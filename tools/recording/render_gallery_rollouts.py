#!/usr/bin/env python3
"""Render gallery task rollout videos from safetensors demos.

Replays robot demonstrations offscreen with curriculum camera, captures
frames, and encodes to MP4.

Usage:
    python -m tools.recording.render_gallery_rollouts
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from tools.recording.camera_paths import slow_zoom, orbit_360
from tools.recording.config import VIDEO_TYPE_CONFIGS
from tools.recording.result_loader import load_task_class_from_file
from roboeval.action_modes import JointPositionActionMode
from roboeval.robots.configs.panda import SinglePanda
from roboeval.demonstrations.demo import Demo
from roboeval.demonstrations.demo_player import DemoPlayer


# Map demo folder names to task code files
TASKS = [
    ("GAL-01", "Color_Grouped_Cube_Line", "ColorGroupedCubeLineTask.py"),
    ("GAL-02", "Five_Color_Cube_Tower", "FiveColorCubeTowerTask.py"),
    ("GAL-03", "Sum_To_Ten_Cubes", "SumToTenCubesTask.py"),
    ("GAL-04", "Tilted_Cube_Placement", "TiltedCubePlacementTask.py"),
    ("GAL-05", "Warm_Cool_Cube_Stacking", "WarmCoolCubeStackingTask.py"),
    ("GAL-06", "Yellow_Gradient_Block_Stacking", "YellowGradientBlockStackingTask.py"),
]

DEMOS_DIR = Path("good_demos")
TASKS_DIR = Path("generated_tasks")
OUTPUT_DIR = Path("output/videos/curriculum")


def setup_offscreen_renderer(env, width, height):
    """Attach offscreen renderer with black background and shadows."""
    from gymnasium.envs.mujoco.mujoco_rendering import OffScreenViewer
    from roboeval.roboeval_renderer import RoboEvalRenderer

    class _Viewer(OffScreenViewer):
        def render(self, render_mode=None, camera_id=None, camera_name=None):
            return super().render("rgb_array", camera_id=camera_id)

    class _Renderer(RoboEvalRenderer):
        def __init__(self, mojo, w, h):
            super().__init__(mojo)
            self.model.vis.global_.offwidth = w
            self.model.vis.global_.offheight = h
            self.viewer = _Viewer(self.model, self.data)

        def _get_viewer(self, render_mode=None):
            self.viewer.make_context_current()
            return self.viewer

        def close(self):
            super().close()
            self.viewer.close()

    renderer = _Renderer(env.mojo, width, height)
    env.mujoco_renderer = renderer

    # Quality
    try:
        renderer.viewer.scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
    except Exception:
        pass
    try:
        renderer.model.vis.quality.offsamples = 4
    except Exception:
        pass

    # Black background
    try:
        renderer.viewer.scn.flags[mujoco.mjtRndFlag.mjRND_FOG] = 0
        renderer.model.vis.rgba.haze[:] = [0.0, 0.0, 0.0, 1.0]
        renderer.model.vis.map.znear = 0.01
        renderer.model.vis.map.zfar = 50.0
        floor_id = mujoco.mj_name2id(
            renderer.model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
        )
        if floor_id >= 0:
            renderer.model.geom_group[floor_id] = 3
    except Exception:
        pass

    return renderer


def render_rollout(task_id, task_path, demo_path, output_path,
                   width=1920, height=1080, target_fps=30):
    """Replay a demo and render to video."""
    # Load task and demo
    env_cls = load_task_class_from_file(task_path)
    demo = Demo.from_safetensors(demo_path)

    control_freq = 50
    env = env_cls(
        action_mode=JointPositionActionMode(
            floating_base=True, absolute=True,
            block_until_reached=False, floating_dofs=[],
        ),
        render_mode="rgb_array",
        control_frequency=control_freq,
        robot_cls=SinglePanda,
    )

    renderer = setup_offscreen_renderer(env, width, height)

    # Camera config — orbit_360 for gallery rollouts
    vtc = VIDEO_TYPE_CONFIGS["curriculum_orbit"]
    cam_kwargs = vtc.get("camera_kwargs", {})
    lookat = vtc.get("lookat", (1.0, 0.0, 1.0))
    cam = renderer.viewer.cam
    cam.lookat[:] = list(lookat)

    # Get timesteps
    timesteps = DemoPlayer._get_timesteps_for_replay(demo, env, demo_frequency=500)
    total_steps = len(timesteps)
    print(f"  Timesteps: {total_steps} (at {control_freq}Hz)")

    # Capture frames
    env.reset(seed=demo.seed)
    frame_interval = max(1, control_freq // target_fps)
    estimated_frames = total_steps // frame_interval + 1
    camera_path = orbit_360(estimated_frames, **cam_kwargs)

    rgb_frames = []
    frame_idx = 0
    for step_i, step in enumerate(timesteps):
        action = step.executed_action
        env.step(action, fast=True)

        if step_i % frame_interval == 0 and frame_idx < len(camera_path):
            cfg = camera_path[frame_idx]
            cam.azimuth = cfg["azimuth"]
            cam.elevation = cfg["elevation"]
            cam.distance = cfg["distance"]
            # Sync physics state before rendering
            mujoco.mj_forward(
                env._mojo.physics.model.ptr, env._mojo.physics.data.ptr
            )
            rgb_frames.append(env.render())
            frame_idx += 1

        if step_i % 500 == 0:
            print(f"  Step {step_i}/{total_steps} ({len(rgb_frames)} frames)", flush=True)

    print(f"  Captured {len(rgb_frames)} frames")

    # Encode to MP4
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        for i, rgb in enumerate(rgb_frames):
            Image.fromarray(rgb).save(f"{tmpdir}/{i:06d}.png")
        cmd = [
            "ffmpeg", "-y", "-r", str(target_fps),
            "-pattern_type", "glob", "-i", f"{tmpdir}/*.png",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(output_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)

    env.close()
    return output_path


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for task_id, demo_name, task_file in TASKS:
        task_path = TASKS_DIR / task_file
        demo_folder = DEMOS_DIR / demo_name
        demo_files = sorted(demo_folder.glob("*.safetensors"))

        if not demo_files:
            print(f"[{task_id}] {demo_name}: NO DEMO FILES — skipping")
            continue

        demo_path = demo_files[0]
        out_path = OUTPUT_DIR / f"{task_id}-rollout.mp4"

        print(f"[{task_id}] {demo_name}")
        print(f"  Task: {task_file}")
        print(f"  Demo: {demo_path.name}")

        try:
            result = render_rollout(task_id, task_path, demo_path, out_path)
            print(f"  -> {result}")
        except Exception as e:
            print(f"  FAILED: {e}")
            import traceback
            traceback.print_exc()
        print()

    print("Done.")


if __name__ == "__main__":
    main()
