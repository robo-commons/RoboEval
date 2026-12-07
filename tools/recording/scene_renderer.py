"""MuJoCo offscreen renderer for static scenes with animated camera.

Instantiates a RoboEval task environment, resets it once, then sweeps
the camera along the supplied path while capturing RGB frames.  Frames
are assembled into an MP4 via ffmpeg.
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, List, Dict, Optional, Sequence, Tuple, Type, Union

import mujoco
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def render_scene_video(
    env_cls: Type,
    camera_path: List[Dict[str, float]],
    width: int,
    height: int,
    fps: int,
    duration: float,
    output_path: str | Path,
    seed: int = 42,
    lookat: Tuple[float, float, float] = (1.0, 0.0, 1.0),
) -> Path:
    """Render a static MuJoCo scene with an animated camera fly-by.

    Parameters
    ----------
    env_cls:
        A RoboEvalEnv subclass to instantiate.
    camera_path:
        Pre-computed list of ``{azimuth, elevation, distance}`` dicts,
        one per frame.  If the list is shorter than *num_frames* it is
        cycled; if longer it is truncated.
    width, height:
        Output resolution in pixels.
    fps:
        Frames per second for the output video.
    duration:
        Video duration in seconds.
    output_path:
        Destination ``.mp4`` file path.
    seed:
        Environment reset seed.
    lookat:
        Camera look-at target ``(x, y, z)``.

    Returns
    -------
    Path
        The written MP4 file path.
    """
    from gymnasium.envs.mujoco.mujoco_rendering import OffScreenViewer
    from mojo import Mojo
    from roboeval.roboeval_renderer import RoboEvalRenderer
    from roboeval.action_modes import JointPositionActionMode
    from roboeval.robots.configs.panda import SinglePanda

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    num_frames = int(fps * duration)

    # --- Instantiate env ---------------------------------------------------
    env = env_cls(
        action_mode=JointPositionActionMode(
            floating_base=True,
            absolute=True,
            block_until_reached=True,
            floating_dofs=[],
        ),
        render_mode="rgb_array",
        control_frequency=50,
        robot_cls=SinglePanda,
    )
    env.reset(seed=seed)

    # --- Custom offscreen viewer (reuses pattern from tools/render_video.py)
    class _OffScreenViewer(OffScreenViewer):
        """Thin wrapper that always returns rgb_array."""

        def render(self, render_mode=None, camera_id=None, camera_name=None):
            return super().render("rgb_array", camera_id=camera_id)

    class _DemoRenderer(RoboEvalRenderer):
        """Offscreen renderer with camera access."""

        def __init__(self, mojo: "Mojo", w: int, h: int):
            super().__init__(mojo)
            # OffScreenViewer reads dimensions from model.vis.global_
            self.model.vis.global_.offwidth = w
            self.model.vis.global_.offheight = h
            self.viewer = _OffScreenViewer(
                self.model, self.data,
            )

        def _get_viewer(self, render_mode=None):
            self.viewer.make_context_current()
            return self.viewer

        def close(self):
            super().close()
            self.viewer.close()

    demo_renderer = _DemoRenderer(env.mojo, width, height)
    env.mujoco_renderer = demo_renderer

    # --- Quality flags -----------------------------------------------------
    try:
        demo_renderer.viewer.scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not enable shadows: %s", exc)

    try:
        demo_renderer.model.vis.quality.offsamples = 4
    except Exception as exc:
        logger.warning("Could not set 4x multisampling: %s", exc)

    # --- Pure black background: disable fog, black haze, clip ground plane ---
    try:
        demo_renderer.viewer.scn.flags[mujoco.mjtRndFlag.mjRND_FOG] = 0
    except Exception as exc:
        logger.warning("Could not disable fog: %s", exc)
    try:
        demo_renderer.model.vis.rgba.haze[:] = [0.0, 0.0, 0.0, 1.0]
    except Exception as exc:
        logger.warning("Could not set haze to black: %s", exc)
    try:
        demo_renderer.model.vis.map.znear = 0.01
        demo_renderer.model.vis.map.zfar = 50.0
    except Exception as exc:
        logger.warning("Could not set clip planes: %s", exc)
    # Hide the floor geom so there's no horizon line at all
    try:
        floor_id = mujoco.mj_name2id(
            demo_renderer.model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
        )
        if floor_id >= 0:
            # Move to non-rendered group (group 3 = collision only)
            demo_renderer.model.geom_group[floor_id] = 3
    except Exception as exc:
        logger.warning("Could not hide floor geom: %s", exc)

    cam = demo_renderer.viewer.cam
    cam.lookat[:] = list(lookat)

    # --- Render frames -----------------------------------------------------
    rgb_frames: list[np.ndarray] = []
    for i in range(num_frames):
        idx = i % len(camera_path)
        frame_cfg = camera_path[idx]
        cam.azimuth = frame_cfg["azimuth"]
        cam.elevation = frame_cfg["elevation"]
        cam.distance = frame_cfg["distance"]
        rgb_frames.append(env.render())

    # --- Assemble MP4 via ffmpeg -------------------------------------------
    with tempfile.TemporaryDirectory() as tmpdir:
        for i, rgb in enumerate(rgb_frames):
            Image.fromarray(rgb).save(f"{tmpdir}/{i:06d}.png")
        cmd = (
            f"ffmpeg -y -r {fps} -pattern_type glob "
            f"-i '{tmpdir}/*.png' -c:v libx264 -pix_fmt yuv420p "
            f"'{output_path}'"
        )
        subprocess.run(cmd, shell=True, check=True, capture_output=True)

    env.close()
    return output_path


def load_optimal_camera(class_name: str) -> Optional[Dict]:
    """Load pre-computed optimal camera params from goal_states/ index."""
    index_path = Path("output/goal_states/index.json")
    if not index_path.exists():
        return None
    try:
        import json
        index = json.loads(index_path.read_text())
        return index.get(class_name, {}).get("camera")
    except Exception:
        return None


def render_from_code_file(
    code_path: str | Path,
    camera_path: List[Dict[str, float]],
    width: int,
    height: int,
    fps: int,
    duration: float,
    output_path: str | Path,
    seed: int = 42,
    lookat: Tuple[float, float, float] = (1.0, 0.0, 1.0),
    class_name: Optional[str] = None,
) -> Path:
    """Render a video from a SimGen-generated .py file.

    Loads the task class dynamically from the code file. If class_name is
    provided and optimal camera params exist in goal_states/, uses them
    to override lookat and rebuild the camera path with scene-specific
    distance and elevation.
    """
    from tools.recording.result_loader import load_task_class_from_file

    code_path = Path(code_path)
    env_cls = load_task_class_from_file(code_path)
    if env_cls is None:
        raise RuntimeError(f"Could not load task class from {code_path}")

    # Try to load optimal camera params for this task
    if class_name:
        optimal = load_optimal_camera(class_name)
        if optimal:
            lookat = tuple(optimal["lookat"])
            # Rebuild camera path with optimal distance/elevation
            num_frames = len(camera_path)
            if num_frames > 0:
                # Preserve the azimuth sweep from the original path but
                # override distance and elevation with optimal values
                opt_dist = optimal["distance"]
                opt_elev = optimal["elevation"]
                from tools.recording import camera_paths
                start_az = camera_path[0]["azimuth"]
                end_az = camera_path[-1]["azimuth"]
                camera_path = camera_paths.pan_flyby(
                    num_frames=num_frames,
                    start_azimuth=start_az,
                    end_azimuth=end_az,
                    start_elevation=opt_elev + 10.0,
                    end_elevation=opt_elev,
                    start_distance=opt_dist + 0.8,
                    end_distance=opt_dist,
                )

    return render_scene_video(
        env_cls=env_cls,
        camera_path=camera_path,
        width=width,
        height=height,
        fps=fps,
        duration=duration,
        output_path=output_path,
        seed=seed,
        lookat=lookat,
    )
