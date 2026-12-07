#!/usr/bin/env python3
"""Render goal-state videos from task code files.

Loads each task, resets it, then places all cubes at their goal positions
before rendering the 360° orbit. Works with both explicit _GOAL_POSITIONS
arrays and computed goal attributes.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Optional

import mujoco
import numpy as np

from tools.recording.result_loader import load_task_class_from_file
from tools.recording.extract_goal_states import compute_optimal_camera
from tools.recording.camera_paths import pan_flyby
from tools.recording.config import RESOLUTION_PRESETS


def _is_single_column(goal_positions) -> bool:
    """Check if all goal positions share the same X,Y (single vertical tower)."""
    if not goal_positions or len(goal_positions) < 2:
        return False
    positions = [np.array(p, dtype=float) for p in goal_positions]
    xy_ref = positions[0][:2]
    return all(np.allclose(p[:2], xy_ref, atol=0.01) for p in positions)


def _place_cubes_at_goals(env, tower_y_shift: float = -0.08) -> bool:
    """Place all cubes at their goal positions after env.reset().

    Only applies a y-shift to single-column tower/stacking tasks
    (where all cubes share the same X,Y) to move them away from
    the robot gripper at y=0. Multi-column and flat arrangements
    are placed without any shift.

    Returns True if placement succeeded.
    """
    identity_quat = np.array([0.0, 0.0, 0.0, 1.0])
    no_shift = np.array([0.0, 0.0, 0.0], dtype=float)
    tower_shift = np.array([0.0, tower_y_shift, 0.0], dtype=float)

    # Try to get cubes list
    cubes = getattr(env, "cubes", None)
    if cubes is None:
        # Try other common attribute names
        for attr in ["_cubes", "blocks", "_blocks"]:
            cubes = getattr(env, attr, None)
            if cubes is not None:
                break
    if cubes is None:
        return False

    # Strategy 1: Explicit _GOAL_POSITIONS array
    goal_positions = getattr(env, "_GOAL_POSITIONS", None)
    if goal_positions is not None and len(goal_positions) >= len(cubes):
        shift = tower_shift if _is_single_column(goal_positions) else no_shift
        for i, cube in enumerate(cubes):
            pos = np.array(goal_positions[i], dtype=float) + shift
            cube.set_pose(position=pos, quat=identity_quat)
        env._mojo.physics.forward()
        return True

    # Strategy 2: _goal_positions (lowercase, computed in _initialize_env)
    goal_positions = getattr(env, "_goal_positions", None)
    if goal_positions is not None and len(goal_positions) >= len(cubes):
        if isinstance(goal_positions, dict):
            goal_list = list(goal_positions.values())
        else:
            goal_list = list(goal_positions)
        shift = tower_shift if _is_single_column(goal_list) else no_shift
        for i, cube in enumerate(cubes):
            if i < len(goal_list):
                pos = np.array(goal_list[i], dtype=float) + shift
                cube.set_pose(position=pos, quat=identity_quat)
        env._mojo.physics.forward()
        return True

    # Strategy 3: Circle tasks with ring + center + inside positions (never towers)
    ring_pos = getattr(env, "_goal_ring_positions", None)
    center_pos = getattr(env, "_goal_center_position", None)
    inside_pos = getattr(env, "_goal_inside_positions", None)
    if ring_pos is not None:
        all_goals = list(ring_pos)
        if inside_pos is not None:
            all_goals.extend(inside_pos)
        if center_pos is not None:
            all_goals.append(center_pos)
        if len(all_goals) >= len(cubes):
            for i, cube in enumerate(cubes):
                pos = np.array(all_goals[i], dtype=float)
                cube.set_pose(position=pos, quat=identity_quat)
            env._mojo.physics.forward()
            return True

    # Strategy 3b: Corner target tasks (never towers)
    corner_targets = getattr(env, "_corner_targets", None)
    if corner_targets is not None and len(corner_targets) >= len(cubes):
        for i, cube in enumerate(cubes):
            pos = np.array(corner_targets[i], dtype=float)
            cube.set_pose(position=pos, quat=identity_quat)
        env._mojo.physics.forward()
        return True

    # Strategy 4: Reconstruct from class constants (always a single column tower)
    goal_quats = getattr(env, "_GOAL_QUATS", None) or getattr(env, "_goal_quats", None)
    if goal_positions is None:
        center_x = getattr(env, "_CENTER_X", None)
        center_y = getattr(env, "_CENTER_Y", None)
        base_z = getattr(env, "_BASE_Z", None)
        cube_size = getattr(env, "_CUBE_SIZE", 0.04)

        if center_x is not None and center_y is not None and base_z is not None:
            positions = []
            for i in range(len(cubes)):
                positions.append(np.array([
                    float(center_x), float(center_y),
                    float(base_z) + i * float(cube_size)
                ], dtype=float) + tower_shift)
            for i, cube in enumerate(cubes):
                q = identity_quat
                if goal_quats is not None and i < len(goal_quats):
                    q = np.array(goal_quats[i], dtype=float)
                cube.set_pose(position=positions[i], quat=q)
            env._mojo.physics.forward()
            return True

    # Strategy 5: Tilted cube (not a tower — no shift)
    cube_target = getattr(env, "cube_target", None)
    cube_support_left = getattr(env, "cube_support_left", None)
    cube_support_right = getattr(env, "cube_support_right", None)
    if cube_target is not None and cube_support_left is not None:
        cx = getattr(env, "_CENTER_X", 0.55)
        cy = getattr(env, "_CENTER_Y", 0.0)
        sy = getattr(env, "_SUPPORT_Y_OFFSET", 0.035)
        sz = getattr(env, "_SUPPORT_Z", 0.97)
        tz = getattr(env, "_TARGET_Z", 1.02)
        tilt_deg = getattr(env, "_TARGET_TILT_DEG", 45.0)
        tilt_rad = float(np.radians(tilt_deg))
        tilt_quat = np.array([np.sin(tilt_rad / 2), 0.0, 0.0, np.cos(tilt_rad / 2)])
        cube_support_left.set_pose(
            position=np.array([cx, cy + sy, sz], dtype=float), quat=identity_quat)
        cube_support_right.set_pose(
            position=np.array([cx, cy - sy, sz], dtype=float), quat=identity_quat)
        cube_target.set_pose(
            position=np.array([cx, cy, tz], dtype=float), quat=tilt_quat)
        env._mojo.physics.forward()
        return True

    # Strategy 5b: SumToTen (not a tower — no shift)
    target_digits = getattr(env, "_TARGET_DIGITS", None)
    face_dir = getattr(env, "_FACE_DIR_WORLD", None)
    if target_digits is not None and face_dir is not None and len(cubes) == 2:
        base_z = getattr(env, "_CUBE_BASE_Z", 0.97)
        spacing = 0.06
        for i, cube in enumerate(cubes):
            y_off = spacing * (i - 0.5)
            cube.set_pose(
                position=np.array([0.55, y_off, base_z], dtype=float),
                quat=identity_quat)
        env._mojo.physics.forward()
        orient_fn = getattr(env, "_orient_cube_to_show_digit", None)
        if orient_fn:
            for i, (cube, digit) in enumerate(zip(cubes, target_digits)):
                try:
                    q = orient_fn(cube, digit, np.array(face_dir, dtype=float))
                    pos = cube.body.get_position()
                    cube.set_pose(position=pos, quat=q)
                except Exception:
                    pass
            env._mojo.physics.forward()
        return True

    # Strategy 6: Offsets dict (smiley-face — not a tower, no shift)
    offsets = getattr(env, "_offsets", None)
    anchor = getattr(env, "_mouth_center_goal", None) or getattr(env, "_anchor_goal", None)
    if offsets is not None and anchor is not None:
        role_to_cube = getattr(env, "_role_to_cube", {})
        for role, cube in role_to_cube.items():
            if role not in offsets:
                cube.set_pose(position=np.array(anchor, dtype=float), quat=identity_quat)
            else:
                pos = np.array(anchor, dtype=float) + np.array(offsets[role], dtype=float)
                cube.set_pose(position=pos, quat=identity_quat)
        env._mojo.physics.forward()
        return True

    return False


def _extract_cube_positions(env) -> list:
    """Extract current cube positions for camera computation."""
    cubes = getattr(env, "cubes", None) or getattr(env, "_cubes", [])
    positions = []
    for cube in cubes:
        try:
            pos = cube.body.get_position()
            positions.append({
                "name": str(cube),
                "position": [float(pos[0]), float(pos[1]), float(pos[2])],
            })
        except Exception:
            pass
    return positions


def render_goal_state_video(
    code_path: Path,
    output_path: Path,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    duration: float = 8.0,
    seed: int = 42,
) -> Optional[Path]:
    """Load task, place cubes at goals, render 360° orbit."""
    from tools.recording.scene_renderer import render_scene_video

    env_cls = load_task_class_from_file(code_path)
    if env_cls is None:
        return None

    from roboeval.action_modes import JointPositionActionMode
    from roboeval.robots.configs.panda import SinglePanda

    # First pass: instantiate, reset, place at goals, extract camera params
    env = env_cls(
        action_mode=JointPositionActionMode(
            floating_base=True, absolute=True,
            block_until_reached=True, floating_dofs=[],
        ),
        render_mode="rgb_array",
        control_frequency=50,
        robot_cls=SinglePanda,
    )
    env.reset(seed=seed)
    placed = _place_cubes_at_goals(env)
    if not placed:
        print(f"  WARNING: Could not find goal positions, rendering as-is")

    objects = _extract_cube_positions(env)
    cam = compute_optimal_camera(objects)
    env.close()

    # Second pass: render with goal-state placement via patched class
    original_on_reset = env_cls._on_reset

    def _goal_state_on_reset(self):
        """Patched _on_reset that places cubes at goal positions and settles physics."""
        original_on_reset(self)
        _place_cubes_at_goals(self)
        # Step physics to let blocks settle onto surfaces
        for _ in range(200):
            mujoco.mj_step(self._mojo.physics.model.ptr, self._mojo.physics.data.ptr)

    env_cls._on_reset = _goal_state_on_reset

    num_frames = int(fps * duration)
    lookat = tuple(cam["lookat"])
    camera_path = pan_flyby(
        num_frames=num_frames,
        start_azimuth=45.0,
        end_azimuth=405.0,
        start_elevation=cam["elevation"] + 10.0,
        end_elevation=cam["elevation"],
        start_distance=cam["distance"] + 0.8,
        end_distance=cam["distance"],
    )

    try:
        result = render_scene_video(
            env_cls=env_cls,
            camera_path=camera_path,
            width=width, height=height,
            fps=fps, duration=duration,
            output_path=output_path,
            seed=seed, lookat=lookat,
        )
    finally:
        # Restore original _on_reset
        env_cls._on_reset = original_on_reset

    return result


def main():
    import sys
    tasks_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("Tasks")
    output_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("output/Good_Tasks")
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(tasks_dir.glob("*.py"))
    print(f"Found {len(files)} task files in {tasks_dir}")

    for i, code_path in enumerate(files, 1):
        class_name = code_path.stem
        out_file = output_dir / f"{class_name}.mp4"
        print(f"[{i}/{len(files)}] {class_name}")

        result = render_goal_state_video(code_path, out_file)
        if result:
            print(f"  -> {out_file}")
        else:
            print(f"  FAILED")

    print("Done.")


if __name__ == "__main__":
    main()
