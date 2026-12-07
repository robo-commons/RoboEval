from __future__ import annotations
import numpy as np
from typing import Dict
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval
from roboeval.utils.cube_factory import ensure_cubes
from roboeval.envs.props.semantic_cube import SemanticCube

class ABCDEFWallBuildingTask(RoboEvalEnv, MetricRolloutEval):
    """
    Arrange six lettered cubes into a 2×3 rectangular wall with three cubes on the bottom row
    and three on the top. Ensure the camera-facing letters read A, B, C on the bottom row
    (left to right) and D, E, F on the top row (left to right).

    Sequential Sub-Goals:
        1. Place A, B, C on the bottom row in left-to-right order (+Y to -Y), letters readable.
        2. Stack D on A, E on B, F on C, letters readable.
        3. Release all cubes (no cube held in any gripper).
    """

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}

    # Use the BACK face (-X) for readability in a stacked "wall" (top faces occluded for bottom row)
    _FACE_DIR_WORLD = np.array([-1.0, 0.0, 0.0], dtype=float)

    # Geometry constants (Colored/Semantic cube is 4cm)
    _CUBE_SIZE = 0.04
    _Z_BOTTOM = 0.97
    _Z_TOP = 0.97 + 0.04  # one cube above
    _X_CENTER = 0.55
    _Y_SPACING = 0.06  # safe spacing for stable placement/stacking

    # Tolerances for success checks
    _POS_TOL_XY = 0.03
    _POS_TOL_Z = 0.03

    def _initialize_env(self):
        # Create props (Table already exists in preset)
        self.table = self._preset.get_props(Table)[0]

        # Create six semantic (lettered) cubes: A-F
        self._letters = list("ABCDEF")
        cubes_info = ensure_cubes("".join(self._letters), universe="ABCDEFGHIJKLMNOPQRSTUVWXYZ")

        self.cubes = []
        self._cube_target_letter = []
        for ch in self._letters:
            cube = SemanticCube(
                self._mojo,
                xml_path=str(cubes_info[ch]["xml"]),
                labels=cubes_info[ch]["labels"],
            )
            self.cubes.append(cube)
            self._cube_target_letter.append(ch)

        # Precompute goal positions in reading order:
        # Bottom row: A(left),B(mid),C(right); Top row: D(left),E(mid),F(right)
        ys = np.array([+self._Y_SPACING, 0.0, -self._Y_SPACING], dtype=float)
        self._goal_positions = {
            "A": np.array([self._X_CENTER, ys[0], self._Z_BOTTOM], dtype=float),
            "B": np.array([self._X_CENTER, ys[1], self._Z_BOTTOM], dtype=float),
            "C": np.array([self._X_CENTER, ys[2], self._Z_BOTTOM], dtype=float),
            "D": np.array([self._X_CENTER, ys[0], self._Z_TOP], dtype=float),
            "E": np.array([self._X_CENTER, ys[1], self._Z_TOP], dtype=float),
            "F": np.array([self._X_CENTER, ys[2], self._Z_TOP], dtype=float),
        }

        # For collision-based "stacked-on" checks
        self._stack_pairs = [("D", "A"), ("E", "B"), ("F", "C")]

        # ⚠️ CRITICAL: Initialize metrics with FULL signature
        self._metric_init(
            track_vel_sync=True,
            track_vertical_sync=True,
            track_slippage=True,
            slip_objects=self.cubes,
            robot=self.robot,
            slip_sample_window=20,
            track_collisions=True,
        )

    def _set_cube_goal_pose(self, cube: SemanticCube, target_letter: str, pos: np.ndarray):
        """Place cube at pos and orient so target_letter is readable on the intended face."""
        # Find which face contains the target letter for THIS cube type
        face_idx = None
        for fi, lab in enumerate(cube._labels):
            if lab == target_letter:
                face_idx = fi
                break

        if face_idx is not None:
            q = cube.get_orientation_for_face_and_glyph(
                face_idx=face_idx,
                face_dir_world=self._FACE_DIR_WORLD,
            )
            cube.set_pose(position=pos, quat=q.elements)
        else:
            # Defensive fallback (should not happen if ensure_cubes worked correctly)
            cube.set_pose(position=pos, quat=np.array([1.0, 0.0, 0.0, 0.0], dtype=float))

    def _on_reset(self):
        # 1. Re-initialize metrics (REQUIRED on every reset)
        self._metric_init(
            track_vel_sync=True,
            track_vertical_sync=True,
            track_slippage=True,
            slip_objects=self.cubes,
            robot=self.robot,
            slip_sample_window=20,
            track_collisions=True,
        )

        # 2. Deterministic randomization
        rng = np.random.default_rng(self.seed)

        # 3. Random UNSOLVED placements within workspace bounds, on table (no stacking)
        x_low, x_high = 0.40, 0.70
        y_low, y_high = -0.25, 0.25
        z_base = self._Z_BOTTOM

        # Keep cubes separated and away from all goal XY locations so reset cannot be "solved"
        min_sep_xy = 0.075
        min_goal_clear_xy = 0.09

        goal_xy = np.array([self._goal_positions[ch][:2] for ch in self._letters], dtype=float)
        chosen_xy = []

        def sample_xy():
            for _ in range(2000):
                xy = np.array([rng.uniform(x_low, x_high), rng.uniform(y_low, y_high)], dtype=float)
                if np.min(np.linalg.norm(goal_xy - xy[None, :], axis=1)) < min_goal_clear_xy:
                    continue
                if chosen_xy:
                    prev = np.array(chosen_xy, dtype=float)
                    if np.min(np.linalg.norm(prev - xy[None, :], axis=1)) < min_sep_xy:
                        continue
                return xy
            # Fallback: spread along Y deterministically (still away from goals by construction)
            k = len(chosen_xy)
            return np.array([x_low + 0.02 + 0.02 * k, y_high - 0.08 * k], dtype=float)

        # Force semantic NOT readable by orienting each target letter to face +X (opposite of required -X)
        opposite_face_dir = -self._FACE_DIR_WORLD  # +X

        for cube, target_letter in zip(self.cubes, self._cube_target_letter):
            xy = sample_xy()
            chosen_xy.append(xy)
            pos = np.array([xy[0], xy[1], z_base], dtype=float)

            face_idx = None
            for fi, lab in enumerate(cube._labels):
                if lab == target_letter:
                    face_idx = fi
                    break

            if face_idx is not None:
                q = cube.get_orientation_for_face_and_glyph(face_idx=face_idx, face_dir_world=opposite_face_dir)
                cube.set_pose(position=pos, quat=q.elements)
            else:
                cube.set_pose(position=pos, quat=np.array([1.0, 0.0, 0.0, 0.0], dtype=float))

        for _ in range(80):
            self._mojo.step()

        # 5. Initialize subgoals to False
        for idx in range(3):
            self._metric_stage(idx, False)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    def _success(self) -> bool:
        # ⚠️ CRITICAL: RESET success flag at START
        self._success_check = False

        # Defensive checks - _success() is called during reset!
        if not hasattr(self, "cubes") or not hasattr(self, "table") or not hasattr(self, "_goal_positions"):
            return False

        # Helper: position closeness
        def _pos_close(actual: np.ndarray, target: np.ndarray) -> bool:
            dxy = np.linalg.norm(actual[:2] - target[:2])
            dz = abs(actual[2] - target[2])
            return (dxy <= self._POS_TOL_XY) and (dz <= self._POS_TOL_Z)

        # 1) Spatial: bottom row positions and on-table contact
        bottom_ok = True
        for i, letter in enumerate(["A", "B", "C"]):
            cube = self.cubes[i]
            actual = cube.body.get_position()
            if not _pos_close(actual, self._goal_positions[letter]):
                bottom_ok = False
                break
            # ensure bottom cubes are on the table surface (collision is reliable)
            if not cube.is_colliding(self.table.table_top):
                bottom_ok = False
                break

        # 2) Spatial: top row positions and stacked contact (on corresponding bottom cube)
        top_ok = True
        for i, (top_letter, bottom_letter) in enumerate(self._stack_pairs):
            top_cube = self.cubes[3 + i]
            bottom_cube = self.cubes[i]

            actual_top = top_cube.body.get_position()
            if not _pos_close(actual_top, self._goal_positions[top_letter]):
                top_ok = False
                break

            # stacked: top collides with bottom and should not be colliding with table top
            if (not top_cube.is_colliding(bottom_cube)) or top_cube.is_colliding(self.table.table_top):
                top_ok = False
                break

        # 3) Semantic: letters readable on intended face direction
        semantic_ok = True
        for cube, target_letter in zip(self.cubes, self._cube_target_letter):
            if not cube.is_face_readable(target_letter, face_dir=self._FACE_DIR_WORLD):
                semantic_ok = False
                break

        # 4) Released: no cube held
        released = not any(
            self.robot.is_gripper_holding_object(obj, s)
            for obj in self.cubes
            for s in self.robot.grippers
        )

        # Subgoals / stages
        if bottom_ok and semantic_ok:
            self._metric_stage(0, True)
        if bottom_ok and top_ok and semantic_ok:
            self._metric_stage(1, True)
        if bottom_ok and top_ok and semantic_ok and released:
            self._metric_stage(2, True)

        positions_ok = bool(bottom_ok and top_ok)
        self._success_check = bool(positions_ok and semantic_ok and released)

        # Metrics payloads
        target_distance = {}
        pose_error = {}
        for cube, letter in zip(self.cubes, self._cube_target_letter):
            target_pos = self._goal_positions[letter]
            actual_pos = cube.body.get_position()
            err = float(np.linalg.norm(actual_pos - target_pos))
            target_distance[letter] = err
            pose_error[letter] = err

        # Finalize metrics at END (MUST be last metric call before return)
        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance=target_distance,
            pose_error=pose_error,
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
