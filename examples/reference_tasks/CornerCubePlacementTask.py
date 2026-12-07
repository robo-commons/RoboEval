from __future__ import annotations
import numpy as np
from typing import Dict
from pyquaternion import Quaternion
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval

class CornerCubePlacementTask(RoboEvalEnv, MetricRolloutEval):
    """
    Place four black cubes so that each cube ends up within 4 cm of a distinct corner
    of the table. All four table corners must each have one cube nearby.

    Sequential Sub-Goals:
        1. Place a cube near the back-left corner of the table.
        2. Place a cube near the back-right corner of the table.
        3. Place a cube near the front-left corner of the table.
        4. Place a cube near the front-right corner of the table.
    """

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}

    # Workspace bounds (given): X [0.35, 0.75], Y [-0.30, 0.30]
    _X_MIN, _X_MAX = 0.35, 0.75
    _Y_MIN, _Y_MAX = -0.30, 0.30

    _TABLE_Z = 0.95
    _CUBE_BASE_Z = 0.97  # ColoredCube base Z (given)
    _CORNER_TOL = 0.04   # 4 cm threshold (task spec)

    def _initialize_env(self):
        # Table already exists in preset
        self.table = self._preset.get_props(Table)[0]

        # ⚠️ Asset constraint: ONLY use table + black_cube_1..4
        self.black_cube_1 = ColoredCube(self._mojo)
        self.black_cube_2 = ColoredCube(self._mojo)
        self.black_cube_3 = ColoredCube(self._mojo)
        self.black_cube_4 = ColoredCube(self._mojo)

        self.cubes = [self.black_cube_1, self.black_cube_2, self.black_cube_3, self.black_cube_4]
        for c in self.cubes:
            c.set_color("black")

        # Define the four table "corner target points" (on the table plane).
        # We treat the workspace rectangle as the reachable table area.
        # Corner order (for subgoals/metrics):
        #   0: back-left  (x_min, y_max)
        #   1: back-right (x_min, y_min)
        #   2: front-left (x_max, y_max)
        #   3: front-right(x_max, y_min)
        self._corner_targets = [
            np.array([self._X_MIN, self._Y_MAX, self._TABLE_Z]),
            np.array([self._X_MIN, self._Y_MIN, self._TABLE_Z]),
            np.array([self._X_MAX, self._Y_MAX, self._TABLE_Z]),
            np.array([self._X_MAX, self._Y_MIN, self._TABLE_Z]),
        ]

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

    def _on_reset(self):
        # Keep colors consistent across resets
        for c in self.cubes:
            c.set_color("black")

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

        # 2. ⚠️ CRITICAL: Use deterministic randomization
        rng = np.random.default_rng(self.seed)

        # 3. Place objects in RANDOM *unsolved* positions within required workspace bounds
        #    Bounds for placement per requirements (do not change class-level bounds used by _success()).
        x_min, x_max = 0.40, 0.70
        y_min, y_max = -0.25, 0.25
        z = self._CUBE_BASE_Z

        # Ensure cubes are NOT within corner tolerance of ANY corner target (so _success() is False).
        # Use a margin to be robust to small physics settling.
        min_corner_dist = self._CORNER_TOL + 0.03  # 7 cm away from corners in XY

        def sample_unsolved_xy() -> np.ndarray:
            for _ in range(5000):
                x = float(rng.uniform(x_min, x_max))
                y = float(rng.uniform(y_min, y_max))
                p = np.array([x, y, z], dtype=float)
                if all(self._euclid(p, corner) > min_corner_dist for corner in self._corner_targets):
                    return p
            # Fallback (center-ish), still far from corners
            return np.array([0.55, 0.0, z], dtype=float)

        # Random yaw; keep roll/pitch 0
        for cube in self.cubes:
            pos = sample_unsolved_xy()
            yaw = float(rng.uniform(-np.pi, np.pi))
            q = Quaternion(axis=[0.0, 0.0, 1.0], angle=yaw)
            quat = np.array([q.w, q.x, q.y, q.z], dtype=float)
            cube.set_pose(position=pos, quat=quat)

        # 4. Physics settling
        for _ in range(50):
            self._mojo.step()

        # 5. Initialize subgoals to False
        for idx in range(4):
            self._metric_stage(idx, False)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    @staticmethod
    def _euclid(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a[:2] - b[:2]))

    def _success(self) -> bool:
        # ⚠️ CRITICAL: RESET success flag at START
        self._success_check = False

        # Defensive checks - _success() is called during reset!
        if not hasattr(self, "cubes") or not hasattr(self, "table") or not hasattr(self, "_corner_targets"):
            return False

        # Released gripper condition
        released = not any(
            self.robot.is_gripper_holding_object(obj, s)
            for obj in self.cubes
            for s in self.robot.grippers
        )

        # On-table sanity: each cube should be colliding with the table top
        on_table = all(cube.is_colliding(self.table.table_top) for cube in self.cubes)

        # Corner occupancy (partial credit / stages): each corner has at least one cube within tolerance
        corner_occupied = []
        for corner in self._corner_targets:
            occupied = False
            for cube in self.cubes:
                cube_pos = cube.body.get_position()
                if self._euclid(cube_pos, corner) <= self._CORNER_TOL:
                    occupied = True
                    break
            corner_occupied.append(occupied)

        for i, ok in enumerate(corner_occupied):
            if ok:
                self._metric_stage(i, True)

        # Distinctness requirement: find a one-to-one assignment of cubes to corners within tolerance.
        # Brute-force all 4! permutations (small and dependency-free).
        cube_positions = [c.body.get_position() for c in self.cubes]
        corners = self._corner_targets

        positions_ok = False
        for perm in [
            (0, 1, 2, 3),
            (0, 1, 3, 2),
            (0, 2, 1, 3),
            (0, 2, 3, 1),
            (0, 3, 1, 2),
            (0, 3, 2, 1),
            (1, 0, 2, 3),
            (1, 0, 3, 2),
            (1, 2, 0, 3),
            (1, 2, 3, 0),
            (1, 3, 0, 2),
            (1, 3, 2, 0),
            (2, 0, 1, 3),
            (2, 0, 3, 1),
            (2, 1, 0, 3),
            (2, 1, 3, 0),
            (2, 3, 0, 1),
            (2, 3, 1, 0),
            (3, 0, 1, 2),
            (3, 0, 2, 1),
            (3, 1, 0, 2),
            (3, 1, 2, 0),
            (3, 2, 0, 1),
            (3, 2, 1, 0),
        ]:
            all_within = True
            for cube_i, corner_i in enumerate(perm):
                if self._euclid(cube_positions[cube_i], corners[corner_i]) > self._CORNER_TOL:
                    all_within = False
                    break
            if all_within:
                positions_ok = True
                break

        semantic_ok = True  # No semantic constraints beyond being black cubes (enforced in reset/init)

        self._success_check = bool(positions_ok and semantic_ok and released and on_table)

        # Metrics for finalization
        # - Per-corner: nearest cube distance (XY)
        target_distance = {}
        for ci, corner in enumerate(corners):
            dmin = min(self._euclid(pos, corner) for pos in cube_positions)
            target_distance[f"corner_{ci}_nearest_cube_xy_m"] = float(dmin)

        # - Per-cube: nearest corner distance (XY)
        for bi, pos in enumerate(cube_positions):
            dmin = min(self._euclid(pos, corner) for corner in corners)
            target_distance[f"cube_{bi}_nearest_corner_xy_m"] = float(dmin)

        pose_error = {}  # No orientation requirement

        # Finalize metrics at END (MUST be last metric call before return)
        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance=target_distance,
            pose_error=pose_error,
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
