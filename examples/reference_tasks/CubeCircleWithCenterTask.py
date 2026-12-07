from __future__ import annotations
import numpy as np
from typing import Dict
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval

class CubeCircleWithCenterTask(RoboEvalEnv, MetricRolloutEval):
    """
    Arrange multiple cubes to form a circular ring with an approximate radius of 8 cm
    on the workspace surface, then place one additional cube at the center of the circle.

    Sequential Sub-Goals:
        1. Form a circular ring of cubes (radius ≈ 0.08 m) on the table surface.
        2. Place one cube at the center of the ring (on the table surface).
    """

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}

    # Task geometry
    _CENTER_XY = np.array([0.55, 0.00], dtype=float)
    _BASE_Z = 0.97  # ColoredCube base z on table
    _RING_RADIUS = 0.08

    # Task sizing (explicit, deterministic)
    _NUM_RING = 8
    _NUM_CUBES = _NUM_RING + 1

    # Success tolerances
    _CENTER_TOL_XY = 0.02          # 2 cm from center
    _RING_TOL_RADIAL = 0.015       # ±1.5 cm around the 8 cm radius
    _ON_TABLE_Z_TOL = 0.02         # loose z tolerance
    _MIN_RING_NEIGHBOR_DIST = 0.035  # avoid heavy overlaps (cube size is 0.04)

    def _initialize_env(self):
        # Create props (Table already exists in preset)
        self.table = self._preset.get_props(Table)[0]

        # Create cubes (ONLY allowed asset: cube -> use ColoredCube)
        self.cubes = [ColoredCube(self._mojo) for _ in range(self._NUM_CUBES)]

        # Precompute goal positions (deterministic)
        angles = np.linspace(0.0, 2.0 * np.pi, self._NUM_RING, endpoint=False)
        ring_xy = np.stack(
            [
                self._CENTER_XY[0] + self._RING_RADIUS * np.cos(angles),
                self._CENTER_XY[1] + self._RING_RADIUS * np.sin(angles),
            ],
            axis=1,
        )
        self._goal_ring_positions = [
            np.array([xy[0], xy[1], self._BASE_Z], dtype=float) for xy in ring_xy
        ]
        self._goal_center_position = np.array(
            [self._CENTER_XY[0], self._CENTER_XY[1], self._BASE_Z], dtype=float
        )

        # Color scheme (purely cosmetic; success is geometric)
        # Last cube is colored red in the default goal layout.
        for i, c in enumerate(self.cubes):
            c.set_color("red" if i == (self._NUM_CUBES - 1) else "blue")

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

        # 3. Randomize object poses into UNSOLVED configurations within workspace bounds
        for i, c in enumerate(self.cubes):
            c.set_color("red" if i == (self._NUM_CUBES - 1) else "blue")

        # Workspace bounds
        x_low, x_high = 0.40, 0.70
        y_low, y_high = -0.25, 0.25
        z = float(self._BASE_Z)

        # Keep cubes separated enough to avoid heavy overlaps while still feasible
        min_xy_sep = 0.06  # > cube size (0.04), helps stability
        max_attempts = 50

        def sample_positions() -> list[np.ndarray]:
            positions: list[np.ndarray] = []
            for _ in range(self._NUM_CUBES):
                for _try in range(2000):
                    x = float(rng.uniform(x_low, x_high))
                    y = float(rng.uniform(y_low, y_high))
                    p = np.array([x, y, z], dtype=float)
                    if all(float(np.linalg.norm(p[:2] - q[:2])) >= min_xy_sep for q in positions):
                        positions.append(p)
                        break
                else:
                    # Fallback: if we failed to find a separated sample, relax and accept any point
                    x = float(rng.uniform(x_low, x_high))
                    y = float(rng.uniform(y_low, y_high))
                    positions.append(np.array([x, y, z], dtype=float))
            return positions

        def yaw_to_quat(yaw: float) -> np.ndarray:
            # Quaternion format: [w, x, y, z], yaw about +Z
            return np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], dtype=float)

        # Resample until reset state is not already successful
        for _ in range(max_attempts):
            positions = sample_positions()

            # Apply poses
            for i, c in enumerate(self.cubes):
                yaw = float(rng.uniform(-np.pi, np.pi))
                c.set_pose(position=positions[i], quat=yaw_to_quat(yaw))

            # Physics settling
            for _ in range(50):
                self._mojo.step()

            # Ensure NOT solved after reset
            if not self._success():
                break

        # 5. Initialize subgoals to False
        for idx in range(2):
            self._metric_stage(idx, False)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    def _success(self) -> bool:
        # ⚠️ CRITICAL: RESET success flag at START
        self._success_check = False

        # Defensive checks - _success() is called during reset!
        if not hasattr(self, "cubes") or not hasattr(self, "table"):
            return False

        if len(self.cubes) < 2:
            return False

        center_xy = self._CENTER_XY

        # Require cubes to be on the table surface (prevents stacking as "ring")
        for c in self.cubes:
            if not c.is_colliding(self.table.table_top):
                self._final_metrics = self._metric_finalize(
                    success_flag=False,
                    target_distance={"on_table": 1.0},
                    pose_error={},
                )
                return False

        # Identify the "center cube" as the cube closest to the target center (permutation-invariant)
        positions = [c.body.get_position().copy() for c in self.cubes]
        dists_to_center = [float(np.linalg.norm(p[:2] - center_xy)) for p in positions]
        center_idx = int(np.argmin(dists_to_center))
        center_pos = positions[center_idx]

        center_ok = (
            dists_to_center[center_idx] <= self._CENTER_TOL_XY
            and abs(float(center_pos[2]) - self._BASE_Z) <= self._ON_TABLE_Z_TOL
        )

        # Remaining cubes are expected to form the ring
        ring_indices = [i for i in range(len(self.cubes)) if i != center_idx]
        ring_positions = [positions[i] for i in ring_indices]

        # Radial constraint
        radial = np.array([np.linalg.norm(p[:2] - center_xy) for p in ring_positions], dtype=float)
        radial_err = np.abs(radial - self._RING_RADIUS)
        ring_radial_ok = bool(np.all(radial_err <= self._RING_TOL_RADIAL))

        # Angular coverage constraint (avoid clustering; still fairly permissive)
        angles = np.array(
            [np.arctan2((p[1] - center_xy[1]), (p[0] - center_xy[0])) for p in ring_positions],
            dtype=float,
        )
        angles = np.sort((angles + 2.0 * np.pi) % (2.0 * np.pi))
        if len(angles) >= 3:
            diffs = np.diff(np.concatenate([angles, angles[:1] + 2.0 * np.pi]))
            expected_gap = (2.0 * np.pi) / float(len(angles))
            max_gap_ok = bool(np.max(diffs) <= 1.6 * expected_gap)
            min_gap_ok = bool(np.min(diffs) >= 0.2 * expected_gap)
            ring_angle_ok = max_gap_ok and min_gap_ok
        else:
            ring_angle_ok = False

        # Minimum neighbor distance (reduce overlaps)
        min_pair_dist_ok = True
        for i in range(len(ring_positions)):
            for j in range(i + 1, len(ring_positions)):
                dij = float(np.linalg.norm(ring_positions[i][:2] - ring_positions[j][:2]))
                if dij < self._MIN_RING_NEIGHBOR_DIST:
                    min_pair_dist_ok = False
                    break
            if not min_pair_dist_ok:
                break

        ring_ok = bool(ring_radial_ok and ring_angle_ok and min_pair_dist_ok)

        # Released gripper condition
        released = not any(
            self.robot.is_gripper_holding_object(obj, s)
            for obj in self.cubes
            for s in self.robot.grippers
        )

        # Subgoal metrics
        if ring_ok:
            self._metric_stage(0, True)
        if ring_ok and center_ok:
            self._metric_stage(1, True)

        # Final success
        self._success_check = bool(ring_ok and center_ok and released)

        # Metrics payload
        mean_radial_err = float(np.mean(radial_err)) if len(radial_err) > 0 else float("inf")
        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance={
                "center_xy_error": float(dists_to_center[center_idx]),
                "ring_mean_radial_error": mean_radial_err,
                "ring_max_radial_error": float(np.max(radial_err)) if len(radial_err) > 0 else float("inf"),
            },
            pose_error={
                "center_z_error": float(abs(float(center_pos[2]) - self._BASE_Z)),
            },
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
