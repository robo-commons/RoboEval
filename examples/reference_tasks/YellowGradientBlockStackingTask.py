from __future__ import annotations
import numpy as np
from typing import Dict
from pyquaternion import Quaternion
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval


class YellowGradientBlockStackingTask(RoboEvalEnv, MetricRolloutEval):
    """
    Stack 6 blocks into a single vertical tower. Arrange the blocks so their yellow shades
    form a vertical gradient from darkest at the bottom to lightest at the top.

    Sequential Sub-Goals:
        1. Build a stable 6-cube vertical tower at the target location.
        2. Ensure the tower's colors form a darkest-to-lightest yellow gradient bottom-to-top.
    """

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}

    # --- Task constants ---
    _N_CUBES = 6
    _CUBE_SIZE = 0.04
    _BASE_Z = 0.97
    _CENTER_XY = np.array([0.55, 0.00])

    # Distinct yellow shades (dark -> light). Keep as strings; set_color() is called with these.
    _YELLOW_SHADES_DARK_TO_LIGHT = [
        "#8A6A00",  # dark golden yellow
        "#B38300",
        "#D59D00",
        "#F0C02A",
        "#F7E07A",
        "#FFF6C7",  # very light yellow
    ]
    _COLOR_TO_RANK = {c: i for i, c in enumerate(_YELLOW_SHADES_DARK_TO_LIGHT)}

    # Tolerances for success checking
    _XY_TOL = 0.025
    _Z_TOL = 0.020
    _DZ_TOL = 0.020

    def _initialize_env(self):
        # Props (Table already exists in preset)
        self.table = self._preset.get_props(Table)[0]

        # Create objects: 6 ColoredCubes with distinct yellow shades
        self.cubes = [ColoredCube(self._mojo) for _ in range(self._N_CUBES)]
        for cube, col in zip(self.cubes, self._YELLOW_SHADES_DARK_TO_LIGHT):
            cube.set_color(col)

        # Precompute goal stack positions (given by spec)
        self._goal_positions = [
            np.array([0.55, 0.00, 0.97]),
            np.array([0.55, 0.00, 1.01]),
            np.array([0.55, 0.00, 1.05]),
            np.array([0.55, 0.00, 1.09]),
            np.array([0.55, 0.00, 1.13]),
            np.array([0.55, 0.00, 1.17]),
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
        # Ensure cube colors are set on every reset (required)
        for cube, col in zip(self.cubes, self._YELLOW_SHADES_DARK_TO_LIGHT):
            cube.set_color(col)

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

        # 3. Place objects in RANDOM unsolved positions within workspace bounds
        # Workspace: X [0.40, 0.70], Y [-0.25, 0.25], Z base = 0.97
        xmin, xmax = 0.40, 0.70
        ymin, ymax = -0.25, 0.25
        z0 = float(self._BASE_Z)

        # Keep cubes separated to avoid accidental stacking/goal satisfaction
        min_xy_sep = 2.2 * self._CUBE_SIZE  # conservative
        max_tries_total = 2000

        def sample_xy(existing_xy):
            for _ in range(max_tries_total):
                xy = np.array([rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)], dtype=float)
                # Avoid sampling too close to goal XY to reduce chance of "almost-solved" tower
                if np.linalg.norm(xy - self._CENTER_XY) < 0.10:
                    continue
                ok = True
                for e in existing_xy:
                    if np.linalg.norm(xy - e) < min_xy_sep:
                        ok = False
                        break
                if ok:
                    return xy
            # Fallback (still bounded)
            return np.array([rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)], dtype=float)

        # Try a few full-scene resamples if somehow success is achieved after settling
        for _scene_attempt in range(10):
            placed = []
            for i in range(self._N_CUBES):
                xy = sample_xy(placed)
                placed.append(xy)

                # Random yaw; keep upright
                yaw = float(rng.uniform(-np.pi, np.pi))
                q = Quaternion(axis=[0.0, 0.0, 1.0], angle=yaw)
                quat = np.array([q.w, q.x, q.y, q.z], dtype=float)

                # Slight z jitter (still essentially on table)
                z = z0 + float(rng.uniform(-0.001, 0.001))

                self.cubes[i].set_pose(position=np.array([xy[0], xy[1], z], dtype=float), quat=quat)

            # Let physics settle
            for _ in range(100):
                self._mojo.step()

            # Ensure reset does not start in a solved state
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
        if not hasattr(self, "cubes") or not hasattr(self, "table") or len(self.cubes) != self._N_CUBES:
            return False

        # Order cubes by height (bottom -> top)
        positions = [c.body.get_position() for c in self.cubes]
        zs = np.array([p[2] for p in positions], dtype=float)
        order = list(np.argsort(zs))  # bottom to top

        # --- Spatial check: single vertical tower at target XY, correct heights, stable contacts ---
        positions_ok = True

        # XY alignment and Z level checks
        for level, cube_idx in enumerate(order):
            p = positions[cube_idx]
            goal_p = self._goal_positions[level]

            xy_err = np.linalg.norm(p[:2] - goal_p[:2])
            if xy_err > self._XY_TOL:
                positions_ok = False
                break

            if abs(p[2] - goal_p[2]) > self._Z_TOL:
                positions_ok = False
                break

        # Check approximate spacing between consecutive cubes in the z-sorted order
        if positions_ok:
            for level in range(1, self._N_CUBES):
                z_low = positions[order[level - 1]][2]
                z_high = positions[order[level]][2]
                if abs((z_high - z_low) - self._CUBE_SIZE) > self._DZ_TOL:
                    positions_ok = False
                    break

        # Collision/contact checks (table + between cubes)
        if positions_ok:
            bottom = self.cubes[order[0]]
            if not bottom.is_colliding(self.table.table_top):
                positions_ok = False

        if positions_ok:
            # Bottom should be on table, others should not collide with table
            for level in range(1, self._N_CUBES):
                if self.cubes[order[level]].is_colliding(self.table.table_top):
                    positions_ok = False
                    break

        if positions_ok:
            # Each upper cube must collide with the cube directly below it
            for level in range(1, self._N_CUBES):
                upper = self.cubes[order[level]]
                lower = self.cubes[order[level - 1]]
                if not upper.is_colliding(lower):
                    positions_ok = False
                    break

        # --- Semantic check: darkest -> lightest by height ---
        semantic_ok = True
        if positions_ok:
            for level, cube_idx in enumerate(order):
                col = self.cubes[cube_idx].get_color()
                rank = self._COLOR_TO_RANK.get(col, None)
                if rank is None or rank != level:
                    semantic_ok = False
                    break
        else:
            semantic_ok = False

        # Released check
        released = not any(
            self.robot.is_gripper_holding_object(obj, s)
            for obj in self.cubes
            for s in self.robot.grippers
        )

        # Subgoal metrics
        if positions_ok:
            self._metric_stage(0, True)
        if positions_ok and semantic_ok:
            self._metric_stage(1, True)

        # Final success condition
        self._success_check = bool(positions_ok and semantic_ok and released)

        # --- Metrics finalize ---
        # Compute per-level position error relative to the corresponding goal level (by observed z-order).
        target_distance = {}
        pose_error = {}
        for level, cube_idx in enumerate(order):
            cur_p = positions[cube_idx]
            goal_p = self._goal_positions[level]
            err = float(np.linalg.norm(np.array(cur_p) - np.array(goal_p)))
            target_distance[f"level_{level}_cube{int(cube_idx)}_dist"] = err
            pose_error[f"level_{level}_xy_err"] = float(np.linalg.norm(np.array(cur_p[:2]) - goal_p[:2]))
            pose_error[f"level_{level}_z_err"] = float(abs(cur_p[2] - goal_p[2]))

        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance=target_distance,
            pose_error=pose_error,
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
