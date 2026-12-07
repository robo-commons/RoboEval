from __future__ import annotations
import numpy as np
from typing import Dict
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval
from roboeval.utils.physics_utils import distance

class WarmCoolCubeStackingTask(RoboEvalEnv, MetricRolloutEval):
    """
    Stack five colored cubes into a single vertical tower such that every warm-colored
    cube (e.g., red/orange/yellow) is positioned below every cool-colored cube
    (e.g., blue/green/purple). The final stack must have no warm cube above any cool cube.

    Sequential Sub-Goals:
        1. Build a single stable 5-cube vertical tower (one column).
        2. Ensure warm-colored cubes are all below cool-colored cubes in the tower.
        3. Release all cubes (robot is not holding any cube).
    """

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}

    # Geometry (given by task spec)
    _STACK_CENTER_XY = np.array([0.55, 0.00])
    _BASE_Z = 0.97
    _DZ = 0.04
    _N_CUBES = 5
    _NUM_SUBGOALS = 3

    # Color semantics
    _WARM = {"red", "orange", "yellow"}
    _COOL = {"blue", "green", "purple"}

    # Use 5 cubes with both warm and cool variants (2 warm, 3 cool)
    _CUBE_COLORS = ["red", "yellow", "blue", "green", "purple"]

    def _initialize_env(self):
        # Create props (Table already exists in preset)
        self.table = self._preset.get_props(Table)[0]

        # Create cubes (ONLY allowed asset besides table)
        self.cubes = [ColoredCube(self._mojo) for _ in range(self._N_CUBES)]
        for cube, color in zip(self.cubes, self._CUBE_COLORS):
            cube.set_color(color)

        # Goal stack positions (bottom -> top), must use the provided coordinates
        self._goal_positions = [
            np.array([self._STACK_CENTER_XY[0], self._STACK_CENTER_XY[1], self._BASE_Z + i * self._DZ])
            for i in range(self._N_CUBES)
        ]

        # ⚠️ CRITICAL: Initialize metrics with FULL signature
        self._metric_init(
            track_vel_sync=True,
            track_vertical_sync=True,
            track_slippage=True,
            slip_objects=self.cubes,  # List of objects to track
            robot=self.robot,
            slip_sample_window=20,
            track_collisions=True,
        )

    def _on_reset(self):
        # ⚠️ CRITICAL: Re-apply colors on every reset
        for cube, color in zip(self.cubes, self._CUBE_COLORS):
            cube.set_color(color)

        # 1. Re-initialize metrics (REQUIRED on every reset)
        self._metric_init(
            track_vel_sync=True,
            track_vertical_sync=True,
            track_slippage=True,
            slip_objects=self.cubes,  # List of objects to track
            robot=self.robot,
            slip_sample_window=20,
            track_collisions=True,
        )

        # 2. ⚠️ CRITICAL: Use deterministic randomization (even if unused here)
        rng = np.random.default_rng(self.seed)

        # 3. Place objects in RANDOM unsolved positions within workspace bounds.
        #    Keep Z base at table height and avoid initializing as a solved tower.
        #    Workspace: X [0.40, 0.70], Y [-0.25, 0.25], Z base = 0.97
        x_min, x_max = 0.40, 0.70
        y_min, y_max = -0.25, 0.25
        base_z = self._BASE_Z

        # Sample well-separated XY points to reduce immediate stacking/tower formation.
        # Deterministic w.r.t. seed.
        points_xy = []
        min_sep = 0.085  # > cube size to discourage accidental contacts/stacking
        max_tries = 2000
        tries = 0
        while len(points_xy) < self._N_CUBES and tries < max_tries:
            tries += 1
            cand = np.array([rng.uniform(x_min, x_max), rng.uniform(y_min, y_max)])
            if all(np.linalg.norm(cand - p) >= min_sep for p in points_xy):
                points_xy.append(cand)

        # Fallback if separation sampling fails
        if len(points_xy) < self._N_CUBES:
            points_xy = [np.array([rng.uniform(x_min, x_max), rng.uniform(y_min, y_max)]) for _ in range(self._N_CUBES)]

        # Random yaw only (stable on table)
        for i, cube in enumerate(self.cubes):
            xy = points_xy[i]
            pos = np.array([xy[0], xy[1], base_z])
            yaw = rng.uniform(-np.pi, np.pi)
            quat = np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)])  # w, x, y, z
            cube.set_pose(position=pos, quat=quat)

        # 4. Physics settling
        for _ in range(150):
            self._mojo.step()

        # 5. Initialize subgoals to False
        for idx in range(self._NUM_SUBGOALS):
            self._metric_stage(idx, False)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    def _success(self) -> bool:
        # ⚠️ CRITICAL: RESET success flag at START
        self._success_check = False

        # Defensive checks - _success() is called during reset!
        if not hasattr(self, "cubes") or not hasattr(self, "table") or len(getattr(self, "cubes", [])) != self._N_CUBES:
            return False

        # --- 1) Tower geometry check (single vertical column, correct stacking contacts) ---
        positions = [c.body.get_position() for c in self.cubes]
        zs = np.array([p[2] for p in positions])
        order = list(np.argsort(zs))  # bottom -> top by current Z

        # XY alignment (all cubes should share approximately the same (x, y))
        xy_tol = 0.03  # 3cm
        center_xy = np.mean([positions[i][:2] for i in order], axis=0)
        xy_aligned = all(np.linalg.norm(positions[i][:2] - center_xy) <= xy_tol for i in order)

        # Height spacing (approximately 4cm per layer)
        dz_tol = 0.02
        z_sorted = zs[order]
        dzs = np.diff(z_sorted) if len(z_sorted) > 1 else np.array([])
        z_spaced = bool(len(dzs) == self._N_CUBES - 1 and np.all(np.abs(dzs - self._DZ) <= dz_tol))

        # Contact checks: bottom cube on table, others not on table; each cube collides with one below
        bottom_idx = order[0]
        on_table = self.cubes[bottom_idx].is_colliding(self.table.table_top)

        stacked_contacts = True
        for k in range(1, self._N_CUBES):
            upper = self.cubes[order[k]]
            lower = self.cubes[order[k - 1]]
            if not upper.is_colliding(lower):
                stacked_contacts = False
                break
            if upper.is_colliding(self.table.table_top):
                stacked_contacts = False
                break

        tower_ok = bool(xy_aligned and z_spaced and on_table and stacked_contacts)

        if tower_ok:
            self._metric_stage(0, True)

        # --- 2) Semantic warm/cool ordering check ---
        # Requirement: in the bottom->top order, once a cool cube appears, no warm cube may appear above it.
        colors_bt = [self.cubes[i].get_color() for i in order]

        # Treat unknown colors conservatively (fail semantic check)
        def _is_warm(c: str) -> bool:
            return c in self._WARM

        def _is_cool(c: str) -> bool:
            return c in self._COOL

        semantic_ok = True
        seen_cool = False
        for c in colors_bt:
            if not (_is_warm(c) or _is_cool(c)):
                semantic_ok = False
                break
            if _is_cool(c):
                seen_cool = True
            if seen_cool and _is_warm(c):
                semantic_ok = False
                break

        if semantic_ok:
            self._metric_stage(1, True)

        # --- 3) Released check ---
        released = not any(
            self.robot.is_gripper_holding_object(obj, s)
            for obj in self.cubes
            for s in self.robot.grippers
        )
        if released:
            self._metric_stage(2, True)

        # Combined success
        self._success_check = bool(tower_ok and semantic_ok and released)

        # --- Metrics finalize ---
        # Pose error vs ideal goal stack positions (match by observed bottom->top ordering)
        pose_error = {}
        target_distance = {}

        for rank, cube_idx in enumerate(order):
            goal_pos = self._goal_positions[rank]
            curr_pos = self.cubes[cube_idx].body.get_position()
            pose_error[f"cube_rank{rank}_pos_err"] = float(np.linalg.norm(curr_pos - goal_pos))

        # Distances between consecutive cubes in the observed stack
        for k in range(1, self._N_CUBES):
            upper = self.cubes[order[k]]
            lower = self.cubes[order[k - 1]]
            target_distance[f"dist_rank{k}_to_rank{k-1}"] = float(distance(upper.body, lower.body))

        # Finalize metrics at END (MUST be last metric call before return)
        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance=target_distance,
            pose_error=pose_error,
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
