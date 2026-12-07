from __future__ import annotations
import numpy as np
from typing import Dict
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval

class RainbowPyramidBuildingTask(RoboEvalEnv, MetricRolloutEval):
    """
    Build a square-based pyramid using colored blocks such that the pyramid is stable,
    centered on the workspace, and uses all rainbow colors in a consistent distribution.

    Pyramid geometry: 3x3 base (9 cubes), 2x2 middle (4 cubes), 1 cube apex (1 cube).

    Sequential Sub-Goals:
        1. Base layer (3x3) is correctly placed and color-consistent.
        2. Middle layer (2x2) is correctly placed and color-consistent.
        3. Apex cube is correctly placed, and the robot releases all cubes.
    """

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False

    _success_check = True
    _final_metrics: Dict = {}

    # --- Geometry (fixed; must match provided coordinates exactly) ---
    _GOAL_POSITIONS = [
        # Layer 0 (Z=0.97): 3x3
        np.array([0.51, 0.04, 0.97]),
        np.array([0.51, 0.00, 0.97]),
        np.array([0.51, -0.04, 0.97]),
        np.array([0.55, 0.04, 0.97]),
        np.array([0.55, 0.00, 0.97]),
        np.array([0.55, -0.04, 0.97]),
        np.array([0.59, 0.04, 0.97]),
        np.array([0.59, 0.00, 0.97]),
        np.array([0.59, -0.04, 0.97]),
        # Layer 1 (Z=1.01): 2x2 (bridging)
        np.array([0.53, 0.02, 1.01]),
        np.array([0.53, -0.02, 1.01]),
        np.array([0.57, 0.02, 1.01]),
        np.array([0.57, -0.02, 1.01]),
        # Layer 2 (Z=1.05): apex (bridging)
        np.array([0.55, 0.00, 1.05]),
    ]

    # --- Semantic goal (colors) ---
    # 14 cubes total, using 7 rainbow colors exactly twice overall.
    # Base layer contains all 7 colors at least once (plus 2 duplicates).
    _RAINBOW = ["red", "orange", "yellow", "green", "blue", "indigo", "violet"]

    # Color per goal-position index (0..13)
    _GOAL_COLORS = [
        # Layer 0 (9): includes all 7 at least once, plus duplicates (red, violet)
        "red", "orange", "yellow",
        "green", "blue", "indigo",
        "violet", "red", "violet",
        # Layer 1 (4): remaining second occurrences for 4 colors
        "orange", "yellow", "green", "blue",
        # Layer 2 (1): remaining second occurrence
        "indigo",
    ]

    _NUM_SUBGOALS = 3

    # Tolerances
    _POS_TOL = 0.025  # meters; allows minor settling drift while still requiring structure

    def _initialize_env(self):
        # Table already exists in preset
        self.table = self._preset.get_props(Table)[0]

        # Create cubes (14 total)
        self.cubes = [ColoredCube(self._mojo) for _ in range(len(self._GOAL_POSITIONS))]

        # Initialize cube colors (also repeated in _on_reset as required)
        for cube, col in zip(self.cubes, self._GOAL_COLORS):
            cube.set_color(col)

        # Metrics (FULL signature required)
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

        # 2. Deterministic RNG
        rng = np.random.default_rng(self.seed)

        # 3. Re-apply colors (REQUIRED pattern)
        for cube, col in zip(self.cubes, self._GOAL_COLORS):
            cube.set_color(col)

        # 4. Place objects in RANDOM unsolved positions within workspace bounds
        x_min, x_max = 0.40, 0.70
        y_min, y_max = -0.25, 0.25
        z0 = 0.97

        # Map color -> list of goal positions for that color (so we can avoid "accidentally solved")
        color_to_goal_pos = {}
        for gi, col in enumerate(self._GOAL_COLORS):
            color_to_goal_pos.setdefault(col, []).append(self._GOAL_POSITIONS[gi])

        # Sampling constraints
        min_cube_sep = 0.055  # keep cubes separated to reduce stacking/contacts at reset
        avoid_goal_margin = max(2.5 * self._POS_TOL, 0.07)  # ensure no cube lands within success tolerance

        placed_positions = []

        def sample_xy():
            return np.array([rng.uniform(x_min, x_max), rng.uniform(y_min, y_max)], dtype=float)

        for i, cube in enumerate(self.cubes):
            col = cube.get_color()
            goal_positions_this_color = color_to_goal_pos.get(col, [])

            pos = None
            for _ in range(2000):
                xy = sample_xy()
                candidate = np.array([xy[0], xy[1], z0], dtype=float)

                # Avoid being close to any goal position of the same color
                too_close_to_goal = False
                for gp in goal_positions_this_color:
                    if float(np.linalg.norm(candidate - gp)) <= avoid_goal_margin:
                        too_close_to_goal = True
                        break
                if too_close_to_goal:
                    continue

                # Avoid being close to already placed cubes (reduce collisions/stacking)
                if placed_positions:
                    dmin = min(float(np.linalg.norm(candidate[:2] - p[:2])) for p in placed_positions)
                    if dmin < min_cube_sep:
                        continue

                pos = candidate
                break

            if pos is None:
                # Fallback: still within bounds, but try to at least avoid exact goals
                xy = sample_xy()
                pos = np.array([xy[0], xy[1], z0], dtype=float)

            # Random yaw (about Z axis)
            yaw = rng.uniform(-np.pi, np.pi)
            quat = np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], dtype=float)
            cube.set_pose(position=pos, quat=quat)
            placed_positions.append(pos)

        # Let physics settle slightly
        for _ in range(50):
            self._mojo.step()

        # 5. Initialize subgoals to False
        for idx in range(self._NUM_SUBGOALS):
            self._metric_stage(idx, False)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    def _match_goal_by_color_and_position(self, goal_indices):
        """
        For a given set of goal indices, check whether each goal position has a cube
        of the expected color within _POS_TOL, using a greedy one-to-one assignment.
        """
        remaining = set(range(len(self.cubes)))
        assigned = {}

        for gi in goal_indices:
            gpos = self._GOAL_POSITIONS[gi]
            gcol = self._GOAL_COLORS[gi]

            best_j = None
            best_d = float("inf")

            for j in list(remaining):
                if self.cubes[j].get_color() != gcol:
                    continue
                cpos = self.cubes[j].body.get_position()
                d = float(np.linalg.norm(cpos - gpos))
                if d < best_d:
                    best_d = d
                    best_j = j

            if best_j is None or best_d > self._POS_TOL:
                return False, {}

            assigned[gi] = (best_j, best_d)
            remaining.remove(best_j)

        return True, assigned

    def _success(self) -> bool:
        # ⚠️ CRITICAL: RESET success flag at START
        self._success_check = False

        # Defensive checks - _success() is called during reset!
        if not hasattr(self, "cubes") or not hasattr(self, "table"):
            return False

        # --- Check layer-by-layer placement + color correctness ---
        base_ok, base_assign = self._match_goal_by_color_and_position(list(range(0, 9)))
        if base_ok:
            self._metric_stage(0, True)

        mid_ok, mid_assign = self._match_goal_by_color_and_position(list(range(9, 13)))
        if mid_ok:
            self._metric_stage(1, True)

        top_ok, top_assign = self._match_goal_by_color_and_position([13])
        # Stage 2 additionally requires release (below)
        # (We still compute top_ok here.)

        # --- Extra stability checks (simple contact sanity) ---
        # Upper-layer cubes should not be on the table top.
        # (Collision checks can be strict; keep this as an additional gate only when layered ok.)
        stability_ok = True
        if base_ok and mid_ok and top_ok:
            # For cubes assigned to upper layers, ensure they are not colliding with the table surface
            for gi in list(range(9, 13)) + [13]:
                cj = (mid_assign.get(gi) or top_assign.get(gi))[0]
                if self.cubes[cj].is_colliding(self.table.table_top):
                    stability_ok = False
                    break

        # --- Released gripper check ---
        released = not any(
            self.robot.is_gripper_holding_object(obj, s)
            for obj in self.cubes
            for s in self.robot.grippers
        )

        if top_ok and released:
            self._metric_stage(2, True)

        positions_ok = bool(base_ok and mid_ok and top_ok)
        semantic_ok = True  # colors are verified in matching; keep as separate semantic flag

        self._success_check = bool(positions_ok and semantic_ok and stability_ok and released)

        # --- Finalize metrics (must be last metric call before return) ---
        # Report per-goal-position distance error (0..13); if unmatched, use NaN.
        all_assign = {}
        all_assign.update(base_assign)
        all_assign.update(mid_assign)
        all_assign.update(top_assign)

        target_distance = {}
        pose_error = {}
        for gi in range(len(self._GOAL_POSITIONS)):
            if gi in all_assign:
                _, d = all_assign[gi]
                target_distance[f"goal_pos_{gi}"] = float(d)
                pose_error[f"goal_pos_{gi}"] = float(d)  # colored cubes: position error proxy
            else:
                target_distance[f"goal_pos_{gi}"] = float("nan")
                pose_error[f"goal_pos_{gi}"] = float("nan")

        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance=target_distance,
            pose_error=pose_error,
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
