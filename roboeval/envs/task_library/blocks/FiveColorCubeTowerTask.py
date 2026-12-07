from __future__ import annotations
from typing import Dict, List

import numpy as np

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval


class FiveColorCubeTowerTask(RoboEvalEnv, MetricRolloutEval):
    """Build a vertical tower of 5 cubes, each a different color.

    Sequential Sub-Goals:
        0. All cubes resting on the table (initial scene).
        1. A partial stack of 3 or more cubes has formed.
        2. All 5 cubes form a single support chain (the full tower) AND
           the five cubes carry five distinct colors AND no cube is held
           in any gripper.
    """

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}

    _NUM_CUBES = 5

    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]

        # Property-based collection — no self.cube_red / self.cube_blue
        self.cubes: List[ColoredCube] = [
            ColoredCube(self._mojo, env=self) for _ in range(self._NUM_CUBES)
        ]
        # Distinct color schedule — observed via cube.get_color()
        self._cube_goal_colors: List[str] = [
            "red", "blue", "green", "yellow", "purple",
        ]
        for cube, color in zip(self.cubes, self._cube_goal_colors):
            cube.set_color(color)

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
        self._metric_init(
            track_vel_sync=True,
            track_vertical_sync=True,
            track_slippage=True,
            slip_objects=self.cubes,
            robot=self.robot,
            slip_sample_window=20,
            track_collisions=True,
        )
        for cube, color in zip(self.cubes, self._cube_goal_colors):
            cube.set_color(color)

        # Anchor derived from table center, NOT a literal coordinate.
        table_xy = np.asarray(self.table.body.get_position())[:2]

        # EXEMPLAR goal state: 5 cubes already stacked into a single tower.
        # Bottom cube on table center; subsequent cubes touching directly above.
        self.cubes[0].place_on(self.table, position=table_xy, settle=False)
        for i in range(1, self._NUM_CUBES):
            self.cubes[i].stack_on(self.cubes[i - 1], gap="touching", settle=False)

        self.settle_environment(max_steps=200)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    # ------------------------------------------------------------------
    # _check_<name> predicates — class methods, all relational/property-based
    # ------------------------------------------------------------------

    def _check_on_table(self) -> bool:
        return all(self.is_on(c) for c in self.cubes)

    def _check_distinct_colors(self) -> bool:
        colors = [c.get_color() for c in self.cubes]
        return len(set(colors)) == self._NUM_CUBES

    def _check_full_tower(self) -> bool:
        chains = self.infer_support_chain(self.cubes)
        return len(chains) == 1 and len(chains[0]) == self._NUM_CUBES

    def _check_partial_tower(self, k: int) -> bool:
        """True if any single support chain has at least *k* cubes."""
        chains = self.infer_support_chain(self.cubes)
        return any(len(ch) >= k for ch in chains)

    # ------------------------------------------------------------------

    def _success(self) -> bool:
        self._success_check = False
        if not hasattr(self, "cubes") or not hasattr(self, "table"):
            return False

        on_table_initial = self._check_on_table()
        partial_3 = self._check_partial_tower(3)
        full_tower = self._check_full_tower()
        distinct_colors = self._check_distinct_colors()
        released = not any(
            self.robot.is_gripper_holding_object(c, side)
            for c in self.cubes
            for side in self.robot.grippers
        )

        # Stage progression: scene -> partial stack -> full distinct-colored tower
        if on_table_initial or partial_3 or full_tower:
            self._metric_stage(0, True)
        if partial_3 or full_tower:
            self._metric_stage(1, True)
        if full_tower and distinct_colors and released:
            self._metric_stage(2, True)

        # Relational metrics — centroid + pairwise XY spread (no absolute coords)
        tower_centroid = self.centroid(self.cubes)
        xy_spreads = [
            float(np.linalg.norm(c.body.get_position()[:2] - tower_centroid[:2]))
            for c in self.cubes
        ]
        max_xy_spread = float(max(xy_spreads)) if xy_spreads else float("nan")

        self._success_check = bool(full_tower and distinct_colors and released)

        target_distance = {
            f"cube_{i}_xy_spread": xy_spreads[i] for i in range(self._NUM_CUBES)
        }
        target_distance["max_xy_spread"] = max_xy_spread
        pose_error = {f"cube_{i}_pose_err": xy_spreads[i] for i in range(self._NUM_CUBES)}

        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance=target_distance,
            pose_error=pose_error,
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
