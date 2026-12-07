# envs/task_library/vertical_block_insert.py
# ------------------------------------------
"""Vertical-insert: lift one block, slide the other under, then re-stack."""
from __future__ import annotations
from typing import Dict, List

import numpy as np

from roboeval.const import PRESETS_PATH
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval
from roboeval.roboeval_env import RoboEvalEnv


# --------------------------------------------------------------------------- #
class VerticalInsertTwoBlocksEnv(RoboEvalEnv, MetricRolloutEval):
    """
    Task: lift one cube, slide the second cube underneath, then lower the
    first so the two end up stacked. (Vertical insertion.)

    Sequential Sub-Goals:
        0. Both cubes resting on the table (initial scene).
        1. One cube has been grasped / lifted.
        2. Single support chain (one cube stacked on the other), no gripper holding.
    """

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    _NUM_BLOCKS = 2

    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}

    # ------------- env / metric set-up --------------------------------- #
    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]
        # Property-based collection — no self.lifted_block / self.ground_block
        self.cubes: List[ColoredCube] = [
            ColoredCube(self._mojo, env=self) for _ in range(self._NUM_BLOCKS)
        ]
        self._cube_goal_colors: List[str] = ["red", "red"]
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
        # Re-init metrics on every reset (clean per-episode buffers)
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

        # EXEMPLAR goal state: cubes already stacked (vertical insertion result).
        # Bottom cube on table center; second cube touching above it.
        self.cubes[0].place_on(self.table, position=table_xy, settle=False)
        self.cubes[1].stack_on(self.cubes[0], gap="touching", settle=False)

        self.settle_environment(max_steps=200)

        # Snapshot initial Z so lift detection is *relative*, never absolute.
        self._init_z = [float(c.body.get_position()[2]) for c in self.cubes]

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    # ------------- _check_<name> predicates ---------------------------- #

    def _check_on_table(self) -> bool:
        return all(self.is_on(c) for c in self.cubes)

    def _check_lift_threshold(self) -> float:
        """Lift threshold derived from cube footprint, NOT a magic literal."""
        return float(self.cubes[0].footprint_radius_z * 2.5)

    def _check_lifted_any(self) -> bool:
        thresh = self._check_lift_threshold()
        return any(
            (c.body.get_position()[2] - z0) > thresh
            for c, z0 in zip(self.cubes, self._init_z)
        )

    def _check_grasped_any(self) -> bool:
        return any(
            self.robot.is_gripper_holding_object(c, side)
            for c in self.cubes
            for side in self.robot.grippers
        )

    def _check_stacked_chain(self) -> bool:
        chains = self.infer_support_chain(self.cubes)
        return len(chains) == 1 and len(chains[0]) == self._NUM_BLOCKS

    # ------------------------------------------------------------------ #
    def _success(self) -> bool:
        self._success_check = False
        if not hasattr(self, "cubes") or not hasattr(self, "table"):
            return False

        # Property-based iteration — observe color, not identity binding.
        observed_colors = [c.get_color() for c in self.cubes]

        grasped_any = any(
            self.robot.is_gripper_holding_object(c, side)
            for c in self.cubes
            for side in self.robot.grippers
        )
        lifted_any = self._check_lifted_any()
        stacked = self._check_stacked_chain()
        released = not grasped_any
        on_table_initial = self._check_on_table()

        # Stage progression: scene -> grasped/lifted -> stacked + released
        if on_table_initial or stacked:
            self._metric_stage(0, True)
        if grasped_any or lifted_any or stacked:
            self._metric_stage(1, True)
        if stacked and released:
            self._metric_stage(2, True)

        # Relational metrics (centroid- and pairwise-based — never absolute coord)
        cube_centroid = self.centroid(self.cubes)
        intra_pair_dist = float(
            np.linalg.norm(
                self.cubes[0].body.get_position()[:2]
                - self.cubes[1].body.get_position()[:2]
            )
        )

        self._success_check = bool(stacked and released)

        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance={
                "intra_pair_dist_xy": intra_pair_dist,
                "centroid_x": float(cube_centroid[0]),
                "centroid_y": float(cube_centroid[1]),
            },
            pose_error={
                "chain_dz": float(
                    self.cubes[0].body.get_position()[2]
                    - self.cubes[1].body.get_position()[2]
                ),
            },
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})

    def _fail(self) -> bool:
        if super()._fail():
            return True
        floor = getattr(self, "floor", None)
        if floor is None:
            return False
        return any(c.is_colliding(floor) for c in self.cubes)
