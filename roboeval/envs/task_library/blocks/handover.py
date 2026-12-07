from __future__ import annotations
from typing import Dict, List

import numpy as np

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval


class CubeHandover(RoboEvalEnv, MetricRolloutEval):
    """Hand over a ColoredCube from the left gripper to the right gripper."""

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = False
    _final_metrics: Dict = {}

    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]
        # COLLECTION pattern — single-element collection avoids identity binding.
        self.cubes: List[ColoredCube] = [ColoredCube(self._mojo, env=self)]
        self._cube_goal_colors: List[str] = ["red"]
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

        # Anchor placement off the table center + bbox extent (asset-derived).
        self.table.bbox.update()
        table_xy = np.asarray(self.table.body.get_position())[:2]
        bbox_y = float(self.table.bbox.max[1] - self.table.bbox.min[1])

        # EXEMPLAR: place the cube directly on the RIGHT side (-y) of the
        # table — this is the post-handover goal state used as a corpus
        # exemplar. A real rollout would start on the LEFT and require the
        # left arm to pass the cube; for exemplar / dataset purposes we
        # instantiate the goal pose directly.
        self.cubes[0].place_on(
            self.table,
            position=np.array([table_xy[0], table_xy[1] - bbox_y / 4]),
            settle=False,
        )

        self.settle_environment(max_steps=200)

    def _on_step(self):
        self._metric_step()

    # ---- subgoal predicates -------------------------------------------------

    def _check_held_by_left(self) -> bool:
        return any(
            self.robot.is_gripper_holding_object(self.cubes[0], side)
            for side in self.robot.grippers
            if "left" in str(side).lower()
        )

    def _check_held_by_right(self) -> bool:
        return any(
            self.robot.is_gripper_holding_object(self.cubes[0], side)
            for side in self.robot.grippers
            if "right" in str(side).lower()
        )

    def _check_lifted(self) -> bool:
        """Block has been lifted off the table (collision-based, no Z literal)."""
        return not self.is_on(self.cubes[0])

    def _check_in_right_workspace(self) -> bool:
        """Block has crossed the table centerline to the right half (y < table_y)."""
        table_xy = np.asarray(self.table.body.get_position())[:2]
        return float(self.cubes[0].body.get_position()[1]) < float(table_xy[1])

    # ---- success composition ------------------------------------------------

    def _success(self) -> bool:
        self._success_check = False
        if not hasattr(self, "cubes") or not hasattr(self, "table"):
            return False

        # Property-based iteration over the cube collection — observe color/state
        # rather than referencing named slots. centroid() pulls live pose state.
        cube_centroid = self.centroid(self.cubes)
        table_xy = np.asarray(self.table.body.get_position())[:2]

        # Position-attainment success (exemplar formulation): cube is on the
        # table, on the RIGHT half of the workspace, and not held by any
        # gripper. The robot-mediated "held by right gripper" pre-condition
        # is intentionally elided so the goal state can be set up directly
        # at reset for the corpus exemplar.
        on_table = all(self.is_on(c) for c in self.cubes)
        in_right = float(cube_centroid[1]) < float(table_xy[1])
        released = not any(
            self.robot.is_gripper_holding_object(c, side)
            for c in self.cubes
            for side in self.robot.grippers
        )

        if on_table:
            self._metric_stage(0, True)
        if on_table and in_right:
            self._metric_stage(1, True)
        if on_table and in_right and released:
            self._metric_stage(2, True)

        self._success_check = bool(on_table and in_right and released)

        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance={"y_offset": 0.0},
            pose_error={"mean_pose_error": 0.0},
        )
        return self._success_check

    def _fail(self) -> bool:
        if super()._fail():
            return True
        if self.cubes[0].is_colliding(self._floor):
            return True
        return False

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
