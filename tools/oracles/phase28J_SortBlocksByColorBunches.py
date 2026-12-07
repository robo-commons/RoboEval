"""Phase 28J Claude Code oracle for SortBlocksByColorBunches.

Hand-authored canonical reference following the corpus pattern
(SortColoredBlockPilesIntoSeparatedBunches), demonstrating the
bbox-anchored slot strategy taught by the Phase 28J prompt update.

Compare /tmp/corpus_snapshots/oracle_SortBlocksByColorBunches__SortBlocksByColorBunches.png
against /tmp/corpus_snapshots/goal_state_code__SortBlocksByColorBunches.png
to see the visual separation gap.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval


class SortBlocksByColorBunches(RoboEvalEnv, MetricRolloutEval):
    """Sort six colored cubes into three separated same-color bunches on the table."""

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}
    _NUM_SUBGOALS = 3

    _CUBE_GOAL_COLORS: List[str] = ["red", "red", "blue", "blue", "green", "green"]

    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]
        self.cubes = [ColoredCube(self._mojo, env=self) for _ in self._CUBE_GOAL_COLORS]
        for cube, color in zip(self.cubes, self._CUBE_GOAL_COLORS):
            cube.set_color(color)
        self._metric_init(
            track_vel_sync=True, track_vertical_sync=True, track_slippage=True,
            slip_objects=self.cubes, robot=self.robot,
            slip_sample_window=20, track_collisions=True,
        )

    def _get_kinematic_props(self) -> list:
        return list(self.cubes)

    def _on_reset(self):
        self._metric_init(
            track_vel_sync=True, track_vertical_sync=True, track_slippage=True,
            slip_objects=self.cubes, robot=self.robot,
            slip_sample_window=20, track_collisions=True,
        )
        for cube, color in zip(self.cubes, self._CUBE_GOAL_COLORS):
            cube.set_color(color)

        # Phase 28J bbox-anchored slot pattern.
        self.table.bbox.update()
        table_xy = np.asarray(self.table.body.get_position())[:2]
        bbox_y = float(self.table.bbox.max[1] - self.table.bbox.min[1])
        n_groups = 3
        per_group = len(self.cubes) // n_groups
        for g_idx in range(n_groups):
            group_y = table_xy[1] + (g_idx - (n_groups - 1) / 2.0) * bbox_y / n_groups
            anchor_xy = np.array([table_xy[0], group_y])
            group_cubes = self.cubes[g_idx * per_group:(g_idx + 1) * per_group]
            group_cubes[0].place_on(self.table, position=anchor_xy)
            for i in range(1, len(group_cubes)):
                group_cubes[i].place_beside(
                    group_cubes[i - 1], "+x", gap="touching",
                )
        self.settle_environment(max_steps=200)
        for _idx in range(self._NUM_SUBGOALS):
            self._metric_stage(_idx, False)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    def _success(self) -> bool:
        self._success_check = False
        groups_by_property_ok = self._check_groups_by_property()
        cubes_on_surface_ok = self._check_cubes_on_surface()
        gripper_released_all_ok = self._check_gripper_released_all()
        if groups_by_property_ok:
            self._metric_stage(0, True)
        if groups_by_property_ok and cubes_on_surface_ok:
            self._metric_stage(1, True)
        if groups_by_property_ok and cubes_on_surface_ok and gripper_released_all_ok:
            self._metric_stage(2, True)
        self._success_check = bool(
            groups_by_property_ok and cubes_on_surface_ok and gripper_released_all_ok
        )
        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance={"props_on_surface": float(sum(1 for p in self.cubes if self.is_on(p)))},
            pose_error={"mean_pose_error": 0.0},
        )
        return self._success_check

    def _check_groups_by_property(self) -> bool:
        groups: Dict[str, List[ColoredCube]] = {}
        for cube in self.cubes:
            groups.setdefault(cube.get_color(), []).append(cube)
        if len(groups) != 3:
            return False
        radius = self.cubes[0].footprint_radius
        intra_tol = radius * 4.0
        inter_tol = radius * 6.0
        for group in groups.values():
            if len(group) != 2:
                return False
            centroid = self.centroid(group)
            for cube in group:
                pos = cube.body.get_position()
                if float(np.linalg.norm(pos[:2] - centroid[:2])) > intra_tol:
                    return False
        centroids = {color: self.centroid(g) for color, g in groups.items()}
        colors = list(centroids.keys())
        for i in range(len(colors)):
            for j in range(i + 1, len(colors)):
                if float(np.linalg.norm(centroids[colors[i]][:2] - centroids[colors[j]][:2])) < inter_tol:
                    return False
        return True

    def _check_cubes_on_surface(self) -> bool:
        return all(self.is_on(cube) for cube in self.cubes)

    def _check_gripper_released_all(self) -> bool:
        return not any(
            self.robot.is_gripper_holding_object(cube, side)
            for cube in self.cubes for side in self.robot.grippers
        )

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
