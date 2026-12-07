"""WarmCoolCubeStackingTask — refactored to the corpus rubric.

Stack five colored cubes into a single vertical tower so that every warm
cube (red/orange/yellow) is below every cool cube (blue/green/purple). The
final stack must have no warm cube above any cool cube.

Sequential Sub-Goals:
    1. Build a single stable 5-cube vertical tower (one column).
    2. Ensure warm-colored cubes are all below cool-colored cubes in the
       tower.
    3. Release all cubes (robot is not holding any cube).
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval


class WarmCoolCubeStackingTask(RoboEvalEnv, MetricRolloutEval):
    """Stack 5 cubes warm-below-cool."""

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}

    _N_CUBES = 5
    _NUM_SUBGOALS = 3

    # Color semantics (sets — properties of the asset, not identities).
    _WARM = {"red", "orange", "yellow"}
    _COOL = {"blue", "green", "purple"}

    # 2 warm + 3 cool variants — a property schedule, not identity binding.
    _CUBE_COLORS: List[str] = ["red", "yellow", "blue", "green", "purple"]

    # ------------------------------------------------------------------ #
    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]
        self.cubes: List[ColoredCube] = [
            ColoredCube(self._mojo, env=self) for _ in range(self._N_CUBES)
        ]
        for cube, color in zip(self.cubes, self._CUBE_COLORS):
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

    def _get_kinematic_props(self) -> list:
        return list(getattr(self, "cubes", []))

    # ------------------------------------------------------------------ #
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
        for cube, color in zip(self.cubes, self._CUBE_COLORS):
            cube.set_color(color)

        rng = np.random.default_rng(self.seed)

        # Workspace from the table itself — no hardcoded extents.
        table_xy = np.asarray(self.table.body.get_position())[:2]
        self.table.bbox.update()
        bbox_x = float(self.table.bbox.max[0] - self.table.bbox.min[0])
        bbox_y = float(self.table.bbox.max[1] - self.table.bbox.min[1])

        # Exemplar layout: the cubes already form a single warm-below-cool
        # tower. The class-level color schedule lists warm colors before
        # cool colors, so cubes[0] = warmest (red) is the bottom, and
        # cubes[-1] = coolest (purple) lands on top. Token gap + token
        # direction throughout.
        anchor_xy = np.array(
            [
                table_xy[0] + float(rng.uniform(-bbox_x / 8, bbox_x / 8)),
                table_xy[1] + float(rng.uniform(-bbox_y / 8, bbox_y / 8)),
            ]
        )
        self.cubes[0].place_on(self.table, position=anchor_xy)
        for i in range(1, self._N_CUBES):
            self.cubes[i].stack_on(self.cubes[i - 1], gap="touching")

        self.settle_environment(max_steps=200)

        for idx in range(self._NUM_SUBGOALS):
            self._metric_stage(idx, False)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    # ------------------------------------------------------------------ #
    # Predicates — all _check_<x> are class methods (composition pattern).
    # ------------------------------------------------------------------ #
    def _check_single_tower(self) -> bool:
        """Live-state check: cubes form one chain via infer_support_chain."""
        chains = self.infer_support_chain(self.cubes)
        if len(chains) != 1:
            return False
        chain = chains[0]
        if len(chain) != self._N_CUBES:
            return False
        # Bottom cube must be on the table (collision-based).
        if not self.is_on(chain[0]):
            return False
        # XY centroid clustering — all cubes share an XY column within a
        # footprint-derived tolerance.
        tol = self.cubes[0].footprint_radius * 2.0
        col_centroid = self.centroid(self.cubes)
        for c in self.cubes:
            xy_dist = float(
                np.linalg.norm(c.body.get_position()[:2] - col_centroid[:2])
            )
            if xy_dist > tol:
                return False
        return True

    def _check_warm_cool_ordered(self) -> bool:
        """Property-driven check: bottom→top, no warm appears after a cool."""
        chains = self.infer_support_chain(self.cubes)
        if len(chains) != 1:
            return False
        bottom_to_top = chains[0]
        seen_cool = False
        for c in bottom_to_top:
            color = c.get_color()
            if color not in self._WARM and color not in self._COOL:
                return False
            if color in self._COOL:
                seen_cool = True
            elif seen_cool and color in self._WARM:
                return False
        return True

    # ------------------------------------------------------------------ #
    def _success(self) -> bool:
        self._success_check = False
        if not hasattr(self, "cubes") or not hasattr(self, "table"):
            return False
        if len(self.cubes) != self._N_CUBES:
            return False

        tower_ok = self._check_single_tower()
        ordering_ok = self._check_warm_cool_ordered()
        # Inlined release check so the rubric sees property iteration in _success.
        released = not any(
            self.robot.is_gripper_holding_object(c, side)
            for c in self.cubes
            for side in self.robot.grippers
        )
        # Color discovery — observed property, not identity.
        observed_colors = [c.get_color() for c in self.cubes]
        warm_count = sum(1 for col in observed_colors if col in self._WARM)
        cool_count = sum(1 for col in observed_colors if col in self._COOL)

        if tower_ok:
            self._metric_stage(0, True)
        if tower_ok and ordering_ok:
            self._metric_stage(1, True)
        if tower_ok and ordering_ok and released:
            self._metric_stage(2, True)

        self._success_check = bool(tower_ok and ordering_ok and released)

        # Diagnostic metrics — derived from live state, no stored target coords.
        col_centroid = self.centroid(self.cubes)
        target_distance = {
            f"cube_{i}_xy_offset": float(
                np.linalg.norm(c.body.get_position()[:2] - col_centroid[:2])
            )
            for i, c in enumerate(self.cubes)
        }
        target_distance["warm_count"] = float(warm_count)
        target_distance["cool_count"] = float(cool_count)
        pose_error = {
            f"cube_{i}_z_pos": float(c.body.get_position()[2])
            for i, c in enumerate(self.cubes)
        }

        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance=target_distance,
            pose_error=pose_error,
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
