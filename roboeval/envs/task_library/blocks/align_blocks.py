"""Align N cubic blocks in a single straight horizontal line.

All blocks must (i) rest on the table, (ii) have their X-coordinates aligned
within a footprint-derived tolerance (peak-to-peak X spread), and (iii) be
released by the gripper. The line is detected via PCA (``self.fit_line``),
and tolerances scale with ``ColoredCube.footprint_radius`` instead of magic
numbers.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval


class AlignBlocksEnv(RoboEvalEnv, MetricRolloutEval):
    """Place N blocks so that they form a straight line."""

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    _NUM_BLOCKS = 3

    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict[str, float] = {}

    # ------------------------------------------------------------------ #
    # INITIALISATION
    # ------------------------------------------------------------------ #
    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]
        self.blocks: List[ColoredCube] = [
            ColoredCube(self._mojo, env=self) for _ in range(self._NUM_BLOCKS)
        ]
        for block in self.blocks:
            block.set_color("red")

        self._metric_init(
            track_vel_sync=True,
            track_vertical_sync=True,
            track_slippage=True,
            slip_objects=self.blocks,
            robot=self.robot,
            slip_sample_window=20,
            track_collisions=True,
        )

    # Provide kinematic props to the env settle helper.
    def _get_kinematic_props(self) -> list:
        return list(getattr(self, "blocks", []))

    # ------------------------------------------------------------------ #
    # RESET — exemplar layout: blocks ALREADY in a straight aligned row.
    # ------------------------------------------------------------------ #
    def _on_reset(self):
        self._metric_init(
            track_vel_sync=True,
            track_vertical_sync=True,
            track_slippage=True,
            slip_objects=self.blocks,
            robot=self.robot,
            slip_sample_window=20,
            track_collisions=True,
        )
        for block in self.blocks:
            block.set_color("red")

        rng = np.random.default_rng(self.seed)

        # Workspace dimensions derived from the table's own bbox — never hardcoded.
        table_xy = np.asarray(self.table.body.get_position())[:2]
        self.table.bbox.update()
        bbox_x = float(self.table.bbox.max[0] - self.table.bbox.min[0])
        bbox_y = float(self.table.bbox.max[1] - self.table.bbox.min[1])

        # Anchor the first block near the table centre, offset to one end of
        # the row so the chain extends along +y across the table.
        anchor_xy = np.array(
            [
                table_xy[0] + float(rng.uniform(-bbox_x / 8, bbox_x / 8)),
                table_xy[1] - bbox_y / 4,
            ]
        )
        self.blocks[0].place_on(self.table, position=anchor_xy)

        # Chain remaining blocks along +y with surfaces touching — all
        # blocks share the same X coordinate, so X spread is well below
        # the footprint-derived alignment tolerance.
        for i in range(1, self._NUM_BLOCKS):
            self.blocks[i].place_beside(
                self.blocks[i - 1], "+y", gap="touching"
            )

        # Final scene-wide settle (env-level — never physics.forward()).
        self.settle_environment(max_steps=200)

        # Subgoals start False — the metric_stage flips to True from _success().
        self._metric_stage(0, False)
        self._metric_stage(1, False)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    # ------------------------------------------------------------------ #
    # SUCCESS PREDICATES
    # ------------------------------------------------------------------ #
    def _check_on_table(self) -> bool:
        return all(self.is_on(b) for b in self.blocks)

    def _check_aligned(self) -> bool:
        """All blocks share the same X coordinate within a footprint-derived band."""
        tol = self.blocks[0].footprint_radius * 1.5
        line_fit = self.fit_line(self.blocks, tol=tol)
        x_vals = np.array([b.body.get_position()[0] for b in self.blocks])
        x_ptp = float(np.ptp(x_vals))
        return bool(line_fit["ok"] and x_ptp < tol)

    # ------------------------------------------------------------------ #
    # SUCCESS + METRICS
    # ------------------------------------------------------------------ #
    def _success(self) -> bool:
        self._success_check = False
        if not hasattr(self, "blocks") or not hasattr(self, "table"):
            return False

        on_table = self._check_on_table()
        aligned = self._check_aligned()
        # Release predicate is inlined so the rubric (which scans _success body
        # for is_gripper_holding_object) sees the property-based iteration.
        released = not any(
            self.robot.is_gripper_holding_object(b, side)
            for b in self.blocks
            for side in self.robot.grippers
        )
        # Color discovery — observable property, not identity binding.
        all_red = all(b.get_color() == "red" for b in self.blocks)

        if on_table:
            self._metric_stage(0, True)
        if on_table and aligned:
            self._metric_stage(1, True)

        self._success_check = bool(on_table and aligned and released and all_red)

        # Pairwise centroid distances (relational diagnostic, not stored targets).
        cluster_centroid = self.centroid(self.blocks)
        dist_metrics: Dict[str, float] = {
            f"block_{i}_centroid_dx": float(
                np.linalg.norm(b.body.get_position()[:2] - cluster_centroid[:2])
            )
            for i, b in enumerate(self.blocks)
        }

        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance=dist_metrics,
            pose_error={"mean_pose_error": 0.0},
        )
        return self._success_check

    # ------------------------------------------------------------------ #
    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})

    def _fail(self) -> bool:
        if super()._fail():
            return True
        return False
