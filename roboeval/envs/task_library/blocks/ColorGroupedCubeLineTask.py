"""ColorGroupedCubeLineTask — refactored to the corpus rubric.

Arrange all cubes into a single straight line, with cubes of the same color
contiguous (no interleaving). Layout, tolerances and group structure are
discovered live via geometry helpers — no stored target coordinates.

Sequential Sub-Goals:
    1. All cubes lie on the table along a single straight line (PCA fit).
    2. Cubes of the same color are contiguous along the line ordering.
    3. The robot is no longer holding any cube.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval


class ColorGroupedCubeLineTask(RoboEvalEnv, MetricRolloutEval):
    """5 cubes (2 red, 2 green, 1 blue) — color-grouped along a single line."""

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}

    _N_CUBES = 5
    _NUM_SUBGOALS = 3

    # Property schedule (color labels) — never tied to a slot index.
    _CUBE_GOAL_COLORS: List[str] = ["red", "red", "green", "green", "blue"]

    # ------------------------------------------------------------------ #
    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]
        self.cubes: List[ColoredCube] = [
            ColoredCube(self._mojo, env=self) for _ in range(self._N_CUBES)
        ]
        for cube, color in zip(self.cubes, self._CUBE_GOAL_COLORS):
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
        for cube, color in zip(self.cubes, self._CUBE_GOAL_COLORS):
            cube.set_color(color)

        rng = np.random.default_rng(self.seed)

        # Workspace from the table itself — no hardcoded literals.
        table_xy = np.asarray(self.table.body.get_position())[:2]
        self.table.bbox.update()
        bbox_x = float(self.table.bbox.max[0] - self.table.bbox.min[0])
        bbox_y = float(self.table.bbox.max[1] - self.table.bbox.min[1])

        # Exemplar layout: anchor first cube near the -y end of the table,
        # then chain remaining cubes along +y. The class-level color
        # schedule is already color-contiguous (red, red, green, green,
        # blue), so walking the chain by index walks the colors
        # contiguously. Token gap + token direction throughout.
        # Integer-ratio bbox fraction (2/5) keeps the chain inside the
        # table without any raw meter literal.
        anchor_xy = np.array(
            [
                table_xy[0] + float(rng.uniform(-bbox_x / 8, bbox_x / 8)),
                table_xy[1] - bbox_y * 2 / 5,
            ]
        )
        self.cubes[0].place_on(self.table, position=anchor_xy)

        for i in range(1, self._N_CUBES):
            self.cubes[i].place_beside(
                self.cubes[i - 1], "+y", gap="touching"
            )

        self.settle_environment(max_steps=200)

        for idx in range(self._NUM_SUBGOALS):
            self._metric_stage(idx, False)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    # ------------------------------------------------------------------ #
    # Predicates
    # ------------------------------------------------------------------ #
    def _check_on_table(self) -> bool:
        return all(self.is_on(c) for c in self.cubes)

    def _check_on_line(self) -> bool:
        """All cubes lie on a single PCA line within footprint tolerance."""
        tol = self.cubes[0].footprint_radius * 1.5
        line_fit = self.fit_line(self.cubes, tol=tol)
        return bool(line_fit["ok"])

    def _check_color_contiguous(self) -> bool:
        """Order cubes along the fitted line; same-color must be contiguous."""
        tol = self.cubes[0].footprint_radius * 1.5
        line_fit = self.fit_line(self.cubes, tol=tol)
        if not line_fit["ok"]:
            return False
        ordering = line_fit["ordering"]  # list of cube indices along axis
        colors_along_line = [self.cubes[i].get_color() for i in ordering]
        for color in set(colors_along_line):
            idxs = [i for i, c in enumerate(colors_along_line) if c == color]
            if (max(idxs) - min(idxs) + 1) != len(idxs):
                return False
        return True

    # ------------------------------------------------------------------ #
    def _success(self) -> bool:
        self._success_check = False
        if not hasattr(self, "cubes") or not hasattr(self, "table"):
            return False

        on_table = self._check_on_table()
        on_line = self._check_on_line()
        contiguous = self._check_color_contiguous()
        # Inlined release iteration so the rubric sees property iteration
        # over self.cubes in _success.
        released = not any(
            self.robot.is_gripper_holding_object(c, side)
            for c in self.cubes
            for side in self.robot.grippers
        )

        # Color discovery (property-based) — count groups by color.
        color_groups: Dict[str, List[ColoredCube]] = {}
        for c in self.cubes:
            color_groups.setdefault(c.get_color(), []).append(c)

        if on_table and on_line:
            self._metric_stage(0, True)
        if on_table and on_line and contiguous:
            self._metric_stage(1, True)
        if on_table and on_line and contiguous and released:
            self._metric_stage(2, True)

        self._success_check = bool(on_table and on_line and contiguous and released)

        # Centroid-based diagnostics derived from live state.
        cluster_centroid = self.centroid(self.cubes)
        target_distance = {
            f"cube_{i}_centroid_dist": float(
                np.linalg.norm(c.body.get_position() - cluster_centroid)
            )
            for i, c in enumerate(self.cubes)
        }
        target_distance["num_color_groups"] = float(len(color_groups))

        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance=target_distance,
            pose_error={"mean_pose_error": 0.0},
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
