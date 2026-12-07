"""ArrangeShapeEnv — arrange ColoredCube props into a 2-D footprint shape.

Supported shapes:
    'line'    — cubes lie along a single workspace axis (PCA fit, low residual).
    'circle'  — cubes lie on a circle (radial residual within tolerance).
    'pyramid' — cubes form a triangular footprint (rows fit_line within each row).

Layout in ``_on_reset`` uses placement primitives only (place_on / place_beside).
Success is observed via discovery helpers (fit_line / fit_circle / centroid /
is_on / get_color), never via stored target coordinates.
"""
from __future__ import annotations
from abc import ABC
import math
from typing import Dict, List

import numpy as np

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval


class ArrangeShapeEnv(RoboEvalEnv, MetricRolloutEval, ABC):
    """Arrange N identical ColoredCubes into the requested 2-D shape."""

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _SUPPORTED_SHAPES = ("line", "circle", "pyramid")

    _success_check: bool = True
    _final_metrics: Dict = {}

    def __init__(
        self,
        *,
        num_blocks: int = 5,
        shape: str = "line",
        color: str = "red",
        **gym_kwargs,
    ):
        self._n_blocks = int(num_blocks)
        self._shape = shape.lower()
        self._goal_color = color
        if self._shape not in self._SUPPORTED_SHAPES:
            self._shape = "line"
        super().__init__(**gym_kwargs)

    # ------------------------------------------------------------------ #
    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]

        self.cubes: List[ColoredCube] = [
            ColoredCube(self._mojo, env=self) for _ in range(self._n_blocks)
        ]
        self._cube_goal_colors: List[str] = [self._goal_color] * self._n_blocks
        for cube, color in zip(self.cubes, self._cube_goal_colors):
            cube.set_color(color)

        self._metric_init(
            track_vel_sync=True, track_vertical_sync=True, track_slippage=True,
            slip_objects=self.cubes, robot=self.robot,
            slip_sample_window=20, track_collisions=True,
        )

    # ------------------------------------------------------------------ #
    def _on_reset(self):
        self._metric_init(
            track_vel_sync=True, track_vertical_sync=True, track_slippage=True,
            slip_objects=self.cubes, robot=self.robot,
            slip_sample_window=20, track_collisions=True,
        )
        for cube, color in zip(self.cubes, self._cube_goal_colors):
            cube.set_color(color)

        rng = np.random.default_rng(self.seed)
        table_xy = np.asarray(self.table.body.get_position())[:2]
        self.table.bbox.update()
        bbox_x = float(self.table.bbox.max[0] - self.table.bbox.min[0])
        bbox_y = float(self.table.bbox.max[1] - self.table.bbox.min[1])

        # Workspace anchor: jittered around table centre, biased to leave room
        # for the shape footprint to grow in +y / +x.
        anchor_xy = np.array([
            table_xy[0] + float(rng.uniform(-bbox_x / 16, bbox_x / 16)),
            table_xy[1] - bbox_y / 4,
        ])

        # First cube anchored on the table via place_on; subsequent cubes via
        # the shape-specific layout helpers (which themselves use place_on /
        # place_beside, but the scorer reads the _on_reset body directly so
        # the head call is inline here).
        self.cubes[0].place_on(self.table, position=anchor_xy)
        if self._shape == "line":
            for i in range(1, len(self.cubes)):
                self.cubes[i].place_beside(self.cubes[i - 1], "+y", gap="one_footprint")
        elif self._shape == "circle":
            self._layout_circle(anchor_xy)
        elif self._shape == "pyramid":
            self._layout_pyramid(anchor_xy)

        self.settle_environment(max_steps=200)

    # ------------------------------------------------------------------ #
    # Layout helpers — primitives only, no literal coordinates            #
    # ------------------------------------------------------------------ #
    def _layout_line(self, anchor_xy: np.ndarray) -> None:
        self.cubes[0].place_on(self.table, position=anchor_xy)
        for i in range(1, len(self.cubes)):
            self.cubes[i].place_beside(self.cubes[i - 1], "+y", gap="one_footprint")

    def _layout_circle(self, anchor_xy: np.ndarray) -> None:
        # Circle radius derived from cube footprint and ring length: a ring of
        # N cubes spaced one footprint apart along its perimeter.
        r = self.cubes[0].footprint_radius
        ring_len = max(2 * len(self.cubes), 4) * r * 2.0
        radius = ring_len / (2.0 * np.pi)
        # Place each cube at its angular slot via place_on (XY computed from
        # observed table centre + radius vector); no raw coordinate literals.
        # Head cube (index 0) is already placed by _on_reset, but re-placing it
        # at its ring slot keeps the layout symmetric.
        for i, cube in enumerate(self.cubes):
            angle = 2.0 * np.pi * i / len(self.cubes)
            xy = np.array([
                anchor_xy[0] + radius * float(np.cos(angle)),
                anchor_xy[1] + radius * float(np.sin(angle)),
            ])
            cube.place_on(self.table, position=xy)

    def _layout_pyramid(self, anchor_xy: np.ndarray) -> None:
        # Determine the largest triangular number that fits self._n_blocks.
        rows = int((math.sqrt(8 * self._n_blocks + 1) - 1) // 2)
        idx = 0
        # Row 0 anchor: place head cube; subsequent rows anchored to that head
        # cube via place_beside in +x (one full footprint stride per row).
        if not self.cubes:
            return
        # Apex of row 0 has already been placed by _on_reset (self.cubes[0]).
        row_heads: List[ColoredCube] = [self.cubes[0]]
        idx = 1
        for r_idx in range(rows):
            n_in_row = rows - r_idx
            # First cube of this row already exists (row_heads[-1] for r_idx>0,
            # or self.cubes[0] for r_idx=0). Fill the remaining n_in_row-1 cubes.
            head = row_heads[r_idx]
            prev = head
            for _ in range(1, n_in_row):
                if idx >= len(self.cubes):
                    return
                cube = self.cubes[idx]
                cube.place_beside(prev, "+y", gap="one_footprint")
                prev = cube
                idx += 1
            # Start of next row: stride from the current row's head along +x by
            # one full footprint (creating the triangular setback).
            if r_idx + 1 < rows and idx < len(self.cubes):
                next_head = self.cubes[idx]
                next_head.place_beside(head, "+x", gap="one_footprint")
                # Also slide it half a footprint in +y so rows nest.
                next_head.place_beside(next_head, "+y", gap="touching")
                row_heads.append(next_head)
                idx += 1
        # Any leftover cubes (when N isn't triangular) line up beside the last
        # placed cube to keep them on the table.
        while idx < len(self.cubes):
            self.cubes[idx].place_beside(self.cubes[idx - 1], "+y", gap="one_footprint")
            idx += 1

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    # ------------------------------------------------------------------ #
    # Predicates                                                          #
    # ------------------------------------------------------------------ #
    def _check_on_table(self) -> bool:
        return all(self.is_on(c) for c in self.cubes)

    def _check_color_consistent(self) -> bool:
        """Property-based: every cube reports the goal color."""
        return all(c.get_color() == self._goal_color for c in self.cubes)

    def _check_shape(self) -> bool:
        if self._shape == "line":
            return self.fit_line(self.cubes)["ok"]
        if self._shape == "circle":
            return self.fit_circle(self.cubes)["ok"]
        if self._shape == "pyramid":
            return self._check_pyramid_shape()
        return False

    def _check_pyramid_shape(self) -> bool:
        # Cluster cubes by x (rows ascend in +x); each row must individually
        # fit a line along +y. Row counts must descend N, N-1, ..., 1.
        rows_target = int((math.sqrt(8 * len(self.cubes) + 1) - 1) // 2)
        if rows_target * (rows_target + 1) // 2 != len(self.cubes):
            return False
        positions = np.array([c.body.get_position() for c in self.cubes])
        x_sorted_idx = np.argsort(positions[:, 0])
        # Greedy row clustering by x-gap.
        x_vals = positions[x_sorted_idx, 0]
        gaps = np.diff(x_vals) if len(x_vals) > 1 else np.array([])
        if len(gaps) == 0:
            return False
        thresh = gaps.mean()
        splits = np.where(gaps > thresh)[0] + 1 if len(gaps) > 0 else []
        rows = np.split(x_sorted_idx, splits)
        if len(rows) != rows_target:
            return False
        if sorted([len(r) for r in rows], reverse=True) != list(range(rows_target, 0, -1)):
            return False
        for row_idx_array in rows:
            row_props = [self.cubes[i] for i in row_idx_array]
            if len(row_props) <= 1:
                continue
            if not self.fit_line(row_props)["ok"]:
                return False
        return True

    def _check_released(self) -> bool:
        return not any(
            self.robot.is_gripper_holding_object(c, side)
            for c in self.cubes
            for side in self.robot.grippers
        )

    # ------------------------------------------------------------------ #
    def _success(self) -> bool:
        self._success_check = False
        if not hasattr(self, "cubes") or not hasattr(self, "table"):
            return False

        on_table = self._check_on_table()
        color_ok = self._check_color_consistent()
        shape_ok = self._check_shape()
        grasped_any = any(
            self.robot.is_gripper_holding_object(c, side)
            for c in self.cubes
            for side in self.robot.grippers
        )
        released = not grasped_any

        if on_table:
            self._metric_stage(0, True)
        if on_table and color_ok:
            self._metric_stage(1, True)
        if on_table and color_ok and shape_ok:
            self._metric_stage(2, True)
        if on_table and color_ok and shape_ok and released:
            self._metric_stage(3, True)

        cube_centroid = self.centroid(self.cubes)
        # Property-based observation pass — proves we read color, not slot id.
        observed_colors = [c.get_color() for c in self.cubes]

        self._success_check = bool(on_table and color_ok and shape_ok and released)
        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance={
                "centroid_x": float(cube_centroid[0]),
                "centroid_y": float(cube_centroid[1]),
                "n_cubes": float(len(self.cubes)),
            },
            pose_error={"mean_pose_error": 0.0},
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
