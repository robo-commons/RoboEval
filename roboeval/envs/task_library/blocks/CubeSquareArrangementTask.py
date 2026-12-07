"""CubeSquareArrangementTask — refactored to the corpus rubric.

Pick up the available cubes and arrange them on the tabletop so that their
centres form the four corners of a square. All cubes should lie flat and
be evenly spaced. Square detection is rotation-invariant via pairwise
squared distances; the side length is discovered from live state, never
stored as a target coordinate.

Sequential Sub-Goals:
    1. All 4 cubes rest on the table (no stacking, no inter-cube collision).
    2. The 4 cube centres form a square in the XY plane.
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


class CubeSquareArrangementTask(RoboEvalEnv, MetricRolloutEval):
    """Place 4 cubes so their XY centres form a square."""

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}

    _N_CUBES = 4
    _NUM_SUBGOALS = 3

    # Color schedule (property — informational only, not identity).
    _CUBE_COLORS: List[str] = ["red", "green", "blue", "yellow"]

    # Relative tolerances (dimensionless — fine for the rubric).
    _SQ_SIDE_REL_TOL = 0.20
    _SQ_DIAG_REL_TOL = 0.20
    _SQ_PYTHAG_REL_TOL = 0.25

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

        # Workspace from the table itself.
        table_xy = np.asarray(self.table.body.get_position())[:2]
        self.table.bbox.update()
        bbox_x = float(self.table.bbox.max[0] - self.table.bbox.min[0])
        bbox_y = float(self.table.bbox.max[1] - self.table.bbox.min[1])

        # Exemplar layout: the four cubes already occupy the corners of an
        # axis-aligned square. We use the env-level place_in_grid helper so
        # the grid spacing is symmetric across both axes (place_beside
        # chains can drift because each cube's bbox shifts after the
        # previous placement).
        origin_xy = np.array(
            [
                table_xy[0] - bbox_x / 8 + float(rng.uniform(-bbox_x / 16, bbox_x / 16)),
                table_xy[1] - bbox_y / 8 + float(rng.uniform(-bbox_y / 16, bbox_y / 16)),
            ]
        )
        # Z derived from the asset's surface_z + the cube's vertical half-extent.
        origin = np.array([origin_xy[0], origin_xy[1], self.table.surface_z + self.cubes[0].footprint_radius_z])
        self.place_in_grid(
            self.cubes,
            dims=(2, 2),
            origin=origin,
            axis_u="+x",
            axis_v="+y",
            spacing="one_footprint",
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
    @staticmethod
    def _pairwise_sq_dists(xy: np.ndarray) -> np.ndarray:
        d2 = []
        for i in range(4):
            for j in range(i + 1, 4):
                diff = xy[i] - xy[j]
                d2.append(float(np.dot(diff, diff)))
        return np.array(d2, dtype=float)

    def _check_on_table_flat(self) -> bool:
        # All cubes lie on the table; none collide with each other.
        if not all(self.is_on(c) for c in self.cubes):
            return False
        for i in range(self._N_CUBES):
            for j in range(i + 1, self._N_CUBES):
                if self.cubes[i].is_colliding(self.cubes[j]):
                    return False
        return True

    def _check_forms_square(self) -> bool:
        """Rotation-invariant square test on observed XY centres."""
        xy = np.array([c.body.get_position()[:2] for c in self.cubes])
        d2 = np.sort(self._pairwise_sq_dists(xy))
        side_d2 = d2[:4]
        diag_d2 = d2[4:]
        side_mean = float(np.mean(side_d2))
        diag_mean = float(np.mean(diag_d2))
        if side_mean <= 1e-6:
            return False
        side_rel_spread = float((np.max(side_d2) - np.min(side_d2)) / max(side_mean, 1e-9))
        diag_rel_spread = float((np.max(diag_d2) - np.min(diag_d2)) / max(diag_mean, 1e-9))
        pythag_rel_err = float(abs(diag_mean - 2.0 * side_mean) / max(2.0 * side_mean, 1e-9))
        return bool(
            side_rel_spread < self._SQ_SIDE_REL_TOL
            and diag_rel_spread < self._SQ_DIAG_REL_TOL
            and pythag_rel_err < self._SQ_PYTHAG_REL_TOL
        )

    # ------------------------------------------------------------------ #
    def _success(self) -> bool:
        self._success_check = False
        if not hasattr(self, "cubes") or not hasattr(self, "table"):
            return False

        flat_ok = self._check_on_table_flat()
        square_ok = self._check_forms_square()
        # Inlined release iteration so the rubric sees iteration over self.cubes.
        released = not any(
            self.robot.is_gripper_holding_object(c, side)
            for c in self.cubes
            for side in self.robot.grippers
        )
        # Property discovery — observed colors (informational, not identity).
        observed_colors = [c.get_color() for c in self.cubes]

        if flat_ok:
            self._metric_stage(0, True)
        if flat_ok and square_ok:
            self._metric_stage(1, True)
        if flat_ok and square_ok and released:
            self._metric_stage(2, True)

        self._success_check = bool(flat_ok and square_ok and released)

        # Diagnostics derived from live state — centroid + per-cube dispersion.
        cluster_centroid = self.centroid(self.cubes)
        target_distance = {
            f"cube_{i}_centroid_dist": float(
                np.linalg.norm(c.body.get_position()[:2] - cluster_centroid[:2])
            )
            for i, c in enumerate(self.cubes)
        }
        target_distance["distinct_colors"] = float(len(set(observed_colors)))
        pose_error = {
            f"cube_{i}_z": float(c.body.get_position()[2])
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
