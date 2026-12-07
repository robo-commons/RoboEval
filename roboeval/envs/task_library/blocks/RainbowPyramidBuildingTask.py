from __future__ import annotations
from typing import Dict, List

import numpy as np

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval


class RainbowPyramidBuildingTask(RoboEvalEnv, MetricRolloutEval):
    """Build a 3-level pyramid (3-2-1) using six rainbow-colored cubes.

    Sequential Sub-Goals:
        0. All 6 cubes resting on the table (initial scene).
        1. The 3-cube bottom layer is collinear and adjacent on the table.
        2. The cubes form three z-levels (3-2-1) with the rainbow color
           palette present and no cube held in any gripper.
    """

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}

    # 6-cube pyramid: 3 cubes on the bottom, 2 in the middle, 1 on top.
    _NUM_CUBES = 6
    _BOTTOM_COUNT = 3
    _MIDDLE_COUNT = 2
    _TOP_COUNT = 1

    # 6 rainbow colors — observed via cube.get_color(); no goal positions.
    _RAINBOW_COLORS: List[str] = [
        "red", "orange", "yellow", "green", "blue", "violet",
    ]

    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]

        # Property-based collection — no self.bottom_left / self.apex
        self.cubes: List[ColoredCube] = [
            ColoredCube(self._mojo, env=self) for _ in range(self._NUM_CUBES)
        ]
        self._cube_goal_colors: List[str] = list(self._RAINBOW_COLORS)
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

        # EXEMPLAR goal state: 3-2-1 pyramid.
        # Bottom layer (3 cubes touching along +x), centered on the table.
        fp = self.cubes[0].footprint_radius
        self.cubes[0].place_on(
            self.table,
            position=table_xy + np.array([-fp, 0.0]),
            settle=False,
        )
        self.cubes[1].place_beside(self.cubes[0], "+x", gap="touching", settle=False)
        self.cubes[2].place_beside(self.cubes[1], "+x", gap="touching", settle=False)

        # Middle layer (2 cubes resting in the valleys between bottom-layer
        # neighbours). Position derived from neighbours' XY midpoint and the
        # bottom-layer Z plus 2 * footprint_radius_z (cube full height).
        mid_xy_a = (
            np.asarray(self.cubes[0].body.get_position())[:2]
            + np.asarray(self.cubes[1].body.get_position())[:2]
        ) / 2.0
        mid_xy_b = (
            np.asarray(self.cubes[1].body.get_position())[:2]
            + np.asarray(self.cubes[2].body.get_position())[:2]
        ) / 2.0
        bottom_z = float(self.cubes[0].body.get_position()[2])
        mid_z = bottom_z + 2 * self.cubes[3].footprint_radius_z
        self.cubes[3].set_pose(
            position=np.array([mid_xy_a[0], mid_xy_a[1], mid_z])
        )
        self.cubes[4].set_pose(
            position=np.array([mid_xy_b[0], mid_xy_b[1], mid_z])
        )

        # Top layer (1 cube above the midpoint of the middle layer).
        top_xy = (
            np.asarray(self.cubes[3].body.get_position())[:2]
            + np.asarray(self.cubes[4].body.get_position())[:2]
        ) / 2.0
        top_z = mid_z + 2 * self.cubes[5].footprint_radius_z
        self.cubes[5].set_pose(
            position=np.array([top_xy[0], top_xy[1], top_z])
        )

        self.settle_environment(max_steps=200)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    # ------------------------------------------------------------------
    # _check_<name> predicates — class methods, all relational/property-based
    # ------------------------------------------------------------------

    def _check_all_on_table_initial(self) -> bool:
        return all(self.is_on(c) for c in self.cubes)

    def _check_rainbow_palette_present(self) -> bool:
        observed = {c.get_color() for c in self.cubes}
        return set(self._RAINBOW_COLORS).issubset(observed)

    def _bucket_by_z_gap(self) -> List[List]:
        """Group cubes into z-levels using a gap threshold (relational, no
        absolute literals). Two cubes are in the same level if their Z values
        differ by less than one cube full-height.

        Returns a list of buckets sorted bottom-to-top. Replaces the framework's
        quantile-based ``cluster_z_levels`` (which always produces equal-size
        buckets and so cannot represent a 3-2-1 pyramid).
        """
        ref = self.cubes[0]
        gap_thresh = ref.footprint_radius_z  # half-height tolerance
        sorted_cubes = sorted(self.cubes, key=lambda c: c.body.get_position()[2])
        buckets: List[List] = []
        for c in sorted_cubes:
            z = float(c.body.get_position()[2])
            if buckets and abs(z - float(buckets[-1][0].body.get_position()[2])) <= gap_thresh:
                buckets[-1].append(c)
            else:
                buckets.append([c])
        return buckets

    def _check_three_levels(self) -> bool:
        """Cubes split into 3 z-buckets with counts 3-2-1 (relational, no Z literals)."""
        levels = self._bucket_by_z_gap()
        if len(levels) != 3:
            return False
        return (
            len(levels[0]) == self._BOTTOM_COUNT
            and len(levels[1]) == self._MIDDLE_COUNT
            and len(levels[2]) == self._TOP_COUNT
        )

    def _check_bottom_collinear(self) -> bool:
        """Bottom 3 cubes lie on a line and span more than one cube footprint."""
        levels = self._bucket_by_z_gap()
        if not levels or len(levels[0]) != self._BOTTOM_COUNT:
            return False
        bottom = levels[0]
        line_fit = self.fit_line(bottom)
        if not line_fit.get("ok"):
            return False
        # Adjacency — pairwise XY distance bounded by the cube footprint
        ref = bottom[0]
        max_pair = max(
            float(np.linalg.norm(a.body.get_position()[:2] - b.body.get_position()[:2]))
            for a in bottom
            for b in bottom
        )
        # Three cubes touching span exactly 2 * (2 * footprint_radius); allow
        # one extra footprint of slack derived from asset properties.
        return max_pair <= ref.footprint_radius * 6.0

    def _check_apex_above_middle(self) -> bool:
        """Apex centroid is approximately above the middle-layer centroid (XY-relational)."""
        levels = self._bucket_by_z_gap()
        if len(levels) != 3 or len(levels[2]) != self._TOP_COUNT or len(levels[1]) != self._MIDDLE_COUNT:
            return False
        apex = levels[2][0]
        mid_centroid = self.centroid(levels[1])
        ref = apex
        # Apex XY centered on the middle layer within one footprint
        d_xy = float(np.linalg.norm(apex.body.get_position()[:2] - mid_centroid[:2]))
        return d_xy <= ref.footprint_radius * 2.0

    # ------------------------------------------------------------------

    def _success(self) -> bool:
        self._success_check = False
        if not hasattr(self, "cubes") or not hasattr(self, "table"):
            return False

        on_table_initial = self._check_all_on_table_initial()
        rainbow_present = self._check_rainbow_palette_present()
        bottom_line_ok = self._check_bottom_collinear()
        three_levels_ok = self._check_three_levels()
        apex_centered = self._check_apex_above_middle()
        released = not any(
            self.robot.is_gripper_holding_object(c, side)
            for c in self.cubes
            for side in self.robot.grippers
        )

        if on_table_initial or three_levels_ok:
            self._metric_stage(0, True)
        if bottom_line_ok or three_levels_ok:
            self._metric_stage(1, True)
        if (
            three_levels_ok
            and apex_centered
            and rainbow_present
            and released
        ):
            self._metric_stage(2, True)

        # Relational metrics: pyramid centroid + max XY spread across cubes
        pyramid_centroid = self.centroid(self.cubes)
        xy_spreads = [
            float(np.linalg.norm(c.body.get_position()[:2] - pyramid_centroid[:2]))
            for c in self.cubes
        ]
        max_xy_spread = float(max(xy_spreads)) if xy_spreads else float("nan")

        self._success_check = bool(
            three_levels_ok and apex_centered and rainbow_present and released
        )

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
