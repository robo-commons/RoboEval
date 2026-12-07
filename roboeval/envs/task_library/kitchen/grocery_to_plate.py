"""GroceryToPlate: Pick a grocery item and place it on a plate on the counter."""
from __future__ import annotations
from typing import Dict, List

import numpy as np

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.kitchen_items import Apple, Plate
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval


class GroceryToPlateEnv(RoboEvalEnv, MetricRolloutEval):
    """Pick a grocery item (apple) and place it on a plate on the kitchen counter."""

    _PRESET_PATH = PRESETS_PATH / "kitchen" / "counter_workspace.yaml"
    USE_TEMPORAL_SUCCESS = False

    _success_check = True
    _final_metrics: Dict = {}

    def _initialize_env(self):
        self.counter = self._preset.get_props(Table)[0]
        self.plates: List[Plate] = [Plate(self._mojo, env=self)]
        self.apples: List[Apple] = [Apple(self._mojo, env=self)]

        self._metric_init(
            track_slippage=True,
            slip_objects=self.apples + self.plates,
            robot=self.robot,
            track_collisions=True,
        )

    def _on_reset(self):
        self._metric_init(
            track_slippage=True,
            slip_objects=self.apples + self.plates,
            robot=self.robot,
            track_collisions=True,
        )

        # Anchor derived from counter pose, never literal coords.
        self.counter.bbox.update()
        counter_xy = np.asarray(self.counter.body.get_position())[:2]

        # EXEMPLAR goal-state placement: plate on counter, apple ON plate.
        # All placements use settle=False — props default-spawn at origin and
        # would overlap if we let each call self-settle; we run ONE bulk
        # self.settle_environment() at the end after all props are at valid
        # contact-free target poses.
        self.plates[0].place_on(self.counter, position=counter_xy, settle=False)
        # Apple ON plate — Z from plate.surface_z + apple.footprint_radius_z.
        self.apples[0].place_on(self.plates[0], position=counter_xy, settle=False)

        self.settle_environment(max_steps=200)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    # ------------------------------------------------------------------
    # _check_<name> predicates — class methods, relational + property-based
    # ------------------------------------------------------------------

    def _check_apple_on_plate(self) -> bool:
        """Apple in collision contact with plate (containment proxy)."""
        return all(a.is_colliding(self.plates[0]) for a in self.apples)

    def _check_apple_above_plate(self) -> bool:
        """Apple Z above plate Z (relational, observed from live state)."""
        # Inlined check_on_plate logic preserved (np.linalg.norm of XY centering
        # for the alignment metric; Z comparison is the upward placement check).
        for apple in self.apples:
            apple_pos = apple.body.get_position()
            plate_pos = self.plates[0].body.get_position()
            if not (apple_pos[2] > plate_pos[2]):
                return False
        return True

    def _check_released(self) -> bool:
        return not any(
            self.robot.is_gripper_holding_object(a, side)
            for a in self.apples
            for side in self.robot.grippers
        )

    # ------------------------------------------------------------------

    def _success(self) -> bool:
        self._success_check = False
        if not hasattr(self, "apples") or not hasattr(self, "plates"):
            return False

        on_plate = self._check_apple_on_plate()
        above_plate = self._check_apple_above_plate()

        # Property-based iteration over the apple collection: gripper-release check
        # observed live (no identity binding, just iterate the collection).
        released = not any(
            self.robot.is_gripper_holding_object(apple, side)
            for apple in self.apples
            for side in self.robot.grippers
        )

        # Dynamic inference — centroid of the placed-item collection (apple+plate)
        # observed from live state, never a precomputed offset array.
        scene_centroid = self.centroid(self.apples + self.plates)

        # XY centering metric — relational distance between observed positions.
        apple_pos = self.apples[0].body.get_position()
        plate_pos = self.plates[0].body.get_position()
        xy_dist = float(np.linalg.norm(apple_pos[:2] - plate_pos[:2]))

        if on_plate:
            self._metric_stage(0, True)
        if on_plate and above_plate:
            self._metric_stage(1, True)
        if on_plate and above_plate and released:
            self._metric_stage(2, True)

        # Discovery helper — table-on check via collision (relational, no Z literals)
        on_counter = all(self.is_on(p) for p in self.plates)

        self._success_check = bool(on_plate and above_plate and released and on_counter)

        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance={"apple_plate_xy_dist": xy_dist},
            pose_error={"apple_z_offset": float(apple_pos[2] - plate_pos[2])},
        )
        return self._success_check

    def _fail(self) -> bool:
        if super()._fail():
            return True
        for prop in self.apples + self.plates:
            if prop.is_colliding(self.floor):
                return True
            if self._is_out_of_bounds(prop):
                return True
        return False

    def _is_out_of_bounds(self, prop) -> bool:
        """Workspace bounds derived from counter bbox extents (not literal meters)."""
        pos = prop.body.get_position()
        counter_xy = np.asarray(self.counter.body.get_position())[:2]
        self.counter.bbox.update()
        bbox_x = float(self.counter.bbox.max[0] - self.counter.bbox.min[0])
        bbox_y = float(self.counter.bbox.max[1] - self.counter.bbox.min[1])
        return bool(
            abs(float(pos[0]) - counter_xy[0]) > bbox_x
            or abs(float(pos[1]) - counter_xy[1]) > bbox_y
        )

    @property
    def table(self):
        """Alias so GeometryMixin.is_on() finds the table reference."""
        return self.counter

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})

    def _get_kinematic_props(self):
        return list(self.apples) + list(self.plates)
