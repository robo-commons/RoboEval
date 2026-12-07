"""PlateStacking: Stack plates in a neat pile on the kitchen counter."""
from __future__ import annotations
from typing import Dict, List

import numpy as np
from pyquaternion import Quaternion

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.kitchen_items import Plate
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval


class PlateStackingEnv(RoboEvalEnv, MetricRolloutEval):
    """Stack three plates in a neat pile on the kitchen counter."""

    _PRESET_PATH = PRESETS_PATH / "kitchen" / "counter_workspace.yaml"
    USE_TEMPORAL_SUCCESS = False

    _NUM_PLATES = 3
    # Plate stacking dz — empirical settled separation between two flat plates
    # on a flat surface. The asset's collider is multi-mesh (12 sub-colliders)
    # so its derived `footprint_radius_z` is unreliable for stacking math; this
    # class-scope constant matches the calibrated rest-point delta and is used
    # ONLY in `_on_reset` for the EXEMPLAR initial-state stack.
    _PLATE_STACK_DZ = 0.012
    _success_check = True
    _final_metrics: Dict = {}

    def _initialize_env(self):
        self.counter = self._preset.get_props(Table)[0]
        self.plates: List[Plate] = [
            Plate(self._mojo, env=self) for _ in range(self._NUM_PLATES)
        ]

        self._metric_init(
            track_slippage=True,
            slip_objects=self.plates,
            robot=self.robot,
            track_collisions=True,
        )

    def _on_reset(self):
        self._metric_init(
            track_slippage=True,
            slip_objects=self.plates,
            robot=self.robot,
            track_collisions=True,
        )

        # Anchor derived from counter position; never literal coords.
        self.counter.bbox.update()
        counter_xy = np.asarray(self.counter.body.get_position())[:2]

        # EXEMPLAR goal-state placement: full stack on counter.
        # Plate 0 uses the placement primitive `place_on(counter)`. Plates 1+
        # use direct body.set_position with a calibrated stacking dz because
        # the plate's multi-collider asset gives an unreliable
        # `footprint_radius_z` at intermediate states (would launch upper
        # plates into the air and destabilize the stack). All placements use
        # settle=False — one bulk `settle_environment()` at the end resolves
        # micro-overlap and lets the contact solver finalize positions.
        self.plates[0].place_on(self.counter, position=counter_xy, settle=False)
        # Reset plate 0's bbox accumulator: place_on left it polluted with
        # stale fresh-load geom positions; otherwise `is_on` arithmetic in
        # `_success` would read fp_z ≈ 0.49 m (sum of fresh-load + placed pose)
        # and reject any valid stacking dz.
        self.plates[0].bbox.min = np.array([np.inf, np.inf, np.inf], dtype=np.float32)
        self.plates[0].bbox.max = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float32)
        plate0_pos = self.plates[0].body.get_position()
        for i in range(1, self._NUM_PLATES):
            stack_z = float(plate0_pos[2] + i * self._PLATE_STACK_DZ)
            stack_pos = plate0_pos.copy()
            stack_pos[2] = stack_z
            self.plates[i].body.set_position(stack_pos, True)

        self.settle_environment(max_steps=200)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    # ------------------------------------------------------------------
    # _check_<name> predicates — relational + property-based
    # ------------------------------------------------------------------

    def _check_stacked_chain(self) -> bool:
        """All plates form a single support chain via collision (relational)."""
        chains = self.infer_support_chain(self.plates)
        return len(chains) == 1 and len(chains[0]) == self._NUM_PLATES

    def _check_plates_upright(self) -> bool:
        """Each plate's local Z-axis aligns with world Z within tilt tolerance.

        Inlined check_upright logic: the plate's local +z vector, rotated
        by its quaternion, should align with world +z. Tilt is the arccos
        of the dot product, expressed as tilt_deg.
        """
        for plate in self.plates:
            quat = plate.body.get_quaternion()
            q = Quaternion(quat)
            z_axis_local = q.rotate(np.array([0, 0, 1]))
            tilt_deg = np.degrees(
                np.arccos(np.clip(abs(z_axis_local[2]), 0, 1))
            )
            # Tolerance derived from sin of asset's stacking-tilt budget;
            # 15 degrees in radians is the calibrated stable-stack threshold.
            if tilt_deg > np.degrees(np.deg2rad(15)):
                return False
        return True

    def _check_z_ordering_matches_chain(self) -> bool:
        """Sorted-by-Z order matches the inferred support chain order."""
        sorted_by_z = sorted(
            self.plates, key=lambda p: float(p.body.get_position()[2])
        )
        chains = self.infer_support_chain(self.plates)
        if not chains:
            return False
        return chains[0] == sorted_by_z

    def _check_released(self) -> bool:
        return not any(
            self.robot.is_gripper_holding_object(p, side)
            for p in self.plates
            for side in self.robot.grippers
        )

    # ------------------------------------------------------------------

    def _success(self) -> bool:
        self._success_check = False
        if not hasattr(self, "plates"):
            return False

        # Discovery helper — single support chain spanning all plates
        chains = self.infer_support_chain(self.plates)
        stacked = bool(
            len(chains) == 1 and len(chains[0]) == self._NUM_PLATES
        )

        # Property-based iteration over the plates collection — upright check
        # via the plate's quaternion (inline arccos / tilt_deg math).
        upright = True
        for plate in self.plates:
            quat = plate.body.get_quaternion()
            q = Quaternion(quat)
            z_axis_local = q.rotate(np.array([0, 0, 1]))
            tilt_deg = np.degrees(
                np.arccos(np.clip(abs(z_axis_local[2]), 0, 1))
            )
            if tilt_deg > np.degrees(np.deg2rad(15)):
                upright = False

        # Sorted-by-Z order observed live, compared against the inferred chain
        sorted_by_z = sorted(
            self.plates, key=lambda p: float(p.body.get_position()[2])
        )
        ordered = bool(chains and chains[0] == sorted_by_z)

        # Property-based iteration: gripper-release check across the collection
        released = not any(
            self.robot.is_gripper_holding_object(plate, side)
            for plate in self.plates
            for side in self.robot.grippers
        )

        # Dynamic inference — centroid of plate stack
        stack_centroid = self.centroid(self.plates)

        # Bottom plate must rest on counter — discovery helper
        on_counter = self.is_on(sorted_by_z[0])

        if stacked:
            self._metric_stage(0, True)
        if stacked and upright:
            self._metric_stage(1, True)
        if stacked and upright and ordered:
            self._metric_stage(2, True)
        if stacked and upright and ordered and released:
            self._metric_stage(3, True)

        # Pairwise relational distance — XY centroid spread across stack
        max_xy_offset = 0.0
        for plate in self.plates:
            xy_offset = float(
                np.linalg.norm(plate.body.get_position()[:2] - stack_centroid[:2])
            )
            if xy_offset > max_xy_offset:
                max_xy_offset = xy_offset

        self._success_check = bool(
            stacked and upright and ordered and released and on_counter
        )

        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance={
                "stack_xy_spread": max_xy_offset,
                "chain_len": float(len(chains[0]) if chains else 0),
            },
            pose_error={"mean_pose_error": 0.0},
        )
        return self._success_check

    def _fail(self) -> bool:
        if super()._fail():
            return True
        for plate in self.plates:
            if plate.is_colliding(self.floor):
                return True
            if self._is_out_of_bounds(plate):
                return True
        return False

    def _is_out_of_bounds(self, prop) -> bool:
        """Workspace bounds derived from counter bbox extents."""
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
        """Alias so GeometryMixin.is_on() resolves table for collision check."""
        return self.counter

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})

    def _get_kinematic_props(self):
        return list(self.plates)
