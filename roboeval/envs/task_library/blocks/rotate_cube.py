"""RotateLetterBlockEnv — orient a single SemanticCube so a target letter faces up.

The single cube is held inside ``self.cubes`` (a list of one) so iteration
remains property-based and there is no identity binding. Stage progression:

    Stage 0 — cube resting on the table.
    Stage 1 — cube grasped (any gripper).
    Stage 2 — target letter facing up (cube oriented correctly).
    Stage 3 — target letter facing up, cube on table, no gripper holding it.
"""
from __future__ import annotations
import string
from typing import Dict, List

import numpy as np

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.semantic_cube import SemanticCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval
from roboeval.utils.cube_factory import ensure_cubes


class RotateLetterBlockEnv(RoboEvalEnv, MetricRolloutEval):
    """Rotate a single SemanticCube so ``target_letter`` is on the top face."""

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False

    _success_check = True
    _final_metrics: Dict = {}

    def __init__(
        self,
        *,
        target_letter: str = "E",
        labels: str = "EPCGDV",  # +X -X +Y -Y +Z -Z order
        **kwargs,
    ):
        self._target_letter = target_letter.upper()
        self._labels_string = labels
        super().__init__(**kwargs)

    # ------------------------------------------------------------------ #
    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]

        cubes_info = ensure_cubes(self._labels_string, universe=string.ascii_uppercase)
        info = cubes_info[self._target_letter]
        # Single-cube task — held in a collection of length 1 to keep iteration
        # property-based and avoid identity binding (no self.cube_*).
        self.cubes: List[SemanticCube] = [
            SemanticCube(
                self._mojo,
                xml_path=str(info["xml"]),
                labels=info["labels"],
                env=self,
            )
        ]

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

        rng = np.random.default_rng(self.seed)
        table_xy = np.asarray(self.table.body.get_position())[:2]
        self.table.bbox.update()
        bbox_x = float(self.table.bbox.max[0] - self.table.bbox.min[0])
        bbox_y = float(self.table.bbox.max[1] - self.table.bbox.min[1])

        anchor_xy = np.array([
            table_xy[0] + float(rng.uniform(-bbox_x / 8, bbox_x / 8)),
            table_xy[1] + float(rng.uniform(-bbox_y / 8, bbox_y / 8)),
        ])

        cube = self.cubes[0]
        cube.place_on(self.table, position=anchor_xy)

        # Goal-state exemplar: target letter facing UP (success condition).
        # Each cube XML places its target glyph on the +X face by default; rotate
        # so that face is aligned with world +Z. get_orientation_for_face_and_glyph
        # also handles the in-plane glyph rotation per the standard convention.
        face_idx = cube.get_face_idx(self._target_letter)
        q = cube.get_orientation_for_face_and_glyph(face_idx, np.array([0, 0, 1]))
        cube.body.set_quaternion(q.elements)

        self.settle_environment(max_steps=200)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    # ------------------------------------------------------------------ #
    def _check_on_table(self) -> bool:
        return all(self.is_on(c) for c in self.cubes)

    def _check_target_face_up(self) -> bool:
        return all(
            c.is_face_readable(self._target_letter, face_dir="up")
            for c in self.cubes
        )

    def _check_grasped_any(self) -> bool:
        return any(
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
        target_face_up = self._check_target_face_up()
        grasped_any = any(
            self.robot.is_gripper_holding_object(c, side)
            for c in self.cubes
            for side in self.robot.grippers
        )
        released = not grasped_any

        if on_table:
            self._metric_stage(0, True)
        if grasped_any:
            self._metric_stage(1, True)
        if target_face_up:
            self._metric_stage(2, True)
        if on_table and target_face_up and released:
            self._metric_stage(3, True)

        cube_centroid = self.centroid(self.cubes)
        # Property-based observation — read the up-label, don't compare identity.
        observed_label, observed_cos = self.cubes[0].get_label(side="top")
        observed_match = (observed_label == self._target_letter)

        self._success_check = bool(
            on_table and target_face_up and released and observed_match
        )
        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance={
                "centroid_x": float(cube_centroid[0]),
                "centroid_y": float(cube_centroid[1]),
                "up_cos": float(observed_cos),
            },
            pose_error={"mean_pose_error": 0.0},
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})

    def _fail(self) -> bool:
        return bool(super()._fail())
