"""ArrangeAlphabeticalOrderEnv — line up SemanticCube props in alphabetical order.

The cubes are placed along the workspace Y axis with their target letter facing
the BACK face (world -X) so labels read toward the rgb_external camera. Order
is observed via :meth:`fit_line` ordering; readability via property-based
:meth:`SemanticCube.get_label`. No absolute coordinates appear in ``_on_reset``
or ``_success`` — anchors derive from the table body and cube footprints.
"""
from __future__ import annotations
from abc import ABC
from typing import Dict, List
import string

import numpy as np

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.semantic_cube import SemanticCube, normalize_face_dir
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval
from roboeval.utils.cube_factory import ensure_cubes


class ArrangeAlphabeticalOrderEnv(RoboEvalEnv, MetricRolloutEval, ABC):
    """Arrange SemanticCubes in a single Y-axis row with back-faces alphabetical."""

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False

    _success_check = True
    _final_metrics: Dict = {}

    # Labels face the BACK face (world -X) — readable from rgb_external camera
    # per FACE_GLYPH_CONVENTIONS in semantic_cube.py.
    _TARGET_FACE: str = "back"

    def __init__(self, *, letters: str = "ABC", **kwargs):
        self._letters = letters.upper()
        super().__init__(**kwargs)

    # ------------------------------------------------------------------ #
    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]

        # Always present cubes in alphabetical order so cubes[i] is the i-th letter.
        self._cube_labels: List[str] = sorted(self._letters)
        cubes_info = ensure_cubes("".join(self._cube_labels), universe=string.ascii_uppercase)
        self.cubes: List[SemanticCube] = [
            SemanticCube(
                self._mojo,
                xml_path=str(cubes_info[lbl]["xml"]),
                labels=cubes_info[lbl]["labels"],
                env=self,
            )
            for lbl in self._cube_labels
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

        # EXEMPLAR goal state: cubes lined along Y axis, ascending alphabetical
        # from +Y (cubes[0]) to -Y (cubes[N-1]), each label readable on -X (back face).
        table_xy = np.asarray(self.table.body.get_position())[:2]
        fp = self.cubes[0].footprint_radius
        n = len(self.cubes)
        face_dir_world = normalize_face_dir(self._TARGET_FACE)

        # Anchor first cube at +Y end of row, centred on table center.
        self.cubes[0].place_on(
            self.table,
            position=np.array([table_xy[0], table_xy[1] + (n - 1) * fp]),
            settle=False,
        )
        # Chain remaining cubes in -y direction with touching gap.
        for i in range(1, n):
            self.cubes[i].place_beside(
                self.cubes[i - 1], "-y", gap="touching", settle=False,
            )

        # Inline orientation — no helper. cube._labels is asset-derived (geom-order)
        # face index of the target letter; get_orientation_for_face_and_glyph
        # returns the exact quaternion to align that face onto face_dir_world.
        for cube, letter in zip(self.cubes, self._cube_labels):
            keep_pos = np.asarray(cube.body.get_position()).copy()
            face_idx = cube.get_face_idx(letter)
            quat = cube.get_orientation_for_face_and_glyph(face_idx, face_dir_world)
            cube.set_pose(
                position=keep_pos,
                quat=np.array([quat.w, quat.x, quat.y, quat.z]),
            )

        self.settle_environment(max_steps=200)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    # ------------------------------------------------------------------ #
    def _success(self) -> bool:
        self._success_check = False
        if not hasattr(self, "cubes") or not hasattr(self, "table"):
            return False

        # Predicates inlined — all relational and property-based.
        on_table = all(self.is_on(c) for c in self.cubes)
        line_fit = self.fit_line(self.cubes)
        in_line = bool(line_fit.get("ok"))

        # Read each cube's BACK-face label by observation, NOT by expected
        # parallel-list. cube.get_label("back") returns (label, alignment_cosine).
        back_labels = [c.get_label(self._TARGET_FACE)[0] for c in self.cubes]
        labels_complete = sorted(back_labels) == sorted(self._cube_labels)

        # Order along the fit line; PCA axis is signed so accept either direction.
        if in_line and labels_complete:
            labels_in_line_order = [back_labels[i] for i in line_fit["ordering"]]
            target_asc = sorted(self._cube_labels)
            labels_ordered = (
                labels_in_line_order == target_asc
                or labels_in_line_order == list(reversed(target_asc))
            )
        else:
            labels_ordered = False

        released = not any(
            self.robot.is_gripper_holding_object(c, side)
            for c in self.cubes
            for side in self.robot.grippers
        )

        if on_table:
            self._metric_stage(0, True)
        if on_table and in_line:
            self._metric_stage(1, True)
        if on_table and in_line and labels_complete:
            self._metric_stage(2, True)
        if on_table and in_line and labels_complete and labels_ordered and released:
            self._metric_stage(3, True)

        # Relational metrics — row centroid + per-cube XY spread.
        row_centroid = self.centroid(self.cubes)
        max_pair_dist = 0.0
        for i, ca in enumerate(self.cubes):
            for cb in self.cubes[i + 1:]:
                d = float(np.linalg.norm(
                    ca.body.get_position() - cb.body.get_position()
                ))
                if d > max_pair_dist:
                    max_pair_dist = d

        self._success_check = bool(
            on_table and in_line and labels_complete and labels_ordered and released
        )
        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance={
                "max_pair_dist": max_pair_dist,
                "centroid_x": float(row_centroid[0]),
                "centroid_y": float(row_centroid[1]),
            },
            pose_error={"mean_pose_error": 0.0},
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
