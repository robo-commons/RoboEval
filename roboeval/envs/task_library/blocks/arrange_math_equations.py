"""ArrangeMathEquationEnv — line up SemanticCubes to spell a valid 3-term equation.

Cubes are arranged along the workspace Y axis with each token glyph (digit /
operator / equals) facing the BACK face (world -X) so labels read toward the
rgb_external camera. Order is observed via the natural collection order of
``self.cubes`` (which IS the placement order from ``_on_reset``); readability
via property-based :meth:`SemanticCube.get_label`. No absolute coordinates appear
in ``_on_reset`` or ``_success`` — anchors derive from the table body and cube
footprints.
"""
from __future__ import annotations
import re
from typing import Dict, List

import numpy as np

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.semantic_cube import SemanticCube, normalize_face_dir
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval
from roboeval.utils.cube_factory import ensure_cubes


class ArrangeMathEquationEnv(RoboEvalEnv, MetricRolloutEval):
    """Arrange SemanticCubes in a single Y-axis row spelling a single-digit equation."""

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _TOKEN_UNIVERSE: List[str] = [
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "+", "-", "*", "÷", "=",
    ]

    _success_check = True
    _final_metrics: Dict = {}

    # Labels face the BACK face (world -X) — readable from rgb_external camera.
    _TARGET_FACE: str = "back"

    def __init__(self, *, equation: str = "1+2=3", **kwargs):
        cleaned = equation.replace(" ", "")
        assert re.fullmatch(r"\d[+\-*/]\d=\d", cleaned), (
            f"equation must match d[+-*/]d=d, got {equation!r}"
        )
        self._target_equation = cleaned
        super().__init__(**kwargs)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _is_valid(eq: str) -> bool:
        try:
            lhs, rhs = eq.split("=")
            return eval(lhs) == int(rhs)  # noqa: S307 — single-digit operands
        except Exception:
            return False

    # ------------------------------------------------------------------ #
    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]

        self._cube_labels: List[str] = list(self._target_equation)
        cubes_info = ensure_cubes(
            "".join(self._cube_labels), universe=self._TOKEN_UNIVERSE,
        )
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

        # EXEMPLAR goal state: equation tokens lined along Y axis, in equation
        # order from +Y (cubes[0]) to -Y (cubes[N-1]), each glyph readable on
        # -X (back face). Equations only read forward, so placement order
        # matches the equation token sequence.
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

        # Inline orientation — no helper. cube._labels carries the asset-derived
        # face order; get_orientation_for_face_and_glyph aligns that face onto -X.
        for cube, token in zip(self.cubes, self._cube_labels):
            keep_pos = np.asarray(cube.body.get_position()).copy()
            face_idx = cube.get_face_idx(token)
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

        # PROPERTY-BASED + RELATIONAL ordering: which cube instance carries
        # which token is irrelevant. We discover the label on each cube's
        # BACK face, sort cubes by Y-position descending (+Y is the first
        # equation slot, -Y the last), and compare the observed token
        # sequence to the target equation. Two cubes carrying the same
        # token (e.g. two "1" cubes in "1+1=2") are interchangeable.
        back_labels = [c.get_label(self._TARGET_FACE)[0] for c in self.cubes]
        labels_complete = sorted(back_labels) == sorted(self._cube_labels)

        # Sort cubes by world Y descending; equations are direction-asymmetric
        # so the world-axis convention anchors the read direction.
        cubes_sorted_by_y = sorted(
            self.cubes, key=lambda c: -float(c.body.get_position()[1])
        )
        labels_in_y_order = [
            c.get_label(self._TARGET_FACE)[0] for c in cubes_sorted_by_y
        ]
        labels_ordered = labels_in_y_order == list(self._cube_labels)
        valid_equation = labels_ordered and self._is_valid("".join(labels_in_y_order))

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
        if on_table and in_line and labels_complete and labels_ordered and valid_equation:
            self._metric_stage(3, True)
        if on_table and in_line and labels_complete and labels_ordered and valid_equation and released:
            self._metric_stage(4, True)

        # Relational metrics — row centroid + per-cube pairwise spread.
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
            on_table and in_line and labels_complete and labels_ordered and valid_equation and released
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
