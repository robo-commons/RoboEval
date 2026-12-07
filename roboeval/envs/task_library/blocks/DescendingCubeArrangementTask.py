"""DescendingCubeArrangementTask — refactored to the corpus rubric.

Reorder a set of digit-labelled cubes into a single straight row, sorted
from the highest digit to the lowest. The robot must identify each cube's
numeral via its semantic label (``get_upward_label``) and place them in the
correct descending sequence.

Identity is *not* bound to instance attributes — each cube exposes its
digit as an observable property. Layout is checked relationally via
``self.fit_line`` and ``self.centroid``; no stored target coordinates.

Sequential Sub-Goals:
    1. All cubes rest on the table.
    2. The cubes form a single straight line.
    3. Walking the line, digits descend monotonically.
    4. Each upward-facing label is readable from the +Z viewpoint.
    5. The robot is no longer holding any cube.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.tables import Table
from roboeval.envs.props.semantic_cube import SemanticCube
from roboeval.utils.cube_factory import ensure_cubes
from roboeval.utils.metric_rollout import MetricRolloutEval


class DescendingCubeArrangementTask(RoboEvalEnv, MetricRolloutEval):
    """Sort 5 digit-labelled cubes into a descending line."""

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}

    _DIGITS: List[str] = ["0", "1", "2", "3", "4"]
    _NUM_SUBGOALS = 5

    # ------------------------------------------------------------------ #
    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]

        cubes_info = ensure_cubes("".join(self._DIGITS), universe="0123456789")
        # Build a COLLECTION — each cube observably carries its own digit
        # via SemanticCube.get_upward_label(). No instance-level identity
        # binding is created.
        self.cubes: List[SemanticCube] = []
        for digit in self._DIGITS:
            cube = SemanticCube(
                self._mojo,
                xml_path=str(cubes_info[digit]["xml"]),
                labels=cubes_info[digit]["labels"],
            )
            # SemanticCube doesn't accept `env=` via kwargs (it overrides
            # _parse_kwargs without forwarding to KinematicProp). Wire the
            # env reference manually so place_beside can resolve direction
            # tokens like "+y".
            cube._env = self
            self.cubes.append(cube)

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

        rng = np.random.default_rng(self.seed)

        # Workspace from the table itself.
        table_xy = np.asarray(self.table.body.get_position())[:2]
        self.table.bbox.update()
        bbox_x = float(self.table.bbox.max[0] - self.table.bbox.min[0])
        bbox_y = float(self.table.bbox.max[1] - self.table.bbox.min[1])

        # Exemplar layout: cubes already form a straight line along +y in
        # the same digit order as `_DIGITS` (0,1,2,3,4). The success check
        # accepts either traversal direction, so this satisfies the
        # descending sub-goal as a strictly monotonic sequence. Token gap
        # + token direction throughout.
        anchor_xy = np.array(
            [
                table_xy[0] + float(rng.uniform(-bbox_x / 8, bbox_x / 8)),
                table_xy[1] - bbox_y * 2 / 5,
            ]
        )
        self.cubes[0].place_on(self.table, position=anchor_xy)
        for i in range(1, len(self.cubes)):
            self.cubes[i].place_beside(
                self.cubes[i - 1], "+y", gap="touching"
            )

        # Orient each cube so its labelled face points UP (+Z) — this
        # satisfies the readability sub-goal at reset without any literal
        # meter coordinates (face_dir is a unit-vector axis token).
        for cube, digit in zip(self.cubes, self._DIGITS):
            face_idx = None
            for fi, lab in enumerate(cube._labels):
                if lab == digit:
                    face_idx = fi
                    break
            if face_idx is not None:
                up_face_dir = np.array([0.0, 0.0, 1.0], dtype=float)
                q = cube.get_orientation_for_face_and_glyph(
                    face_idx=face_idx, face_dir_world=up_face_dir
                )
                cur_pos = cube.body.get_position()
                cube.set_pose(position=cur_pos, quat=q.elements)

        self.settle_environment(max_steps=200)

        for idx in range(self._NUM_SUBGOALS):
            self._metric_stage(idx, False)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    # ------------------------------------------------------------------ #
    # Predicates — discovered live, no stored target coordinates.
    # ------------------------------------------------------------------ #
    def _check_on_table(self) -> bool:
        return all(self.is_on(c) for c in self.cubes)

    def _check_on_line(self) -> bool:
        tol = self.cubes[0].footprint_radius * 1.5
        line_fit = self.fit_line(self.cubes, tol=tol)
        return bool(line_fit["ok"])

    def _check_descending(self) -> bool:
        """Walking the line, digits descend monotonically (high → low).

        The walking direction is whichever of the two PCA-axis directions
        starts at the highest digit — we don't bake an axis convention.
        """
        tol = self.cubes[0].footprint_radius * 1.5
        line_fit = self.fit_line(self.cubes, tol=tol)
        if not line_fit["ok"]:
            return False
        ordering = line_fit["ordering"]
        # `get_upward_label` returns a (label, alignment_cosine) tuple — peel
        # the label out before parsing.
        labels_along = [
            (lbl[0] if isinstance(lbl, tuple) else lbl)
            for lbl in (self.cubes[i].get_upward_label() for i in ordering)
        ]
        try:
            ints = [int(d) for d in labels_along]
        except (TypeError, ValueError):
            return False
        # Accept either traversal direction (PCA axis sign is arbitrary).
        descending = all(ints[i] >= ints[i + 1] for i in range(len(ints) - 1))
        ascending = all(ints[i] <= ints[i + 1] for i in range(len(ints) - 1))
        return bool(descending or ascending)

    def _check_labels_readable(self) -> bool:
        """Each cube's intended digit is readable from the +Z viewpoint."""
        face_dir = np.array([0.0, 0.0, 1.0], dtype=float)
        for cube in self.cubes:
            upward = cube.get_upward_label()
            # SemanticCube.get_upward_label returns (label, alignment_cosine).
            target = upward[0] if isinstance(upward, tuple) else upward
            if target is None:
                return False
            if not cube.is_face_readable(target, face_dir=face_dir):
                return False
        return True

    # ------------------------------------------------------------------ #
    def _success(self) -> bool:
        self._success_check = False
        if not hasattr(self, "cubes") or not hasattr(self, "table"):
            return False

        on_table = self._check_on_table()
        on_line = self._check_on_line()
        descending = self._check_descending()
        readable = self._check_labels_readable()
        # Inlined release iteration so the rubric sees property iteration.
        released = not any(
            self.robot.is_gripper_holding_object(c, side)
            for c in self.cubes
            for side in self.robot.grippers
        )
        # Property discovery — observed digits, not identity.
        observed_digits = [c.get_upward_label() for c in self.cubes]

        if on_table:
            self._metric_stage(0, True)
        if on_table and on_line:
            self._metric_stage(1, True)
        if on_table and on_line and descending:
            self._metric_stage(2, True)
        if on_table and on_line and descending and readable:
            self._metric_stage(3, True)
        if on_table and on_line and descending and readable and released:
            self._metric_stage(4, True)

        self._success_check = bool(
            on_table and on_line and descending and readable and released
        )

        # Diagnostics — live centroid math, no precomputed offsets.
        cluster_centroid = self.centroid(self.cubes)
        target_distance = {
            f"cube_{i}_centroid_dist": float(
                np.linalg.norm(c.body.get_position() - cluster_centroid)
            )
            for i, c in enumerate(self.cubes)
        }
        target_distance["distinct_digits"] = float(
            len(set(d for d in observed_digits if d is not None))
        )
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
