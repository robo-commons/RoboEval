from __future__ import annotations
from typing import Dict, List

import numpy as np

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval
from roboeval.utils.cube_factory import ensure_cubes
from roboeval.envs.props.semantic_cube import SemanticCube, normalize_face_dir


class ABCDEFWallBuildingTask(RoboEvalEnv, MetricRolloutEval):
    """Arrange 6 lettered cubes in a row along the Y axis (A at +Y, F at -Y),
    all labels facing back (-X) so they read toward the external camera.

    Sequential Sub-Goals:
        0. All 6 cubes resting on the table.
        1. The cubes lie on a single straight line (PCA fit on XY).
        2. Each letter A..F appears exactly once on a back face.
        3. Reading back-labels along the line gives alphabetical sequence
           AND no cube is held in any gripper.
    """

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}

    _NUM_CUBES = 6
    _LETTERS: List[str] = list("ABCDEF")
    # Labels face the BACK face (world -X) — readable from rgb_external camera
    # per FACE_GLYPH_CONVENTIONS in semantic_cube.py.
    _TARGET_FACE: str = "back"

    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]

        cubes_info = ensure_cubes(
            "".join(self._LETTERS),
            universe="ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        )

        # Property-based collection — no self.cube_a / self.cube_b
        self.cubes: List[SemanticCube] = [
            SemanticCube(
                self._mojo,
                xml_path=str(cubes_info[ch]["xml"]),
                labels=cubes_info[ch]["labels"],
                env=self,
            )
            for ch in self._LETTERS
        ]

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

        # EXEMPLAR goal state: 6 cubes lined along Y axis, alphabetically
        # ordered from +Y (A) to -Y (F), each label readable on -X (back face).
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

        # Orient each cube so its assigned letter shows on the back face.
        # cube._labels is the asset-derived (geom-order) label mapping; index
        # of the target letter is the cube's local face_idx that carries it.
        # get_orientation_for_face_and_glyph returns the exact quaternion that
        # rotates that local face onto face_dir_world.
        for cube, letter in zip(self.cubes, self._LETTERS):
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
        labels_complete = sorted(back_labels) == sorted(self._LETTERS)

        # Order along the fit line; PCA axis is signed so accept either direction.
        if in_line and labels_complete:
            labels_in_line_order = [back_labels[i] for i in line_fit["ordering"]]
            target_asc = sorted(self._LETTERS)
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
        xy_spreads = [
            float(np.linalg.norm(c.body.get_position()[:2] - row_centroid[:2]))
            for c in self.cubes
        ]

        self._success_check = bool(
            on_table and in_line and labels_complete and labels_ordered and released
        )

        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance={
                f"cube_{i}_xy_spread": xy_spreads[i] for i in range(self._NUM_CUBES)
            },
            pose_error={
                f"cube_{i}_pose_err": xy_spreads[i] for i in range(self._NUM_CUBES)
            },
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
