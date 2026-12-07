from __future__ import annotations
import numpy as np
from typing import Dict
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval
from roboeval.utils.cube_factory import ensure_cubes
from roboeval.envs.props.semantic_cube import SemanticCube


class DescendingCubeArrangementTask(RoboEvalEnv, MetricRolloutEval):
    """
    Reorder a set of numbered cubes so they are placed in a single row sorted from the highest number to the lowest number.
    The robot must identify each cube's numeral and place them in the correct descending sequence.

    Sequential Sub-Goals:
        1. Place cube '4' at the leftmost goal slot.
        2. Place cube '3' at the second goal slot.
        3. Place cube '2' at the center goal slot.
        4. Place cube '1' at the fourth goal slot.
        5. Place cube '0' at the rightmost goal slot.
    """

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}

    # Computed spatial analysis (MUST use these exact coordinates)
    _GOAL_POSITIONS = [
        np.array([0.55, 0.10, 0.97]),
        np.array([0.55, 0.05, 0.97]),
        np.array([0.55, 0.00, 0.97]),
        np.array([0.55, -0.05, 0.97]),
        np.array([0.55, -0.10, 0.97]),
    ]

    # All cubes use top face for readability (computed)
    _CUBE_FACE_DIRECTIONS = {
        0: [0.0, 0.0, 1.0],
        1: [0.0, 0.0, 1.0],
        2: [0.0, 0.0, 1.0],
        3: [0.0, 0.0, 1.0],
        4: [0.0, 0.0, 1.0],
    }

    # Descending order left-to-right in camera view (+Y to -Y)
    # pos_idx 0..4 correspond to Y=[+0.10, +0.05, 0.00, -0.05, -0.10]
    _POSITION_TO_LABEL = {
        0: "4",
        1: "3",
        2: "2",
        3: "1",
        4: "0",
    }

    _NUM_SUBGOALS = 5
    _POS_THRESH = 0.03  # 3 cm tolerance

    def _initialize_env(self):
        # Table already exists in preset (tabletop_workspace)
        self.table = self._preset.get_props(Table)[0]

        # Assets (mandatory): numbered_cube_0..4
        # Implemented as SemanticCube instances with digit labels '0'..'4' baked into each cube type.
        cubes_info = ensure_cubes("01234", universe="0123456789")

        self.cubes = []
        self._cube_target_digit = []  # digit each cube is (identity)
        for digit in ["0", "1", "2", "3", "4"]:
            cube = SemanticCube(
                self._mojo,
                xml_path=str(cubes_info[digit]["xml"]),
                labels=cubes_info[digit]["labels"],
            )
            self.cubes.append(cube)
            self._cube_target_digit.append(digit)

        # Metrics (FULL signature required)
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
        # 1. Re-initialize metrics (REQUIRED on every reset)
        self._metric_init(
            track_vel_sync=True,
            track_vertical_sync=True,
            track_slippage=True,
            slip_objects=self.cubes,
            robot=self.robot,
            slip_sample_window=20,
            track_collisions=True,
        )

        # 2. Deterministic randomization handle
        rng = np.random.default_rng(self.seed)

        # 3. Place objects in RANDOM UNSOLVED positions within workspace bounds
        # Bounds: X [0.40, 0.70], Y [-0.25, 0.25], Z base = 0.97
        x_min, x_max = 0.40, 0.70
        y_min, y_max = -0.25, 0.25
        z_base = 0.97

        # Ensure cubes are not initialized already at/near their goal slots
        label_to_pos_idx = {lab: idx for idx, lab in self._POSITION_TO_LABEL.items()}
        goal_pos_by_digit = {
            digit: self._GOAL_POSITIONS[label_to_pos_idx[digit]].copy() for digit in self._cube_target_digit
        }

        # Sample non-overlapping positions, also rejecting positions too close to each cube's own goal
        min_sep = 0.06  # keep cubes separated to reduce interpenetration
        min_goal_away = max(self._POS_THRESH * 1.5, 0.05)

        placed_positions = []
        max_tries_total = 5000
        tries = 0

        # Force semantic NOT readable by orienting each target digit to face the
        # opposite direction (making it unreadable from the intended viewpoint).
        # Success requires face_dir +Z; orient to -Z so digits face downward.
        opposite_face_dir = np.array([0.0, 0.0, -1.0], dtype=float)

        for cube, digit in zip(self.cubes, self._cube_target_digit):
            placed = False
            while not placed:
                tries += 1
                if tries > max_tries_total:
                    # Fallback: deterministic spread that is clearly not the goal row
                    idx = int(digit)
                    pos = np.array([0.45 + 0.03 * idx, 0.22 - 0.04 * idx, z_base], dtype=float)
                else:
                    x = float(rng.uniform(x_min, x_max))
                    y = float(rng.uniform(y_min, y_max))
                    pos = np.array([x, y, z_base], dtype=float)

                # Reject if too close to this cube's own goal
                if float(np.linalg.norm(pos - goal_pos_by_digit[digit])) <= min_goal_away:
                    continue

                # Reject if too close to any already-placed cube
                ok = True
                for p in placed_positions:
                    if float(np.linalg.norm(pos[:2] - p[:2])) < min_sep:
                        ok = False
                        break
                if not ok:
                    continue

                # Orient digit to face opposite direction (unreadable from intended viewpoint)
                face_idx = None
                for fi, lab in enumerate(cube._labels):
                    if lab == digit:
                        face_idx = fi
                        break

                if face_idx is not None:
                    q = cube.get_orientation_for_face_and_glyph(face_idx=face_idx, face_dir_world=opposite_face_dir)
                    cube.set_pose(position=pos, quat=q.elements)
                else:
                    cube.set_pose(position=pos, quat=np.array([1.0, 0.0, 0.0, 0.0], dtype=float))

                placed_positions.append(pos)
                placed = True

        # 4. Physics settling
        for _ in range(50):
            self._mojo.step()

        # 5. Initialize subgoals to False
        for idx in range(self._NUM_SUBGOALS):
            self._metric_stage(idx, False)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    def _success(self) -> bool:
        # RESET success flag at START
        self._success_check = False

        # Defensive checks - _success() can be called during reset
        if not hasattr(self, "cubes") or not hasattr(self, "table"):
            return False

        # Map digit -> cube instance (identity fixed by baked label)
        digit_to_cube = {d: c for d, c in zip(self._cube_target_digit, self.cubes)}

        # 1) Position correctness: each digit cube at its required goal slot
        positions_ok = True
        per_slot_ok = [False] * self._NUM_SUBGOALS

        for pos_idx in range(self._NUM_SUBGOALS):
            target_digit = self._POSITION_TO_LABEL[pos_idx]
            cube = digit_to_cube.get(target_digit, None)
            if cube is None:
                positions_ok = False
                continue

            goal_pos = self._GOAL_POSITIONS[pos_idx]
            cur_pos = cube.body.get_position()
            pos_err = float(np.linalg.norm(cur_pos - goal_pos))

            # Ensure cube is resting on the table surface (not stacked)
            on_table = cube.is_colliding(self.table.table_top)

            slot_ok = (pos_err <= self._POS_THRESH) and on_table
            per_slot_ok[pos_idx] = bool(slot_ok)
            if not slot_ok:
                positions_ok = False

        # 2) Semantic correctness: each cube's intended digit is readable from the intended face direction
        semantic_ok = True
        for pos_idx in range(self._NUM_SUBGOALS):
            target_digit = self._POSITION_TO_LABEL[pos_idx]
            cube = digit_to_cube[target_digit]
            face_dir = np.array(self._CUBE_FACE_DIRECTIONS.get(pos_idx, [0.0, 0.0, 1.0]))
            if not cube.is_face_readable(target_digit, face_dir=face_dir):
                semantic_ok = False
                break

        # 3) Released gripper: no cube is currently grasped
        released = not any(
            self.robot.is_gripper_holding_object(obj, s)
            for obj in self.cubes
            for s in self.robot.grippers
        )

        # Subgoal staging (per-slot success)
        for i in range(self._NUM_SUBGOALS):
            if per_slot_ok[i]:
                self._metric_stage(i, True)

        # Final success
        self._success_check = bool(positions_ok and semantic_ok and released)

        # Finalize metrics (MUST be last metric call before return)
        target_distance = {}
        pose_error = {}
        label_to_pos_idx = {lab: idx for idx, lab in self._POSITION_TO_LABEL.items()}
        for digit, cube in digit_to_cube.items():
            pos_idx = label_to_pos_idx[digit]
            goal_pos = self._GOAL_POSITIONS[pos_idx]
            cur_pos = cube.body.get_position()
            err = float(np.linalg.norm(cur_pos - goal_pos))
            target_distance[f"digit_{digit}"] = err
            pose_error[f"digit_{digit}"] = err

        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance=target_distance,
            pose_error=pose_error,
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
