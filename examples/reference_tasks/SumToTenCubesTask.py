from __future__ import annotations
import numpy as np
from typing import Dict
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval
from roboeval.utils.cube_factory import ensure_cubes
from roboeval.envs.props.semantic_cube import SemanticCube

class SumToTenCubesTask(RoboEvalEnv, MetricRolloutEval):
    """
    Arrange two numbered cubes side by side on a flat surface such that the numbers
    facing forward sum to 10. The cubes should be adjacent with their front faces
    clearly visible from the camera/front viewpoint.

    Sequential Sub-Goals:
        1. Place both cubes on the tabletop and adjacent side-by-side (along Y).
        2. Orient cubes so the visible forward-facing digits sum to 10 (here: 4 and 6).
        3. Release both cubes (no gripper holding either cube).
    """
    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}

    # Task constants
    _CUBE_SIZE = 0.04
    _TABLE_Z = 0.95
    _CUBE_BASE_Z = 0.97

    # "Forward" for the provided camera view (camera sees back/top/right faces)
    _FACE_DIR_WORLD = np.array([-1.0, 0.0, 0.0])

    # We fix the two visible digits to make the task well-defined: 4 + 6 = 10
    _TARGET_DIGITS = ("4", "6")

    def _initialize_env(self):
        # Table already exists in preset
        self.table = self._preset.get_props(Table)[0]

        # Create two numbered cubes (implemented via SemanticCube digit glyphs)
        cubes_info = ensure_cubes("".join(self._TARGET_DIGITS), universe="0123456789")
        self.cubes = [
            SemanticCube(
                self._mojo,
                xml_path=str(cubes_info[d]["xml"]),
                labels=cubes_info[d]["labels"],
            )
            for d in self._TARGET_DIGITS
        ]

        # Initialize metrics (FULL signature required)
        self._metric_init(
            track_vel_sync=True,
            track_vertical_sync=True,
            track_slippage=True,
            slip_objects=self.cubes,
            robot=self.robot,
            slip_sample_window=20,
            track_collisions=True,
        )

    def _orient_cube_to_show_digit(self, cube: SemanticCube, digit: str, face_dir_world: np.ndarray):
        """Orient cube so that `digit` is readable on the face pointing along `face_dir_world`."""
        face_idx = None
        for fi, lab in enumerate(cube._labels):
            if lab == digit:
                face_idx = fi
                break
        if face_idx is None:
            return np.array([1.0, 0.0, 0.0, 0.0])  # fallback (should not happen)
        q = cube.get_orientation_for_face_and_glyph(face_idx=face_idx, face_dir_world=face_dir_world)
        return q.elements

    def _on_reset(self):
        # 1) Re-initialize metrics (REQUIRED on every reset)
        self._metric_init(
            track_vel_sync=True,
            track_vertical_sync=True,
            track_slippage=True,
            slip_objects=self.cubes,
            robot=self.robot,
            slip_sample_window=20,
            track_collisions=True,
        )

        # 2) Deterministic RNG (required pattern, even if goal-state placement is deterministic)
        rng = np.random.default_rng(self.seed)

        # 3) Place objects in RANDOM *unsolved* positions/orientations within workspace bounds
        # Workspace bounds: X [0.40, 0.70], Y [-0.25, 0.25], Z base = 0.97
        x_min, x_max = 0.40, 0.70
        y_min, y_max = -0.25, 0.25
        z = self._CUBE_BASE_Z

        # Sample positions such that at least one success-critical condition fails.
        # We guarantee non-adjacent placement by enforcing |dy| outside the success adjacency band.
        # Success band for adjacency: abs(|dy| - CUBE_SIZE) < 0.015 => |dy| in (0.025, 0.055)
        # We enforce |dy| >= 0.10 (well outside band) while staying inside bounds.
        max_tries = 200
        p0 = p1 = None
        for _ in range(max_tries):
            x0 = float(rng.uniform(x_min, x_max))
            y0 = float(rng.uniform(y_min, y_max))
            x1 = float(rng.uniform(x_min, x_max))
            y1 = float(rng.uniform(y_min, y_max))

            dy = abs(y0 - y1)
            if dy >= 0.10:
                p0 = np.array([x0, y0, z])
                p1 = np.array([x1, y1, z])
                break

        if p0 is None:
            # Fallback: force far apart along Y deterministically within bounds
            x0 = float(rng.uniform(x_min, x_max))
            x1 = float(rng.uniform(x_min, x_max))
            p0 = np.array([x0, 0.20, z])
            p1 = np.array([x1, -0.20, z])

        # Random orientations to further reduce chance of semantic satisfaction
        def random_quat(r: np.random.Generator) -> np.ndarray:
            u1, u2, u3 = r.random(3)
            q = np.array(
                [
                    np.sqrt(1.0 - u1) * np.sin(2.0 * np.pi * u2),
                    np.sqrt(1.0 - u1) * np.cos(2.0 * np.pi * u2),
                    np.sqrt(u1) * np.sin(2.0 * np.pi * u3),
                    np.sqrt(u1) * np.cos(2.0 * np.pi * u3),
                ],
                dtype=float,
            )
            # return as w,x,y,z
            return np.array([q[3], q[0], q[1], q[2]], dtype=float)

        poses = [(p0, random_quat(rng)), (p1, random_quat(rng))]
        for cube, (pos, quat) in zip(self.cubes, poses):
            cube.set_pose(position=pos, quat=quat)

        # 4) Physics settling
        for _ in range(50):
            self._mojo.step()

        # 5) Initialize subgoals to False
        for idx in range(3):
            self._metric_stage(idx, False)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    def _success(self) -> bool:
        # Reset success flag at start
        self._success_check = False

        # Defensive checks - _success() is called during reset!
        if not hasattr(self, "cubes") or not hasattr(self, "table"):
            return False

        c0, c1 = self.cubes[0], self.cubes[1]

        p0 = c0.body.get_position()
        p1 = c1.body.get_position()
        dp = p0 - p1

        # Spatial: both on table, adjacent side-by-side
        on_table = (
            c0.is_colliding(self.table.table_top)
            and c1.is_colliding(self.table.table_top)
        )

        same_x = abs(dp[0]) < 0.02
        same_z = abs(dp[2]) < 0.02
        y_dist = abs(dp[1])
        adjacent = abs(y_dist - self._CUBE_SIZE) < 0.015  # allow small tolerance

        positions_ok = bool(on_table and same_x and same_z and adjacent)

        # Semantic: required digits are readable on the "forward" face direction
        readable_0 = c0.is_face_readable(self._TARGET_DIGITS[0], face_dir=self._FACE_DIR_WORLD)
        readable_1 = c1.is_face_readable(self._TARGET_DIGITS[1], face_dir=self._FACE_DIR_WORLD)
        semantic_ok = bool(readable_0 and readable_1)

        # Released: no gripper holding either cube
        released = not any(
            self.robot.is_gripper_holding_object(obj, s)
            for obj in self.cubes
            for s in self.robot.grippers
        )

        # Subgoals
        if positions_ok:
            self._metric_stage(0, True)
        if positions_ok and semantic_ok:
            self._metric_stage(1, True)
        if positions_ok and semantic_ok and released:
            self._metric_stage(2, True)

        self._success_check = bool(positions_ok and semantic_ok and released)

        # Finalize metrics (MUST be last metric call before return)
        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance={
                "y_adjacent_error": float(abs(y_dist - self._CUBE_SIZE)),
                "x_alignment_error": float(abs(dp[0])),
            },
            pose_error={
                "digit4_readable": float(0.0 if readable_0 else 1.0),
                "digit6_readable": float(0.0 if readable_1 else 1.0),
            },
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
