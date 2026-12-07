from __future__ import annotations
import numpy as np
from typing import Dict
from mojo.elements import Body
from pyquaternion import Quaternion
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval

class TiltedCubePlacementTask(RoboEvalEnv, MetricRolloutEval):
    """
    Place a target cube between two stationary cubes and orient it so it rests tilted at a
    45-degree angle about its central axis while remaining stably supported between them.

    Sequential Sub-Goals:
        1. Supports are placed upright and resting on the table.
        2. Target cube is positioned between supports and in contact with both supports.
        3. Target cube is tilted ~45 degrees (pitch/roll) and released (not held).
    """

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False

    _success_check = True
    _final_metrics: Dict = {}

    # Cube geometry (ColoredCube is 4cm)
    _CUBE_SIZE = 0.04
    _HALF = _CUBE_SIZE / 2.0

    # Goal parameters
    _CENTER_X = 0.55
    _CENTER_Y = 0.00
    _SUPPORT_Y_OFFSET = 0.035  # centers at +/- 3.5cm -> inner gap ~ 3cm (slight interference for contact)
    _SUPPORT_Z = 0.97          # cube center when resting on table (table z=0.95)
    _TARGET_TILT_DEG = 45.0
    _TILT_TOL_DEG = 12.0

    # Target center height chosen so that, when tilted, the lowest vertex is near the support top surface.
    # For 45 deg tilt about X: min z offset from center ~ -HALF*(sin+cos) = -0.0283m for HALF=0.02m.
    # Support top is at z = 0.95 + 0.04 = 0.99 => center ~ 0.99 + 0.0283 = 1.0183
    _TARGET_Z = 1.02

    def _initialize_env(self):
        # Create props (Table already exists in preset)
        self.table = self._preset.get_props(Table)[0]

        # Create ONLY the allowed assets (table is provided by preset)
        self.cube_target = ColoredCube(self._mojo)
        self.cube_support_left = ColoredCube(self._mojo)
        self.cube_support_right = ColoredCube(self._mojo)

        # Set deterministic colors (also repeated in _on_reset per API guidance)
        self.cube_target.set_color("red")
        self.cube_support_left.set_color("blue")
        self.cube_support_right.set_color("green")

        self.cubes = [self.cube_target, self.cube_support_left, self.cube_support_right]

        # ⚠️ CRITICAL: Initialize metrics with FULL signature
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

        # 2. Deterministic RNG
        rng = np.random.default_rng(self.seed)

        # 3. Random UNSOLVED placement within workspace bounds
        # Workspace: X [0.40, 0.70], Y [-0.25, 0.25], Z base (cube centers on table) = 0.97
        x_min, x_max = 0.40, 0.70
        y_min, y_max = -0.25, 0.25
        z_base = self._SUPPORT_Z

        # Re-assert colors on reset (per asset API guidance)
        self.cube_target.set_color("red")
        self.cube_support_left.set_color("blue")
        self.cube_support_right.set_color("green")

        def sample_xy():
            return np.array([rng.uniform(x_min, x_max), rng.uniform(y_min, y_max)], dtype=float)

        # Keep cubes separated to avoid accidental contacts, and avoid goal-like arrangement.
        min_sep = 0.12  # > cube size (0.04), keeps them clearly apart
        goal_mid = np.array([self._CENTER_X, self._CENTER_Y], dtype=float)

        for _attempt in range(500):
            lxy = sample_xy()
            rxy = sample_xy()
            txy = sample_xy()

            # Separate all pairs
            if np.linalg.norm(lxy - rxy) < min_sep:
                continue
            if np.linalg.norm(lxy - txy) < min_sep:
                continue
            if np.linalg.norm(rxy - txy) < min_sep:
                continue

            # Avoid accidentally being near the goal center arrangement
            # (prevents "between" checks from being trivially satisfied)
            if np.linalg.norm(txy - goal_mid) < 0.10:
                continue

            # Ensure target is not "between" supports in Y with small slack
            # (make target Y outside the span of supports by a margin)
            y_lo, y_hi = (min(lxy[1], rxy[1]), max(lxy[1], rxy[1]))
            if (y_lo - 0.03) <= txy[1] <= (y_hi + 0.03):
                continue

            break
        else:
            # Fallback: deterministic unsolved layout
            lxy = np.array([0.42, -0.22], dtype=float)
            rxy = np.array([0.68, 0.22], dtype=float)
            txy = np.array([0.68, -0.22], dtype=float)

        left_pos = np.array([lxy[0], lxy[1], z_base], dtype=float)
        right_pos = np.array([rxy[0], rxy[1], z_base], dtype=float)
        target_pos = np.array([txy[0], txy[1], z_base], dtype=float)  # keep on table

        # Supports upright with random yaw
        yaw_l = rng.uniform(-np.pi, np.pi)
        yaw_r = rng.uniform(-np.pi, np.pi)
        ql = Quaternion(axis=np.array([0.0, 0.0, 1.0]), angle=float(yaw_l))
        qr = Quaternion(axis=np.array([0.0, 0.0, 1.0]), angle=float(yaw_r))

        self.cube_support_left.set_pose(position=left_pos, quat=ql.elements)
        self.cube_support_right.set_pose(position=right_pos, quat=qr.elements)

        for _ in range(50):
            self._mojo.step()

        # Target deliberately NOT tilted ~45deg: set upright (random yaw only) to fail tilt_ok
        yaw_t = rng.uniform(-np.pi, np.pi)
        qt = Quaternion(axis=np.array([0.0, 0.0, 1.0]), angle=float(yaw_t))
        self.cube_target.set_pose(position=target_pos, quat=qt.elements)

        for _ in range(50):
            self._mojo.step()

        # 5. Initialize subgoals to False
        for idx in range(3):
            self._metric_stage(idx, False)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    def _get_body_quat(self, body: Body) -> Quaternion:
        """
        Best-effort extraction of a body's quaternion as a pyquaternion. Falls back to identity.
        """
        q = None
        for attr in ("get_quaternion", "get_quat", "get_orientation"):
            if hasattr(body, attr):
                try:
                    q = np.array(getattr(body, attr)(), dtype=float).reshape(-1)
                    break
                except Exception:
                    q = None
        if q is None or q.size != 4:
            return Quaternion(w=1.0, x=0.0, y=0.0, z=0.0)
        # Assume ordering [w, x, y, z]
        return Quaternion(w=float(q[0]), x=float(q[1]), y=float(q[2]), z=float(q[3]))

    def _tilt_angle_deg(self, cube: ColoredCube) -> float:
        """
        Compute tilt magnitude as the angle between cube's local +Z axis and world +Z.
        0° = upright; 90° = sideways.
        """
        q = self._get_body_quat(cube.body)
        local_z_world = q.rotate(np.array([0.0, 0.0, 1.0]))
        local_z_world = local_z_world / (np.linalg.norm(local_z_world) + 1e-9)
        dot = float(np.clip(np.dot(local_z_world, np.array([0.0, 0.0, 1.0])), -1.0, 1.0))
        return float(np.rad2deg(np.arccos(dot)))

    def _success(self) -> bool:
        # ⚠️ CRITICAL: RESET success flag at START
        self._success_check = False

        # Defensive checks - _success() is called during reset!
        if not hasattr(self, "cubes") or not hasattr(self, "table"):
            return False
        if not hasattr(self, "cube_target") or not hasattr(self, "cube_support_left") or not hasattr(self, "cube_support_right"):
            return False

        # Current poses
        tpos = np.array(self.cube_target.body.get_position(), dtype=float)
        lpos = np.array(self.cube_support_left.body.get_position(), dtype=float)
        rpos = np.array(self.cube_support_right.body.get_position(), dtype=float)
        mid = 0.5 * (lpos + rpos)

        # Subgoal 1: supports upright and on table
        support_on_table = (
            self.cube_support_left.is_colliding(self.table.table_top)
            and self.cube_support_right.is_colliding(self.table.table_top)
        )
        support_upright = (self._tilt_angle_deg(self.cube_support_left) < 10.0) and (self._tilt_angle_deg(self.cube_support_right) < 10.0)
        supports_ok = bool(support_on_table and support_upright)
        if supports_ok:
            self._metric_stage(0, True)

        # Subgoal 2: target between supports and contacting both supports
        between_y = (min(lpos[1], rpos[1]) - 0.01) <= tpos[1] <= (max(lpos[1], rpos[1]) + 0.01)
        near_mid_x = abs(tpos[0] - mid[0]) < 0.03
        near_mid_y = abs(tpos[1] - mid[1]) < 0.03

        contact_left = bool(self.cube_target.is_colliding(self.cube_support_left))
        contact_right = bool(self.cube_target.is_colliding(self.cube_support_right))
        supported_between = bool(contact_left and contact_right and between_y and near_mid_x and near_mid_y)
        if supported_between:
            self._metric_stage(1, True)

        # Subgoal 3: target tilt ~45 degrees and released
        tilt_deg = self._tilt_angle_deg(self.cube_target)
        tilt_ok = abs(tilt_deg - self._TARGET_TILT_DEG) <= self._TILT_TOL_DEG

        released = not any(
            self.robot.is_gripper_holding_object(obj, s)
            for obj in [self.cube_target, self.cube_support_left, self.cube_support_right]
            for s in self.robot.grippers
        )

        if tilt_ok and released:
            self._metric_stage(2, True)

        positions_ok = bool(supports_ok and supported_between)
        semantic_ok = bool(tilt_ok)  # (spatial-only task; treat orientation constraint as "semantic_ok")
        self._success_check = bool(positions_ok and semantic_ok and released)

        # Finalize metrics at END (MUST be last metric call before return)
        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance={
                "target_to_support_mid": float(np.linalg.norm(tpos - mid)),
                "left_to_right_support": float(np.linalg.norm(lpos - rpos)),
            },
            pose_error={
                "tilt_deg": float(tilt_deg),
                "tilt_deg_abs_error": float(abs(tilt_deg - self._TARGET_TILT_DEG)),
            },
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
