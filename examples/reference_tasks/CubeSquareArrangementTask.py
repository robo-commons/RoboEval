from __future__ import annotations
import numpy as np
from typing import Dict
from pyquaternion import Quaternion
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval

class CubeSquareArrangementTask(RoboEvalEnv, MetricRolloutEval):
    """
    Pick up the available cubes and arrange them on the tabletop so that their centers
    form the four corners of a square. All cubes should lie flat and be evenly spaced
    to create a clear square shape.

    Sequential Sub-Goals:
        1. All cubes are resting on the table (not stacked / not held).
        2. The 4 cube centers form a square in the XY plane (4 equal sides, 2 equal diagonals).
        3. Cubes are released (no gripper holding any cube).
    """

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}

    # Task constants
    _N_CUBES = 4
    _CUBE_Z = 0.97  # ColoredCube base Z on the table
    _CENTER_XY = np.array([0.55, 0.00])
    _SQUARE_SIDE = 0.10  # meters (center-to-center)
    _POS_TOL = 0.03      # meters (used for diagnostics / goal-distance metric)
    _Z_TOL = 0.015       # meters

    # Geometry tolerances (pairwise-distance based square check; rotation-invariant)
    _SQ_SIDE_REL_TOL = 0.20      # relative tolerance on side-length consistency
    _SQ_DIAG_REL_TOL = 0.20      # relative tolerance on diagonal-length consistency
    _SQ_PYTHAG_REL_TOL = 0.25    # relative tolerance for diag^2 ≈ 2*side^2

    def _initialize_env(self):
        # Table already exists in preset
        self.table = self._preset.get_props(Table)[0]

        # Create cubes (ONLY allowed asset: cube -> use ColoredCube)
        self.cubes = [ColoredCube(self._mojo) for _ in range(self._N_CUBES)]

        # Fixed, distinct colors (not required for success, but helps visualization)
        self._cube_colors = ["red", "green", "blue", "yellow"]

        # Precompute goal corner positions (axis-aligned square in XY; any cube can occupy any corner)
        half = self._SQUARE_SIDE / 2.0
        cx, cy = float(self._CENTER_XY[0]), float(self._CENTER_XY[1])
        self._goal_xy = np.array(
            [
                [cx - half, cy - half],
                [cx - half, cy + half],
                [cx + half, cy - half],
                [cx + half, cy + half],
            ],
            dtype=float,
        )
        self._goal_positions = [np.array([xy[0], xy[1], self._CUBE_Z], dtype=float) for xy in self._goal_xy]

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

        # 2. Deterministic RNG
        rng = np.random.default_rng(self.seed)

        # 3. Place objects in RANDOM unsolved positions (within workspace bounds)
        # Workspace bounds
        x_lo, x_hi = 0.40, 0.70
        y_lo, y_hi = -0.25, 0.25
        z = float(self._CUBE_Z)

        # Keep cubes separated so they don't start colliding (simple distance-based rejection)
        min_sep = 0.06  # conservative separation in meters

        def sample_xy_set(max_tries: int = 500) -> np.ndarray:
            for _ in range(max_tries):
                pts = np.column_stack(
                    [
                        rng.uniform(x_lo, x_hi, size=self._N_CUBES),
                        rng.uniform(y_lo, y_hi, size=self._N_CUBES),
                    ]
                )

                # separation check
                ok = True
                for i in range(self._N_CUBES):
                    for j in range(i + 1, self._N_CUBES):
                        if float(np.linalg.norm(pts[i] - pts[j])) < min_sep:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    continue

                # ensure not already a square (rotation-invariant)
                if bool(self._forms_square(pts)["square_ok"] > 0.5):
                    continue

                # also avoid being exactly the canonical goal assignment (very unlikely, but explicit)
                if self._min_assignment_cost(pts, self._goal_xy) < 1e-6:
                    continue

                return pts

            # Fallback: a non-square, non-colliding line-like arrangement
            base_x = rng.uniform(x_lo + 0.05, x_hi - 0.05)
            base_y = rng.uniform(y_lo + 0.05, y_hi - 0.05)
            dx = 0.07
            pts = np.array(
                [
                    [base_x - 1.5 * dx, base_y],
                    [base_x - 0.5 * dx, base_y + 0.01],
                    [base_x + 0.5 * dx, base_y - 0.01],
                    [base_x + 1.5 * dx, base_y],
                ],
                dtype=float,
            )
            pts[:, 0] = np.clip(pts[:, 0], x_lo, x_hi)
            pts[:, 1] = np.clip(pts[:, 1], y_lo, y_hi)
            return pts

        xy = sample_xy_set()

        for i, cube in enumerate(self.cubes):
            cube.set_color(self._cube_colors[i % len(self._cube_colors)])

            # random yaw, flat on table
            yaw = float(rng.uniform(-np.pi, np.pi))
            quat = Quaternion(axis=[0.0, 0.0, 1.0], angle=yaw)
            quat_wxyz = np.array([quat.w, quat.x, quat.y, quat.z], dtype=float)

            cube.set_pose(position=np.array([float(xy[i, 0]), float(xy[i, 1]), z], dtype=float), quat=quat_wxyz)

        # 4. Physics settling
        for _ in range(50):
            self._mojo.step()

        # If somehow solved after settling (extremely unlikely), re-sample a few times
        for _ in range(10):
            if not self._success():
                break
            xy = sample_xy_set()
            for i, cube in enumerate(self.cubes):
                yaw = float(rng.uniform(-np.pi, np.pi))
                quat = Quaternion(axis=[0.0, 0.0, 1.0], angle=yaw)
                quat_wxyz = np.array([quat.w, quat.x, quat.y, quat.z], dtype=float)
                cube.set_pose(
                    position=np.array([float(xy[i, 0]), float(xy[i, 1]), z], dtype=float),
                    quat=quat_wxyz,
                )
            for _ in range(50):
                self._mojo.step()

        # 5. Initialize subgoals to False
        for idx in range(3):
            self._metric_stage(idx, False)

        # keep rng "used" deterministically
        _ = rng.random()

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    @staticmethod
    def _pairwise_sq_dists(xy: np.ndarray) -> np.ndarray:
        """Return the 6 squared pairwise distances for 4 points in xy (shape: [4,2])."""
        d2 = []
        for i in range(4):
            for j in range(i + 1, 4):
                diff = xy[i] - xy[j]
                d2.append(float(np.dot(diff, diff)))
        return np.array(d2, dtype=float)

    def _forms_square(self, xy: np.ndarray) -> Dict[str, float]:
        """
        Rotation-invariant square test using the 6 pairwise distances:
          - 4 equal sides (small distances)
          - 2 equal diagonals (large distances)
          - diag^2 ≈ 2 * side^2
        Returns diagnostic dict with booleans encoded as 0/1 and errors.
        """
        d2 = self._pairwise_sq_dists(xy)
        d2_sorted = np.sort(d2)

        # Expect: first 4 are sides, last 2 are diagonals
        side_d2 = d2_sorted[:4]
        diag_d2 = d2_sorted[4:]

        side_mean = float(np.mean(side_d2))
        diag_mean = float(np.mean(diag_d2))

        # Guard against degenerate/near-zero configurations
        if side_mean <= 1e-6:
            return {
                "square_ok": 0.0,
                "side_mean": side_mean,
                "diag_mean": diag_mean,
                "side_rel_spread": 1.0,
                "diag_rel_spread": 1.0,
                "pythag_rel_err": 1.0,
            }

        side_rel_spread = float((np.max(side_d2) - np.min(side_d2)) / max(side_mean, 1e-9))
        diag_rel_spread = float((np.max(diag_d2) - np.min(diag_d2)) / max(diag_mean, 1e-9))
        pythag_rel_err = float(abs(diag_mean - 2.0 * side_mean) / max(2.0 * side_mean, 1e-9))

        square_ok = (
            side_rel_spread < self._SQ_SIDE_REL_TOL
            and diag_rel_spread < self._SQ_DIAG_REL_TOL
            and pythag_rel_err < self._SQ_PYTHAG_REL_TOL
        )

        return {
            "square_ok": 1.0 if square_ok else 0.0,
            "side_mean": side_mean,
            "diag_mean": diag_mean,
            "side_rel_spread": side_rel_spread,
            "diag_rel_spread": diag_rel_spread,
            "pythag_rel_err": pythag_rel_err,
        }

    def _min_assignment_cost(self, cube_xy: np.ndarray, goal_xy: np.ndarray) -> float:
        """Brute-force minimal sum of distances for 4-to-4 assignment (no extra imports)."""
        # Precompute distance matrix
        D = np.zeros((4, 4), dtype=float)
        for i in range(4):
            for j in range(4):
                D[i, j] = float(np.linalg.norm(cube_xy[i] - goal_xy[j]))

        best = float("inf")

        # Manual enumeration of 4! permutations
        for a in range(4):
            for b in range(4):
                if b == a:
                    continue
                for c in range(4):
                    if c == a or c == b:
                        continue
                    for d in range(4):
                        if d == a or d == b or d == c:
                            continue
                        cost = D[0, a] + D[1, b] + D[2, c] + D[3, d]
                        if cost < best:
                            best = cost
        return float(best)

    def _success(self) -> bool:
        # ⚠️ CRITICAL: RESET success flag at START
        self._success_check = False

        # Defensive checks - _success() is called during reset!
        if not hasattr(self, "cubes") or not hasattr(self, "table"):
            return False

        # Gather cube poses
        positions = [cube.body.get_position() for cube in self.cubes]
        positions = np.asarray(positions, dtype=float)
        xy = positions[:, :2]
        z = positions[:, 2]

        # Subgoal 1: on table, not stacked, not colliding with each other
        on_table = all(cube.is_colliding(self.table.table_top) for cube in self.cubes)
        z_ok = bool(np.all(np.abs(z - self._CUBE_Z) < self._Z_TOL))

        not_stacked = True
        not_colliding_each_other = True
        for i in range(self._N_CUBES):
            for j in range(i + 1, self._N_CUBES):
                if self.cubes[i].is_colliding(self.cubes[j]):
                    not_colliding_each_other = False
                # If they collide, they are definitely not evenly spaced / flat arrangement
        stage1_ok = bool(on_table and z_ok and not_stacked and not_colliding_each_other)
        if stage1_ok:
            self._metric_stage(0, True)

        # Subgoal 2: square geometry (rotation-invariant)
        square_diag = self._forms_square(xy)
        square_ok = bool(square_diag["square_ok"] > 0.5)
        if square_ok:
            self._metric_stage(1, True)

        # Subgoal 3: released
        released = not any(
            self.robot.is_gripper_holding_object(obj, s)
            for obj in self.cubes
            for s in self.robot.grippers
        )
        if released:
            self._metric_stage(2, True)

        # Overall success
        positions_ok = bool(stage1_ok and square_ok)
        semantic_ok = True  # no semantic constraints in this task
        self._success_check = bool(positions_ok and semantic_ok and released)

        # Diagnostics: distance to the canonical (axis-aligned) square corner set
        min_sum_corner_dist = self._min_assignment_cost(xy, self._goal_xy)
        mean_corner_dist = float(min_sum_corner_dist / 4.0)

        # Finalize metrics at END (MUST be last metric call before return)
        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance={
                "mean_corner_dist": mean_corner_dist,
                "sum_corner_dist": float(min_sum_corner_dist),
                "side_len_err": float(abs(np.sqrt(square_diag["side_mean"]) - self._SQUARE_SIDE)),
            },
            pose_error={
                "z_abs_max_err": float(np.max(np.abs(z - self._CUBE_Z))),
                "square_side_rel_spread": float(square_diag["side_rel_spread"]),
                "square_diag_rel_spread": float(square_diag["diag_rel_spread"]),
                "square_pythag_rel_err": float(square_diag["pythag_rel_err"]),
            },
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
