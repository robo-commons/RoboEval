from __future__ import annotations
import numpy as np
from typing import Dict
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval

class LargestAlternatingCubeCircleTask(RoboEvalEnv, MetricRolloutEval):
    """
    Using the green and blue cubes on the table, arrange the largest possible circle made of cubes
    with colors alternating green and blue around the ring. Place all remaining (unused) cubes
    inside the circle’s interior.

    Sequential Sub-Goals:
        1. Form a circular ring on the table using the maximum feasible number of cubes.
        2. Ensure ring colors alternate green/blue all the way around.
        3. Place any remaining cubes inside the ring interior and release all cubes.
    """

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}

    # Workspace/table constants
    _TABLE_Z = 0.95
    _CUBE_Z = 0.97
    _CUBE_SIZE = 0.04

    def _initialize_env(self):
        # Table already exists in preset
        self.table = self._preset.get_props(Table)[0]

        # --- Task setup: choose counts such that the "largest alternating ring" leaves leftovers ---
        # Largest alternating ring uses 2 * min(n_green, n_blue). With one extra green, 1 cube remains inside.
        self._n_green = 11
        self._n_blue = 10

        self.green_cubes = [ColoredCube(self._mojo) for _ in range(self._n_green)]
        self.blue_cubes = [ColoredCube(self._mojo) for _ in range(self._n_blue)]
        self.cubes = list(self.green_cubes) + list(self.blue_cubes)

        # Colors must be set in BOTH _initialize_env and _on_reset
        for c in self.green_cubes:
            c.set_color("green")
        for c in self.blue_cubes:
            c.set_color("blue")

        # --- Goal geometry (fixed center/radius) ---
        self._center_xy = np.array([0.55, 0.00], dtype=float)
        self._ring_radius = 0.16  # chosen so 20-cube ring fits in bounds with stable spacing

        self._ring_count_target = 2 * min(self._n_green, self._n_blue)  # 20
        self._inside_count_target = len(self.cubes) - self._ring_count_target  # 1

        # Precompute ideal ring positions (used for metrics and for placing the goal state)
        thetas = np.linspace(0.0, 2.0 * np.pi, self._ring_count_target, endpoint=False)
        self._goal_ring_positions = [
            np.array(
                [self._center_xy[0] + self._ring_radius * np.cos(t),
                 self._center_xy[1] + self._ring_radius * np.sin(t),
                 self._CUBE_Z],
                dtype=float
            )
            for t in thetas
        ]

        # Precompute interior goal positions for leftovers (centered small cluster)
        self._goal_inside_positions = []
        if self._inside_count_target > 0:
            # Simple deterministic fill: center, then small offsets (if ever needed)
            offsets = [
                np.array([0.0, 0.0]),
                np.array([0.03, 0.0]),
                np.array([-0.03, 0.0]),
                np.array([0.0, 0.03]),
                np.array([0.0, -0.03]),
                np.array([0.03, 0.03]),
                np.array([0.03, -0.03]),
                np.array([-0.03, 0.03]),
                np.array([-0.03, -0.03]),
            ]
            for k in range(self._inside_count_target):
                dxy = offsets[k % len(offsets)]
                self._goal_inside_positions.append(
                    np.array([self._center_xy[0] + dxy[0], self._center_xy[1] + dxy[1], self._CUBE_Z], dtype=float)
                )

        # ⚠️ CRITICAL: Initialize metrics with FULL signature
        self._metric_init(
            track_vel_sync=True,
            track_vertical_sync=True,
            track_slippage=True,
            slip_objects=self.cubes,
            robot=self.robot,
            slip_sample_window=20,
            track_collisions=True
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
            track_collisions=True
        )

        # 2. Deterministic RNG (kept for pipeline compatibility)
        rng = np.random.default_rng(self.seed)

        # Ensure colors are set on reset as well
        for c in self.green_cubes:
            c.set_color("green")
        for c in self.blue_cubes:
            c.set_color("blue")

        # --- Place RANDOM UNSOLVED STATE (ensure _success() == False) ---
        # Workspace bounds
        x_min, x_max = 0.40, 0.70
        y_min, y_max = -0.25, 0.25
        z = self._CUBE_Z

        # Sample non-overlapping-ish positions
        min_sep = 0.045
        placed_xy = []

        def sample_xy():
            for _ in range(5000):
                x = float(rng.uniform(x_min, x_max))
                y = float(rng.uniform(y_min, y_max))
                ok = True
                for (px, py) in placed_xy:
                    if (x - px) ** 2 + (y - py) ** 2 < (min_sep ** 2):
                        ok = False
                        break
                if ok:
                    return x, y
            # Fallback: no separation guarantee
            return float(rng.uniform(x_min, x_max)), float(rng.uniform(y_min, y_max))

        # First cube is forced to be a "stray" well outside ring/inside regions -> cannot be success
        # (center is [0.55, 0.0], ring_radius=0.16; choose far corner)
        forced_xy = (0.40, 0.25)
        placed_xy.append(forced_xy)

        # Randomize orientations (yaw only) to keep stable
        def yaw_quat(yaw: float) -> np.ndarray:
            # w, x, y, z
            return np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], dtype=float)

        # Place all cubes
        for i, cube in enumerate(self.cubes):
            if i == 0:
                x, y = forced_xy
            else:
                x, y = sample_xy()
                placed_xy.append((x, y))

            yaw = float(rng.uniform(-np.pi, np.pi))
            cube.set_pose(position=np.array([x, y, z], dtype=float), quat=yaw_quat(yaw))

        # Let physics settle
        for _ in range(80):
            self._mojo.step()

        # 5. Initialize subgoals to False
        NUM_SUBGOALS = 3
        for idx in range(NUM_SUBGOALS):
            self._metric_stage(idx, False)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    def _greedy_mean_match_error(self, src_positions, goal_positions, max_dist=0.04) -> float:
        """
        Greedy one-to-one matching error from goal_positions -> nearest src_positions.
        Returns mean distance; returns inf if any goal has no close match.
        """
        if len(goal_positions) == 0:
            return 0.0
        if len(src_positions) == 0:
            return float("inf")

        src_positions = [np.array(p, dtype=float) for p in src_positions]
        used = [False] * len(src_positions)
        dists = []

        for gp in goal_positions:
            best_j = None
            best_d = float("inf")
            for j, sp in enumerate(src_positions):
                if used[j]:
                    continue
                d = float(np.linalg.norm(sp[:2] - gp[:2]))
                if d < best_d:
                    best_d = d
                    best_j = j
            if best_j is None or best_d > max_dist:
                return float("inf")
            used[best_j] = True
            dists.append(best_d)

        return float(np.mean(dists)) if dists else 0.0

    def _success(self) -> bool:
        # ⚠️ CRITICAL: RESET success flag at START
        self._success_check = False

        # Defensive checks - _success() is called during reset!
        if not hasattr(self, "cubes") or not hasattr(self, "table"):
            return False

        # Released gripper check (works for single or dual arm)
        released = not any(
            self.robot.is_gripper_holding_object(obj, s)
            for obj in self.cubes
            for s in self.robot.grippers
        )

        # Parameters/tolerances
        ring_band = 0.025
        inner_margin = 0.06  # must be clearly inside the ring
        min_neighbor_dist = 0.035

        # Gather cube states
        positions = []
        colors = []
        on_table = []
        for c in self.cubes:
            p = np.array(c.body.get_position(), dtype=float)
            positions.append(p)
            colors.append(c.get_color())
            on_table.append(bool(c.is_colliding(self.table.table_top)))

        positions = np.array(positions, dtype=float)

        # Compute radial distances to the fixed goal center
        dxy = positions[:, :2] - self._center_xy[None, :]
        radial = np.linalg.norm(dxy, axis=1)

        # Classify cubes
        ring_idxs = [
            i for i in range(len(self.cubes))
            if on_table[i] and abs(radial[i] - self._ring_radius) <= ring_band
        ]
        inside_idxs = [
            i for i in range(len(self.cubes))
            if on_table[i] and radial[i] <= (self._ring_radius - inner_margin)
        ]

        # Every cube must be either on the ring or inside (no strays)
        covered = set(ring_idxs) | set(inside_idxs)
        all_covered = (len(covered) == len(self.cubes))

        # Ring size must be maximal alternating size
        ring_size_ok = (len(ring_idxs) == self._ring_count_target)
        inside_size_ok = (len(inside_idxs) == self._inside_count_target)

        # Geometry sanity for ring (radius consistency + spacing)
        ring_geom_ok = False
        ring_mean_radial_err = float("inf")
        ring_min_pair_dist = 0.0
        ring_center_err = float("inf")

        if ring_size_ok:
            ring_pos = positions[ring_idxs]
            ring_radial = radial[ring_idxs]
            ring_mean_radial_err = float(np.mean(np.abs(ring_radial - self._ring_radius)))

            # approximate center check: mean of ring positions should be near center
            ring_center = np.mean(ring_pos[:, :2], axis=0)
            ring_center_err = float(np.linalg.norm(ring_center - self._center_xy))

            # min pairwise distance to discourage clumping
            ring_min_pair_dist = float("inf")
            for i in range(len(ring_pos)):
                for j in range(i + 1, len(ring_pos)):
                    dij = float(np.linalg.norm(ring_pos[i, :2] - ring_pos[j, :2]))
                    if dij < ring_min_pair_dist:
                        ring_min_pair_dist = dij

            ring_geom_ok = (
                ring_mean_radial_err <= 0.015 and
                ring_center_err <= 0.03 and
                ring_min_pair_dist >= min_neighbor_dist
            )

        # Alternating color check around the ring (rotation-invariant)
        alternation_ok = False
        ring_color_balance_ok = False
        if ring_size_ok:
            ring_pos = positions[ring_idxs]
            ring_cols = [colors[i] for i in ring_idxs]
            ang = np.arctan2(ring_pos[:, 1] - self._center_xy[1], ring_pos[:, 0] - self._center_xy[0])
            order = np.argsort(ang)
            ordered_cols = [ring_cols[k] for k in order.tolist()]

            # adjacency alternation including wrap-around
            alternation_ok = all(
                ordered_cols[k] != ordered_cols[(k + 1) % len(ordered_cols)]
                for k in range(len(ordered_cols))
            )
            ring_color_balance_ok = (
                ordered_cols.count("green") == len(ordered_cols) // 2 and
                ordered_cols.count("blue") == len(ordered_cols) // 2
            )

        inside_ok = False
        inside_max_radial = 0.0
        if inside_size_ok:
            inside_max_radial = float(np.max(radial[inside_idxs])) if inside_idxs else 0.0
            inside_ok = all(radial[i] <= (self._ring_radius - inner_margin) for i in inside_idxs)

        # Position-based metrics (not used for success directly)
        ring_match_err = float("inf")
        inside_match_err = float("inf")
        if ring_size_ok:
            ring_match_err = self._greedy_mean_match_error(
                src_positions=[positions[i] for i in ring_idxs],
                goal_positions=self._goal_ring_positions,
                max_dist=0.05
            )
        if inside_size_ok and self._inside_count_target > 0:
            inside_match_err = self._greedy_mean_match_error(
                src_positions=[positions[i] for i in inside_idxs],
                goal_positions=self._goal_inside_positions,
                max_dist=0.05
            )
        if self._inside_count_target == 0:
            inside_match_err = 0.0

        # Subgoals
        NUM_SUBGOALS = 3
        stage0 = bool(all_covered and ring_size_ok and ring_geom_ok)
        stage1 = bool(stage0 and alternation_ok and ring_color_balance_ok)
        stage2 = bool(stage1 and inside_size_ok and inside_ok and released)

        self._metric_stage(0, stage0)
        self._metric_stage(1, stage1)
        self._metric_stage(2, stage2)

        positions_ok = bool(all_covered and ring_size_ok and inside_size_ok and ring_geom_ok and inside_ok)
        semantic_ok = bool(alternation_ok and ring_color_balance_ok)

        self._success_check = bool(positions_ok and semantic_ok and released)

        # Finalize metrics at END (MUST be last metric call before return)
        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance={
                "ring_mean_radial_error": float(ring_mean_radial_err),
                "ring_center_error": float(ring_center_err),
                "ring_min_pairwise_xy_dist": float(ring_min_pair_dist if ring_size_ok else 0.0),
                "inside_max_radial": float(inside_max_radial),
                "ring_greedy_match_mean_xy": float(ring_match_err),
                "inside_greedy_match_mean_xy": float(inside_match_err),
            },
            pose_error={
                "ring_count_error": float(abs(len(ring_idxs) - self._ring_count_target)),
                "inside_count_error": float(abs(len(inside_idxs) - self._inside_count_target)),
            },
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
