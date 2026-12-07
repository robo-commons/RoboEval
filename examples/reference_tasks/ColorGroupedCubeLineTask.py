from __future__ import annotations
import numpy as np
from typing import Dict
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval

class ColorGroupedCubeLineTask(RoboEvalEnv, MetricRolloutEval):
    """
    Arrange all cubes into a single straight line, grouping cubes by their color so that
    cubes of the same color are contiguous. The final line should contain one contiguous
    block per color with no interleaving between colors.

    Sequential Sub-Goals:
        1. Place all cubes on the 5 designated line slots on the tabletop (straight line).
        2. Ensure colors are grouped contiguously (no interleaving between colors).
        3. Release all cubes (robot not holding anything).
    """

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}

    # Computed "line" goal slots (left-to-right in camera view = +Y to -Y)
    _GOAL_POSITIONS = [
        np.array([0.55, 0.10, 0.97]),
        np.array([0.55, 0.05, 0.97]),
        np.array([0.55, 0.00, 0.97]),
        np.array([0.55, -0.05, 0.97]),
        np.array([0.55, -0.10, 0.97]),
    ]

    _POS_TOL = 0.03  # meters, per-slot matching tolerance
    _LINE_X_TOL = 0.03
    _LINE_Z_TOL = 0.03

    _NUM_SUBGOALS = 3

    def _initialize_env(self):
        # Table already exists in preset
        self.table = self._preset.get_props(Table)[0]

        # Create cubes (ColoredCube only; colors set explicitly)
        # 5 cubes total: 2 red, 2 green, 1 blue
        self.cubes = [ColoredCube(self._mojo) for _ in range(5)]
        self._cube_goal_colors = ["red", "red", "green", "green", "blue"]  # one valid success configuration

        # Initialize colors in init (also repeated in _on_reset per requirements)
        for cube, c in zip(self.cubes, self._cube_goal_colors):
            cube.set_color(c)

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

        # 2. Deterministic RNG (required pattern; randomization added by pipeline later)
        rng = np.random.default_rng(self.seed)

        # 3. Random UNSOLVED object placement (must make _success() False after reset)
        # Set colors again (required)
        for cube, c in zip(self.cubes, self._cube_goal_colors):
            cube.set_color(c)

        # Workspace bounds
        x_lo, x_hi = 0.40, 0.70
        y_lo, y_hi = -0.25, 0.25
        z_base = 0.97

        # Sampling constraints
        min_pairwise_dist = 0.06  # keep cubes from spawning too close/overlapping
        max_tries = 2000

        positions = []
        tries = 0
        while len(positions) < len(self.cubes) and tries < max_tries:
            tries += 1

            x = float(rng.uniform(x_lo, x_hi))
            y = float(rng.uniform(y_lo, y_hi))
            p = np.array([x, y, z_base], dtype=float)

            # Avoid starting already solved: don't allow being within slot tolerance of any goal slot
            if min(np.linalg.norm(p - gp) for gp in self._GOAL_POSITIONS) <= self._POS_TOL:
                continue

            # Keep cubes separated
            if any(np.linalg.norm(p - q) < min_pairwise_dist for q in positions):
                continue

            positions.append(p)

        # Fallback (very unlikely): place deterministically but still unsolved
        if len(positions) < len(self.cubes):
            positions = []
            ys = np.linspace(y_hi, y_lo, len(self.cubes))
            for i in range(len(self.cubes)):
                positions.append(np.array([0.40 + 0.02 * i, float(ys[i]), z_base], dtype=float))

        # Ensure _success() is False: force at least one cube to violate the straight-line X band
        # (line_ok requires max |x-0.55| <= _LINE_X_TOL)
        positions[0] = positions[0].copy()
        positions[0][0] = 0.40  # |0.40 - 0.55| = 0.15 > _LINE_X_TOL

        # Apply poses
        for cube, pos in zip(self.cubes, positions):
            cube.set_pose(position=pos)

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

    def _assign_cubes_to_goal_slots(self):
        """
        Returns:
            assignment: dict[int, int] mapping cube_idx -> goal_pos_idx
            per_cube_dist: dict[int, float]
            unique_ok: bool
        """
        cube_positions = [c.body.get_position() for c in self.cubes]

        # Nearest-slot assignment; fail if any two cubes claim same slot or too far.
        used_slots = set()
        assignment = {}
        per_cube_dist = {}
        for i, p in enumerate(cube_positions):
            dists = [np.linalg.norm(p - gp) for gp in self._GOAL_POSITIONS]
            j = int(np.argmin(dists))
            d = float(dists[j])
            per_cube_dist[i] = d
            if d > self._POS_TOL:
                return {}, per_cube_dist, False
            if j in used_slots:
                return {}, per_cube_dist, False
            used_slots.add(j)
            assignment[i] = j

        return assignment, per_cube_dist, (len(assignment) == len(self._GOAL_POSITIONS))

    @staticmethod
    def _colors_are_contiguous(colors_lr):
        """
        colors_lr: list[str], ordered left->right in camera view (+Y to -Y)
        Condition: for each color present, its occurrences form one contiguous block.
        """
        for color in set(colors_lr):
            idxs = [i for i, c in enumerate(colors_lr) if c == color]
            if not idxs:
                continue
            if (max(idxs) - min(idxs) + 1) != len(idxs):
                return False
        return True

    def _success(self) -> bool:
        # ⚠️ CRITICAL: RESET success flag at START
        self._success_check = False

        # Defensive checks - _success() is called during reset!
        if not hasattr(self, "cubes") or not hasattr(self, "table"):
            return False

        # --- Spatial: all cubes occupy the 5 goal slots (unique) ---
        assignment, per_cube_dist, slots_filled = self._assign_cubes_to_goal_slots()

        # --- Spatial: straight line check (tight band in X and Z), and on table ---
        cube_positions = [c.body.get_position() for c in self.cubes]
        xs = np.array([p[0] for p in cube_positions], dtype=float)
        zs = np.array([p[2] for p in cube_positions], dtype=float)

        line_ok = (np.max(np.abs(xs - 0.55)) <= self._LINE_X_TOL) and (
            np.max(np.abs(zs - 0.97)) <= self._LINE_Z_TOL
        )

        on_table_ok = True
        for c in self.cubes:
            if not c.is_colliding(self.table.table_top):
                on_table_ok = False
                break
            if hasattr(self, "_floor") and c.is_colliding(self._floor):
                on_table_ok = False
                break

        positions_ok = bool(slots_filled and line_ok and on_table_ok)

        # Stage 0: line slots filled
        if positions_ok:
            self._metric_stage(0, True)

        # --- Semantic: color grouping contiguous in left-to-right order (+Y to -Y) ---
        group_ok = False
        transitions = None
        if positions_ok:
            # Build left-to-right list using assigned slot indices (slot 0 is leftmost, slot 4 rightmost)
            slot_to_cube = {}
            for ci, si in assignment.items():
                if si not in slot_to_cube:
                    slot_to_cube[si] = ci

            colors_lr = []
            for slot_idx in range(len(self._GOAL_POSITIONS)):
                ci = slot_to_cube.get(slot_idx, None)
                if ci is None:
                    colors_lr = []
                    break
                colors_lr.append(self.cubes[ci].get_color())

            if colors_lr:
                group_ok = self._colors_are_contiguous(colors_lr)
                # number of color transitions (smaller is better; perfect is distinct_colors-1)
                transitions = int(sum(1 for i in range(1, len(colors_lr)) if colors_lr[i] != colors_lr[i - 1]))

        if positions_ok and group_ok:
            self._metric_stage(1, True)

        # --- Released gripper check ---
        released = not any(
            self.robot.is_gripper_holding_object(obj, s) for obj in self.cubes for s in self.robot.grippers
        )
        if positions_ok and group_ok and released:
            self._metric_stage(2, True)

        self._success_check = bool(positions_ok and group_ok and released)

        # Finalize metrics at END (MUST be last metric call before return)
        mean_slot_error = float(np.mean(list(per_cube_dist.values()))) if per_cube_dist else 1.0
        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance={
                "mean_goal_slot_distance": mean_slot_error,
                **{f"cube_{i}_to_slot_dist": float(d) for i, d in (per_cube_dist or {}).items()},
                "color_transitions_left_to_right": float(transitions) if transitions is not None else -1.0,
            },
            pose_error={
                "mean_pose_error": 0.0  # orientation not required for ColoredCube line tasks
            },
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
