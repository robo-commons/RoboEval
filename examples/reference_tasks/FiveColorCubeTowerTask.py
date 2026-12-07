from __future__ import annotations
import numpy as np
from typing import Dict
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval

class FiveColorCubeTowerTask(RoboEvalEnv, MetricRolloutEval):
    """
    Build a vertical tower by stacking 5 cubes one on top of another. Each cube in the stack
    must be a different color, resulting in five distinct colors in the completed tower.

    Sequential Sub-Goals:
        1. Red cube placed at layer 0 (base) in the tower
        2. Blue cube placed at layer 1 in the tower
        3. Green cube placed at layer 2 in the tower
        4. Yellow cube placed at layer 3 in the tower
        5. Purple cube placed at layer 4 (top) in the tower
    """

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}

    # Workspace/table/task constants
    _CENTER_X = 0.55
    _CENTER_Y = 0.00
    _BASE_Z = 0.97
    _CUBE_SIZE = 0.04  # 4cm
    _NUM_CUBES = 5

    # Exact goal positions (must match provided computed coordinates)
    _GOAL_POSITIONS = [
        np.array([0.55, -0.08, 0.97]),
        np.array([0.55, -0.08, 1.01]),
        np.array([0.55, -0.08, 1.05]),
        np.array([0.55, -0.08, 1.09]),
        np.array([0.55, -0.08, 1.13]),
    ]

    def _initialize_env(self):
        # Table already exists in preset
        self.table = self._preset.get_props(Table)[0]

        # Create ONLY the mandatory assets (5 colored cubes)
        self.cube_red = ColoredCube(self._mojo)
        self.cube_blue = ColoredCube(self._mojo)
        self.cube_green = ColoredCube(self._mojo)
        self.cube_yellow = ColoredCube(self._mojo)
        self.cube_purple = ColoredCube(self._mojo)

        # Store in a stable order (bottom -> top)
        self.cubes = [
            self.cube_red,
            self.cube_blue,
            self.cube_green,
            self.cube_yellow,
            self.cube_purple,
        ]

        # Set colors (must be done in both _initialize_env and _on_reset)
        self.cube_red.set_color("red")
        self.cube_blue.set_color("blue")
        self.cube_green.set_color("green")
        self.cube_yellow.set_color("yellow")
        self.cube_purple.set_color("purple")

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

    def _on_reset(self):
        # Re-assert colors (required)
        self.cube_red.set_color("red")
        self.cube_blue.set_color("blue")
        self.cube_green.set_color("green")
        self.cube_yellow.set_color("yellow")
        self.cube_purple.set_color("purple")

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

        # 2) Deterministic RNG (validation may add perturbations later)
        rng = np.random.default_rng(self.seed)

        # 3) Place objects in RANDOM (unsolved) positions within workspace bounds
        x_min, x_max = 0.40, 0.70
        y_min, y_max = -0.25, 0.25
        z = float(self._BASE_Z)

        identity_quat = np.array([1.0, 0.0, 0.0, 0.0])

        # Sample non-overlapping-ish XY positions; also ensure not all cubes match goal layers
        min_sep = 0.06  # > cube size to reduce initial intersections
        max_tries = 5000

        positions = []
        tries = 0
        while len(positions) < self._NUM_CUBES and tries < max_tries:
            tries += 1
            x = float(rng.uniform(x_min, x_max))
            y = float(rng.uniform(y_min, y_max))
            p = np.array([x, y, z], dtype=float)

            # Keep away from exact goal XY to avoid accidental success
            if np.linalg.norm(p[:2] - self._GOAL_POSITIONS[len(positions)][:2]) < 0.04:
                continue

            if all(np.linalg.norm(p[:2] - q[:2]) >= min_sep for q in positions):
                positions.append(p)

        # Fallback deterministic spread if sampling fails
        if len(positions) < self._NUM_CUBES:
            xs = np.linspace(0.42, 0.68, self._NUM_CUBES)
            ys = np.linspace(-0.20, 0.20, self._NUM_CUBES)
            positions = [np.array([float(xs[i]), float(ys[i]), z], dtype=float) for i in range(self._NUM_CUBES)]

        # Place all cubes, let them settle
        for i, cube in enumerate(self.cubes):
            cube.set_pose(position=positions[i].copy(), quat=identity_quat)

        for _ in range(200):
            self._mojo.step()

        # 5) Initialize subgoals to False
        for idx in range(self._NUM_CUBES):
            self._metric_stage(idx, False)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    def _success(self) -> bool:
        # RESET success flag at START
        self._success_check = False

        # Defensive checks - _success() may be called during reset
        if not hasattr(self, "cubes") or not hasattr(self, "table"):
            return False

        # --- Semantic condition: all five cubes must be different colors ---
        try:
            colors = [c.get_color() for c in self.cubes]
        except Exception:
            colors = []
        semantic_ok = (len(colors) == self._NUM_CUBES) and (len(set(colors)) == self._NUM_CUBES)

        # --- Spatial condition: cubes stacked at the exact tower coordinates ---
        pos_tol_xy = 0.015  # 1.5cm
        pos_tol_z = 0.015   # 1.5cm

        positions_ok = True
        per_layer_ok = [False] * self._NUM_CUBES

        # Check each cube is near its target pose
        for i, cube in enumerate(self.cubes):
            pos = cube.body.get_position()
            goal = self._GOAL_POSITIONS[i]

            xy_err = float(np.linalg.norm(pos[:2] - goal[:2]))
            z_err = float(abs(pos[2] - goal[2]))
            layer_ok = (xy_err <= pos_tol_xy) and (z_err <= pos_tol_z)

            per_layer_ok[i] = layer_ok
            if layer_ok:
                self._metric_stage(i, True)
            positions_ok = positions_ok and layer_ok

        # Additional stacking/collision sanity:
        # - base cube should touch table top
        # - each upper cube should collide with the cube beneath it
        # - upper cubes should not be colliding with table top
        stacking_ok = True
        if self._NUM_CUBES >= 1:
            stacking_ok = stacking_ok and self.cubes[0].is_colliding(self.table.table_top)
        for i in range(1, self._NUM_CUBES):
            stacking_ok = stacking_ok and self.cubes[i].is_colliding(self.cubes[i - 1])
            stacking_ok = stacking_ok and (not self.cubes[i].is_colliding(self.table.table_top))

        # Released: no cube held by any gripper
        released = not any(
            self.robot.is_gripper_holding_object(obj, s)
            for obj in self.cubes
            for s in self.robot.grippers
        )

        self._success_check = bool(positions_ok and stacking_ok and semantic_ok and released)

        # Finalize metrics (must be last metric call before return)
        target_distance = {}
        pose_error = {}
        for i, cube in enumerate(self.cubes):
            pos = cube.body.get_position()
            goal = self._GOAL_POSITIONS[i]
            err = float(np.linalg.norm(pos - goal))
            target_distance[f"cube_{i}_to_goal"] = err
            pose_error[f"cube_{i}_pose_error"] = err  # no orientation requirement for ColoredCube

        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance=target_distance,
            pose_error=pose_error,
        )
        return self._success_check

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
