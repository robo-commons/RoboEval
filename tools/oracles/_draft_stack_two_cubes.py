"""StackTwoCubesTowerEveryCubeTask — stack two cubes into a vertical tower.

The two cubes spawn at random, well-separated positions on the tabletop each
episode (positions sampled from the per-episode RNG, so no two episodes share a
layout). Success is a single vertical tower: one cube rests on the table, the
other rests directly on top of it (XY-aligned, one cube-height above), and the
robot holds neither.

Sequential Sub-Goals:
    0. A two-cube vertical tower exists (one on table, one stacked on it).
    1. The robot has released both cubes.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from pyquaternion import Quaternion

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.metric_rollout import MetricRolloutEval
from gensim.core.placement_ops import is_on, is_released


class StackTwoCubesTowerEveryCubeTask(RoboEvalEnv, MetricRolloutEval):
    """Stack two cubes into a tower; every cube's start position is randomized."""

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = True
    _final_metrics: Dict = {}

    _NUM_SUBGOALS = 2
    _N_CUBES = 2
    _CUBE_COLORS: List[str] = ["red", "blue"]

    # ------------------------------------------------------------------ #
    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]
        self.cubes: List[ColoredCube] = [ColoredCube(self._mojo) for _ in range(self._N_CUBES)]
        for cube, color in zip(self.cubes, self._CUBE_COLORS):
            cube.set_color(color)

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
    def _episode_rng(self):
        rng = getattr(self, "np_random", None)
        if rng is None:
            rng = getattr(self, "_gensim_rng", None)
        if rng is None:
            rng = np.random.default_rng(self.seed)
        return rng

    def _cube_half_height(self) -> float:
        return float(self.cubes[0].footprint_radius_z)

    def _workspace_center_xy(self) -> np.ndarray:
        return np.asarray(self.table.body.get_position(), dtype=float)[:2]

    # ------------------------------------------------------------------ #
    def _place_goal_layout(self):
        """Solved layout: cube 0 on the table, cube 1 stacked directly on it."""
        z_half = self._cube_half_height()
        cx, cy = self._workspace_center_xy()
        surface_z = float(self.table.surface_z)
        upright = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

        self.cubes[0].set_pose(
            position=np.array([cx, cy, surface_z + z_half], dtype=float), quat=upright
        )
        self.cubes[1].set_pose(
            position=np.array([cx, cy, surface_z + 3.0 * z_half], dtype=float), quat=upright
        )
        for _ in range(120):
            self._mojo.step()

    def _place_initial_layout(self):
        """Two cubes at random, well-separated upright poses on the tabletop."""
        rng = self._episode_rng()
        z_half = self._cube_half_height()
        surface_z = float(self.table.surface_z)
        z0 = surface_z + z_half

        # Workspace bounds from the table footprint (asset-derived, not literals).
        self.table.bbox.update()
        bx_lo, bx_hi = float(self.table.bbox.min[0]), float(self.table.bbox.max[0])
        by_lo, by_hi = float(self.table.bbox.min[1]), float(self.table.bbox.max[1])
        margin = 4.0 * z_half
        xmin, xmax = bx_lo + margin, bx_hi - margin
        ymin, ymax = by_lo + margin, by_hi - margin
        min_sep = 4.0 * z_half  # keep cubes apart so the tower is not pre-built

        for _attempt in range(12):
            placed: List[np.ndarray] = []
            for cube in self.cubes:
                xy = None
                for _ in range(400):
                    cand = np.array(
                        [rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)], dtype=float
                    )
                    if all(np.linalg.norm(cand - e) >= min_sep for e in placed):
                        xy = cand
                        break
                if xy is None:
                    xy = np.array(
                        [rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)], dtype=float
                    )
                placed.append(xy)

                yaw = float(rng.uniform(-np.pi, np.pi))
                q = Quaternion(axis=[0.0, 0.0, 1.0], angle=yaw)
                quat = np.array([q.w, q.x, q.y, q.z], dtype=float)
                cube.set_pose(position=np.array([xy[0], xy[1], z0], dtype=float), quat=quat)

            for _ in range(100):
                self._mojo.step()

            if not self._success():
                break

    # ------------------------------------------------------------------ #
    def _on_reset(self, stage: str = "initial"):
        for cube, color in zip(self.cubes, self._CUBE_COLORS):
            cube.set_color(color)

        self._metric_init(
            track_vel_sync=True,
            track_vertical_sync=True,
            track_slippage=True,
            slip_objects=self.cubes,
            robot=self.robot,
            slip_sample_window=20,
            track_collisions=True,
        )

        if stage == "goal":
            self._place_goal_layout()
        else:
            self._place_initial_layout()
            for idx in range(self._NUM_SUBGOALS):
                self._metric_stage(idx, False)

    def _on_step(self):
        if self.USE_TEMPORAL_SUCCESS:
            super()._on_step()
        self._metric_step()

    # ------------------------------------------------------------------ #
    def _check_stacked(self) -> bool:
        """One cube rests on the table, the other rests directly on it (a tower).

        Order-agnostic: the lower cube (by z) is the base and must rest on the
        table; the upper cube must rest on the base. Both are MEASURED
        on-support verdicts (``is_on``), plus an XY-column sanity so two cubes
        merely both-on-table cannot pass.
        """
        if not hasattr(self, "cubes") or len(self.cubes) != self._N_CUBES:
            return False

        positions = [np.asarray(c.body.get_position(), dtype=float) for c in self.cubes]
        order = list(np.argsort([p[2] for p in positions]))  # bottom -> top
        bottom, top = self.cubes[order[0]], self.cubes[order[1]]
        p_bot, p_top = positions[order[0]], positions[order[1]]

        # Base rests on the table; upper cube rests on the base (measured).
        if not is_on(bottom, self.table):
            return False
        if not is_on(top, bottom):
            return False
        # Single vertical column: upper cube XY-aligned over the base.
        if float(np.linalg.norm(p_top[:2] - p_bot[:2])) > self._cube_half_height():
            return False
        return True

    def _check_released(self) -> bool:
        return all(is_released(c) for c in self.cubes)

    def _success(self) -> bool:
        self._success_check = False

        stacked = self._check_stacked()
        released = self._check_released()

        if stacked:
            self._metric_stage(0, True)
        if stacked and released:
            self._metric_stage(1, True)

        self._success_check = bool(stacked and released)
        return self._success_check
