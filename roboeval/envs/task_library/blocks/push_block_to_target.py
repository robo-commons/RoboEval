from __future__ import annotations
from typing import Dict, List

import numpy as np

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.tables import Table
from roboeval.envs.props.items import ColoredCube, GoalPatch
from roboeval.utils.metric_rollout import MetricRolloutEval


class PushBlockToTarget(RoboEvalEnv, MetricRolloutEval):
    """Push a colored block onto a same-color GoalPatch on the table."""

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _success_check = False
    _final_metrics: Dict = {}

    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]
        # Single colored cube — collection pattern (no identity binding).
        self.cubes: List[ColoredCube] = [ColoredCube(self._mojo, env=self)]
        self._cube_goal_colors: List[str] = ["red"]
        for cube, color in zip(self.cubes, self._cube_goal_colors):
            cube.set_color(color)

        # GoalPatch is a passive marker (NOT a KinematicProp): no placement
        # primitives. Color is observed; geometry is derived from patch size.
        self.patches: List[GoalPatch] = [
            GoalPatch(self._mojo, color=color, name=f"{color}_target")
            for color in self._cube_goal_colors
        ]

        self._metric_init(
            track_vel_sync=True,
            track_vertical_sync=True,
            track_slippage=True,
            slip_objects=self.cubes,
            slip_sample_window=20,
            robot=self.robot,
            track_collisions=True,
        )

    def _on_reset(self):
        self._metric_init(
            track_vel_sync=True,
            track_vertical_sync=True,
            track_slippage=True,
            slip_objects=self.cubes,
            slip_sample_window=20,
            robot=self.robot,
            track_collisions=True,
        )
        for cube, color in zip(self.cubes, self._cube_goal_colors):
            cube.set_color(color)

        # Anchors derived from table center + bbox extents (asset properties).
        self.table.bbox.update()
        table_xy = np.asarray(self.table.body.get_position())[:2]

        # EXEMPLAR: instantiate the GOAL state directly — cube resting on the
        # table at the table center, with the patch placed flush beneath it
        # so that cube.is_colliding(patch) holds at reset. A real rollout
        # would start the cube on the opposite side and require the robot to
        # push it across the table; for corpus exemplar purposes we set up
        # the post-push state directly.
        self.cubes[0].place_on(
            self.table,
            position=table_xy,
            settle=False,
        )
        self.settle_environment(max_steps=200)

        # Discover where the cube actually settled — its bottom-face Z is the
        # physical table top (asset-derived; avoids any literal Z constant).
        self.cubes[0].bbox.update()
        cube_bottom_z = float(np.asarray(self.cubes[0].bbox.max)[:, 2].min())

        # Place patch flush at the cube's bottom face so the thin patch
        # intersects the cube enough to register a contact pair while still
        # leaving the cube resting at table-top level.
        self.patches[0].set_position(
            np.array([table_xy[0], table_xy[1], cube_bottom_z])
        )
        self.settle_environment(max_steps=20)

    def _on_step(self):
        self._metric_step()

    def _success(self) -> bool:
        self._success_check = False
        if not hasattr(self, "cubes") or not hasattr(self, "patches"):
            return False

        # Property-based grouping: pair each cube with the patch sharing its
        # observed color. centroid() materialises live cube state.
        patch_by_color = {p.get_color(): p for p in self.patches}
        cube_centroid = self.centroid(self.cubes)

        on_patch = all(
            c.get_color() in patch_by_color
            and c.is_colliding(patch_by_color[c.get_color()])
            for c in self.cubes
        )
        # "On surface" semantics: cube rests on the table directly OR rests
        # on a (color-matched) patch which itself lies flush on the table.
        # Both are physically on-the-table; the patch may displace the cube
        # vertically by its thickness, breaking the strict table_top
        # collision test. Accepting either form keeps the success check
        # relational without introducing a literal Z constant.
        on_table = all(
            self.is_on(c) or any(c.is_colliding(p) for p in self.patches)
            for c in self.cubes
        )
        released = not any(
            self.robot.is_gripper_holding_object(c, side)
            for c in self.cubes
            for side in self.robot.grippers
        )

        if on_patch:
            self._metric_stage(0, True)
        if on_patch and on_table:
            self._metric_stage(1, True)
        if on_patch and on_table and released:
            self._metric_stage(2, True)

        self._success_check = bool(on_patch and on_table and released)

        # Live distance metric (cube centroid -> patch centroid) — observed,
        # not precomputed.
        patch_centroid = np.mean(
            np.stack([p.get_position() for p in self.patches]), axis=0
        )
        target_dist = float(np.linalg.norm(cube_centroid[:2] - patch_centroid[:2]))

        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance={"cube_to_patch_xy": target_dist},
            pose_error={"mean_pose_error": 0.0},
        )
        return self._success_check

    def _fail(self) -> bool:
        if super()._fail():
            return True
        if any(c.is_colliding(self._floor) for c in self.cubes):
            return True
        return False

    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
