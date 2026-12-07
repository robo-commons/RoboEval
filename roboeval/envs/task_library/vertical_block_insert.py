# envs/task_library/vertical_insert.py
# ------------------------------------
import numpy as np
from pyquaternion import Quaternion

from roboeval.const import PRESETS_PATH, HandSide
from roboeval.envs.props.items import ColoredCube
from roboeval.envs.props.tables import Table
from roboeval.utils.env_utils  import get_random_points_on_plane
from roboeval.utils.metric_rollout import MetricRolloutEval
from roboeval.utils.physics_utils import distance
from roboeval.roboeval_env import RoboEvalEnv

# --------------------------------------------------------------------------- #
class _TwoBlockBaseEnv(RoboEvalEnv):
    """Common two-block set-up (side-by-side start)."""
    _PRESET_PATH      = PRESETS_PATH / "bimanual_setup.yaml"
    _NUM_BLOCKS        = 2
    _BLOCKS_CENTRE     = np.array([0.55, 0.0, 1.0])
    _BLOCKS_EXTENTS    = np.array([0.12, 0.20])      # x/y scattering
    _BLOCKS_SEPARATION = 0.12                        # ≥ 12 cm apart initially

    def _initialize_env(self):
        self.blocks = [ColoredCube(self._mojo) for _ in range(self._NUM_BLOCKS)]
        for block in self.blocks:
            block.set_color("red")  # Default color
        self.table = self._preset.get_props(Table)[0]

    def _on_reset(self):
        # Goal state: blocks stacked at center of workspace
        for block in self.blocks:
            block.set_color("red")
        self.blocks[0].body.set_position(np.array([0.55, 0.0, 1.0]))
        self.blocks[1].body.set_position(np.array([0.55, 0.0, 1.06]))


# --------------------------------------------------------------------------- #
class VerticalInsertTwoBlocksEnv(_TwoBlockBaseEnv, MetricRolloutEval):
    """
    Task: lift one block, slide the second block underneath, then lower the
    first so that it ends up stacked.  (Vertical insertion)

    Stage-1  – any block lifted by ≥ _LIFT_THRESH
    Stage-2  – other block is positioned underneath (table contact, x-y overlap)
    Stage-3  – lifted block placed on top (stack satisfied, no block grasped)
    """

    _LIFT_THRESH   = 0.05     # ≥ 5 cm counts as “lifted”
    _XY_TOL        = 0.03     # centres must coincide within 3 cm
    _success_check = True
    _final_metrics = {}

    # ------------- metric buffers -------------------------------------- #
    def _initialize_env(self):
        super()._initialize_env()
        self._metric_init(track_vel_sync=True, track_vertical_sync=True,
                          track_slippage=True, slip_objects=self.blocks,
                          robot=self.robot, slip_sample_window=20,
                          track_collisions=True)

    def _on_reset(self):
        super()._on_reset()
        self._init_z = [c.body.get_position()[2] for c in self.blocks]
        self._metric_init(track_vel_sync=True, track_vertical_sync=True,
                          track_slippage=True, slip_objects=self.blocks,
                          robot=self.robot, slip_sample_window=20,
                          track_collisions=True)
        for s in range(1, 4):
            self._metric_stage(s, False)

    def _on_step(self):
        self._metric_step()

    # ------------- helper utilities ------------------------------------ #
    @staticmethod
    def _block_height(block):
        return block.body.get_position()[2]

    @staticmethod
    def _xy_dist(b1, b2):
        p1 = b1.body.get_position()[:2]
        p2 = b2.body.get_position()[:2]
        return float(np.linalg.norm(p1 - p2))

    # ------------- success logic --------------------------------------- #
    def _success(self) -> bool:
        self._success_check = True
        b0, b1 = self.blocks
        z0, z1 = self._block_height(b0), self._block_height(b1)

        grasped = any(self.robot.is_gripper_holding_object(block, side)
                      for side in self.robot.grippers
                      for block in self.blocks)

        # --- identify which block is being lifted -----------------------
        lift0 = z0 - self._init_z[0] > self._LIFT_THRESH
        lift1 = z1 - self._init_z[1] > self._LIFT_THRESH

        self.lifted_block  = b0 if lift0 and not lift1 else b1 if lift1 and not lift0 else b0
        self.ground_block = b1 if lift1 and not lift0 else b0 if lift0 and not lift1 else b1


        # --- check ground block slid under ------------------------------
        under_ok = (self.ground_block.is_colliding(self.table) and self._xy_dist(self.lifted_block, self.ground_block) < self._XY_TOL)

        # --- final stack ------------------------------------------------
        stacked_ok = (self.lifted_block.is_colliding(self.ground_block) and
                          not self.lifted_block.is_colliding(self.table) and
                          not any(self.robot.is_gripper_holding_object(block, side)
                                  for side in self.robot.grippers
                                  for block in self.blocks))

        if grasped: self._metric_stage(1)
        if under_ok: self._metric_stage(2)
        if stacked_ok: self._metric_stage(3)

        # --- fine-grained metrics --------------------------------------
        dist_metrics = {
            "lift dist block 0": z0 - self._init_z[0],
            "lift dist block 1": z1 - self._init_z[1],
            "xy dist": self._xy_dist(b0, b1),
        }
        self._success_check = stacked_ok
        self._final_metrics = self._metric_finalize(
            success_flag=self._success_check,
            target_distance=dist_metrics,
        )
        return self._success_check

    # expose metrics every step (optional):
    def _get_task_info(self):
        return getattr(self, "_final_metrics", {})
    
    def _fail(self) -> bool:
        super()._fail()
        if not self.ground_block.is_colliding(self.table):
            return True
