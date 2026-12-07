"""Retrieve and replay demonstration from the dataset.

Notes:
    - On the first run, the latest demos are downloaded and saved locally.
    - Demos are re-recorded at `control_frequency` and cached locally on the first run.
"""


from roboeval.envs.lift_pot import LiftPot, LiftPotPosition, LiftPotOrientation, LiftPotPositionAndOrientation
from roboeval.envs.bread_in_toaster import BreadInToaster, BreadInToasterPosition, BreadInToasterOrientation, BreadInToasterPositionAndOrientation
from roboeval.envs.manipulation import ( CubeHandover, CubeHandoverPosition, CubeHandoverOrientation, CubeHandoverPositionAndOrientation, VerticalCubeHandover, StackBlocksTargetArea, StackBlocksTargetAreaPositionAndOrientation, StackBlocksTargetAreaFloatingBase, StackMultipleBlocks, StackTwoBlocks, StackTwoBlocksPosition, StackTwoBlocksOrientation, LiftCube)


from roboeval.envs.stack_books import(
    StackSingleBookShelf,
)
from roboeval.envs.stack_books import (
    StackSingleBookShelf,
    StackSingleBookShelfPosition,
    StackSingleBookShelfPositionAndOrientation,
    StackBooksUpright,
    PickSingleBookFromShelf,
    PickSingleBookFromTable,
    StackBooksRightSide,
    PickBookFromStack,
    InsertBookInStack,
    PickSingleBookFromTablePosition,
    PickSingleBookFromTableOrientation,
    PickSingleBookFromTablePositionAndOrientation,
)

from roboeval.envs.pack_objects import (
    PackCubes,
    UnpackCubes,
    PackYCB,
    UnpackYCB,
    PackBox,
    PackBoxOrientation,
    PackBoxPosition,
    PackBoxPositionAndOrientation
)

from roboeval.envs.lift_tray import BalanceAndMoveTray, MoveStackedOBJLiftTray, MoveTray, LiftTray, LiftTrayPosition, LiftTrayOrientation, LiftTrayPositionAndOrientation, DragOverAndLiftTray
from roboeval.envs.rotate_utility_objects import (
    RotateValve,
    RotateLever,
    RotateValvePosition, 
    RotateValvePositionAndOrientation,
    RotateValveObstacle)


from roboeval.action_modes import TorqueActionMode, JointPositionActionMode
from roboeval.robots.configs.panda import BimanualPanda, SinglePanda
from roboeval.utils.observation_config import ObservationConfig, CameraConfig
import numpy as np
from roboeval.envs.task_library.push_block_to_target import PushBlockToTarget
from roboeval.envs.task_library.stack_blocks import StackTwoBlocksEnv
from roboeval.envs.manipulation import StackTwoBlocks, StackNBlocks
from roboeval.envs.task_library.sequential_push_block_to_target import SequentialPushBlockToTarget

from roboeval.demonstrations.demo_player import DemoPlayer
from roboeval.demonstrations.demo_store import DemoStore
from roboeval.demonstrations.utils import Metadata
from roboeval.demonstrations.demo_converter import DemoConverter
from roboeval.demonstrations.demo import Demo
from pathlib import Path

control_frequency = 500

env = SequentialPushBlockToTarget(
    action_mode=JointPositionActionMode(floating_base=True, absolute=True, block_until_reached=True, floating_dofs=[]),
    render_mode="human",
    control_frequency=control_frequency,
    robot_cls=SinglePanda,
    observation_config=ObservationConfig(
        cameras=[
            CameraConfig(
                name="external",
                rgb=True,
                depth=False,
                resolution=(128, 128),
                pos=np.array([0.0, 10.0, 10.0]).tolist(),
                
            )
        ],
    ),
)

# env = StackNBlocks(
#     _NUM_BLOCKS=3,
#     action_mode=JointPositionActionMode(floating_base=True, absolute=True, block_until_reached=True, floating_dofs=[]),
#     render_mode="human",
#     control_frequency=control_frequency,
#     robot_cls=SinglePanda,
#     observation_config=ObservationConfig(
#         cameras=[
#             CameraConfig(
#                 name="external",
#                 rgb=True,
#                 depth=False,
#                 resolution=(128, 128),
#                 pos=np.array([0.0, 10.0, 10.0]).tolist(),
                
#             )
#         ],
#     ),
# )

# env = StackTwoBlocksEnv(
#     action_mode=JointPositionActionMode(floating_base=True, absolute=True, block_until_reached=True, floating_dofs=[]),
#     render_mode="human",
#     control_frequency=control_frequency,
#     robot_cls=SinglePanda,
#     observation_config=ObservationConfig(
#         cameras=[
#             CameraConfig(
#                 name="external",
#                 rgb=True,
#                 depth=False,
#                 resolution=(128, 128),
#                 pos=np.array([0.0, 10.0, 10.0]).tolist(),
                
#             )
#         ],
#     ),
# )

metadata = Metadata.from_env(env)

# # Get demonstrations from DemoStore
demo_store = DemoStore()
# demos = demo_store.get_demos(metadata, amount=1, frequency=control_frequency)
file_path = Path(__file__).resolve().parents[1] / 'roboeval/data_collection/recorded_demos/sequentialpushblocktotarget_cutamp_result'
# demo = Demo.from_safetensors(file_path)
demos = demo_store.get_demos_from_folder( 
    demos_dir=file_path,
    metadata=metadata,
    amount=1,
    frequency=control_frequency,
)

# env.reset(seed=demo.seed)

for demo in demos:
    env.reset(seed=demo.seed)
    # Replay first demonstration
    player = DemoPlayer()
    player.replay_in_env(demo, env, demo_frequency=control_frequency)
