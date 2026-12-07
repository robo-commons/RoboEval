"""An example of using RoboEval with state."""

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
from roboeval.envs.task_library.push_block_to_target import PushBlockToTarget

from roboeval.action_modes import TorqueActionMode, JointPositionActionMode
from roboeval.robots.configs.panda import BimanualPanda, SinglePanda
from roboeval.utils.observation_config import ObservationConfig, CameraConfig
from roboeval.envs.task_library.stack_blocks import StackTwoBlocksEnv
import numpy as np

print("Running 1000 steps without pixels...")

env = PushBlockToTarget(
    action_mode=JointPositionActionMode(floating_base=True, absolute=True, floating_dofs=[], block_until_reached=False),
    render_mode="human",
    robot_cls=SinglePanda,
    ObservationConfig=ObservationConfig(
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

print("Observation Space:")
print(env.observation_space)
print("Action Space:")
print(env.action_space)

env.reset()
for i in range(10000):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    print("eval info", info)
    print("eval obs", obs)
    img = env.render()
    if i % 500 == 0:
        env.reset()
env.close()
