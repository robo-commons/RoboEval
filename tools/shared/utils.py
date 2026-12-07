"""Shared entities."""
from enum import Enum
from pathlib import Path
from typing import Type, Union, Callable, Optional, Dict

from roboeval.roboeval_env import RoboEvalEnv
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

from roboeval.envs.sweep_floor import SweepFloor, SweepTable
from roboeval.envs.empty import EmptyEnv
from roboeval.envs.lift_tray import BalanceAndMoveTray, MoveStackedOBJLiftTray, MoveTray, LiftTray, LiftTrayPosition, LiftTrayOrientation, LiftTrayPositionAndOrientation, DragOverAndLiftTray
from roboeval.envs.rotate_utility_objects import (
    RotateValve,
    RotateLever,
    RotateValvePosition, 
    RotateValvePositionAndOrientation,
    RotateValveObstacle)
from roboeval.robots.robot import Robot
from roboeval.robots.configs.google_robot import GoogleRobot
from roboeval.robots.configs.h1 import H1, H1FineManipulation, create_h1_config
from roboeval.robots.configs.stretch import StretchRobot
from roboeval.demonstrations.const import SAFETENSORS_SUFFIX

from dearpygui import dearpygui as dpg

from roboeval.robots.configs.panda import BimanualPanda, create_bimanual_panda_config, SinglePanda, create_single_panda_config
from roboeval.data_collection.teleop import Teleop


class ReplayMode(Enum):
    """Enum controlling joint position mode during demo replay."""

    Absolute = 0
    Delta = 1


DATA_COLLECTION_MODES: Dict[str, Callable[[], Type[Teleop]]] = {
    "VR": lambda: __import__("roboeval.data_collection.vr_input").data_collection.vr_input.VRTeleop,
    "Oculus": lambda: __import__("roboeval.data_collection.oculus_input").data_collection.oculus_input.OculusTeleop,
    "Keyboard": lambda: __import__("roboeval.data_collection.keyboard_input").data_collection.keyboard_input.KeyboardTeleop,
    "MotionPlanning": lambda: __import__("roboeval.data_collection.mp_input").data_collection.mp_input.MotionPlanningTeleop,
}

REPLAY_MODES: dict[str, ReplayMode] = {
    "Absolute": ReplayMode.Absolute,
    "Delta": ReplayMode.Delta,
}

ENVIRONMENTS: dict[str, Type[RoboEvalEnv]] = {
    "Pack Cubes": PackCubes,
    "Unpack Cubes": UnpackCubes,
    "Pack YCB": PackYCB,
    "Unpack YCB":UnpackYCB,
    "Pack Box": PackBox,
    "Pack Box Rotation": PackBoxOrientation,
    "Pack Box Position": PackBoxPosition,
    "Pack Box Position and Rotation": PackBoxPositionAndOrientation,
    "Stack Single Book Shelf": StackSingleBookShelf,
    "Stack Single Book Shelf Position": StackSingleBookShelfPosition,
    "Stack Single Book Shelf Position and Orientation": StackSingleBookShelfPositionAndOrientation,
    "Stack Books Upright": StackBooksUpright,
    "Pick Single Book From Shelf": PickSingleBookFromShelf,
    "Pick Single Book From Table": PickSingleBookFromTable,
    "PIck Single Book From Table Position": PickSingleBookFromTablePosition,
    "Pick Single Book From Table Orientation": PickSingleBookFromTableOrientation,
    "Pick Single Book From Table Position and Orientation": PickSingleBookFromTablePositionAndOrientation,
    "Pick Book From Stack": PickBookFromStack,
    "Insert Book In Stack": InsertBookInStack,
    "Sweep Table": SweepTable,
    "Lift Tray": LiftTray,
    "Lift Tray Position": LiftTrayPosition,
    "Lift Tray Orientation": LiftTrayOrientation,
    "Lift Tray Position and Orientation": LiftTrayPositionAndOrientation,
    "Drag Over and Lift Tray": DragOverAndLiftTray,
    "Balance and Move Tray": BalanceAndMoveTray,
    "Move Stacked Tray": MoveStackedOBJLiftTray,
    "Move Tray": MoveTray,
    "Cube Handover": CubeHandover,
    "Cube Handover Position": CubeHandoverPosition,
    "Cube Handover Orientation": CubeHandoverOrientation,
    "Cube Handover Position and Orientation": CubeHandoverPositionAndOrientation,
    "Vertical Cube Handover": VerticalCubeHandover,
    "Stack Blocks Target Area ": StackBlocksTargetArea,
    "Stack Blocks Target Area Position and Orientation": StackBlocksTargetAreaPositionAndOrientation,
    "Stack Blocks Target Area Floating Base": StackBlocksTargetAreaFloatingBase,
    "Stack Multiple Blocks": StackMultipleBlocks,
    "Stack Two Blocks": StackTwoBlocks,
    "Stack Two Blocks Position": StackTwoBlocksPosition,
    "Stack Two Blocks Orientation": StackTwoBlocksOrientation,
    "Lift Cube": LiftCube,
    "Lift Pot": LiftPot,
    "Lift Pot Position":LiftPotPosition,
    "Lift Pot Orientation": LiftPotOrientation,
    "Lift Pot Position and Orientation": LiftPotPositionAndOrientation,
    "Bread In Toaster": BreadInToaster,
    "Bread In Toaster Position": BreadInToasterPosition,
    "Bread In Toaster Orientation": BreadInToasterOrientation,
    "Bread In Toaster Position and Orientation": BreadInToasterPositionAndOrientation,
    "Rotate Valve": RotateValve,
    "Rotate Lever": RotateLever,
    "Rotate Valve Random Position": RotateValvePosition,
    "Rotate Valve Random Position and Orientation": RotateValvePositionAndOrientation,
    "Rotate Valve Obstacle": RotateValveObstacle,
    "Empty Environment": EmptyEnv,  # Placeholder for an empty environment
}

ROBOTS: dict[str, Optional[Type[Robot]]] = {
    "Default": None,
    "H1": H1,
    "H1 Fine Manipulation": H1FineManipulation,
    "Google Robot": GoogleRobot,
    "Stretch Robot": StretchRobot,
    "Bimanual Panda": BimanualPanda,
    "Single Panda": SinglePanda,
}

IK_CONFIGS: dict[str, dict] = {
    "Default": create_h1_config(),
    "H1": create_h1_config(),
    "Bimanual Panda": create_bimanual_panda_config(),
    "Single Panda": create_single_panda_config(),
}


def get_demos_in_dir(directory: Path) -> list[Path]:
    """Get all demonstrations files in directory."""
    demos = list(directory.glob(f"*{SAFETENSORS_SUFFIX}"))
    return sorted(demos)


def select_directory(default_path: Union[Path, str], callback: Callable[[Path], None]):
    """Show directory selection dialog."""
    with dpg.file_dialog(
        modal=True,
        show=True,
        directory_selector=True,
        default_path=default_path,
        callback=lambda _, app_data: callback(Path(app_data["file_path_name"])),
        width=850,
        height=400,
    ):
        dpg.add_file_extension(".*")


def show_popup(
    header: str = "",
    message: str = "",
    actions: dict[str, Optional[Callable]] = None,
    loading_indicator: bool = False,
) -> int:
    """Show Popup."""

    def popup_callback(sender, app_data, user_data):
        popup_item = user_data["popup"]
        callback_action = user_data["action"]
        if callback_action:
            callback_action()
        dpg.delete_item(popup_item)

    def center():
        dpg.split_frame()
        window_width = dpg.get_viewport_width()
        window_height = dpg.get_viewport_height()
        popup_width, popup_height = dpg.get_item_rect_size(popup)
        x = (window_width - popup_width) / 2
        y = (window_height - popup_height) / 2
        dpg.set_item_pos(popup, [x, y])

    with dpg.window(
        label=header,
        modal=True,
        show=True,
        popup=True,
        no_resize=True,
        min_size=(400, 100),
        autosize=True,
        no_close=True,
    ) as popup:
        if message:
            dpg.add_text(message)
        if loading_indicator:
            dpg.add_loading_indicator(style=1)
        with dpg.group(horizontal=True):
            actions = actions or {}
            for label, action in actions.items():
                dpg.add_button(
                    label=label,
                    user_data={"popup": popup, "action": action},
                    callback=popup_callback,
                )
    center()
    return popup
