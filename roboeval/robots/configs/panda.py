import numpy as np
from mojo.elements.consts import JointType
from roboeval.const import ASSETS_PATH, THIRD_PARTY_PATH, HandSide
from roboeval.robots.config import ArmConfig, FloatingBaseConfig, RobotConfig, GripperConfig, RobotIKConfig
from roboeval.robots.robot import Robot
from roboeval.utils.dof import Dof
from roboeval.action_modes import PelvisDof

from roboeval.robots.configs.robotiq import ROBOTIQ_2F85
from roboeval.robots.camera_rig import arm_linked_camera

# Constants
PANDA_WRIST_DOF = None
STIFFNESS_XY = 1e4
STIFFNESS_Z = 1e6
RANGE_DOF_Z = (0.4, 1.0)

# Common configurations
PANDA_ARM = ArmConfig(
    site="attachment_site",
    links=["link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7"],
    wrist_dof=PANDA_WRIST_DOF,
    model=THIRD_PARTY_PATH / "mujoco_menagerie/franka_emika_panda/panda_nohand_modified.xml",
    joints=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"],
    actuators=["actuator1", "actuator2", "actuator3", "actuator4", "actuator5", "actuator6", "actuator7"],
)

PANDA_ACTUATORS = {
    "actuator1": True, "actuator2": True, "actuator3": True,
    "actuator4": True, "actuator5": True, "actuator6": True,
    "actuator7": True, "left_wrist": True, "right_wrist": True,
}

# Diagnostic views use the measured SinglePanda base frame. The policy-facing
# external camera below uses the native DROID link0 transform.
_LINK0_WORLD_POS = np.array([0.0, 0.0, 0.6])        # measured: data.xpos[link0]
_LINK0_WORLD_MAT = np.eye(3)                          # measured: data.xmat[link0]


def _panda_cam(eye_world, target_world, **kw):
    """Express diagnostic look-at views in the stable base-link frame."""
    kw.setdefault("parent", "panda nohand_left/link0")
    kw.setdefault("link_pos", _LINK0_WORLD_POS)
    kw.setdefault("link_mat", _LINK0_WORLD_MAT)
    return arm_linked_camera(eye_world, target_world, **kw)


# Native DROID left-shoulder view: MolmoSpaces FrankaDroidCameraSystem.
# Link0-local MuJoCo optical pose (wxyz); no additional frame conversion.
EXTERNAL_CAMERA_RESOLUTION = (624, 352)
_EXTERNAL_CAMERA = {
    "manual": True,
    "parent": "panda nohand_left/link0",
    "position": (0.1, 0.57, 0.66),
    "quaternion": (-0.3633, -0.1241, 0.4263, 0.8191),
    "fovy": 71.0,
}

# 'top' — looking straight down at the workspace (slight −X offset so the down-vector
# is not exactly parallel to world-up; up=+X keeps the table's far edge at the top).
_TOP_CAMERA = _panda_cam(
    eye_world=(0.58, 0.0, 1.85), target_world=(0.6, 0.0, 0.95), up=(1.0, 0.0, 0.0), fovy=58,
)
# 'front' — from the far side of the table (+X), looking back toward the robot,
# modest downward tilt, level horizon.
_FRONT_CAMERA = _panda_cam(
    eye_world=(1.85, 0.0, 1.35), target_world=(0.55, 0.0, 0.92), fovy=62,
)
# 'left_side' / 'right_side' — side-on views of the same workspace, level horizon.
_LEFT_SIDE_CAMERA = _panda_cam(
    eye_world=(0.6, -1.25, 1.1), target_world=(0.6, 0.0, 0.95), fovy=58,
)
_RIGHT_SIDE_CAMERA = _panda_cam(
    eye_world=(0.6, 1.25, 1.1), target_world=(0.6, 0.0, 0.95), fovy=58,
)
# 'head' — high over the robot's shoulder looking forward into the bench (bimanual).
_HEAD_CAMERA = _panda_cam(
    eye_world=(-0.45, 0.0, 1.75), target_world=(0.55, 0.0, 0.92), fovy=60,
)

# Camera configurations
CAMERA_CONFIG = {
    "external": _EXTERNAL_CAMERA,
    "head": _HEAD_CAMERA,
    "left_wrist": {
        "manual": True,
        "parent": "panda nohand_left/left_wrist_link",
        "position": (0.05, 0, 0.07),
        "quaternion": (0, 1, 0, 0),
        "fovy": 60,
    },
    "right_wrist": {
        "manual": True,
        "parent": "panda nohand_right/right_wrist_link",
        "position": (0.05, 0, 0.07),
        "quaternion": (0, 1, 0, 0),
        "fovy": 60,
    },
}

CAMERA_CONFIG_SINGLE = {
    "external": _EXTERNAL_CAMERA,
    "top": _TOP_CAMERA,
    "left_side": _LEFT_SIDE_CAMERA,
    "right_side": _RIGHT_SIDE_CAMERA,
    "front": _FRONT_CAMERA,
    "left_wrist": {
        "manual": True,
        "parent": "panda nohand_left/left_wrist_link",
        "position": (-0.05, 0.0, 0.00),
        "quaternion": (0, 1, 0, 0),
        "fovy": 60,
    },
}

# Base configurations
PANDA_FLOATING_BASE_XYZRZ = FloatingBaseConfig(
    dofs={
        PelvisDof.X: Dof(joint_type=JointType.SLIDE, axis=(1, 0, 0), stiffness=STIFFNESS_XY),
        PelvisDof.Y: Dof(joint_type=JointType.SLIDE, axis=(0, 1, 0), stiffness=STIFFNESS_XY),
        PelvisDof.Z: Dof(
            joint_type=JointType.SLIDE, 
            axis=(0, 0, 1),
            joint_range=RANGE_DOF_Z,
            action_range=RANGE_DOF_Z,
            stiffness=STIFFNESS_Z,
        ),
        PelvisDof.RZ: Dof(joint_type=JointType.HINGE, axis=(0, 0, 1), stiffness=STIFFNESS_XY),
    },
    delta_range_position=(-0.01, 0.01),
    delta_range_rotation=(-0.05, 0.05),
    offset_position=np.array([0, 0, 0]),
)

PANDA_FLOATING_BASE = FloatingBaseConfig(
    dofs=[],  # Fixed base, no floating dofs
    delta_range_position=(-0.01, 0.01),
    delta_range_rotation=(-0.05, 0.05),
    offset_position=np.array([0, 0, 0]),
)

# Gripper configurations
PANDA_GRIPPER = GripperConfig(
    model=THIRD_PARTY_PATH / 'mujoco_menagerie/franka_emika_panda/hand_modified.xml',
    actuators=["actuator8"],
    range=np.array([0, 1]),
    reverse_control=True,
    pad_bodies=["left_finger", "right_finger"],
)

ROBOTIQ_GRIPPER = GripperConfig(
    model=ASSETS_PATH / "robotiq_2f85/2f85.xml",
    actuators=["fingers_actuator"],
    range=np.array([0, 1]),
    pinch_site="pinch",
    pad_bodies=["left_pad", "right_pad"],
)

# Robot configurations
PANDA_CONFIG_WITH_PANDA_GRIPPER = RobotConfig(
    delta_range=(-0.1, 0.1),
    position_kp=4500,
    pelvis_body=None,
    floating_base=PANDA_FLOATING_BASE,
    gripper=PANDA_GRIPPER,
    arms={HandSide.LEFT: PANDA_ARM, HandSide.RIGHT: PANDA_ARM},
    arm_offset={HandSide.LEFT: np.array([-0., 0.3, 0.6]), HandSide.RIGHT: np.array([-0., -0.3, 0.6])},
    arm_offset_euler={HandSide.LEFT: np.array([0, 0, 0]), HandSide.RIGHT: np.array([0, 0, 0])},
    actuators=PANDA_ACTUATORS,
    cameras=CAMERA_CONFIG,
    namespaces_to_remove=['key'],
    model_name="Bimanual Panda",
)

PANDA_CONFIG_WITH_PANDA_GRIPPER_LOWER = RobotConfig(
    **{k: v for k, v in PANDA_CONFIG_WITH_PANDA_GRIPPER.__dict__.items() if k != 'arm_offset'},
    arm_offset={HandSide.LEFT: np.array([0, 0.3, 0.2]), HandSide.RIGHT: np.array([0, -0.3, 0.2])},
)

PANDA_CONFIG_WITH_PANDA_GRIPPER_SINGLE = RobotConfig(
    delta_range=(-0.1, 0.1),
    position_kp=4500,
    pelvis_body=None,
    floating_base=PANDA_FLOATING_BASE,
    gripper=PANDA_GRIPPER,
    arms={HandSide.LEFT: PANDA_ARM, HandSide.RIGHT: None},
    arm_offset={HandSide.LEFT: np.array([-0., 0.0, 0.6])},
    arm_offset_euler={HandSide.LEFT: np.array([0, 0, 0])},
    actuators=PANDA_ACTUATORS,
    cameras=CAMERA_CONFIG_SINGLE,
    namespaces_to_remove=['key'],
    model_name="Single Panda",
)

# DROID embodiment: bench-height mount + Robotiq; shares the real ZED camera.
_DROID_MOUNT_Z = 0.945   # link0 at table-top height (≈ molmo pedestal top)
CAMERA_CONFIG_DROID_SINGLE = dict(CAMERA_CONFIG_SINGLE)

PANDA_CONFIG_DROID_SINGLE = RobotConfig(
    delta_range=(-0.1, 0.1),
    position_kp=4500,
    pelvis_body=None,
    floating_base=PANDA_FLOATING_BASE,
    gripper=ROBOTIQ_GRIPPER,
    arms={HandSide.LEFT: PANDA_ARM, HandSide.RIGHT: None},
    arm_offset={HandSide.LEFT: np.array([-0., 0.0, _DROID_MOUNT_Z])},
    arm_offset_euler={HandSide.LEFT: np.array([0, 0, 0])},
    actuators=PANDA_ACTUATORS,
    cameras=CAMERA_CONFIG_DROID_SINGLE,
    namespaces_to_remove=['key'],
    model_name="Single Panda DROID",
)

PANDA_CONFIG_WITH_ROBOTIQ_GRIPPER = RobotConfig(
    model=THIRD_PARTY_PATH / "mujoco_menagerie/franka_emika_panda/panda_nohand_modified.xml",
    delta_range=(-0.1, 0.1),
    position_kp=4500,
    pelvis_body=None,
    floating_base=PANDA_FLOATING_BASE,
    gripper=ROBOTIQ_GRIPPER,
    arms={"panda_arm": PANDA_ARM},
    actuators=PANDA_ACTUATORS,
    cameras=[],
    namespaces_to_remove=[],
)


def create_bimanual_panda_config() -> RobotIKConfig:
    """Create config for a bimanual Panda robot."""
    joint_limits = {
        "panda nohand_left/joint1": (-2.8973, 2.8973),
        "panda nohand_left/joint2": (-1.7628, 1.7628),
        "panda nohand_left/joint3": (-2.8973, 2.8973),
        "panda nohand_left/joint4": (-3.0718, -0.0698),
        "panda nohand_left/joint5": (-2.8973, 2.8973),
        "panda nohand_left/joint6": (-0.0175, 3.7525),
        "panda nohand_left/joint7": (-2.8973, 2.8973),
    }
    
    # Add right arm joint limits by copying left arm limits
    right_limits = {k.replace("left", "right"): v for k, v in joint_limits.items()}
    joint_limits.update(right_limits)
    
    return RobotIKConfig(
        robot_prefix="",
        root_body_name="invisible_base",
        torso_name="invisible_base",
        arm_roots=[
            "panda nohand_left\\link0",
            "panda nohand_right\\link0",
        ],
        arm_sites=[
            "panda nohand_left\\attachment_site",
            "panda nohand_right\\attachment_site",
        ],
        joint_limits=joint_limits,
        end_effector_exclude_word="finger",
    )


def create_single_panda_config() -> RobotIKConfig:
    """Create config for a single Panda robot."""
    return RobotIKConfig(
        robot_prefix="",
        root_body_name="invisible_base",
        torso_name="invisible_base",
        arm_roots=["panda nohand_left\\link0"],
        arm_sites=["panda nohand_left\\attachment_site"],
        joint_limits={
            "panda nohand_left/joint1": (-2.8973, 2.8973),
            "panda nohand_left/joint2": (-1.7628, 1.7628),
            "panda nohand_left/joint3": (-2.8973, 2.8973),
            "panda nohand_left/joint4": (-3.0718, -0.0698),
            "panda nohand_left/joint5": (-2.8973, 2.8973),
            "panda nohand_left/joint6": (-0.0175, 3.7525),
            "panda nohand_left/joint7": (-2.8973, 2.8973),
        },
        end_effector_exclude_word="finger",
    )


class BimanualPanda(Robot):
    """Panda Robot with two arms."""

    @property
    def ik_config(self) -> RobotIKConfig:
        """Get robot IK config."""
        return create_bimanual_panda_config()

    @property
    def config(self) -> RobotConfig:
        """Get robot config."""
        return PANDA_CONFIG_WITH_PANDA_GRIPPER
    

class SinglePanda(Robot):
    """Panda Robot with a single arm."""

    @property
    def ik_config(self) -> RobotIKConfig:
        """Get robot IK config."""
        return create_single_panda_config()

    @property
    def config(self) -> RobotConfig:
        """Get robot config."""
        return PANDA_CONFIG_WITH_PANDA_GRIPPER_SINGLE


class SinglePandaDroid(Robot):
    """Bench-mounted Panda + Robotiq with the real ZED base-relative camera.

    Robot kinematics/mount are unchanged; the camera is not the Molmo rig.
    """

    @property
    def ik_config(self) -> RobotIKConfig:
        """Get robot IK config."""
        return create_single_panda_config()

    @property
    def config(self) -> RobotConfig:
        """Get robot config."""
        return PANDA_CONFIG_DROID_SINGLE


class PandaWithRobotiqGripper(Robot):
    """Panda Robot with Robotiq Gripper."""

    @property
    def config(self) -> RobotConfig:
        """Get robot config."""
        return PANDA_CONFIG_WITH_ROBOTIQ_GRIPPER
