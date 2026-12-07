#!/usr/bin/env python3
"""
Example script demonstrating how to use RoboEval's IK module for a single Franka robot.

Provides helper functions to solve IK and return joint config or None if no solution exists.
"""

import numpy as np
from pyquaternion import Quaternion
from scipy.spatial.transform import Rotation as R

from roboeval.ik.base_ik import GenericUpperBodyIK, Pose
from roboeval.robots.config import RobotIKConfig


def create_single_franka_ik_config() -> RobotIKConfig:
    """Create IK configuration for a single Franka Panda robot."""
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
        solver_max_steps=40,
        convergence_threshold=0.01,
    )


def solve_ik_single_arm(
    ik_solver: GenericUpperBodyIK,
    target_position: np.ndarray,
    target_orientation: Quaternion,
    current_joint_positions: np.ndarray,
    enable_warning: bool = False,
) -> np.ndarray | None:
    """
    Solve inverse kinematics for a single arm Franka robot.
    
    Args:
        ik_solver: Initialized GenericUpperBodyIK solver (from env.inverse_kinematics)
        target_position: Target position [x, y, z] in meters
        target_orientation: Target orientation as pyquaternion Quaternion
        current_joint_positions: Current joint positions (7 DOF for Franka)
        enable_warning: Whether to print warnings if IK fails
    
    Returns:
        Joint configuration (np.ndarray) if solution exists, None otherwise
        
    Example:
        >>> ik_solver = env.inverse_kinematics
        >>> target_pos = np.array([0.5, 0.0, 0.5])
        >>> target_quat = Quaternion(axis=[0, 0, 1], angle=0.0)
        >>> current_joints = env._robot.get_joint_positions()
        >>> result = solve_ik_single_arm(ik_solver, target_pos, target_quat, current_joints)
        >>> if result is not None:
        >>>     print(f"Solution: {result}")
        >>> else:
        >>>     print("No solution found")
    """
    try:
        target_pose = Pose(position=target_position, orientation=target_orientation)
        
        joint_solution = ik_solver.solve_arms_only(
            qpos_arm_left=current_joint_positions,
            qpos_arm_right=None,  # For single arm
            target_pose_left=target_pose,
            target_pose_right=None,  # For single arm
            forward=False,
            enable_warning=enable_warning,
            inplace=True,
        )
        
        return joint_solution
        
    except Exception as e:
        if enable_warning:
            print(f"[ERROR] IK failed: {e}")
        return None


def solve_ik_with_pose_array(
    ik_solver: GenericUpperBodyIK,
    target_pose_array: np.ndarray,
    current_joint_positions: np.ndarray,
    enable_warning: bool = False,
) -> np.ndarray | None:
    """
    Solve IK given target pose as array.
    
    Args:
        ik_solver: Initialized GenericUpperBodyIK solver (from env.inverse_kinematics)
        target_pose_array: Target pose as array:
                          [x, y, z, rx, ry, rz] (euler angles in radians) OR
                          [x, y, z, qw, qx, qy, qz] (quaternion)
        current_joint_positions: Current joint positions (7 DOF)
        enable_warning: Whether to print warnings
    
    Returns:
        Joint configuration (np.ndarray) if solution exists, None otherwise
        
    Example:
        >>> ik_solver = env.inverse_kinematics
        >>> # Using euler angles
        >>> target_pose = np.array([0.5, 0.0, 0.5, 0.0, 0.0, 0.0])  # [x, y, z, rx, ry, rz]
        >>> current_joints = env._robot.get_joint_positions()
        >>> result = solve_ik_with_pose_array(ik_solver, target_pose, current_joints)
        >>> 
        >>> # Using quaternion
        >>> target_pose_quat = np.array([0.5, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0])  # [x,y,z,qw,qx,qy,qz]
        >>> result = solve_ik_with_pose_array(ik_solver, target_pose_quat, current_joints)
    """
    target_position = target_pose_array[:3]
    
    if len(target_pose_array) == 6:
        # Euler angles
        quaternion = R.from_euler("xyz", target_pose_array[3:]).as_quat(scalar_first=True)
        target_orientation = Quaternion(quaternion)
    elif len(target_pose_array) == 7:
        # Quaternion
        target_orientation = Quaternion(target_pose_array[3:])
    else:
        raise ValueError(f"Invalid pose array length: {len(target_pose_array)}. Expected 6 or 7.")
    
    return solve_ik_single_arm(
        ik_solver,
        target_position,
        target_orientation,
        current_joint_positions,
        enable_warning,
    )


if __name__ == "__main__":
    # This demonstrates the IK solver with a real environment
    # You need a RoboEval environment with a single Franka robot
    
    from mojo import Mojo
    from roboeval.const import WORLD_MODEL
    from roboeval.action_modes import JointPositionActionMode
    from roboeval.robots.configs.panda import SinglePanda
    
    print("Setting up environment with single Franka robot...")
    
    # Create a simple environment
    mojo = Mojo(WORLD_MODEL)
    action_mode = JointPositionActionMode(floating_base=False)
    robot = SinglePanda(action_mode, mojo)
    
    # Create IK solver
    ik_config = robot.ik_config
    
    class MockEnv:
        def __init__(self, mojo):
            self.mojo = mojo
    
    env = MockEnv(mojo)
    ik_solver = GenericUpperBodyIK(env, ik_config)
    
    print("✓ Environment and IK solver created\n")
    
    # Test 1: Solve IK with position and quaternion
    print("Test 1: Solving IK with position + quaternion")
    target_pos = np.array([0.4, 0.0, 0.5])
    target_quat = Quaternion(axis=[0, 0, 1], angle=0.0)
    current_joints = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
    
    result = solve_ik_single_arm(
        ik_solver,
        target_pos,
        target_quat,
        current_joints,
        enable_warning=False
    )
    
    if result is not None:
        print(f"  ✓ Solution found: {result.shape} joints")
        print(f"    Values: {result}")
    else:
        print("  ✗ No solution found")
    
    # Test 2: Solve IK with pose array (euler angles)
    print("\nTest 2: Solving IK with pose array (euler angles)")
    target_pose_euler = np.array([0.5, 0.1, 0.6, 0.0, 0.0, 0.0])
    
    result2 = solve_ik_with_pose_array(
        ik_solver,
        target_pose_euler,
        current_joints,
        enable_warning=False
    )
    
    if result2 is not None:
        print(f"  ✓ Solution found: {result2.shape} joints")
        print(f"    Values: {result2}")
    else:
        print("  ✗ No solution found")
    
    # Test 3: Try unreachable pose
    print("\nTest 3: Testing unreachable pose (should fail)")
    unreachable_pose = np.array([5.0, 5.0, 5.0, 0.0, 0.0, 0.0])
    
    result3 = solve_ik_with_pose_array(
        ik_solver,
        unreachable_pose,
        current_joints,
        enable_warning=False
    )
    
    if result3 is not None:
        print(f"  ✓ Solution found (unexpected!): {result3.shape} joints")
    else:
        print("  ✗ No solution found (expected)")
    
    print("\n" + "=" * 60)
    print("Tests complete!")
    print("=" * 60)
