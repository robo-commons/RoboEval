"""Demo: generate a symbolic stacking plan with cuTAMP task planner
and execute it using the low-level API primitives (CuRoboContext, Pick, Place).

This mirrors the logic of task_planning/run_stack_demo.py but replaces the
hand-authored PDDL-like parser with direct symbolic construction in
`cutamp_adapter` and reuses the existing motion layer.
"""
from roboeval.envs.manipulation import StackTwoBlocks, StackNBlocks
from roboeval.action_modes import JointPositionActionMode
from roboeval.robots.configs.panda import SinglePanda
from roboeval.utils.observation_config import ObservationConfig, CameraConfig

from roboeval.integrations.cutamp_adapter import plan_and_execute

import numpy as np


def make_env(camera_views=["external"]):
    camera_configs = []
    for camera_view in camera_views:
        camera_config = CameraConfig(
            name=f"{camera_view}",
            rgb=True,
            depth=False,
            resolution=(480, 480),
            # pos=np.array([0.0, 10.0, 10.0]).tolist(),
        )

        camera_configs.append(camera_config)
    env = StackNBlocks(
        num_blocks=3,
        blocks_step=0.15,  # Step size for the number of blocks  
        action_mode=JointPositionActionMode(floating_base=True, absolute=True, floating_dofs=[], block_until_reached=True),
        render_mode=None,
        robot_cls=SinglePanda,
        observation_config=ObservationConfig(
            cameras=camera_configs,
        ),
    )
    env.reset()
    return env


def main():
    env = make_env()
    success, ctx = plan_and_execute(env, stack_height=2, max_skeletons=50, video_path='cutamp_result.mp4', fps=30)
    print('Success:', success, 'Frames:', len(ctx.frames))


if __name__ == '__main__':
    main()
