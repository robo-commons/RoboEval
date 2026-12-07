"""End-to-end CuTAMP + RoboEval StackNBlocks demo.

Pipeline:
1. Spawn MuJoCo StackNBlocks env.
2. Extract world config -> YAML (mesh + cuboid) via RoboEvalCuTAMPBridge.
3. Load YAML into CuTAMP TAMPEnvironment and run run_cutamp producing motion (accum_plans).
4. Convert accum_plans to env joint+gripper actions.
5. Step through MuJoCo and record camera frames to MP4 via moviepy.

Note: Keep particle counts and plan counts modest for quicker turnaround. Increase for better success probability.
"""
import os
import sys
from typing import List

# Ensure thirdparty paths (cuTAMP + curobo)
THIS_DIR = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
THIRDPARTY = os.path.join(ROOT, "thirdparty")
for p in [os.path.join(THIRDPARTY, "cuTAMP"), os.path.join(THIRDPARTY, "curobo")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
from roboeval.envs.manipulation import StackNBlocks, StackTwoBlocks  # noqa: E402
from roboeval.action_modes import JointPositionActionMode  # noqa: E402
from roboeval.robots.configs.panda import SinglePanda  # noqa: E402
from roboeval.utils.observation_config import ObservationConfig, CameraConfig  # noqa: E402
from roboeval.integrations.cutamp_integration import RoboEvalCuTAMPBridge  # noqa: E402
from cutamp.config import TAMPConfiguration  # noqa: E402


def make_env(camera_views: List[str]):
    cams = [
        CameraConfig(name=cv, rgb=True, depth=False, resolution=(480, 480))
        for cv in camera_views
    ]
    env = StackNBlocks(
        num_blocks=3,
        blocks_step=0.12,  # Step size for the number of blocks
        action_mode=JointPositionActionMode(
            floating_base=True, absolute=True, floating_dofs=[], block_until_reached=True
        ),
        render_mode=None,
        robot_cls=SinglePanda,
        observation_config=ObservationConfig(cameras=cams),
    )
    env.reset()
    for _ in range(500):
        env.step()  # settle
    return env


def main():  # noqa: D401
    camera_views = ["external"]  # add more ("head") if needed
    env = make_env(camera_views)
    bridge = RoboEvalCuTAMPBridge(env)

    # Generate YAML representing current world
    yaml_path = bridge.generate_cutamp_yaml_config(
        env_name="stack_blocks_demo",
        num_blocks=3,
        output_path="./examples/stack_blocks_demo.yml",
        treat_table_mesh_as_cuboid=True  # ensure table exported as single cuboid
    )
    print(f"Generated YAML: {yaml_path}")

    # TAMP configuration (sampling for speed). Ensure curobo_plan True so motion trajectories are produced.
    tamp_config = TAMPConfiguration(
        num_particles=1024,
        robot="panda",
        approach="optimization",           # or "optimization" for full algorithm
        num_initial_plans=200,
        curobo_plan=True,               # produce cuRobo motion segments
        enable_visualizer=True,
        enable_experiment_logging=True,
        warmup_motion_gen=True,
        warmup_ik=True,
        max_loop_dur=None              # max time in seconds for TAMP search
    )

    curobo_plan, num_satisfying = bridge.run_cutamp_and_get_plan(yaml_path, tamp_config)
    if (curobo_plan is None) or (len(curobo_plan) == 0) or (num_satisfying == 0):
        print("No satisfying plan / motion produced by cuTAMP. Adjust config (increase particles / attempts).")
        return

    # Convert plan to env actions (8 DOF: 7 joints + gripper). Panda gripper open~0.0 close~1.0 per env usage.
    actions = bridge.curobo_plan_to_env_actions(curobo_plan, initial_gripper=0.0, open_val=0.0, close_val=1.0)
    print(f"Total actions: {len(actions)}")
    if actions:
        print("First 3 actions sample:")
        for a in actions[:3]:
            print(a)

    # Execute & record video + demo
    results = bridge.execute_actions_and_record(
        actions, 
        camera_views, 
        video_prefix="cutamp_stack_demo", 
        fps=30,
        save_demo=True
    )
    print("Execution complete!")
    print(f"Demo saved: {results['demo_path']}")
    print(f"Steps recorded: {results['num_steps']}")
    print("Saved videos:")
    for k, v in results['videos'].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
