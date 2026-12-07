"""An example of demo collection using RoboEval with pixels."""
import matplotlib.pyplot as plt
import numpy as np
import tempfile

from roboeval.action_modes import JointPositionActionMode
from demonstrations.demo_recorder import DemoRecorder
from demonstrations.demo_converter import DemoConverter
from demonstrations.demo import Demo

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.robots.configs.panda import BimanualPanda

import copy

render = True
cam = "head"
cam_key = f"rgb_{cam}"
absolute = False
joint = False
robot = 'bimanual_panda'

robot_cls_from_string = {
    "default": RoboEvalEnv.DEFAULT_ROBOT,
    # "panda": Panda,
    # "panda_with_leap_hand": PandaWithLeap,
    # "panda_with_robotiq": PandaWithRobotiq,
    "bimanual_panda": BimanualPanda,
}

robot_cls = robot_cls_from_string[robot]
    

env = ReachTarget(
    action_mode=JointPositionActionMode(floating_base=True, absolute=True, floating_dofs=[]),
    render_mode="human" if render else None,
    robot_cls=robot_cls,
)


def update_plots(axs, requested, expected, actual, xlim=None, ylim=None):
    """Update plots."""
    for i, (r, e, a) in enumerate(zip(requested, expected, actual)):
        axs[i].clear()  # Clear previous plot
        axs[i].plot(r, label="Request")
        axs[i].plot(e, label="Expected")
        axs[i].plot(a, label="Actual")
        axs[i].set_title(f"Variable {i}")
        axs[i].legend()
        if xlim is not None:
            axs[i].set_xlim(xlim)
        if ylim is not None:
            axs[i].set_ylim(ylim)

    plt.tight_layout()


def init_subplots(n):
    """Initialize subplots."""
    fig = plt.figure(figsize=(8, 2 * n))
    axs = [fig.add_subplot(n, 1, i + 1) for i in range(n)]
    return fig, axs


with tempfile.TemporaryDirectory() as temp_dir:
    demo_recorder = DemoRecorder(temp_dir)

    amplitude = 0.2
    frequency = 0.02
    episode_length = 500

    # Record the demo
    env.reset()
    demo_recorder.record(env)

    expected = []
    
    if robot == 'bimanual_panda':
        action = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853,0, 0, 0, -1.57079, 0, 1.57079, -0.7853,0,0])
    else:
        action = np.zeros_like(env.action_space.sample())

    for i in range(episode_length):
        # Only move elbow joints
        # action[3] = amplitude * np.sin(frequency * i)
        # action[11] = amplitude * -np.sin(frequency * i)
        action[0] = amplitude * np.sin(frequency * i)
        action[7] = amplitude * -np.sin(frequency * i)
        # action[:3] = np.zeros(3)
        timestep = env.step(action)
        demo_recorder.add_timestep(copy.deepcopy(timestep), copy.deepcopy(action))
        expected.append(env.robot.qpos_actuated)
        if render:
            env.render()
    demo_recorder.stop()
    env.close()

    # Save the time steps to a safetensors
    filepath = demo_recorder.save_demo()

    # Load the time steps from a safetensors
    demo = Demo.from_safetensors(filepath)

    env = ReachTarget(
        action_mode=JointPositionActionMode(floating_base=True, absolute=absolute, ee = not joint, floating_dofs = []),
        render_mode="human" if render else None,
        robot_cls=robot_cls,
    )
    env.reset(seed=demo.seed)

    request = []
    actual = []
    if not joint and not absolute:
        demo = DemoConverter.joint_absolute_to_ee_delta(demo)
    elif not joint:
        demo = DemoConverter.joint_to_ee(demo)
    elif not absolute:
        demo = DemoConverter.absolute_to_delta(demo)

    env.reset(seed=demo.seed)

    # Replay the demo
    for timestep in demo.timesteps:
        # Using joint positions as action does not reproduce the same trajectory
        # since the simulation is controlled using PID controllers.
        action = timestep.executed_action
        obs, reward, termination, truncation, info = env.step(action)
        request.append(action)
        actual.append(env.robot.qpos_actuated)
        # for key, val in timestep.observation.items():
        #     assert np.allclose(val, obs[key], atol=1e-3), f"Key: {key}"
        if render:
            env.render()

    # Update the plots
    request = np.array(request).T
    expected = np.array(expected).T
    actual = np.array(actual).T
    fig, axs = init_subplots(len(env.action_space.sample()))
    amplitude = abs(actual).max()
    update_plots(
        axs,
        request,
        expected,
        actual,
        ylim=(-amplitude * 1.1, amplitude * 1.1),
    )
    plt.show()
