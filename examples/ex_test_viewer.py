import argparse
import glfw

import numpy as np

import roboeval.envs as envs_module
from roboeval.action_modes import TorqueActionMode
from roboeval.utils.observation_config import ObservationConfig, CameraConfig
from roboeval.utils.shared import find_class_in_module


def should_close(env) -> bool:
    if env.mujoco_renderer.viewer is not None:
        return glfw.window_should_close(env.mujoco_renderer.viewer.window)
    return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--env",
        type=str,
        default="BreadInToaster",
        help="The environment to be used for this example",
    )

    np.random.seed(42)

    args = parser.parse_args()
    env_cls = find_class_in_module(envs_module, args.env)

    env = env_cls(
        action_mode=TorqueActionMode(floating_base=True),
        observation_config=ObservationConfig(
            cameras=[
                CameraConfig(
                    name="head",
                    rgb=True,
                    depth=False,
                    resolution=(128, 128),
                )
            ],
        ),
        render_mode="human",
        num_toast=4,
    )

    _ = env.reset()
    while not should_close(env):
        _, _, _, _, _ = env.step(env.action_space.sample())
        env.render()

    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
