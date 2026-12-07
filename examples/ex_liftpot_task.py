import glfw

from roboeval.action_modes import TorqueActionMode
from roboeval.envs.lift_pot import LiftPot
from roboeval.utils.observation_config import ObservationConfig, CameraConfig


def should_close(env) -> bool:
    if env.mujoco_renderer.viewer is not None:
        return glfw.window_should_close(env.mujoco_renderer.viewer.window)
    return False


def main() -> int:
    env = LiftPot(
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
    )

    _ = env.reset()
    while not should_close(env):
        _, _, _, _, _ = env.step(env.action_space.sample())
        env.render()

    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
