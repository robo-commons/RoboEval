#!/usr/bin/env python3

from roboeval.action_modes import JointPositionActionMode
from roboeval.envs.kitchen import KitchenEnv

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.robots.configs.panda import BimanualPanda



import rich_click as click
from click_prompt import choice_option


robot_cls_from_string = {

    "default": RoboEvalEnv.DEFAULT_ROBOT,
    "bimanual_panda": BimanualPanda,
}


@click.command()
@choice_option("--robot-name", type=click.Choice(robot_cls_from_string.keys()))
def cli(robot_name):
    env = KitchenEnv(
        action_mode=JointPositionActionMode(floating_base=True),        
        render_mode="human",
        robot_cls=robot_cls_from_string[robot_name],
    )

    _ = env.reset()
    for _ in range(10000):
        # _, _, _, _, _ = env.step(env.action_space.sample())
        env.render()

    env.close()


if __name__ == "__main__":
    cli()