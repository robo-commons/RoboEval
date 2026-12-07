# Entry point that ties the symbolic planner to the cuRobo API executor
from roboeval.envs.manipulation import StackTwoBlocks
from roboeval.action_modes import JointPositionActionMode
from roboeval.robots.configs.panda import SinglePanda
from roboeval.utils.observation_config import ObservationConfig, CameraConfig

from task_planning.solver import parse_pddl_like, plan
from task_planning.api import CuRoboContext, Pick, Place

# Video
from moviepy.editor import VideoClip
import numpy as np


def make_env():
    env = StackTwoBlocks(
        action_mode=JointPositionActionMode(floating_base=True, absolute=True, floating_dofs=[]),
        render_mode=None,
        robot_cls=SinglePanda,
        observation_config=ObservationConfig(
            cameras=[
                CameraConfig(
                    name="external",
                    rgb=True,
                    depth=False,
                    resolution=(480, 480),
                    # pos=np.array([0.0, 10.0, 10.0]).tolist(),
                )
            ],
        ),
    )
    env.reset()
    return env


def execute(env, plan_seq):
    ctx = CuRoboContext(env)
    # settle and record a few frames
    for _ in range(10):
        q = np.zeros(env._robot.qpos_actuated.shape[0])
        ctx.step(q)

    for name, params in plan_seq:
        print('Execute:', name, params)
        if name == 'pick':
            _, obj = params
            obj_map = {'b1': 'b1', 'b2': 'b2'}
            if not Pick(ctx, obj_map[obj]):
                raise RuntimeError('Pick failed')
        elif name == 'place-on':
            _, src, tgt = params
            success = False
            # More feasible ladder: moderate preheight, slightly larger final clearance
            for pre_h, final_h in [(0.25, 0.03), (0.28, 0.035), (0.22, 0.04)]:
                if Place(ctx, src, tgt, pre_h=pre_h, final_h=final_h):
                    success = True
                    break
            if not success:
                raise RuntimeError('Place failed')
        else:
            raise NotImplementedError(name)
    return ctx


def write_video(ctx: CuRoboContext, path: str = "tamp_result.mp4", fps: int = 60):
    if not ctx.frames:
        print("No frames recorded; skipping video.")
        return
    frames = np.moveaxis(np.array(ctx.frames), 1, -1)
    clip = VideoClip(lambda t: frames[int(min(len(frames) - 1, t * fps))], duration=len(frames) / fps)
    clip.write_videofile(path, fps=fps, codec="libx264")


def main():
    objects, init, goal = parse_pddl_like()
    plan_seq = plan(init, goal)
    print('Symbolic plan:', plan_seq)

    env = make_env()
    ctx = execute(env, plan_seq)
    write_video(ctx, path="tamp_result.mp4", fps=30)


if __name__ == '__main__':
    main()
