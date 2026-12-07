"""Render the single-arm Panda 'external' (right-shoulder) camera to a PNG.

Confirms the shoulder-relative external mount frames robot + workspace.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import mujoco
from PIL import Image

from roboeval.action_modes import JointPositionActionMode
from roboeval.robots.configs.panda import SinglePanda
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.utils.observation_config import ObservationConfig

REPO = Path(__file__).resolve().parents[2]
TASK = REPO / "roboeval/envs/task_library/blocks/FiveColorCubeTowerTask.py"
OUT = REPO / "tools/oracle/reports"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    spec = importlib.util.spec_from_file_location("_render_tower", TASK)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_render_tower"] = mod
    spec.loader.exec_module(mod)
    cls = mod.FiveColorCubeTowerTask

    obs = ObservationConfig(cameras=[], proprioception=False, privileged_information=False)
    e = cls(
        action_mode=JointPositionActionMode(floating_base=False, absolute=True, block_until_reached=False),
        observation_config=obs,
        render_mode="rgb_array",
        start_seed=0,
        robot_cls=SinglePanda,
    )
    e.reset()
    try:
        e.settle_environment(max_steps=200, strict=False)
    except Exception:
        pass

    model, data = e._mojo.model, e._mojo.data
    mujoco.mj_forward(model, data)

    W, H = 960, 720
    renderer = mujoco.Renderer(model, height=H, width=W)
    for cam_name in ["external", "left_side", "right_side", "front", "top", "left_wrist"]:
        # resolve camera id by name (manual cams are added under their config name)
        cam_id = -1
        for i in range(model.ncam):
            if model.camera(i).name == cam_name or model.camera(i).name.endswith("/" + cam_name):
                cam_id = i
                break
        if cam_id < 0:
            print(f"  [skip] camera '{cam_name}' not found in model")
            continue
        renderer.update_scene(data, camera=cam_id)
        rgb = renderer.render()
        path = OUT / f"single_panda_{cam_name}.png"
        Image.fromarray(rgb).save(path)
        print(f"  wrote {path}  (cam_id={cam_id}, name='{model.camera(cam_id).name}')")

    print("\nAll camera names in model:")
    for i in range(model.ncam):
        print(f"  [{i}] {model.camera(i).name}")
    e.close()


if __name__ == "__main__":
    main()
