"""Measure the single-arm Panda link world poses after reset.

Purpose: find exactly where the 'shoulder' of the single Panda arm sits in world
coords so the external camera can be mounted relationally to a shoulder JOINT
(not the base link0). Run from repo root.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import mujoco

from roboeval.action_modes import JointPositionActionMode
from roboeval.robots.configs.panda import SinglePanda
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.utils.observation_config import ObservationConfig

REPO = Path(__file__).resolve().parents[2]
TASK_PATH = REPO / "roboeval/envs/task_library/blocks/FiveColorCubeTowerTask.py"


def load_task_cls():
    spec = importlib.util.spec_from_file_location("_measure_tower", TASK_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    cls = getattr(module, "FiveColorCubeTowerTask")
    assert issubclass(cls, RoboEvalEnv)
    return cls


def main():
    cls = load_task_cls()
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

    model = e._mojo.model
    data = e._mojo.data
    mujoco.mj_forward(model, data)

    np.set_printoptions(precision=4, suppress=True)
    print("=== ALL bodies containing 'nohand_left' or 'link' (single arm) ===")
    rows = []
    for bid in range(model.nbody):
        name = model.body(bid).name
        if not name:
            continue
        low = name.lower()
        if "nohand_left" in low or low.endswith("/link0") or "wrist" in low:
            pos = np.array(data.xpos[bid])
            mat = np.array(data.xmat[bid]).reshape(3, 3)
            # camera-relevant: each column of mat is a world axis of the body frame
            rows.append((bid, name, pos, mat))

    for bid, name, pos, mat in rows:
        print(f"\n[{bid:3d}] {name}")
        print(f"      world pos = {pos}")
        print(f"      world rot (cols = body x,y,z in world):\n{mat}")

    # Quick anchors
    def find(substr):
        for bid in range(model.nbody):
            if substr in model.body(bid).name:
                return bid, np.array(data.xpos[bid]), np.array(data.xmat[bid]).reshape(3, 3)
        return None

    print("\n=== KEY ANCHORS ===")
    for key in ["nohand_left/link0", "nohand_left/link1", "nohand_left/link2",
                "nohand_left/link3", "nohand_left/link7", "left_wrist_link"]:
        r = find(key)
        if r:
            bid, pos, mat = r
            print(f"{key:30s} pos={pos}")

    # workspace / table reference
    print("\n=== SCENE REFERENCE BODIES ===")
    for bid in range(model.nbody):
        nm = model.body(bid).name
        if any(k in nm.lower() for k in ["table", "cube", "block"]):
            print(f"  [{bid:3d}] {nm:40s} pos={np.array(data.xpos[bid])}")

    e.close()


if __name__ == "__main__":
    main()
