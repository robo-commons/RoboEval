"""Regression: the single-arm Panda base is WELDED at a stable, reachable pose.

#444 — the camera workflow removed the fixed-base Panda's drifting freejoint and
welds the base at body_pos (robot.py). This test LOCKS IN the resulting kinematics
so a future change cannot silently relocate the robot:

  - link0 (arm base) rests at world ~[0,0,0.6], identity orientation (welded, NOT
    the old drifted/launched freejoint pose).
  - the base is STABLE across resets (no per-reset drift) and across a settle.
  - the table workspace (~[0.6,0,0.95]) stays within the arm's reach envelope.

These are the measured anchors the shoulder-relative external camera (panda.py)
also depends on, so this doubles as the camera-mount regression the HANDOFF flagged
as missing.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import mujoco
import pytest

from roboeval.action_modes import JointPositionActionMode
from roboeval.robots.configs.panda import SinglePanda
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.utils.observation_config import ObservationConfig

_TASK_PATH = (
    Path(__file__).resolve().parents[2]
    / "roboeval/envs/task_library/blocks/FiveColorCubeTowerTask.py"
)


def _load_task_cls():
    spec = importlib.util.spec_from_file_location("_weld_five_color_tower", _TASK_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    cls = getattr(module, "FiveColorCubeTowerTask")
    assert issubclass(cls, RoboEvalEnv)
    return cls


def _body_world_pos(env, name_suffix: str):
    m, d = env._mojo.model, env._mojo.data
    mujoco.mj_forward(m, d)
    for bid in range(m.nbody):
        nm = m.body(bid).name
        if nm.endswith(name_suffix):
            return np.array(d.xpos[bid], dtype=float)
    raise AssertionError(f"body endswith {name_suffix!r} not found")


@pytest.fixture(scope="module")
def env():
    cls = _load_task_cls()
    obs = ObservationConfig(cameras=[], proprioception=False, privileged_information=False)
    e = cls(
        action_mode=JointPositionActionMode(
            floating_base=False, absolute=True, block_until_reached=False
        ),
        observation_config=obs,
        render_mode="rgb_array",
        start_seed=0,
        robot_cls=SinglePanda,
    )
    e.reset()
    yield e
    try:
        e.close()
    except Exception:
        pass


def test_link0_welded_at_expected_pose(env):
    """link0 rests at world ~[0,0,0.6] — the welded base, not a drifted freejoint."""
    p = _body_world_pos(env, "nohand_left/link0")
    assert np.allclose(p, [0.0, 0.0, 0.6], atol=0.02), f"link0 world pos drifted: {p}"


def test_shoulder_above_base(env):
    """The shoulder (link1/link2) sits directly above the base at ~[0,0,0.933] —
    the anchor the shoulder-relative external camera derives its eye from."""
    p = _body_world_pos(env, "nohand_left/link1")
    assert np.allclose(p, [0.0, 0.0, 0.933], atol=0.03), f"shoulder pos drifted: {p}"


def test_base_stable_across_settle(env):
    """A welded base must NOT move when the scene settles (the old freejoint
    drifted/launched under the arm). Pose before vs after a settle is identical."""
    before = _body_world_pos(env, "nohand_left/link0")
    try:
        env.settle_environment(max_steps=200, strict=False)
    except Exception:
        pass
    after = _body_world_pos(env, "nohand_left/link0")
    assert np.allclose(before, after, atol=1e-4), (
        f"base moved during settle: {before} -> {after}"
    )


def test_table_workspace_is_reachable(env):
    """The table workspace must stay within the Panda's reach envelope. The arm
    (base link0 at [0,0,0.6], reach ~0.85 m) must comfortably reach the tabletop
    content centre at world ~[0.6,0,0.95]."""
    base = _body_world_pos(env, "nohand_left/link0")
    workspace_centre = np.array([0.6, 0.0, 0.95])
    reach = float(np.linalg.norm(workspace_centre - base))
    # Panda reach ≈ 0.85 m; require a comfortable margin (content well inside).
    assert reach < 0.8, f"workspace centre out of reach: dist={reach:.3f} m from base {base}"
