"""G-δ — MuJoCo full-integration keyframe round-trip determinism test.

Proves the reproducibility claim behind ``roboeval.utils.keyframe``:

  1. BIT-EXACT RESTORE — capture a settled scene, perturb it with many
     physics steps, restore: qpos / qvel come back byte-identical.
  2. DETERMINISTIC CONTINUED ROLLOUT — capture S0, step N → S1; restore
     S0, step the SAME N → S1b; assert S1b == S1 byte-for-byte. This is
     the property a plain MJCF ``<key>`` CANNOT provide (it omits
     ``qacc_warmstart``); ``mjSTATE_INTEGRATION`` does.
  3. SAVE / LOAD — round-trips through a ``.npy`` file unchanged.

Uses ``FiveColorCubeTowerTask`` — the lightest directly-importable
``RoboEvalEnv`` task in ``roboeval/envs/task_library/blocks`` (5 cubes +
table, no articulation), instantiated via the snapshot-harness pattern.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from roboeval.action_modes import JointPositionActionMode
from roboeval.robots.configs.panda import SinglePanda
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.utils.keyframe import (
    capture_integration_state,
    load_keyframe,
    restore_integration_state,
    save_keyframe,
)
from roboeval.utils.observation_config import ObservationConfig

_ROOT = Path(__file__).resolve().parents[2]
_TASK_PATH = (
    _ROOT
    / "roboeval/envs/task_library/blocks/FiveColorCubeTowerTask.py"
)


def _load_task_cls():
    spec = importlib.util.spec_from_file_location(
        "_kf_five_color_cube_tower", _TASK_PATH
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    cls = getattr(module, "FiveColorCubeTowerTask")
    assert issubclass(cls, RoboEvalEnv)
    return cls


@pytest.fixture(scope="module")
def env():
    cls = _load_task_cls()
    obs = ObservationConfig(
        cameras=[], proprioception=False, privileged_information=False
    )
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
    # Settle so the captured scene is genuinely at rest (the use-case: a
    # persisted SETTLED goal scene). Best-effort — convergence isn't the
    # property under test here.
    try:
        e.settle_environment(max_steps=200, strict=False)
    except Exception:
        pass
    yield e
    try:
        e.close()
    except Exception:
        pass


def _physics(env):
    return env._mojo.physics


def _step(env, n):
    p = _physics(env)
    for _ in range(n):
        p.step()


def test_restore_is_bit_exact(env):
    """Capture → perturb → restore returns byte-identical qpos & qvel."""
    p = _physics(env)
    s0 = capture_integration_state(_physics(env))
    qpos0 = p.data.qpos.copy()
    qvel0 = p.data.qvel.copy()

    # Perturb hard so a non-exact restore would be obvious.
    _step(env, 200)
    assert not np.array_equal(p.data.qpos, qpos0), (
        "200 steps did not move qpos — scene is frozen, test is vacuous"
    )

    restore_integration_state(_physics(env), s0)
    assert np.array_equal(p.data.qpos, qpos0), (
        "restored qpos is NOT byte-identical to the captured scene"
    )
    assert np.array_equal(p.data.qvel, qvel0), (
        "restored qvel is NOT byte-identical to the captured scene"
    )


def test_continued_rollout_is_deterministic(env):
    """Restored keyframe → identical N-step rollout (warm-start proof).

    This is the property a plain MJCF <key> cannot give: same start state
    AND same warm-start ⇒ byte-identical continued physics.
    """
    p = _physics(env)
    n = 75

    s0 = capture_integration_state(_physics(env))
    _step(env, n)
    s1 = capture_integration_state(_physics(env))

    # Roll back to S0 and replay the EXACT same number of steps.
    restore_integration_state(_physics(env), s0)
    _step(env, n)
    s1b = capture_integration_state(_physics(env))

    assert np.array_equal(s1b, s1), (
        "continued rollout from a restored keyframe diverged — "
        "warm-start (qacc_warmstart) was not restored bit-exactly"
    )
    # And leave the env back at S0 for any later test.
    restore_integration_state(_physics(env), s0)


def test_save_load_roundtrip(env, tmp_path):
    """save_keyframe / load_keyframe preserve the state vector exactly."""
    s0 = capture_integration_state(_physics(env))
    path = tmp_path / "goal.npy"
    save_keyframe(str(path), s0)
    loaded = load_keyframe(str(path))

    assert loaded.shape == s0.shape
    assert loaded.dtype == np.float64
    assert np.array_equal(loaded, s0), "loaded keyframe differs from saved"

    # And a loaded keyframe restores bit-exactly too (end-to-end persist).
    p = _physics(env)
    qpos0 = p.data.qpos.copy()
    _step(env, 50)
    restore_integration_state(_physics(env), loaded)
    assert np.array_equal(p.data.qpos, qpos0), (
        "restore from a file-loaded keyframe is not bit-exact"
    )
