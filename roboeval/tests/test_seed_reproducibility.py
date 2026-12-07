"""G-ζ (reproducible seeding) — determinism regression test.

Several samplers historically drew from the PROCESS-GLOBAL ``np.random``
stream or, worse, created a FRESH UNSEEDED ``np.random.default_rng()`` per
reset — so two runs at the same ``start_seed`` produced different scenes
(fresh entropy every process). G-ζ seeds every per-task generator from the
env's per-reset seed (``self.seed``) and threads an optional ``rng`` kwarg
through the shared sampling utilities.

This test pins the contract empirically:

  * SAME ``start_seed``  → post-reset physics state is BYTE-IDENTICAL.
  * DIFFERENT ``start_seed`` → post-reset physics state DIFFERS.

It exercises ``ColorGradientLineAlignment`` — one of the three generated
tasks whose ``_on_reset()`` was switched from the unseeded
``np.random.default_rng()`` to the seeded ``np.random.default_rng(self.seed)``.
That task's randomized rejection-sampled cube placement is precisely the
draw that used to desync, so a green result here proves the fix end-to-end.

The three fixed generated tasks have NO import header of their own (the
pipeline prepends a canonical import block before exec), so this module
reconstructs that header and exec's the task source into a synthetic module
— the same way the generation pipeline loads it.
"""
from __future__ import annotations

import inspect
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from roboeval.action_modes import JointPositionActionMode
from roboeval.robots.configs.panda import SinglePanda
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.utils.observation_config import ObservationConfig

# Repo root (…/roboeval/tests/this_file -> parents[2]).
_ROOT = Path(__file__).resolve().parents[2]
_TASK_PATH = (
    _ROOT / "roboeval/envs/generated_tasks/ColorGradientLineAlignment.py"
)

# Canonical import header the generation pipeline ALWAYS prepends to task
# source before exec (mirrors e.g. hexagoncubearrangementtask.py lines 4-21).
# The three G-ζ-fixed task files omit it, relying on this injected context.
_STD_IMPORTS = """\
from __future__ import annotations
from abc import ABC
import numpy as np
from typing import Dict
import re
from mojo.elements import Body, Geom
from mojo.elements.consts import GeomType
import string
from pyquaternion import Quaternion
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH, HandSide
from roboeval.envs.props.items import ColoredCube, GoalPatch
from roboeval.envs.props.tables import Table
from roboeval.utils.env_utils import get_random_points_on_plane
from roboeval.utils.metric_rollout import MetricRolloutEval
from roboeval.utils.physics_utils import distance
from roboeval.utils.cube_factory import ensure_cubes
from roboeval.envs.props.semantic_cube import SemanticCube
"""


def _load_task_class():
    """Exec the headerless generated task with the canonical import block."""
    src = _TASK_PATH.read_text()
    mod_name = "_seed_repro_color_gradient_line"
    module = types.ModuleType(mod_name)
    module.__dict__["__name__"] = mod_name
    sys.modules[mod_name] = module
    code = compile(_STD_IMPORTS + src, str(_TASK_PATH), "exec")
    exec(code, module.__dict__)  # noqa: S102 — trusted in-repo task source

    classes = [
        obj
        for _, obj in inspect.getmembers(module, inspect.isclass)
        if issubclass(obj, RoboEvalEnv)
        and obj is not RoboEvalEnv
        and obj.__module__ == mod_name
    ]
    assert classes, "no RoboEvalEnv subclass found in task module"
    return classes[0]


def _build_and_reset(cls, start_seed: int):
    """Construct a FRESH env at ``start_seed`` and reset it once.

    A fresh env is required per measurement: ``reset()`` consumes the queued
    seed then rolls a new ``_next_seed`` from the global stream, so calling
    reset twice on one env intentionally yields two different scenes. Two
    separate envs at the same ``start_seed`` are the reproducibility unit.
    """
    obs = ObservationConfig(
        cameras=[], proprioception=False, privileged_information=False
    )
    env = cls(
        action_mode=JointPositionActionMode(
            floating_base=False, absolute=True, block_until_reached=False
        ),
        observation_config=obs,
        render_mode="rgb_array",
        start_seed=start_seed,
        robot_cls=SinglePanda,
    )
    env.reset()
    return env


def _qpos_after_reset(cls, start_seed: int) -> np.ndarray:
    env = _build_and_reset(cls, start_seed)
    try:
        return env._mojo.physics.data.qpos.copy()
    finally:
        try:
            env.close()
        except Exception:
            pass


@pytest.fixture(scope="module")
def _task_cls():
    return _load_task_class()


def test_same_seed_is_byte_identical(_task_cls):
    """Two envs built at the same start_seed reset to identical physics."""
    q_a = _qpos_after_reset(_task_cls, 123)
    q_b = _qpos_after_reset(_task_cls, 123)
    assert q_a.shape == q_b.shape
    # Byte-identical: exact equality, not approximate — reproducibility means
    # the random draw consumed the same seeded stream both runs.
    assert np.array_equal(q_a, q_b), (
        "post-reset qpos differs at the SAME start_seed — placement is not "
        "reproducible (unseeded generator regression)"
    )


def test_different_seed_changes_scene(_task_cls):
    """A different start_seed must produce a different scene (sampler runs)."""
    q_a = _qpos_after_reset(_task_cls, 123)
    q_c = _qpos_after_reset(_task_cls, 999)
    assert q_a.shape == q_c.shape
    assert not np.array_equal(q_a, q_c), (
        "post-reset qpos identical across DIFFERENT seeds — randomization is "
        "not seed-sensitive (sampler may be ignoring the env seed)"
    )


def test_shared_utilities_accept_rng_kwarg():
    """env_utils / spawn_boundary expose a back-compatible optional rng kwarg.

    Passing a seeded Generator must be reproducible; omitting it preserves
    the legacy global-stream behavior (kwarg defaults to None).
    """
    from roboeval.utils import env_utils

    sig_sites = inspect.signature(env_utils.get_random_sites)
    assert "rng" in sig_sites.parameters
    assert sig_sites.parameters["rng"].default is None

    sig_plane = inspect.signature(env_utils.get_random_points_on_plane)
    assert "rng" in sig_plane.parameters
    assert sig_plane.parameters["rng"].default is None

    from roboeval.utils.spawn_boundary import BoundaryObject

    sig_bound = inspect.signature(BoundaryObject._get_position_within_boundary)
    assert "rng" in sig_bound.parameters
    assert sig_bound.parameters["rng"].default is None

    # Seeded rng → reproducible plane points; same seed, identical output.
    pts_a = env_utils.get_random_points_on_plane(
        amount=3,
        origin=np.zeros(3),
        extents=np.array([0.2, 0.2]),
        spacing=0.05,
        rng=np.random.default_rng(7),
    )
    pts_b = env_utils.get_random_points_on_plane(
        amount=3,
        origin=np.zeros(3),
        extents=np.array([0.2, 0.2]),
        spacing=0.05,
        rng=np.random.default_rng(7),
    )
    assert all(np.array_equal(a, b) for a, b in zip(pts_a, pts_b))

    # Omitting rng must still work (back-compat global path).
    pts_legacy = env_utils.get_random_points_on_plane(
        amount=3,
        origin=np.zeros(3),
        extents=np.array([0.2, 0.2]),
        spacing=0.05,
    )
    assert len(pts_legacy) == 3
