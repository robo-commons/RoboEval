"""F2-setpose (#438) — Prop.set_pose must not desync the process-global RNG.

``Prop.set_pose`` is on the hot path of nearly every task. It historically
drew jitter offsets via ``np.random.uniform(-bounds, bounds)`` on the
PROCESS-GLOBAL ``np.random`` stream EVEN WHEN the bounds were zero (the
default for ``settle=False`` chained placement). Two problems:

  * It consumed the global stream on every no-jitter placement — desyncing
    the seeded ``self._env.np_random`` and the env's ``_next_seed`` advance
    (``roboeval_env.py`` rolls ``_next_seed`` from the same global stream),
    so two runs at one ``start_seed`` diverged.
  * Even with nonzero bounds it drew from the global stream, not the
    per-reset seeded generator, so the jitter itself wasn't reproducible.

The fix routes every jitter draw through ``self._env.np_random`` when an
env back-reference is present, and SKIPS the draw entirely (offset = zeros)
when the bounds are zero — consuming NO randomness from any stream.

This module pins all three contracts:

  (a) Same fresh-seeded generator + nonzero bounds → identical offsets.
  (b) Zero bounds → the GLOBAL ``np.random`` state is byte-unchanged across
      the call (proves no global consumption on the hot path).
  (c) Two fresh envs at the same ``start_seed`` that apply NONZERO jitter to
      a real prop produce byte-identical qpos (end-to-end reproducibility).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from roboeval.action_modes import JointPositionActionMode
from roboeval.envs.props.prop import Prop
from roboeval.robots.configs.panda import SinglePanda
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.utils.observation_config import ObservationConfig

_ROOT = Path(__file__).resolve().parents[2]
_TASK_PATH = (
    _ROOT / "roboeval/envs/task_library/blocks/FiveColorCubeTowerTask.py"
)


# ---------------------------------------------------------------------------
# Lightweight stubs for the pure-logic tests (a) + (b). They exercise the RNG
# routing in ``Prop.set_pose`` WITHOUT loading a MuJoCo model: the method only
# touches ``self._env``, ``self.body`` and ``self._mojo`` once the offsets are
# computed, so cheap recorders suffice.
# ---------------------------------------------------------------------------
class _StubBody:
    def __init__(self):
        self.position = None
        self.quaternion = None

    def set_position(self, pos, *_args, **_kwargs):
        self.position = np.asarray(pos, dtype=float).copy()

    def set_quaternion(self, quat, *_args, **_kwargs):
        self.quaternion = np.asarray(quat, dtype=float).copy()

    def get_position(self):
        return self.position if self.position is not None else np.zeros(3)


class _StubPhysics:
    def forward(self):  # mj_forward no-op for the stub scene
        pass


class _StubMojo:
    def __init__(self):
        self.physics = _StubPhysics()


class _StubEnv:
    def __init__(self, rng):
        self.np_random = rng


class _StubProp(Prop):
    """Concrete Prop whose construction is bypassed — we set attributes by
    hand and call the real ``set_pose`` to test only its RNG routing."""

    @property
    def _model_path(self):  # never loaded; abstract-method satisfier
        raise NotImplementedError

    def __init__(self, env):  # noqa: D401 — deliberately skips Prop.__init__
        self._env = env
        self.body = _StubBody()
        self._mojo = _StubMojo()


def _make_prop(rng):
    return _StubProp(_StubEnv(rng))


# ---------------------------------------------------------------------------
# (a) Same fresh-seeded generator + nonzero bounds → identical offsets.
# ---------------------------------------------------------------------------
def test_same_seed_nonzero_bounds_identical_offset():
    position = np.array([0.1, 0.2, 0.3])
    pbounds = np.array([0.05, 0.05, 0.0])
    rbounds = np.array([0.1, 0.0, 0.2])

    prop_a = _make_prop(np.random.default_rng(7))
    prop_a.set_pose(
        position=position,
        position_bounds=pbounds,
        rotation_bounds=rbounds,
    )

    prop_b = _make_prop(np.random.default_rng(7))
    prop_b.set_pose(
        position=position,
        position_bounds=pbounds,
        rotation_bounds=rbounds,
    )

    assert prop_a.body.position is not None
    assert np.array_equal(prop_a.body.position, prop_b.body.position), (
        "two set_pose calls with the SAME fresh-seeded generator + nonzero "
        "position_bounds produced different positions — jitter is not routed "
        "through the seeded generator"
    )
    assert np.array_equal(prop_a.body.quaternion, prop_b.body.quaternion), (
        "rotation jitter not reproducible across same-seeded generators"
    )

    # And the jitter actually moved the position off the requested center —
    # proving a draw happened (the test isn't vacuously comparing zeros).
    assert not np.array_equal(prop_a.body.position, position), (
        "nonzero position_bounds produced no offset — no draw occurred"
    )


# ---------------------------------------------------------------------------
# (b) Zero bounds → the GLOBAL np.random state is byte-unchanged.
# ---------------------------------------------------------------------------
def _global_state_tuple(state):
    # np.random.get_state() returns (str, ndarray, int, int, float).
    kind, keys, pos, has_gauss, cached = state
    return (kind, keys.copy(), pos, has_gauss, cached)


def _global_states_equal(s_before, s_after) -> bool:
    return (
        s_before[0] == s_after[0]
        and np.array_equal(s_before[1], s_after[1])
        and s_before[2] == s_after[2]
        and s_before[3] == s_after[3]
        and s_before[4] == s_after[4]
    )


def test_zero_bounds_leaves_global_rng_untouched():
    # An env-bound prop: even so, with zero bounds NO stream is drawn from.
    prop = _make_prop(np.random.default_rng(7))

    np.random.seed(12345)
    before = _global_state_tuple(np.random.get_state())
    prop.set_pose(
        position=np.array([0.5, 0.5, 0.1]),
        position_bounds=np.zeros(3),
        rotation_bounds=np.zeros(3),
    )
    after = _global_state_tuple(np.random.get_state())

    assert _global_states_equal(before, after), (
        "set_pose with ZERO bounds advanced the global np.random state — "
        "the no-op draw still consumed the process-global stream (#438)"
    )
    # Zero bounds → pose equals the requested target exactly (no offset).
    assert np.array_equal(prop.body.position, np.array([0.5, 0.5, 0.1]))


def test_zero_bounds_untouched_even_without_env():
    # No env back-reference at all: the global stream must STILL be untouched
    # at zero bounds, because the draw is skipped entirely (not redirected).
    prop = _StubProp(env=None)
    prop._env = None

    np.random.seed(777)
    before = _global_state_tuple(np.random.get_state())
    prop.set_pose(
        position=np.array([0.2, 0.0, 0.1]),
        position_bounds=np.zeros(3),
        rotation_bounds=np.zeros(3),
    )
    after = _global_state_tuple(np.random.get_state())

    assert _global_states_equal(before, after), (
        "zero-bounds set_pose consumed the global stream when _env is None"
    )


# ---------------------------------------------------------------------------
# (c) End-to-end: two fresh envs at the same start_seed applying NONZERO
#     jitter to a real prop produce byte-identical qpos.
# ---------------------------------------------------------------------------
def _load_task_cls():
    spec = importlib.util.spec_from_file_location(
        "_setpose_five_color_cube_tower", _TASK_PATH
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    cls = getattr(module, "FiveColorCubeTowerTask")
    assert issubclass(cls, RoboEvalEnv)
    return cls


def _build_and_reset(cls, start_seed: int):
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


@pytest.fixture(scope="module")
def _task_cls():
    return _load_task_cls()


def _qpos_after_jitter(cls, start_seed: int) -> np.ndarray:
    """Reset a fresh env, then jitter every cube via the seeded generator.

    FiveColorCubeTowerTask's own ``_on_reset`` uses ``settle=False`` chained
    placement (zero bounds), so it does not itself exercise jitter — we apply
    a NONZERO-bounds ``set_pose`` to each real cube here. Because each cube was
    constructed with ``env=self``, its ``set_pose`` jitter is drawn from the
    env's per-reset ``np_random``, which is seeded from ``start_seed``. Two
    fresh envs at the same seed must therefore land byte-identical qpos.
    """
    env = _build_and_reset(cls, start_seed)
    try:
        pbounds = np.array([0.03, 0.03, 0.0])
        rbounds = np.array([0.0, 0.0, 0.15])
        for cube in env.cubes:
            base = np.asarray(cube.body.get_position(), dtype=float).copy()
            cube.set_pose(
                position=base,
                position_bounds=pbounds,
                rotation_bounds=rbounds,
            )
        return env._mojo.physics.data.qpos.copy()
    finally:
        try:
            env.close()
        except Exception:
            pass


def test_same_seed_jitter_byte_identical_qpos(_task_cls):
    q_a = _qpos_after_jitter(_task_cls, 123)
    q_b = _qpos_after_jitter(_task_cls, 123)
    assert q_a.shape == q_b.shape
    assert np.array_equal(q_a, q_b), (
        "post-jitter qpos differs at the SAME start_seed — set_pose jitter is "
        "not reproducible (it is not routed through the seeded env generator)"
    )


def test_jitter_actually_moved_qpos(_task_cls):
    """Guard against a vacuous (c): the nonzero jitter must change qpos vs the
    pre-jitter scene, so the byte-identity above is meaningful."""
    env = _build_and_reset(_task_cls, 123)
    try:
        before = env._mojo.physics.data.qpos.copy()
        pbounds = np.array([0.03, 0.03, 0.0])
        for cube in env.cubes:
            base = np.asarray(cube.body.get_position(), dtype=float).copy()
            cube.set_pose(position=base, position_bounds=pbounds)
        after = env._mojo.physics.data.qpos.copy()
        assert not np.array_equal(before, after), (
            "nonzero jitter did not move qpos — test (c) would be vacuous"
        )
    finally:
        try:
            env.close()
        except Exception:
            pass
