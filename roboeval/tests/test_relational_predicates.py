"""Frame-aware relational predicates (#393).

Complex arrangement tasks need MEASURED directional relations that share the
SAME frame convention as place_beside (so "left" means the same whether you
place or verify). These guards prove the env-level directional predicates
(is_left_of / is_right_of / is_in_front_of / is_behind / is_between /
is_aligned) and the pairwise prop predicates (is_above / is_under / is_near)
read geometry correctly for arbitrary assets — and agree with the
_resolve_direction frame used by placement.

Requires a live MuJoCo build:
    ROBOEVAL_REPO_ROOT=/path/to/RoboEval \
    PYTHONPATH=thirdparty/SimGen python -m pytest \
    roboeval/tests/test_relational_predicates.py -q
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gensim")
pytest.importorskip("mujoco")


def _env_with_cubes():
    """Scratch env + three ColoredCubes we can pose freely."""
    from gensim.idioms.probe_runner import _build_scratch_env
    from roboeval.envs.props.items import ColoredCube

    env = _build_scratch_env(ColoredCube)
    a = env.probe_asset
    b = ColoredCube(env._mojo, env=env)
    c = ColoredCube(env._mojo, env=env)
    return env, a, b, c


def _place(prop, x, y, z):
    prop.set_pose(position=np.array([float(x), float(y), float(z)]))


# ── directional predicates agree with the placement frame ──────────────────


def test_left_right_match_resolve_direction_frame(env_pair=None):
    env, a, b, _c = _env_with_cubes()
    z = float(env.table.surface_z) + 0.02
    # Offset a from b purely along the measured "left" direction.
    left = np.asarray(env._resolve_direction("left"), dtype=float)
    bx, by = 0.5, 0.0
    _place(b, bx, by, z)
    _place(a, bx + 0.15 * left[0], by + 0.15 * left[1], z)
    env._mojo.physics.forward()
    assert env.is_left_of(a, b) is True
    assert env.is_right_of(a, b) is False
    # symmetry: b is to the right of a
    assert env.is_right_of(b, a) is True


def test_front_behind_match_frame():
    env, a, b, _c = _env_with_cubes()
    z = float(env.table.surface_z) + 0.02
    front = np.asarray(env._resolve_direction("front"), dtype=float)
    _place(b, 0.5, 0.0, z)
    _place(a, 0.5 + 0.15 * front[0], 0.0 + 0.15 * front[1], z)
    env._mojo.physics.forward()
    assert env.is_in_front_of(a, b) is True
    assert env.is_behind(a, b) is False
    assert env.is_behind(b, a) is True


# ── between + aligned ──────────────────────────────────────────────────────


def test_between_and_aligned():
    env, a, b, c = _env_with_cubes()
    z = float(env.table.surface_z) + 0.02
    # a and c flank b along +Y; b sits between them and all three are collinear.
    _place(a, 0.5, -0.20, z)
    _place(b, 0.5, 0.00, z)
    _place(c, 0.5, 0.20, z)
    env._mojo.physics.forward()
    assert env.is_between(b, a, c) is True
    assert env.is_between(a, b, c) is False        # a is an endpoint, not between
    assert env.is_aligned([a, b, c], axis="left") is True
    # break alignment: shove c off the line
    _place(c, 0.65, 0.20, z)
    env._mojo.physics.forward()
    assert env.is_aligned([a, b, c], axis="left") is False


# ── pairwise prop predicates (auto-advertised) ─────────────────────────────


def test_above_under_near():
    env, a, b, _c = _env_with_cubes()
    z = float(env.table.surface_z) + 0.02
    _place(b, 0.5, 0.0, z)
    _place(a, 0.5, 0.0, z + 0.05)        # directly overhead, no contact
    env._mojo.physics.forward()
    assert a.is_above(b) is True
    assert b.is_under(a) is True
    assert a.is_above(b) and not b.is_above(a)
    assert a.is_near(b) is True          # 5cm < default 2*(r_a+r_b) neighborhood
    # move a far away → not near, not above
    _place(a, 0.85, 0.28, z)
    env._mojo.physics.forward()
    assert a.is_near(b) is False
    assert a.is_above(b) is False
