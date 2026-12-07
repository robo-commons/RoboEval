"""Measured support-region affordance + ray-based is_supported (#392).

SAGE-style generality. The legacy ``is_on`` stacking check approximates
support with a centroid-over-footprint test; ``is_supported`` instead casts
downward rays against MuJoCo's OWN collision geometry, so it discriminates a
genuinely-supported object from a floating one for ANY asset (primitive, mesh,
or articulated). These guards prove:

  1. support_region() is a measured world region at the prop's top face.
  2. get_affordance("support_region") returns its world center (dispatch table).
  3. a settled cube on the table reads is_supported True (bottom=None and
     bottom=table).
  4. a cube floating well above the table reads is_supported False — the ray
     measurement discriminates support, where the footprint heuristic could not.
  5. the affordance dispatch table still serves "interior_cavity".
  6. generality: an articulated asset (Microwave) also exposes a support_region.

Requires a live MuJoCo build:
    ROBOEVAL_REPO_ROOT=/path/to/RoboEval \
    PYTHONPATH=thirdparty/SimGen python -m pytest \
    roboeval/tests/test_support_region.py -q
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gensim")
pytest.importorskip("mujoco")


def _cube_env():
    """Scratch env hosting a table + a ColoredCube (placed + settled)."""
    from gensim.idioms.probe_runner import _build_scratch_env
    from roboeval.envs.props.items import ColoredCube

    env = _build_scratch_env(ColoredCube)
    return env, env.probe_asset


def _spawn(env, prop_cls):
    return prop_cls(env._mojo, env=env)


# ── 1. support_region is a measured world region at the top face ───────────


def test_support_region_is_measured_world_region():
    env, cube = _cube_env()
    region = cube.support_region()
    assert region is not None, "cube reported NO support region"
    assert region["frame"] == "world"
    cx, cy, cz = region["center"]
    hx, hy, hz = region["half_extents"]
    # top face is flat (zero z half-extent) and sits at/above the table top
    assert hz == 0.0
    assert hx > 0.0 and hy > 0.0
    assert cz > float(env.table.surface_z) - 0.05


# ── 2. dispatch table exposes support_region via get_affordance ────────────


def test_get_affordance_support_region_world_point():
    _env, cube = _cube_env()
    pt = cube.get_affordance("support_region")
    assert pt is not None and np.asarray(pt).shape == (3,)


# ── 3. a settled cube on the table is supported ────────────────────────────


def test_settled_cube_is_supported():
    env, cube = _cube_env()
    env.settle_environment()
    assert env.is_supported(cube) is True               # by anything below
    assert env.is_supported(cube, env.table) is True    # specifically the table


# ── 4. a floating cube is NOT supported (the discriminating case) ──────────


def test_floating_cube_is_not_supported():
    env, _cube = _cube_env()
    flo = _spawn(env, type(env.probe_asset))
    table_top = float(env.table.surface_z)
    # park it 30cm above the surface — clearly unsupported
    flo.set_pose(position=np.array([0.5, 0.0, table_top + 0.30]))
    env._mojo.physics.forward()
    assert env.is_supported(flo) is False


# ── 5. dispatch table still serves the original measured affordance ────────


def test_dispatch_table_still_resolves_interior_cavity_none_on_cube():
    _env, cube = _cube_env()
    # a solid cube encloses no cavity → measured affordance returns None
    assert cube.get_affordance("interior_cavity") is None


# ── 6. generality: an articulated asset also exposes a support_region ──────


def test_articulated_asset_has_support_region():
    from gensim.idioms.probe_runner import _build_scratch_env
    from roboeval.envs.props.kitchen_items import Microwave

    env = _build_scratch_env(Microwave)
    region = env.probe_asset.support_region()
    assert region is not None
    assert region["frame"] == "world"
    assert region["half_extents"][2] == 0.0
