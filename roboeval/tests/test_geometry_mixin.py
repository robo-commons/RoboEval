"""Tests for GeometryMixin -- 8 discovery helpers + env primitives (REQ-31.5-12).

RoboEval-conformance unit test. Lives on the RoboEval side (not inside the
framework-agnostic gensim package) so gensim/tests imports nothing from
roboeval — the import-nothing mandate. Run from the repo root.
"""
from unittest.mock import MagicMock

import numpy as np
import pytest

from roboeval.utils.geometry_mixin import GeometryMixin


class _TestHost(GeometryMixin):
    RESET_ROBOT_QUAT = np.array([1.0, 0.0, 0.0, 0.0])

    def __init__(self):
        self._mojo = MagicMock()
        self._mojo.physics = MagicMock()


@pytest.fixture
def mixin():
    return _TestHost()


def _mock_prop(position, footprint_radius=0.02, footprint_radius_z=0.02, surface_z=0.95):
    p = MagicMock()
    p.body = MagicMock()
    p.body.get_position.return_value = np.asarray(position, dtype=float)
    p.footprint_radius = footprint_radius
    p.footprint_radius_z = footprint_radius_z
    p.surface_z = surface_z
    return p


# --- _resolve_direction ---

def test_resolve_direction_plus_x(mixin):
    np.testing.assert_allclose(mixin._resolve_direction("+x"), [1, 0, 0])


def test_resolve_direction_minus_y(mixin):
    np.testing.assert_allclose(mixin._resolve_direction("-y"), [0, -1, 0])


def test_resolve_direction_plus_z(mixin):
    np.testing.assert_allclose(mixin._resolve_direction("+z"), [0, 0, 1])


def test_resolve_direction_up_alias(mixin):
    np.testing.assert_allclose(mixin._resolve_direction("up"), [0, 0, 1])


def test_relative_direction_requires_selected_workspace(mixin):
    with pytest.raises(ValueError, match="cannot resolve relative direction"):
        mixin._resolve_direction("forward")


def test_resolve_direction_array_passthrough(mixin):
    result = mixin._resolve_direction(np.array([3.0, 4.0, 0.0]))
    np.testing.assert_allclose(result, [0.6, 0.8, 0.0])


def test_resolve_direction_unknown_raises(mixin):
    with pytest.raises(ValueError):
        mixin._resolve_direction("bogus")


# --- centroid ---

def test_centroid_three_points(mixin):
    props = [_mock_prop([0, 0, 0]), _mock_prop([1, 0, 0]), _mock_prop([0, 1, 0])]
    c = mixin.centroid(props)
    np.testing.assert_allclose(c, [1 / 3, 1 / 3, 0], atol=1e-9)


# --- is_on ---

def test_is_on_table_true(mixin):
    # is_on(top, None) uses collision with self.table.table_top. Wire a
    # mock table whose table_top reports a collision with `top`.
    table = MagicMock()
    table.table_top = MagicMock()
    mixin.table = table
    top = _mock_prop([0.5, 0.0, 0.97], surface_z=0.95, footprint_radius_z=0.02)
    top.is_colliding = MagicMock(return_value=True)
    assert mixin.is_on(top, None) is True


def test_is_on_table_false(mixin):
    table = MagicMock()
    table.table_top = MagicMock()
    mixin.table = table
    top = _mock_prop([0.5, 0.0, 1.5], surface_z=0.95, footprint_radius_z=0.02)
    top.is_colliding = MagicMock(return_value=False)
    assert mixin.is_on(top, None) is False


def test_is_on_stacked_true(mixin):
    bot = _mock_prop([0.5, 0.1, 0.99])
    top = _mock_prop([0.5, 0.1, 1.03])
    assert mixin.is_on(top, bot, tol=0.005) is True


def test_is_on_stacked_false_xy_offset(mixin):
    bot = _mock_prop([0.5, 0.1, 0.99])
    top = _mock_prop([0.6, 0.1, 1.03])
    assert mixin.is_on(top, bot) is False


# --- fit_line ---

def test_fit_line_collinear_ok(mixin):
    props = [_mock_prop([i * 0.04, 0, 0]) for i in range(5)]
    result = mixin.fit_line(props, tol=0.01)
    assert result["ok"] is True
    assert result["max_residual"] < 0.01


def test_fit_line_offline_not_ok(mixin):
    props = [_mock_prop([0, 0, 0]), _mock_prop([0.04, 0, 0]),
             _mock_prop([0.08, 0.1, 0]), _mock_prop([0.12, 0, 0])]
    result = mixin.fit_line(props, tol=0.01)
    assert result["ok"] is False


# --- fit_circle ---

def test_fit_circle_hexagon(mixin):
    angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    props = [_mock_prop([np.cos(a), np.sin(a), 0]) for a in angles]
    result = mixin.fit_circle(props, tol=0.01)
    assert result["radius"] == pytest.approx(1.0, abs=1e-6)
    assert result["ok"] is True


# --- cluster_z_levels ---

def test_cluster_z_levels_three(mixin):
    props = ([_mock_prop([0, 0, 0]) for _ in range(3)] +
             [_mock_prop([0, 0, 1]) for _ in range(3)] +
             [_mock_prop([0, 0, 2]) for _ in range(3)])
    buckets = mixin.cluster_z_levels(props, num_levels=3)
    assert len(buckets) == 3
    # Lowest bucket has 3 props, highest has 3
    assert len(buckets[0]) == 3
    assert len(buckets[-1]) == 3


# --- infer_support_chain ---

def test_infer_support_chain_single_tower(mixin):
    # Three cubes stacked at same xy, z-spaced by 0.04
    props = [_mock_prop([0.5, 0.1, 0.99]),
             _mock_prop([0.5, 0.1, 1.03]),
             _mock_prop([0.5, 0.1, 1.07])]
    chains = mixin.infer_support_chain(props, tol=0.01)
    assert len(chains) == 1
    assert len(chains[0]) == 3


# --- fit_lattice_3d ---

def test_fit_lattice_3d_3x3x3(mixin):
    props = []
    for i in range(3):
        for j in range(3):
            for k in range(3):
                props.append(_mock_prop([i * 0.04, j * 0.04, 0.97 + k * 0.04]))
    result = mixin.fit_lattice_3d(props, dims=(3, 3, 3))
    assert result["ok"] is True
    assert len(set(result["z_levels"])) == 3  # Three distinct z levels


# --- MRO inheritance check ---

def test_roboeval_env_inherits_mixin():
    """Verify GeometryMixin is in RoboEvalEnv MRO."""
    try:
        from roboeval.roboeval_env import RoboEvalEnv
        assert GeometryMixin in RoboEvalEnv.__mro__
    except ImportError as e:
        pytest.skip(f"roboeval_env has deeper import chain: {e}")
