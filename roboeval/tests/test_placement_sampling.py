"""T3c (2026-06-10) — footprint-inset + collision-rejection placement
sampling (the robosuite UniformRandomSampler analog).

Randomization that is settleable BY CONSTRUCTION: XY sampled within the
support region inset by each prop's footprint_radius; rejection on
footprint-circle overlap; precise resting Z; fail-loud on exhaustion.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from roboeval.utils.geometry_mixin import (
    GeometryMixin,
    PlacementSamplingError,
)


class _Body:
    def __init__(self, pos):
        self._pos = np.asarray(pos, dtype=float)

    def get_position(self):
        return self._pos

    def get_quaternion(self):
        return np.array([0.9238795325, 0, 0, 0.3826834324])


class _FakeProp:
    def __init__(self, r=0.02, r_z=0.02):
        self.footprint_radius = r
        self.footprint_radius_z = r_z
        self.body = _Body([0.5, 0.0, 1.0])


class _FakeSurface:
    """Surface with a calibrated surface_z and NO bbox — region must be
    passed explicitly (exercises the explicit-region path)."""

    def __init__(self, top_z=0.945):
        self.surface_z = top_z
        self.body = _Body([0.5, 0.0, 0.9])


class _Env(GeometryMixin):
    pass


_REGION = ((0.30, 0.88), (-0.30, 0.30))


def test_poses_inset_by_footprint_and_on_surface():
    env = _Env()
    surface = _FakeSurface(top_z=0.945)
    props = [_FakeProp(r=0.02, r_z=0.02) for _ in range(6)]
    rng = np.random.default_rng(7)
    poses = env.sample_placement_poses(
        surface, props, region=_REGION, rng=rng,
    )
    assert len(poses) == 6
    for p in poses:
        # Footprint fully on-surface: center inset by r from every edge.
        assert 0.30 + 0.02 <= p[0] <= 0.88 - 0.02
        assert -0.30 + 0.02 <= p[1] <= 0.30 - 0.02
        # Precise resting Z = surface top + footprint_radius_z.
        assert p[2] == pytest.approx(0.945 + 0.02 + 0.005)  # rest z + drop clearance (place_on parity)


def test_no_pairwise_footprint_overlap():
    env = _Env()
    surface = _FakeSurface()
    props = [_FakeProp(r=0.02) for _ in range(8)]
    rng = np.random.default_rng(3)
    poses = env.sample_placement_poses(
        surface, props, region=_REGION, clearance=0.01, rng=rng,
    )
    for i in range(len(poses)):
        for j in range(i + 1, len(poses)):
            d = math.hypot(
                poses[i][0] - poses[j][0], poses[i][1] - poses[j][1],
            )
            assert d > 0.02 + 0.02 + 0.01  # r_i + r_j + clearance


def test_fail_loud_when_region_too_dense():
    env = _Env()
    surface = _FakeSurface()
    # 4 props of radius 0.05 cannot fit collision-free in a 0.12 x 0.12
    # region (inset leaves a 0.02 x 0.02 center patch).
    props = [_FakeProp(r=0.05) for _ in range(4)]
    tiny = ((0.50, 0.62), (-0.06, 0.06))
    # The area pre-check may decline instantly (over-subscribed) instead of
    # burning the attempt budget — either loud decline is the pinned contract.
    with pytest.raises(PlacementSamplingError,
                       match="no collision-free|over-subscribed"):
        env.sample_placement_poses(
            surface, props, region=tiny, max_attempts=200,
            rng=np.random.default_rng(0),
        )


def test_footprint_larger_than_region_raises_value_error():
    env = _Env()
    surface = _FakeSurface()
    props = [_FakeProp(r=0.30)]
    tiny = ((0.50, 0.60), (-0.05, 0.05))
    # The area pre-check (over-subscribed region) may decline BEFORE the
    # per-prop span check — either loud decline is the pinned contract.
    with pytest.raises((ValueError, PlacementSamplingError),
                       match="exceeds region|over-subscribed"):
        env.sample_placement_poses(surface, props, region=tiny)


def test_no_bbox_and_no_region_raises():
    env = _Env()
    surface = _FakeSurface()  # no .bbox attribute
    with pytest.raises(ValueError, match="bbox"):
        env.sample_placement_poses(surface, [_FakeProp()])


def test_deterministic_under_seeded_rng():
    env = _Env()
    surface = _FakeSurface()
    props = [_FakeProp() for _ in range(5)]
    a = env.sample_placement_poses(
        surface, props, region=_REGION, rng=np.random.default_rng(42),
    )
    b = env.sample_placement_poses(
        surface, props, region=_REGION, rng=np.random.default_rng(42),
    )
    assert all(np.allclose(x, y) for x, y in zip(a, b))


def test_scatter_on_uses_sampler_and_settles():
    """scatter_on rewires to sample_placement_poses: poses land via
    set_pose and settle_environment fires once at the end."""
    calls = {"set_pose": [], "settle": 0}

    class _RecordingProp(_FakeProp):
        def set_pose(self, position=None, quat=None):
            assert quat == pytest.approx(self.body.get_quaternion())
            calls["set_pose"].append(np.asarray(position))
            # Realistic: placement moves the prop. Landing at the sampler's
            # resting Z means _has_fallen reads False (#395 re-sampling
            # correctly does NOT fire when everything settled).
            self.body._pos = np.asarray(position, dtype=float)

        def _resolve_gap(self, token, other):
            return 2 * self.footprint_radius + 0.01

    class _ScatterEnv(_Env):
        def settle_environment(self, *a, **kw):
            calls["settle"] += 1
            return 3

    env = _ScatterEnv()
    surface = _FakeSurface()
    props = [_RecordingProp() for _ in range(4)]
    for prop in props:
        prop._support_surfaces = [object()]  # previous stack must not survive reset
    env.scatter_on(
        surface, props,
        within_radius=0.25,
    )
    assert len(calls["set_pose"]) == 4
    assert calls["settle"] == 1
    for prop in props:
        assert prop._support_surfaces == [surface]
        assert prop._placed_quat == pytest.approx(prop.body.get_quaternion())
    for pos in calls["set_pose"]:
        # within_radius region centered on surface XY (0.5, 0.0)
        assert 0.25 - 0.02 >= abs(pos[0] - 0.5)
        assert 0.25 - 0.02 >= abs(pos[1] - 0.0)
        assert pos[2] == pytest.approx(0.945 + 0.02 + 0.005)  # rest z + drop clearance (place_on parity)


class _FakeRectProp(_FakeProp):
    """Prop with an elongated measured AABB (tray/knife shape)."""

    def __init__(self, hx, hy, r_z=0.02):
        super().__init__(r=max(hx, hy), r_z=r_z)
        self._hx, self._hy = hx, hy

    def _forward_consistent_aabb(self):
        import numpy as np
        return (np.array([-self._hx, -self._hy, 0.0]),
                np.array([self._hx, self._hy, 2 * self.footprint_radius_z]))


def test_rect_aware_sampling_fits_tray_set_that_circles_refuse():
    """2026-07-02 (live KC2b) — a breakfast-tray place-setting must FIT.

    As circumscribed circles the set is infeasible (tray r=0.279 disc on a
    0.58 m bench with 5 more items); as rectangles (the true bounds — no yaw
    is sampled) it packs trivially. The sampler now rejects on per-axis
    AABB overlap, so the set places without PlacementSamplingError.
    """
    import numpy as np
    env = _Env()
    tray = _FakeRectProp(0.20, 0.14)   # 0.40 x 0.28 tray -> old circle r=0.20? no: r=max=0.20
    tray.footprint_radius = 0.279      # the live circumscribed radius
    props = [
        tray,
        _FakeRectProp(0.13, 0.13),     # plate
        _FakeRectProp(0.10, 0.02),     # fork
        _FakeRectProp(0.10, 0.02),     # spoon
        _FakeRectProp(0.11, 0.02),     # knife
        _FakeRectProp(0.04, 0.04),     # apple
    ]
    poses = env.sample_placement_poses(
        _FakeSurface(), props,
        region=((0.30, 0.88), (-0.45, 0.45)),
        rng=np.random.default_rng(0),
    )
    assert len(poses) == 6
    # No pair of true rectangles overlaps.
    for i in range(6):
        for j in range(i + 1, 6):
            dx = abs(poses[i][0] - poses[j][0])
            dy = abs(poses[i][1] - poses[j][1])
            assert (dx > props[i]._hx + props[j]._hx
                    or dy > props[i]._hy + props[j]._hy), (i, j, dx, dy)



def test_native_sampler_and_utilities_do_not_import_generator(monkeypatch):
    import builtins
    original_import = builtins.__import__

    def native_only(name, *args, **kwargs):
        if name == "gensim" or name.startswith("gensim."):
            raise AssertionError(f"native framework imported generator: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", native_only)
    from roboeval.utils import support, cavity, errors
    assert support.clamp_xy_into_region((2., 0.), ((0., 1.), (-1., 1.))) == (1., 0.)
    assert issubclass(errors.PrimitiveResolutionError, RuntimeError)
    assert callable(cavity.measure_interior_cavity)
    poses = _Env().sample_placement_poses(
        _FakeSurface(), [_FakeProp()], region=_REGION,
        rng=np.random.default_rng(3))
    assert len(poses) == 1 and np.isfinite(poses).all()


def test_native_direction_uses_live_base_and_selected_workspace():
    from types import SimpleNamespace
    env = _Env()
    base = np.array([0., 0., .6])
    env.robot = SimpleNamespace(pelvis=SimpleNamespace(mjcf=object()))
    env._mojo = SimpleNamespace(physics=SimpleNamespace(
        bind=lambda _: SimpleNamespace(xpos=base)))
    env._workspace_bounds = ((.5, 1.5), (-.5, .5))
    np.testing.assert_allclose(env._resolve_direction("left"), [0., 1., 0.])
    np.testing.assert_allclose(env._resolve_direction("front"), [-1., 0., 0.])
    env._workspace_bounds = ((-.5, .5), (.5, 1.5))
    np.testing.assert_allclose(env._resolve_direction("left"), [-1., 0., 0.])
    base[:] = [-1., 1., .6]
    np.testing.assert_allclose(env._resolve_direction("left"), [0., 1., 0.])
    base[:] = [0., 1., .6]
    with pytest.raises(ValueError, match="coincident"):
        env._resolve_direction("left")


@pytest.mark.parametrize("bounds", [((0., 0.), (0., 1.)),
                                    ((float("nan"), 1.), (0., 1.))])
def test_native_direction_rejects_invalid_selected_workspace(bounds):
    env = _Env()
    env._workspace_bounds = bounds
    with pytest.raises(ValueError, match="workspace bounds"):
        env._resolve_direction("left")
