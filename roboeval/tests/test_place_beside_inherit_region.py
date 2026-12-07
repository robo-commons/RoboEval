"""GAP #357 — place_beside inherit_quat + explicit region kwargs.

Offline unit tests (no MuJoCo): a duck-typed fake body/prop exercises the
real KinematicProp.place_beside under three contracts:
  (a) inherit_quat=True copies the reference's RUNTIME quaternion onto B;
  (b) region=((x_min,x_max),(y_min,y_max)) constrains the placed XY in-bounds;
  (c) defaults (both kwargs off) reproduce the pre-change directional behavior.
"""
from __future__ import annotations

import numpy as np
import pytest

from roboeval.envs.props.prop import KinematicProp


class _FakeBody:
    """Minimal duck-typed mojo Body: holds a position + quaternion in memory."""

    def __init__(self, pos, quat):
        self._pos = np.asarray(pos, dtype=float)
        self._quat = np.asarray(quat, dtype=float)

    def get_position(self):
        return self._pos.copy()

    def get_quaternion(self):
        return self._quat.copy()

    def set_position(self, pos, _kinematic=True):
        self._pos = np.asarray(pos, dtype=float)

    def set_quaternion(self, quat, _kinematic=True):
        self._quat = np.asarray(quat, dtype=float)


class _FakePhysics:
    def forward(self):
        pass


class _FakeMojo:
    physics = _FakePhysics()


class _FakeProp:
    """Duck-typed Prop binding the REAL place_beside under test.

    set_pose / settle_until_static are stubbed to the parts place_beside needs:
    set_pose writes pos + quat through the fake body; settle is a no-op.
    footprint_radius is a fixed scalar so _resolve_gap is deterministic.
    """

    footprint_radius = 0.025  # 2.5cm half-extent — fixed, not a placed coordinate

    def __init__(self, pos, quat, env=None):
        self.body = _FakeBody(pos, quat)
        self._mojo = _FakeMojo()
        self._env = env

    def set_pose(self, position=None, quat=None, **_):
        # Mirror production Prop.set_pose: quat defaults to identity when the
        # caller omits it (so the no-inherit path normalizes orientation).
        if position is not None:
            self.body.set_position(np.asarray(position), True)
        if quat is None:
            quat = IDENTITY
        self.body.set_quaternion(np.asarray(quat), True)
        self._mojo.physics.forward()

    def settle_until_static(self, *a, **k):
        return 0

    def _seat_offset_z(self):
        # Real impl measures the world AABB (needs a live mojo); for a centered
        # box this EQUALS footprint_radius_z (per its own docstring), so the fake
        # returns that directly.
        return float(getattr(self, "footprint_radius_z", 0.02) or 0.02)

    # Bind the real methods under test.
    _resolve_gap = KinematicProp._resolve_gap
    place_beside = KinematicProp.place_beside
    stack_on = KinematicProp.stack_on


class _FakeEnv:
    """Env back-ref exposing _resolve_direction + an np_random RNG."""

    def __init__(self, direction=np.array([1.0, 0.0, 0.0]), seed=0):
        self._dir = np.asarray(direction, dtype=float)
        self.np_random = np.random.default_rng(seed)

    def _resolve_direction(self, _token):
        return self._dir


IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
SETTLED = np.array([0.92388, 0.0, 0.0, 0.38268])  # ~45deg about z


# ---------------------------------------------------------------------------
# (a) inherit_quat=True copies the reference's runtime quaternion
# ---------------------------------------------------------------------------

def test_inherit_quat_copies_reference_runtime_quaternion():
    env = _FakeEnv()
    ref = _FakeProp(pos=[0.5, 0.2, 1.0], quat=SETTLED)
    b = _FakeProp(pos=[0, 0, 0], quat=IDENTITY, env=env)

    b.place_beside(ref, "+x", inherit_quat=True)

    np.testing.assert_allclose(b.body.get_quaternion(), SETTLED)


def test_inherit_quat_false_leaves_default_identity_quat():
    env = _FakeEnv()
    ref = _FakeProp(pos=[0.5, 0.2, 1.0], quat=SETTLED)
    b = _FakeProp(pos=[0, 0, 0], quat=[9, 9, 9, 9], env=env)

    b.place_beside(ref, "+x")  # inherit_quat defaults False

    # set_pose with no quat → identity (back-compat), NOT the reference's.
    np.testing.assert_allclose(b.body.get_quaternion(), IDENTITY)


# ---------------------------------------------------------------------------
# (b) region constrains the placed XY within bounds; Z from reference
# ---------------------------------------------------------------------------

def test_region_constrains_xy_within_bounds():
    env = _FakeEnv(seed=42)
    ref = _FakeProp(pos=[0.5, 0.2, 1.0], quat=IDENTITY)
    region = ((0.10, 0.20), (-0.30, -0.20))

    for _ in range(50):
        b = _FakeProp(pos=[0, 0, 0], quat=IDENTITY, env=env)
        b.place_beside(ref, "+x", region=region)
        x, y, z = b.body.get_position()
        assert 0.10 <= x <= 0.20, x
        assert -0.30 <= y <= -0.20, y
        assert z == pytest.approx(1.0), z  # Z preserved from reference


def test_region_falls_back_to_numpy_when_no_env_rng():
    # No env at all → region path uses np.random, no PrimitiveResolutionError.
    ref = _FakeProp(pos=[0.5, 0.2, 0.8], quat=IDENTITY)
    b = _FakeProp(pos=[0, 0, 0], quat=IDENTITY, env=None)
    region = ((1.0, 1.0), (2.0, 2.0))  # degenerate box → exact point

    b.place_beside(ref, "+x", region=region)

    x, y, z = b.body.get_position()
    assert (x, y) == pytest.approx((1.0, 2.0))
    assert z == pytest.approx(0.8)


def test_region_with_inherit_quat_combines_both():
    env = _FakeEnv(seed=7)
    ref = _FakeProp(pos=[0.5, 0.2, 1.0], quat=SETTLED)
    b = _FakeProp(pos=[0, 0, 0], quat=IDENTITY, env=env)
    region = ((0.0, 0.0), (0.0, 0.0))  # degenerate → origin XY

    b.place_beside(ref, "+x", region=region, inherit_quat=True)

    x, y, z = b.body.get_position()
    assert (x, y) == pytest.approx((0.0, 0.0))
    assert z == pytest.approx(1.0)
    np.testing.assert_allclose(b.body.get_quaternion(), SETTLED)


# ---------------------------------------------------------------------------
# (c) defaults reproduce pre-change directional behavior
# ---------------------------------------------------------------------------

def test_defaults_reproduce_directional_placement():
    env = _FakeEnv(direction=np.array([1.0, 0.0, 0.0]))
    ref = _FakeProp(pos=[0.5, 0.2, 1.0], quat=SETTLED)
    b = _FakeProp(pos=[0, 0, 0], quat=IDENTITY, env=env)

    b.place_beside(ref, "+x")  # gap='touching' default

    expected_gap = b.footprint_radius + ref.footprint_radius  # 'touching'
    x, y, z = b.body.get_position()
    assert x == pytest.approx(0.5 + expected_gap)
    assert y == pytest.approx(0.2)
    assert z == pytest.approx(1.0)  # reference Z preserved
    # quaternion untouched → identity, NOT inherited.
    np.testing.assert_allclose(b.body.get_quaternion(), IDENTITY)


def test_string_direction_without_env_resolves_world_frame():
    """No-env fallback (2026-07-08 de-tailoring): a KNOWN string token resolves
    in the WORLD frame when the prop has no env (robot-frame semantics need the
    env; the world map keeps raw/unseen-framework props placeable). An UNKNOWN
    token still raises loudly."""
    from roboeval.utils.errors import PrimitiveResolutionError

    ref = _FakeProp(pos=[0.5, 0.2, 1.0], quat=IDENTITY)
    b = _FakeProp(pos=[0, 0, 0], quat=IDENTITY, env=None)
    b.place_beside(ref, "+x")  # gap default "touching" = r_self + r_ref = 0.05
    np.testing.assert_allclose(b.body.get_position()[:2], [0.55, 0.2], atol=1e-9)

    with pytest.raises(PrimitiveResolutionError):
        b.place_beside(ref, "sideways-ish")


# ---------------------------------------------------------------------------
# (d) creep baseline — place_beside records _placed_xy at its OWN seat so the
#     settle-aware recovery measures drift from THIS placement, not a stale
#     prior one. Without it, a relationally-placed prop reads a huge false
#     displacement (it "moved" from its initial-scatter XY) and the recovery
#     re-samples it collision-free — scattering a precise arrangement
#     (spelled word / pyramid / any oriented layout) before evaluation.
# ---------------------------------------------------------------------------

def test_place_beside_records_creep_baseline_at_its_own_seat():
    env = _FakeEnv(direction=np.array([1.0, 0.0, 0.0]))
    _SURF = object()  # opaque support-surface sentinel inherited from the ref
    ref = _FakeProp(pos=[0.5, 0.2, 1.0], quat=IDENTITY)
    ref._support_surface = _SURF
    b = _FakeProp(pos=[0, 0, 0], quat=IDENTITY, env=env)
    # Simulate a STALE baseline from an earlier place_on / scatter far away.
    b._placed_xy = (9.0, 9.0)

    b.place_beside(ref, "+x", gap="touching")  # touching = r_self + r_ref = 0.05

    # baseline now tracks THIS seat (ref_x + 0.05, ref_y), not the stale (9,9).
    assert b._placed_xy is not None
    np.testing.assert_allclose(b._placed_xy, (0.55, 0.2), atol=1e-6)
    # support surface inherited from the reference (so the recovery can resolve
    # top_z and run its measured drift check at all).
    assert b._support_surface is _SURF
    # seated orientation recorded for the topple-delta check.
    assert getattr(b, "_placed_quat", None) is not None


# ---------------------------------------------------------------------------
# (e) stack_on multi-support (saddle/nested) — a cube straddling two supports
#     seats at their XY centroid on the highest top; single-support unchanged.
# ---------------------------------------------------------------------------

def test_stack_on_single_support_centres_on_below():
    env = _FakeEnv()
    below = _FakeProp(pos=[0.5, 0.2, 1.0], quat=IDENTITY, env=env)
    top = _FakeProp(pos=[0, 0, 0], quat=IDENTITY, env=env)
    top.footprint_radius_z = 0.025
    below.footprint_radius_z = 0.025
    top.stack_on(below)
    p = top.body.get_position()
    np.testing.assert_allclose(p[:2], [0.5, 0.2], atol=1e-6)  # same XY as below
    assert p[2] > 1.0  # seated above below's centre
    assert top._placed_xy == (0.5, 0.2)


def test_stack_on_multi_support_seats_at_centroid_saddle():
    env = _FakeEnv()
    a = _FakeProp(pos=[0.5, 0.24, 1.0], quat=IDENTITY, env=env)
    b = _FakeProp(pos=[0.5, 0.16, 1.0], quat=IDENTITY, env=env)  # touching neighbour
    for p in (a, b):
        p.footprint_radius_z = 0.025
    top = _FakeProp(pos=[0, 0, 0], quat=IDENTITY, env=env)
    top.footprint_radius_z = 0.025
    top.stack_on([a, b])  # nest in the groove between a and b
    pos = top.body.get_position()
    # XY = centroid of the two supports (the saddle), NOT either one alone.
    np.testing.assert_allclose(pos[:2], [0.5, 0.20], atol=1e-6)
    assert pos[2] > 1.0  # resting on top of the supports
    assert top._placed_xy == (0.5, 0.20)
