"""Extended measured relations (#401) — geometry correctness + auto-advertise.

These relations were added through the open marker seam with NO introspector
edit. The tests pin (a) their geometry on lightweight fake props (no MuJoCo) and
(b) that they auto-advertise — i.e. the open vocabulary genuinely extends with
one decorated method.
"""
from __future__ import annotations

import numpy as np
import pytest

from roboeval.utils.geometry_mixin import GeometryMixin


class _FakeBody:
    def __init__(self, pos):
        self._pos = np.asarray(pos, dtype=float)

    def get_position(self):
        return self._pos


class _FakeProp:
    def __init__(self, pos, footprint_radius=0.03):
        self.body = _FakeBody(pos)
        self.footprint_radius = footprint_radius


class _Geo(GeometryMixin):
    """Bare host exposing the mixin with a fixed tolerance (no env needed)."""

    def _resolve_tolerance(self):
        return 0.05


@pytest.fixture
def geo():
    return _Geo()


def test_is_within_footprint(geo):
    plate = _FakeProp([0.5, 0.0, 0.95], footprint_radius=0.12)
    on = _FakeProp([0.54, 0.03, 0.97])      # within 0.12 of plate centre
    off = _FakeProp([0.70, 0.0, 0.97])      # 0.20 away — outside footprint
    assert geo.is_within_footprint(on, plate) is True
    assert geo.is_within_footprint(off, plate) is False


def test_is_centered_above_pyramid_vs_tower(geo):
    # 2-cube base touching along Y (centres 0.04 apart), centroid at (0.6, 0).
    base = [_FakeProp([0.6, -0.02, 0.97]), _FakeProp([0.6, 0.02, 0.97])]
    pyramid_apex = _FakeProp([0.6, 0.00, 1.01])   # centred over both -> pyramid
    tower_apex = _FakeProp([0.6, -0.02, 1.01])    # over ONE base prop -> tower
    below = _FakeProp([0.6, 0.00, 0.90])          # centred but NOT above
    assert geo.is_centered_above(pyramid_apex, base) is True
    assert geo.is_centered_above(tower_apex, base) is False   # #474: tower != pyramid
    assert geo.is_centered_above(below, base) is False
    assert geo.is_centered_above(pyramid_apex, []) is False


def test_surrounds_encircle(geo):
    # 4 cubes at the corners of a square, target at the centre → surrounded.
    ring = [
        _FakeProp([0.4, -0.1, 0.95]),
        _FakeProp([0.6, -0.1, 0.95]),
        _FakeProp([0.6, 0.1, 0.95]),
        _FakeProp([0.4, 0.1, 0.95]),
    ]
    inside = _FakeProp([0.5, 0.0, 0.95])
    outside = _FakeProp([0.9, 0.0, 0.95])
    assert geo.surrounds(ring, inside) is True
    assert geo.surrounds(ring, outside) is False
    # < 3 ring props cannot encircle anything
    assert geo.surrounds(ring[:2], inside) is False


def test_is_radially_arranged(geo):
    # 6 props evenly on a circle of radius 0.15 → radially arranged.
    c = np.array([0.5, 0.0])
    even = [
        _FakeProp([*(c + 0.15 * np.array([np.cos(t), np.sin(t)])), 0.95])
        for t in np.linspace(0, 2 * np.pi, 6, endpoint=False)
    ]
    assert geo.is_radially_arranged(even) is True
    # crowd 3 of them into one arc → equidistant but NOT equiangular.
    lop = [
        _FakeProp([*(c + 0.15 * np.array([np.cos(t), np.sin(t)])), 0.95])
        for t in [0.0, 0.2, 0.4, np.pi, np.pi + 0.2, np.pi + 0.4]
    ]
    assert geo.is_radially_arranged(lop) is False


def test_is_clustered(geo):
    tight = [_FakeProp([0.5 + dx, 0.0 + dy, 0.95])
             for dx, dy in [(0, 0), (0.03, 0.01), (-0.02, 0.02), (0.01, -0.03)]]
    spread = [_FakeProp([0.3, -0.2, 0.95]), _FakeProp([0.8, 0.25, 0.95]),
              _FakeProp([0.5, 0.0, 0.95])]
    assert geo.is_clustered(tight) is True
    assert geo.is_clustered(spread) is False


def test_are_separated(geo):
    red = [_FakeProp([0.40, -0.15, 0.95]), _FakeProp([0.43, -0.12, 0.95])]
    blue_far = [_FakeProp([0.75, 0.20, 0.95]), _FakeProp([0.78, 0.18, 0.95])]
    blue_near = [_FakeProp([0.45, -0.10, 0.95])]
    assert geo.are_separated(red, blue_far) is True
    assert geo.are_separated(red, blue_near) is False


def test_new_relations_auto_advertise():
    from roboeval.utils.measured import iter_measured
    names = {n for n, _, m in iter_measured(GeometryMixin, kind="predicate")}
    for novel in ("is_within_footprint", "surrounds", "is_radially_arranged",
                  "is_clustered", "are_separated"):
        assert novel in names, f"{novel} must auto-advertise with no allowlist edit"
