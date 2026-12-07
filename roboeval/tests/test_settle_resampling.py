"""Settle-aware re-sampling mechanics (#395).

The gap neither SAGE (deletes unstable objects) nor robocasa (tolerates them)
closes: when a settled prop did not come to rest on the surface, re-sample a
fresh pose for JUST that prop — avoiding the ones that settled fine — and
re-settle. These guard the two mechanics that enable it, offline (no MuJoCo):
  1. sample_placement_poses(occupied=...) avoids pre-occupied footprint circles
     and returns ONLY the new props' poses.
  2. _has_fallen flags a prop whose Z is far from its expected resting height.
"""
from __future__ import annotations

import math

import numpy as np

from roboeval.utils.geometry_mixin import GeometryMixin


class _Body:
    def __init__(self, pos):
        self._pos = np.asarray(pos, dtype=float)

    def get_position(self):
        return self._pos


class _FakeProp:
    def __init__(self, r=0.02, r_z=0.02, pos=(0.5, 0.0, 1.0)):
        self.footprint_radius = r
        self.footprint_radius_z = r_z
        self.body = _Body(pos)


class _FakeSurface:
    def __init__(self, top_z=0.945):
        self.surface_z = top_z
        self.body = _Body([0.5, 0.0, 0.9])


class _Env(GeometryMixin):
    pass


_REGION = ((0.30, 0.88), (-0.30, 0.30))


def test_occupied_circles_avoided_and_only_new_returned():
    env = _Env()
    surface = _FakeSurface(top_z=0.945)
    new_props = [_FakeProp(r=0.03) for _ in range(3)]
    # Pretend three big stable circles already occupy the centre band.
    occupied = [(0.5, -0.1, 0.06), (0.5, 0.0, 0.06), (0.5, 0.1, 0.06)]

    poses = env.sample_placement_poses(
        surface, new_props, region=_REGION, clearance=0.005, occupied=occupied,
    )
    # Returns ONLY the new props' poses (not the seeded occupied).
    assert len(poses) == 3
    # None of the new poses overlaps any occupied circle.
    for (x, y, _z) in poses:
        for (ox, oy, orad) in occupied:
            assert math.hypot(x - ox, y - oy) > 0.03 + orad, (
                "new sample overlapped an occupied circle"
            )


def test_occupied_none_is_unchanged_behavior():
    env = _Env()
    surface = _FakeSurface()
    props = [_FakeProp() for _ in range(4)]
    poses = env.sample_placement_poses(surface, props, region=_REGION)
    assert len(poses) == 4  # occupied=None → one pose per prop, as before


def test_has_fallen_detects_off_surface_z():
    env = _Env()
    top_z = 0.945
    # r_z = 0.02 → expected resting z = 0.965.
    settled = _FakeProp(r_z=0.02, pos=(0.5, 0.0, 0.965))
    tipped = _FakeProp(r_z=0.02, pos=(0.5, 0.0, 1.05))   # 8.5cm too high
    fell_off = _FakeProp(r_z=0.02, pos=(0.5, 0.0, 0.80))  # below the surface
    assert env._has_fallen(settled, top_z) is False
    assert env._has_fallen(tipped, top_z) is True
    assert env._has_fallen(fell_off, top_z) is True
