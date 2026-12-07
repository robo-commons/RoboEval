"""place_on off-surface clamp math (#418 — robocasa "place within the support
region"). The place_on analog of the #414 place_beside clamp.

These guard the PURE geometry helper that keeps an explicitly-requested XY on
the supporting surface (whole footprint inside the measured region). The live
ray-based support gate + region resolution are exercised end-to-end by the
domain runs; here we lock the deterministic, reproducible clamp arithmetic
offline (no MuJoCo).
"""
from __future__ import annotations

import numpy as np

from roboeval.utils.support import clamp_xy_into_region, measure_free_placement_region


# A table-top region centered near the robot, half-extents 0.4 x 0.4.
_REGION = ((0.10, 0.90), (-0.40, 0.40))


def test_in_bounds_request_unchanged():
    # A centered placement is fully supported → returned byte-identical (the
    # clamp must never perturb a valid request → reproducibility preserved).
    xy = (0.50, 0.05)
    assert clamp_xy_into_region(xy, _REGION, radius=0.06) == (0.50, 0.05)


def test_off_edge_y_pulled_in_preserving_side():
    # "mug to the RIGHT" overshoots the +y edge (0.447 > 0.40) → pulled to the
    # inset edge but STAYS on the +y side (intent direction preserved).
    cx, cy = clamp_xy_into_region((0.50, 0.447), _REGION, radius=0.06)
    assert cx == 0.50
    assert cy == 0.40 - 0.06  # y_max - r
    assert cy > 0.0  # still on the right


def test_off_edge_x_pulled_in_preserving_side():
    # "apple to the LEFT" overshoots the -x edge (-0.449 < 0.10) toward the void.
    cx, cy = clamp_xy_into_region((-0.449, 0.0), _REGION, radius=0.06)
    assert cx == 0.10 + 0.06  # x_min + r
    assert cy == 0.0


def test_whole_footprint_stays_inside():
    # The clamped point + footprint radius never crosses the region edge.
    r = 0.10
    cx, cy = clamp_xy_into_region((10.0, -10.0), _REGION, radius=r)
    (x_min, x_max), (y_min, y_max) = _REGION
    assert x_min <= cx - r and cx + r <= x_max
    assert y_min <= cy - r and cy + r <= y_max


def test_degenerate_inset_returns_request_unchanged():
    # Footprint wider than the surface → inset region empty → never silently
    # snap a too-big object into a corner; hand back the request as-is so the
    # downstream settle/goal-validity gate fails it honestly.
    xy = (0.5, 0.0)
    assert clamp_xy_into_region(xy, _REGION, radius=5.0) == (0.5, 0.0)


# ── measure_free_placement_region: walls excluded from the bbox (#418) ────────
# robocasa get_reset_regions analog. Offline via a scripted ray: a flat tabletop
# in |x|,|y| <= 0.4, a RAISED wall band beyond that, void past the bbox.
_SURF_Z = 0.945


class _FakePhysics:
    class _M:
        ptr = object()
    class _D:
        ptr = object()
    model = _M()
    data = _D()
    def forward(self):
        pass


def _install_scripted_ray(monkeypatch):
    import mujoco

    def fake_mj_ray(m, d, pnt, vec, geomgroup, flg_static, bodyexclude, gid):
        x, y, z0 = float(pnt[0]), float(pnt[1]), float(pnt[2])
        if abs(x) <= 0.40 and abs(y) <= 0.40:        # flat tabletop
            gid[0] = 0
            return z0 - _SURF_Z
        if abs(x) <= 0.55 and abs(y) <= 0.55:        # raised wall/rim top
            gid[0] = 1
            return z0 - (_SURF_Z + 0.25)
        gid[0] = -1                                   # void
        return -1.0

    monkeypatch.setattr(mujoco, "mj_ray", fake_mj_ray)


def test_free_region_excludes_walls(monkeypatch):
    _install_scripted_ray(monkeypatch)
    bbox = ((-0.60, 0.60), (-0.60, 0.60))
    free = measure_free_placement_region(_FakePhysics(), bbox, _SURF_Z, nx=21, ny=21)
    assert free is not None
    (x0, x1), (y0, y1) = free
    # Strictly inside the raw bbox (walls/rim carved off) ...
    assert -0.60 < x0 and x1 < 0.60 and -0.60 < y0 and y1 < 0.60
    # ... and contained within the flat band (never reaches the wall at 0.42+).
    assert x0 >= -0.40 - 1e-9 and x1 <= 0.40 + 1e-9
    assert y0 >= -0.40 - 1e-9 and y1 <= 0.40 + 1e-9


def test_free_region_none_when_centre_not_flat(monkeypatch):
    # If the bbox centre is over a wall (e.g. the robot/base occupies it), the
    # measurement declines → caller falls back to the raw bbox (strictly additive).
    import mujoco

    def all_wall(m, d, pnt, vec, geomgroup, flg_static, bodyexclude, gid):
        gid[0] = 1
        return float(pnt[2]) - (_SURF_Z + 0.25)

    monkeypatch.setattr(mujoco, "mj_ray", all_wall)
    free = measure_free_placement_region(
        _FakePhysics(), ((-0.6, 0.6), (-0.6, 0.6)), _SURF_Z
    )
    assert free is None


def test_free_region_deterministic(monkeypatch):
    # Reproducibility: same scripted geometry → identical region twice.
    _install_scripted_ray(monkeypatch)
    bbox = ((-0.60, 0.60), (-0.60, 0.60))
    a = measure_free_placement_region(_FakePhysics(), bbox, _SURF_Z)
    _install_scripted_ray(monkeypatch)
    b = measure_free_placement_region(_FakePhysics(), bbox, _SURF_Z)
    assert a == b
