"""Measured support-region affordance + ray-based support predicate (#392).

SAGE-style generality. The legacy ``is_on`` stacking check approximates
"X rests on Y" with a centroid-over-footprint test, which a ledge-balanced or
overhanging object passes incorrectly. Here we instead cast downward rays from
a grid spanning X's bottom face against MuJoCo's OWN collision geometry
(``mujoco.mj_ray``) and ask how many land on supporting geometry within a small
gap.

Why this generalizes to ANY unseen asset: it queries the exact geometry the
physics engine collides — primitive box, decomposed walls, convex mesh, or an
articulated appliance — never an asset-specific mesh or label. Pillar A:
measured, never asset-identity-coded. Everything degrades gracefully (returns
None) so callers can fall back to the existing predicate; it is strictly
additive and never worse than the status quo.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


def clamp_xy_into_region(xy, region, radius: float = 0.0):
    """Clamp an (x, y) into a rectangular support region, inset by ``radius``
    so the whole footprint stays inside (#418 — robocasa "place within the
    support region").

    Pure geometry (no MuJoCo): the placement primitives resolve ``region`` from
    LIVE surface bbox and ``radius`` from the prop's MEASURED footprint, then
    call this to keep an explicitly-requested XY on-surface. Deterministic — the
    clamped point is the nearest in-bounds point, so an in-bounds request is
    returned unchanged and the intent direction (e.g. "to the right") is
    preserved (it is pulled to the nearest supported point on that side).

    Args:
        xy: requested (x, y) — any length-2 sequence.
        region: ``((x_min, x_max), (y_min, y_max))`` measured surface extents.
        radius: footprint inset (meters); the whole footprint circle stays in.

    Returns:
        ``(x, y)`` floats clamped into the inset region, or the input XY
        unchanged when the inset region is degenerate (footprint wider than the
        surface) so a too-big object is never silently snapped to a corner.
    """
    (x_min, x_max), (y_min, y_max) = region
    r = float(radius or 0.0)
    lo_x, hi_x = x_min + r, x_max - r
    lo_y, hi_y = y_min + r, y_max - r
    if lo_x > hi_x or lo_y > hi_y:
        return float(xy[0]), float(xy[1])
    cx = min(max(float(xy[0]), lo_x), hi_x)
    cy = min(max(float(xy[1]), lo_y), hi_y)
    return cx, cy


def measure_free_placement_region(
    physics,
    region,
    surface_z: float,
    *,
    probe_height: float = 0.30,
    tol: float = 0.02,
    nx: int = 21,
    ny: int = 21,
    body_exclude: int = -1,
):
    """robocasa ``get_reset_regions`` analog — the MEASURED flat placeable
    sub-region of a surface, with walls / rims / backsplashes excluded
    (#418 root-cause fix, 2026-06-23).

    A surface prop's bbox (``_resolve_surface_region``) can include non-flat
    geometry: a raised rim, a backsplash, a wall behind the table. An object
    placed over that band penetrates the wall and is EJECTED during settle
    (a single object alone, no dense interaction). This finds the largest
    CENTERED rectangle of the bbox whose every cell is FLAT placeable
    tabletop, by classifying each cell with a single downward ray cast from
    well ABOVE the surface:

      * hit at ``~surface_z``          → flat tabletop (placeable)
      * hit ABOVE surface_z (+tol)     → a raised wall / rim top (exclude)
      * hit far below / no hit         → void / table edge (exclude)

    Pillar A: measured, never asset-identity-coded — it queries the exact
    collision geometry MuJoCo owns (``mujoco.mj_ray``), so it generalizes to
    ANY surface in ANY MuJoCo framework, not just RoboEval tables. The centre
    is the anchor because a surface's geometric centre is its most reliably
    flat point; if even the centre is non-flat the measurement declines
    (returns ``None``) and the caller falls back to the raw bbox — strictly
    additive, never worse than the status quo.

    Args:
        physics: a ``mojo.physics`` handle (``.model``/``.data``, ``.forward``).
        region: ``((x_min,x_max),(y_min,y_max))`` raw bbox to refine.
        surface_z: measured tabletop top Z (the expected resting plane).
        probe_height: ray start height above ``surface_z`` (must clear a wall).
        tol: |hit_z - surface_z| ≤ tol counts as flat.
        nx, ny: grid resolution.
        body_exclude: MuJoCo body id to exclude from the ray (default none).

    Returns:
        ``((x_min,x_max),(y_min,y_max))`` of the centred flat rectangle, or
        ``None`` when unavailable (no MuJoCo / degenerate / centre not flat).
    """
    try:
        import mujoco
    except Exception:
        return None
    try:
        m = physics.model.ptr if hasattr(physics.model, "ptr") else physics.model
        d = physics.data.ptr if hasattr(physics.data, "ptr") else physics.data
        try:
            physics.forward()
        except Exception:
            pass
    except Exception:
        return None

    (x_min, x_max), (y_min, y_max) = region
    if not (x_max > x_min and y_max > y_min):
        return None
    xs = np.linspace(float(x_min), float(x_max), int(nx))
    ys = np.linspace(float(y_min), float(y_max), int(ny))
    z0 = float(surface_z) + float(probe_height)
    vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    def _hit_z(x: float, y: float):
        pnt = np.array([float(x), float(y), z0], dtype=np.float64)
        gid = np.zeros(1, dtype=np.int32)
        try:
            # geomgroup=None (all), flg_static=1 (table/walls), exclude self only.
            dist = mujoco.mj_ray(m, d, pnt, vec, None, 1, int(body_exclude), gid)
        except Exception:
            return None
        if dist is None or dist < 0 or int(gid[0]) < 0:
            return None
        return z0 - float(dist)

    # Anchor the flat plane at the CENTER HIT, not the caller's surface_z: for
    # a RECESSED surface (a rimmed tray) surface_z is the AABB/rim top while
    # the placeable floor sits below it — anchoring at surface_z would DECLINE
    # (center reads non-flat) and fall back to the rim-inclusive bbox, placing
    # objects on the rim (ejected on settle). The center is the most reliably
    # flat point of any surface; for a plain tabletop center_hit == surface_z
    # and behavior is unchanged. Only re-anchor DOWNWARD (a recess): a center
    # hit far ABOVE surface_z means clutter on the surface → decline as before.
    ci, cj = int(nx) // 2, int(ny) // 2
    center_hit = _hit_z(float(xs[ci]), float(ys[cj]))
    if center_hit is None or center_hit > float(surface_z) + float(tol):
        return None  # centre not measurable / obstructed → caller falls back
    anchor_z = min(float(surface_z), float(center_hit))

    def _flat(x: float, y: float) -> bool:
        hz = _hit_z(x, y)
        return hz is not None and abs(hz - anchor_z) <= float(tol)

    flat = np.array([[_flat(x, y) for y in ys] for x in xs], dtype=bool)
    if not flat[ci, cj]:
        return None  # centre not flat → cannot anchor; caller falls back to bbox

    # Grow a centred rectangle [i0..i1] x [j0..j1] outward while each new border
    # row/column is entirely flat. Deterministic (fixed side order) → reproducible.
    i0 = i1 = ci
    j0 = j1 = cj
    grew = True
    while grew:
        grew = False
        if i0 > 0 and flat[i0 - 1, j0:j1 + 1].all():
            i0 -= 1
            grew = True
        if i1 < int(nx) - 1 and flat[i1 + 1, j0:j1 + 1].all():
            i1 += 1
            grew = True
        if j0 > 0 and flat[i0:i1 + 1, j0 - 1].all():
            j0 -= 1
            grew = True
        if j1 < int(ny) - 1 and flat[i0:i1 + 1, j1 + 1].all():
            j1 += 1
            grew = True
    return ((float(xs[i0]), float(xs[i1])), (float(ys[j0]), float(ys[j1])))


def _world_aabb(prop):
    """Forward-consistent world AABB ``(min, max)`` over all of prop's geoms.

    Same primitive the cavity measurement uses: each geom's tight AABB in its
    own frame, transformed to world, unioned. Forces ``physics.forward()`` so
    the read is forward-consistent regardless of lifecycle timing.
    """
    phys = prop._mojo.physics
    try:
        phys.forward()
    except Exception:
        pass
    mn = np.array([np.inf] * 3)
    mx = -mn
    for g in prop.body.geoms:
        try:
            b = phys.bind(g.mjcf)
            aabb = np.asarray(b.aabb)
            c, s = aabb[:3], aabb[3:]
            rot = np.asarray(b.xmat).reshape(3, 3)
            ctr = np.asarray(b.xpos) + rot.dot(c)
            cor = np.array([
                [sx * s[0], sy * s[1], sz * s[2]]
                for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
            ])
            wc = cor.dot(rot.T) + ctr
            mn = np.minimum(mn, wc.min(0))
            mx = np.maximum(mx, wc.max(0))
        except Exception:
            continue
    if not np.all(np.isfinite(mn)) or np.any(mx <= mn):
        return None
    return mn, mx


def measure_support_region(prop) -> Optional[Dict[str, Any]]:
    """Measured TOP-surface region of ``prop`` in the WORLD frame — the area
    another object can rest on.

    Returns ``{"frame": "world", "center": [cx, cy, top_z],
    "half_extents": [hx, hy, 0.0]}`` (the flat top face of the prop's world
    AABB), or ``None`` when no geoms are measurable. This is the general
    MEASURED counterpart to a DECLARED ``top_surface`` XML site: any asset that
    lacks the authored site still exposes a support region by measurement.
    """
    ab = _world_aabb(prop)
    if ab is None:
        return None
    mn, mx = ab
    return {
        "frame": "world",
        "center": [
            float((mn[0] + mx[0]) / 2.0),
            float((mn[1] + mx[1]) / 2.0),
            float(mx[2]),
        ],
        "half_extents": [
            float((mx[0] - mn[0]) / 2.0),
            float((mx[1] - mn[1]) / 2.0),
            0.0,
        ],
    }


def measure_footprint_radius_in_band(
    prop, z_lo: float, z_hi: float
) -> Optional[float]:
    """Max horizontal half-extent of ``prop``'s collision geoms that occupy the
    world z-band ``[z_lo, z_hi]`` — the prop's footprint AT THAT HEIGHT.

    Why this exists (H1b, 2026-06-22): ``footprint_radius`` is the prop's widest
    horizontal extent at ANY height — for a tall articulated asset that is the
    arm/shade reaching out high up (a desk lamp ~0.26 m). Placing a small object
    *beside* such a reference at table level must clear only the reference's
    geometry IN the object's own thin z-band (the lamp's small ~0.1 m base), not
    its arm span — otherwise the "beside" gap pushes the object off-surface or
    into the reference's convex hull, where it is ejected on settle.

    Measured exactly like ``_world_aabb`` (each geom's forward-consistent world
    AABB) but a geom contributes only when it intersects the band. Returns the
    larger of the two horizontal half-extents (a conservative circular radius),
    or ``None`` when no geom occupies the band. Asset-agnostic — queries the
    simulator's own geometry, never an asset name (Pillar A).
    """
    phys = prop._mojo.physics
    try:
        phys.forward()
    except Exception:
        pass
    xmn = ymn = np.inf
    xmx = ymx = -np.inf
    found = False
    for g in prop.body.geoms:
        try:
            b = phys.bind(g.mjcf)
            aabb = np.asarray(b.aabb)
            c, s = aabb[:3], aabb[3:]
            rot = np.asarray(b.xmat).reshape(3, 3)
            ctr = np.asarray(b.xpos) + rot.dot(c)
            cor = np.array([
                [sx * s[0], sy * s[1], sz * s[2]]
                for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
            ])
            wc = cor.dot(rot.T) + ctr
            gmn, gmx = wc.min(0), wc.max(0)
            if gmx[2] < z_lo or gmn[2] > z_hi:
                continue  # geom does not occupy the object's z-band
            xmn = min(xmn, gmn[0]); xmx = max(xmx, gmx[0])
            ymn = min(ymn, gmn[1]); ymx = max(ymx, gmx[1])
            found = True
        except Exception:
            continue
    if not found or not np.all(np.isfinite([xmn, xmx, ymn, ymx])):
        return None
    return float(max((xmx - xmn) / 2.0, (ymx - ymn) / 2.0))


def _geom_ids(prop, phys) -> set:
    out = set()
    for g in prop.body.geoms:
        try:
            out.add(int(phys.bind(g.mjcf).element_id))
        except Exception:
            continue
    return out


def quiesce_rest_state(props, phys, *, steps: int = 3, drift_tol: float = 2e-3) -> list:
    """SIMULTANEOUS zero-velocity rest adoption (SAGE fixed-point convention).

    Nonconvex scanned meshes ROCK in place indefinitely — pose stationary to
    sub-mm while contact chatter keeps qvel jittering — and SEQUENTIAL per-prop
    settles can never close a multi-prop scene: each settle steps the SHARED
    physics and re-excites whichever prop was zeroed last (live YCB: banana
    settled ⇒ box jitters; box settled ⇒ banana jitters). The fix is one
    simultaneous pass as the FINAL act of a settle sequence: step ``steps``
    frames to measure pose drift, then zero the root freejoint velocity of
    EVERY prop that is pose-stationary (< ``drift_tol``) AND touching
    something, all at once, followed by a single ``forward()`` and no further
    stepping. Genuinely moving bodies (drift ≥ tol) and contactless bodies
    (free fall is not a rest state) are left untouched. Returns the adopted
    prop class names.
    """
    import numpy as np

    poses0 = {}
    for p in props:
        try:
            poses0[id(p)] = np.asarray(p.body.get_position(), float)
        except Exception:
            continue
    try:
        for _ in range(int(steps)):
            phys.step()
    except Exception:
        return []
    adopted = []
    for p in props:
        p0 = poses0.get(id(p))
        if p0 is None:
            continue
        try:
            drift = float(np.linalg.norm(
                np.asarray(p.body.get_position(), float) - p0))
            if drift >= drift_tol:
                continue
            gids = _geom_ids(p, phys)
            d = phys.data
            if not any(
                int(d.contact[k].geom1) in gids
                or int(d.contact[k].geom2) in gids
                for k in range(int(d.ncon))
            ):
                continue
            fj = getattr(p.body.mjcf, "freejoint", None)
            if fj is None:
                continue
            phys.bind(fj).qvel[:] = 0.0
            adopted.append(type(p).__name__)
        except Exception:
            continue
    if adopted:
        try:
            phys.forward()
        except Exception:
            pass
    return adopted


def support_fraction(
    top, bottom=None, *, n: int = 3, max_gap: float = 0.02,
    max_penetration: float = 0.01,
) -> Optional[float]:
    """Fraction of an ``n``×``n`` grid over ``top``'s footprint whose downward
    ray lands on supporting geometry within ``max_gap`` of ``top``'s underside.

    Casts each ray from ABOVE ``top`` straight down, excluding ``top``'s own
    body, so the first reported hit is whatever lies beneath. A sample counts
    as supported when the gap between ``top``'s underside and the hit is in
    ``[-max_penetration, max_gap]``.

    ``bottom=None``  → any non-``top`` geom counts (rests on anything below).
    ``bottom`` given → only hits on ``bottom``'s geoms count.

    Returns ``None`` (not a number) when ray casting is unavailable or the
    excluding body id can't be resolved, so the caller can fall back safely.
    """
    try:
        import mujoco
    except Exception:
        return None
    ab = _world_aabb(top)
    if ab is None:
        return None
    mn, mx = ab
    phys = top._mojo.physics
    try:
        m = phys.model.ptr
        d = phys.data.ptr
        phys.forward()
    except Exception:
        return None
    # Resolve the body to exclude (so a downward ray skips top's own geoms).
    # Without it, the ray would hit top's own top face first → wrong answer.
    try:
        body_excl = int(phys.bind(top.body.mjcf).element_id)
    except Exception:
        return None
    if body_excl < 0:
        return None
    top_ids = _geom_ids(top, phys)
    bottom_ids = _geom_ids(bottom, phys) if bottom is not None else None

    obj_height = float(mx[2] - mn[2])
    z_start = float(mx[2]) + 0.01           # just above the top face
    expected_to_bottom = z_start - float(mn[2])   # ray distance to underside
    vec = np.array([0.0, 0.0, -1.0])
    xs = np.linspace(mn[0], mx[0], n)
    ys = np.linspace(mn[1], mx[1], n)
    geomid = np.zeros(1, dtype=np.int32)
    hits = 0
    total = 0
    for x in xs:
        for y in ys:
            total += 1
            pnt = np.array([float(x), float(y), z_start])
            try:
                dist = mujoco.mj_ray(m, d, pnt, vec, None, 1, body_excl, geomid)
            except Exception:
                return None
            gid = int(geomid[0])
            if gid < 0 or dist < 0:
                continue
            if gid in top_ids:              # belt-and-suspenders self-hit guard
                continue
            if bottom_ids is not None and gid not in bottom_ids:
                continue
            gap = float(dist) - expected_to_bottom
            if -max_penetration <= gap <= max_gap:
                hits += 1
    if total == 0:
        return None
    return hits / total
