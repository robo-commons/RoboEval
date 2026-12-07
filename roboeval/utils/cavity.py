"""Runtime measured-cavity accessor (#367, 2026-06-18).

THE GAP THIS CLOSES (system-plumbing): the pipeline MEASURES an unseen
asset's interior free space during discovery (``probe_runner.
_measure_interior_free_space``), but that measurement dead-ends as PROSE in
a prompt. There is a complete chain for DECLARED affordances
(``prop.get_affordance("top_surface")`` → ``PlacementMixin.place_on``) but
NO runtime accessor for a MEASURED affordance (a cavity), so authored task
code hand-computes cavity coordinates and gets them wrong.

This module ports the GENERAL OBB-sampling free-space measurement out of
``gensim/idioms/probe_runner.py`` into RoboEval so it is callable by authored
task code WITHOUT importing gensim. It is Pillar A — measured, never
asset-specific: it works for ANY enclosing asset (microwave, drawer, box,
oven) because it reasons purely about geom oriented-bounding-boxes, not asset
identity.

Key difference from the probe_runner port: this returns the cavity center in
the WORLD frame (not asset-local) so ``place_inside`` / ``is_inside`` callers
can use it directly without re-applying the body transform.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


def _geom_world_obbs(prop, phys):
    """``[(world_center, world_rot 3x3, half_size 3), ...]`` for every geom.

    The same primitive the framework's ``BodyBoundingBox`` uses
    (``physics.bind(geom.mjcf).aabb`` + ``.xpos`` + ``.xmat``): each geom's
    tight AABB in its own frame, transformed to world. A point is OCCUPIED
    iff it lies inside any geom's oriented box — no raycast, no test-geom
    insertion, deterministic. (Ported from probe_runner._geom_obbs.)
    """
    obbs = []
    for g in prop.body.geoms:
        try:
            b = phys.bind(g.mjcf)
            aabb = np.asarray(b.aabb)
            c, s = aabb[:3], aabb[3:]
            rot = np.asarray(b.xmat).reshape(3, 3)
            ctr = np.asarray(b.xpos) + rot.dot(np.asarray(c))
            obbs.append((ctr, rot, np.asarray(s)))
        except Exception:
            continue
    return obbs


def measure_interior_cavity(prop) -> Optional[Dict[str, Any]]:
    """Largest UNOCCUPIED interior box of ``prop`` in its CURRENT pose.

    Approach (collision-by-OBB-sampling, no raycast — ported from
    ``probe_runner._measure_interior_free_space``):
      1. Build every geom's world oriented-bounding-box.
      2. Coarse 3D grid over the asset's world AABB; a cell is OCCUPIED if it
         lies inside any geom OBB.
      3. An empty cell is INTERIOR iff it is bounded by an occupied cell on
         EVERY axis (so exterior air, open on a whole axis, is excluded; the
         open-door face is fine because the cavity is still bounded by
         back/walls/floor/ceiling).
      4. Report the bounding box of the interior free cells.

    Returns ``{"center": [x,y,z] WORLD, "half_extents": [hx,hy,hz],
    "frame": "world"}`` for the largest enclosed free cavity, or ``None`` when
    no interior cavity is found (non-enclosing assets, or an enclosing asset
    that is closed so there is no measurable free volume).

    Forces ``prop._mojo.physics.forward()`` before reading geom poses so the
    measurement is forward-consistent regardless of WHEN in the lifecycle it
    is called (the #378 rationale: a stale kinematics tree yields phantom
    geometry → a cavity in the wrong place).
    """
    phys = prop._mojo.physics
    try:
        phys.forward()
    except Exception:
        pass
    obbs = _geom_world_obbs(prop, phys)
    if not obbs:
        return None

    def _occupied(pt) -> bool:
        for ctr, rot, s in obbs:
            if np.all(np.abs(rot.T.dot(pt - ctr)) <= s):
                return True
        return False

    # World AABB of the whole asset (in its current pose).
    mn = np.array([np.inf] * 3)
    mx = -mn
    for ctr, rot, s in obbs:
        cor = np.array([
            [sx * s[0], sy * s[1], sz * s[2]]
            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
        ])
        wc = cor.dot(rot.T) + ctr
        mn = np.minimum(mn, wc.min(0))
        mx = np.maximum(mx, wc.max(0))
    if not np.all(np.isfinite(mn)) or np.any(mx <= mn):
        return None

    N = 24  # #387: finer grid (was 16) so thin walls/floors of small hollow
    # containers (e.g. a 0.015 m bin wall) register reliably; ~13.8k occupancy
    # tests, still deterministic & cheap. PURE resolution bump — the enclosure
    # RULE below is unchanged (an earlier attempt that ALSO relaxed the rule
    # regressed the microwave box cavity; this does not touch the rule).
    axes = [np.linspace(mn[a], mx[a], N) for a in range(3)]
    grid = np.zeros((N, N, N), dtype=bool)
    for i, x in enumerate(axes[0]):
        for j, y in enumerate(axes[1]):
            for k, z in enumerate(axes[2]):
                grid[i, j, k] = _occupied(np.array([x, y, z]))

    def _bounded(i, j, k) -> bool:
        if grid[i, j, k]:
            return False
        for ax, idx in ((0, i), (1, j), (2, k)):
            hit_axis = False
            for d in (-1, 1):
                t = idx + d
                while 0 <= t < N:
                    c = [i, j, k]
                    c[ax] = t
                    if grid[c[0], c[1], c[2]]:
                        hit_axis = True
                        break
                    t += d
            if not hit_axis:
                return False  # open along a whole axis → exterior air
        return True

    interior = [
        (i, j, k)
        for i in range(N) for j in range(N) for k in range(N)
        if _bounded(i, j, k)
    ]
    if not interior:
        return None

    arr = np.array(interior, dtype=float)
    cell = (mx - mn) / (N - 1)
    pts = mn + arr * cell  # interior cell centers, WORLD frame
    wmin = pts.min(0)
    wmax = pts.max(0)
    center_w = (wmin + wmax) / 2.0
    half = (wmax - wmin) / 2.0

    return {
        "frame": "world",
        "center": [round(float(x), 4) for x in center_w],
        "half_extents": [round(float(x), 4) for x in half],
        "n_interior_cells": len(interior),
        "grid_resolution": N,
    }
