"""GeometryMixin -- discovery helpers and env primitives for Phase 31.5.

Mixed into RoboEvalEnv to provide geometry analysis (fit_line, fit_grid,
fit_lattice_3d, fit_circle, cluster_z_levels, infer_support_chain, is_on,
centroid) and placement primitives (scatter_on, place_in_grid, place_in_line,
settle_environment) without cross-package imports.
"""

from __future__ import annotations

import math
import os
from typing import Sequence, Optional

import numpy as np

from roboeval.utils.measured import measured_predicate


class PlacementSamplingError(RuntimeError):
    """T3c (2026-06-10) — collision-free placement sampling exhausted its
    attempt budget. Fail-loud analog of robosuite's RandomizationError:
    a silent overlapping placement would settle into interpenetration
    or push props off the surface."""


class PlacementError(RuntimeError):
    """F1-runtime-ws — a deterministic (grid/line) placement cannot fit inside
    the resolved placement region. The robosuite ``RandomizationError`` analog
    the orchestrator can catch: a marched grid that overruns the
    manifest-declared workspace would push props out of reach / off-surface, so
    we fail loud rather than emit an out-of-bounds layout."""


class GeometryMixin:
    """Mix into RoboEvalEnv to provide discovery helpers and env primitives.

    This class is a mixin -- it does not define __init__. The host class
    (RoboEvalEnv) provides attributes the mixin methods depend on:
    RESET_ROBOT_QUAT, _mojo, and the list of kinematic props (retrieved
    via introspection or a host-provided property).
    """

    # --- Direction resolution ---

    _DIRECTION_VECTORS = {
        "+x": np.array([1.0, 0.0, 0.0]),
        "-x": np.array([-1.0, 0.0, 0.0]),
        "+y": np.array([0.0, 1.0, 0.0]),
        "-y": np.array([0.0, -1.0, 0.0]),
        "+z": np.array([0.0, 0.0, 1.0]),
        "-z": np.array([0.0, 0.0, -1.0]),
        "up": np.array([0.0, 0.0, 1.0]),
        "down": np.array([0.0, 0.0, -1.0]),
    }

    _ROBOT_FRAME_TOKENS = {
        "forward", "front", "back", "behind", "left", "right"}

    def _resolve_direction(self, token, frame: str = "world") -> np.ndarray:
        """Resolve explicit axes or directions viewed from the live robot.

        With native workspace bounds, left/right refer to the view toward its
        center; front is toward the robot. Without selected bounds, preserve
        RoboEval's native base-orientation convention.
        """
        if isinstance(token, np.ndarray):
            vec = np.asarray(token, dtype=float)
            if vec.shape != (3,) or not np.isfinite(vec).all():
                raise ValueError("direction vector must contain three finite values")
            norm = np.linalg.norm(vec)
            return vec / norm if norm > 0 else vec
        if not isinstance(token, str):
            raise ValueError(f"direction must be str or np.ndarray, got {type(token)}")
        if token in self._DIRECTION_VECTORS:
            return self._DIRECTION_VECTORS[token].copy()
        if token not in self._ROBOT_FRAME_TOKENS:
            raise ValueError(f"unknown direction token '{token}'")
        bounds = getattr(self, "_workspace_bounds", None)
        if bounds is not None:
            bounds = np.asarray(bounds, dtype=float)
            if (bounds.shape != (2, 2) or not np.isfinite(bounds).all()
                    or np.any(bounds[:, 0] >= bounds[:, 1])):
                raise ValueError("selected workspace bounds must be finite world-XY intervals")
            try:
                base = np.asarray(self._mojo.physics.bind(self.robot.pelvis.mjcf).xpos,
                                  dtype=float)
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError("selected workspace requires a readable native robot base") from exc
            if base.shape != (3,) or not np.isfinite(base).all():
                raise ValueError("native robot base must contain three finite values")
            forward = np.r_[bounds.mean(axis=1) - base[:2], 0.0]
            norm = np.linalg.norm(forward)
            if norm <= 1e-6:
                raise ValueError("robot base and workspace center have coincident XY")
            forward /= norm
            left = np.array([-forward[1], forward[0], 0.0])
            return {"left": left, "right": -left, "front": -forward,
                    "forward": forward, "back": forward, "behind": forward}[token]
        from pyquaternion import Quaternion
        quat = self._live_robot_base_quat()
        if quat is None:
            quat = getattr(self, "RESET_ROBOT_QUAT", np.array([1., 0., 0., 0.]))
        axis = {"forward": "+x", "behind": "-x", "left": "+y", "right": "-y",
                "front": "-x", "back": "+x"}[token]
        return Quaternion(quat).rotate(self._DIRECTION_VECTORS[axis])

    def _live_robot_base_quat(self):
        """Live world orientation of the robot base (wxyz) from the loaded
        model, or None when unreadable (no robot / probe scene) — callers
        fall back to RESET_ROBOT_QUAT."""
        try:
            robot = getattr(self, "robot", None)
            if robot is None:
                return None
            q = np.asarray(
                self._mojo.physics.bind(robot.pelvis.mjcf).xquat, dtype=float)
            if q.shape == (4,) and np.isfinite(q).all() \
                    and np.linalg.norm(q) > 1e-6:
                return q
        except Exception:
            pass
        return None

    def _resolve_tolerance(self, base: str = "footprint_radius", factor: float = 1.0) -> float:
        """Default tolerance for discovery helpers, derived from asset footprint.

        Returns 0.02 * factor (2 cm default, half of a 4 cm cube).
        """
        return 0.02 * factor

    # --- Discovery helpers ---

    @measured_predicate(category="analysis")
    def centroid(self, props: Sequence) -> np.ndarray:
        """3D centroid of prop positions."""
        positions = np.array([p.body.get_position() for p in props])
        return positions.mean(axis=0)

    @measured_predicate(category="relation")
    def is_on(self, top, bottom=None, *, tol: Optional[float] = None) -> bool:
        """True iff *top* rests directly on *bottom* (or on the table if bottom is None).

        For on-table checks (bottom is None): uses collision with the table's
        top geom as the primary gate. No absolute Z comparison — table body
        position is the body ORIGIN (z≈0), not the mesh surface (z≈0.95).
        Collision is the physically correct and domain-agnostic check.

        For stacking checks: uses relative Z between the two props (observed
        stacking increment) plus XY proximity within combined footprint radii.
        """
        if tol is None:
            tol = self._resolve_tolerance()
        top_pos = top.body.get_position()

        if bottom is None:
            # On-table: collision-based. Works for any table mesh geometry.
            table = getattr(self, "table", None)
            if table is not None:
                table_top = getattr(table, "table_top", None)
                if table_top is not None and hasattr(top, "is_colliding"):
                    return bool(top.is_colliding(table_top))
            # Fallback if no table ref: check if prop is roughly at the lowest
            # occupied Z level (peer-relative, no absolute constant).
            all_cubes = getattr(self, "cubes", [])
            if all_cubes:
                all_z = [float(c.body.get_position()[2]) for c in all_cubes]
                min_z = min(all_z)
                return bool(abs(float(top_pos[2]) - min_z) < tol)
            return False

        bot_pos = bottom.body.get_position()
        # Expected origin-to-origin dz when ``top`` rests on ``bottom``'s top
        # surface MUST mirror how place_on/stack_on actually SEAT the object:
        # they place top.origin at  surface_top_z + top._seat_offset_z  (the
        # measured origin-to-bottom offset, #412/#413). So the predicate's
        # expected dz is  (bottom origin→top)  +  (top origin→bottom):
        #   bottom origin→top = 2*footprint_radius_z(bottom) − seat_offset(bottom)
        #   top    origin→bottom = seat_offset(top)
        # For a vertically-centred origin (cube) seat_offset == footprint_radius_z
        # and this collapses to the old fr_z(bottom)+fr_z(top) — symmetric assets
        # unchanged. For an OFF-CENTRE origin (lamp, freejoint-above-centre) the
        # old formula was off by (origin_z−centre_z), failing is_on by ~0.12 m on
        # a physically-correct stack → silent _success() failure. Measured, no
        # asset names, defensive fallback to footprint_radius_z. (C3, 2026-06-21)
        def _seat(p):
            fn = getattr(p, "_seat_offset_z", None)
            try:
                return float(fn()) if callable(fn) else float(getattr(p, "footprint_radius_z", 0.02))
            except Exception:
                return float(getattr(p, "footprint_radius_z", 0.02))
        bot_fr = float(getattr(bottom, "footprint_radius_z", 0.02))
        expected_dz = (2.0 * bot_fr - _seat(bottom)) + _seat(top)
        z_ok = abs(float(top_pos[2] - bot_pos[2]) - expected_dz) < tol
        xy_dist = float(np.linalg.norm(top_pos[:2] - bot_pos[:2]))
        xy_ok = xy_dist < (getattr(top, "footprint_radius", 0.02) + getattr(bottom, "footprint_radius", 0.02))
        return bool(z_ok and xy_ok)

    @measured_predicate(category="relation")
    def is_supported(self, top, bottom=None, *, frac: float = 0.7,
                     tol: Optional[float] = None) -> bool:
        """Stronger, geometry-general sibling of ``is_on`` (#392, SAGE rays).

        Casts downward rays over ``top``'s footprint against MuJoCo's OWN
        collision geometry (``roboeval.utils.support.support_fraction``) and
        returns True iff at least ``frac`` of the samples land on supporting
        geometry within a small gap. Because it queries the simulator's own
        geometry it works for ANY asset — primitive, mesh, or articulated — and
        catches edge-balancing / overhang that ``is_on``'s centroid+footprint
        test passes incorrectly.

        ``bottom=None`` → supported by anything below; ``bottom`` given → only
        support from that prop counts. Falls back to ``is_on`` whenever ray
        casting is unavailable, so it is strictly additive and never worse.
        """
        try:
            from roboeval.utils.support import support_fraction
            f = support_fraction(top, bottom)
        except Exception:
            f = None
        if f is None:
            return self.is_on(top, bottom, tol=tol)
        return bool(f >= frac)

    # ── frame-aware relational predicates (#393) ──────────────────────────
    # Complex arrangement tasks ("fork left of plate", "mug behind bowl",
    # "napkin between the forks") need MEASURED directional relations. These
    # reuse the SAME frame map as place_beside (_resolve_direction), so "left"
    # means the same thing whether you PLACE relative to it or VERIFY it — the
    # place/predicate symmetry. All operate on measured body positions +
    # footprints, zero asset-specific logic. (LLM authors were reinventing
    # these per-task as private _is_left_of/_is_behind/_is_aligned helpers;
    # now they are first-class so authored _success() bodies share one correct
    # convention instead of each guessing the frame.)

    def _planar_offset(self, a, b, token) -> float:
        """Signed XY offset of ``a`` relative to ``b`` along frame ``token``
        (Z ignored). ``>0`` means ``a`` lies in the ``token`` direction from
        ``b``. Uses the same _resolve_direction map as place_beside."""
        d = np.asarray(self._resolve_direction(token), dtype=float)[:2]
        n = np.linalg.norm(d)
        if n == 0.0:
            return 0.0
        d = d / n
        pa = np.asarray(a.body.get_position(), dtype=float)[:2]
        pb = np.asarray(b.body.get_position(), dtype=float)[:2]
        return float((pa - pb).dot(d))

    @measured_predicate(category="relation")
    def is_left_of(self, a, b, *, tol: Optional[float] = None) -> bool:
        """True iff ``a`` is to the LEFT of ``b`` (same frame as
        place_beside(direction='left'))."""
        return self._planar_offset(a, b, "left") > (0.0 if tol is None else tol)

    @measured_predicate(category="relation")
    def is_right_of(self, a, b, *, tol: Optional[float] = None) -> bool:
        """True iff ``a`` is to the RIGHT of ``b`` (robot/camera frame)."""
        return self._planar_offset(a, b, "right") > (0.0 if tol is None else tol)

    @measured_predicate(category="relation")
    def is_in_front_of(self, a, b, *, tol: Optional[float] = None) -> bool:
        """True iff ``a`` is IN FRONT OF ``b`` (toward the robot, frame-aware)."""
        return self._planar_offset(a, b, "front") > (0.0 if tol is None else tol)

    @measured_predicate(category="relation")
    def is_behind(self, a, b, *, tol: Optional[float] = None) -> bool:
        """True iff ``a`` is BEHIND ``b`` (away from the robot, frame-aware)."""
        return self._planar_offset(a, b, "behind") > (0.0 if tol is None else tol)

    @measured_predicate(category="relation")
    def is_between(self, x, a, b, *, tol: Optional[float] = None) -> bool:
        """True iff ``x`` lies on the segment between ``a`` and ``b`` (within
        ``tol`` perpendicular distance, projection parameter in [0,1])."""
        if tol is None:
            tol = self._resolve_tolerance()
        px = np.asarray(x.body.get_position(), dtype=float)[:2]
        pa = np.asarray(a.body.get_position(), dtype=float)[:2]
        pb = np.asarray(b.body.get_position(), dtype=float)[:2]
        ab = pb - pa
        l2 = float(ab.dot(ab))
        if l2 == 0.0:
            return bool(np.linalg.norm(px - pa) <= tol)
        t = float((px - pa).dot(ab) / l2)
        if not (-1e-6 <= t <= 1.0 + 1e-6):
            return False
        proj = pa + t * ab
        return bool(np.linalg.norm(px - proj) <= tol)

    @measured_predicate(category="relation")
    def is_aligned(self, props, *, axis: str = "forward",
                   tol: Optional[float] = None) -> bool:
        """True iff all ``props`` are collinear along frame direction ``axis``
        (their spread PERPENDICULAR to that axis is within ``tol``)."""
        if tol is None:
            tol = self._resolve_tolerance()
        if len(props) < 2:
            return True
        d = np.asarray(self._resolve_direction(axis), dtype=float)[:2]
        n = np.linalg.norm(d)
        if n == 0.0:
            return True
        d = d / n
        perp = np.array([-d[1], d[0]])
        offs = [
            float(np.asarray(p.body.get_position(), dtype=float)[:2].dot(perp))
            for p in props
        ]
        return bool(max(offs) - min(offs) <= tol)

    # ── #401 extended measured relations ──────────────────────────────────
    # New relations added through the open marker seam (#400): each is a single
    # decorated method, MEASURED from positions + footprints, and auto-advertises
    # to the author with zero other wiring. They unlock novel arrangement intents
    # (encircle, on-surface containment, even radial spacing, tight pile, sorted
    # bunches) that the prior vocabulary could not express.

    @measured_predicate(category="relation")
    def is_within_footprint(self, inner, outer, *, frac: float = 1.0) -> bool:
        """True iff ``inner``'s XY centre lies within ``outer``'s MEASURED
        footprint (radius × ``frac``). The "resting ON the surface of / within
        the rim of" relation — e.g. food on a plate, a coaster under a mug —
        distinct from ``is_on`` (contact at the stacking increment) and
        ``is_inside`` (enclosed cavity). Footprint is measured; no literal."""
        ip = np.asarray(inner.body.get_position(), dtype=float)[:2]
        op = np.asarray(outer.body.get_position(), dtype=float)[:2]
        r = float(getattr(outer, "footprint_radius", 0.02)) * float(frac)
        return bool(float(np.linalg.norm(ip - op)) <= r)

    @measured_predicate(category="relation")
    def is_centered_above(self, top, base_props, *,
                          tol: Optional[float] = None) -> bool:
        """True iff ``top``'s XY centre sits over the CENTROID of ``base_props``
        AND ``top`` rests ABOVE them (higher Z). The pyramid-apex relation: an
        apex stacked SYMMETRICALLY on a multi-prop base. Distinct from ``is_on``
        (apex on ONE base prop, ~half the base-span off-centre = a leaning tower,
        NOT a pyramid — the spell→pyramid free-form failure #474). Tolerance
        auto-scales to the base spread (40% of the widest base separation), so a
        centred apex (~0 off) passes and a tower (~50% of the span off) fails, at
        any cube size. Measured from positions; no literal."""
        bases = list(base_props)
        if not bases:
            return False
        tp = np.asarray(top.body.get_position(), dtype=float)
        pts = [np.asarray(b.body.get_position(), dtype=float) for b in bases]
        centroid = np.mean(pts, axis=0)
        if tol is None:
            span = 0.0
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    span = max(span, float(np.linalg.norm(pts[i][:2] - pts[j][:2])))
            tol = 0.4 * span if span > 1e-6 else self._resolve_tolerance()
        centred = float(np.linalg.norm(tp[:2] - centroid[:2])) <= tol
        above = float(tp[2]) > float(centroid[2])
        return bool(centred and above)

    @measured_predicate(category="relation")
    def surrounds(self, ring, target, *, tol: Optional[float] = None) -> bool:
        """True iff ``target`` lies inside the XY polygon formed by the ``ring``
        props' centres (≥3) — the ENCIRCLE / "arrange around" relation. The ring
        is ordered by angle about its centroid, so the caller need not pre-sort.
        Measured from positions; works for any assets."""
        if len(ring) < 3:
            return False
        pts = np.array(
            [np.asarray(p.body.get_position(), dtype=float)[:2] for p in ring]
        )
        c = pts.mean(axis=0)
        order = np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))
        poly = pts[order]
        tp = np.asarray(target.body.get_position(), dtype=float)[:2]
        return bool(self._point_in_polygon(tp, poly))

    @measured_predicate(category="relation")
    def is_radially_arranged(self, props, *, center=None,
                             tol: Optional[float] = None) -> bool:
        """True iff ``props`` are both EQUIDISTANT from ``center`` (their XY
        centroid when None) AND roughly EQUIANGULAR about it — evenly spread on a
        ring. Stronger than ``fit_circle`` (which checks equidistance only).
        Measured. ``tol`` bounds both the radial spread (metres) and the angular
        gap deviation (as a fraction of the ideal 2π/N spacing)."""
        if len(props) < 3:
            return True
        if tol is None:
            tol = self._resolve_tolerance()
        pts = np.array(
            [np.asarray(p.body.get_position(), dtype=float)[:2] for p in props]
        )
        c = np.asarray(center, dtype=float)[:2] if center is not None else pts.mean(axis=0)
        radii = np.linalg.norm(pts - c, axis=1)
        if radii.max() - radii.min() > tol:
            return False  # not equidistant → not a clean ring
        angles = np.sort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))
        gaps = np.diff(np.concatenate([angles, [angles[0] + 2 * np.pi]]))
        ideal = 2 * np.pi / len(props)
        # angular regularity: every gap within `tol` (as a fraction) of ideal
        return bool(np.all(np.abs(gaps - ideal) <= max(tol, 0.15) * ideal * 4))

    @measured_predicate(category="relation")
    def is_clustered(self, props, *, radius: Optional[float] = None,
                     tol: Optional[float] = None) -> bool:
        """True iff every prop lies within ``radius`` of the group's XY centroid
        — a tight bunch / pile / heap. Default ``radius`` is derived from the
        props' MEASURED footprints (mean footprint × props count factor), never a
        hardcoded literal (Pillar D). Measured."""
        if len(props) < 2:
            return True
        pts = np.array(
            [np.asarray(p.body.get_position(), dtype=float)[:2] for p in props]
        )
        c = pts.mean(axis=0)
        if radius is None:
            mean_fp = float(np.mean(
                [float(getattr(p, "footprint_radius", 0.02)) for p in props]
            ))
            # A compact bunch. The old factor max(2.0, sqrt(n)) was the THEORETICAL
            # touching-distance; a physically SETTLED free-cube pile relaxes a little
            # wider (#418 — a tight-placed 3-cube pile settles to ~2.7× footprint, not
            # 2×), so the tighter bound rejected perfectly-good settled piles. Floor at
            # 3.0× (a still-visibly-tight heap of ≤9 props) so the layout's compact
            # placement survives settle by measurement; larger piles scale with sqrt(n).
            radius = mean_fp * max(3.0, len(props) ** 0.5)
        return bool(np.all(np.linalg.norm(pts - c, axis=1) <= radius))

    @measured_predicate(category="relation")
    def are_separated(self, group_a, group_b, *, gap: Optional[float] = None) -> bool:
        """True iff the CLOSEST pair across ``group_a`` and ``group_b`` is at
        least ``gap`` apart — two bunches kept distinct (the sorting / "keep the
        piles apart" relation). Default ``gap`` = sum of the two groups' mean
        footprints (measured, no literal). Measured."""
        if not group_a or not group_b:
            return True
        pa = np.array(
            [np.asarray(p.body.get_position(), dtype=float)[:2] for p in group_a]
        )
        pb = np.array(
            [np.asarray(p.body.get_position(), dtype=float)[:2] for p in group_b]
        )
        if gap is None:
            fa = float(np.mean([float(getattr(p, "footprint_radius", 0.02)) for p in group_a]))
            fb = float(np.mean([float(getattr(p, "footprint_radius", 0.02)) for p in group_b]))
            gap = (fa + fb) * 2.0
        # min pairwise distance between the two point sets
        dmin = min(
            float(np.linalg.norm(a - b)) for a in pa for b in pb
        )
        return bool(dmin >= gap)

    @staticmethod
    def _point_in_polygon(pt, poly) -> bool:
        """Ray-cast point-in-polygon test on XY (poly = Nx2, ordered). Measured
        geometry helper shared by ``surrounds``."""
        x, y = float(pt[0]), float(pt[1])
        n = len(poly)
        inside = False
        j = n - 1
        for i in range(n):
            xi, yi = float(poly[i][0]), float(poly[i][1])
            xj, yj = float(poly[j][0]), float(poly[j][1])
            if ((yi > y) != (yj > y)) and (
                x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi
            ):
                inside = not inside
            j = i
        return inside

    @measured_predicate(category="analysis")
    def fit_line(self, props: Sequence, *, tol: Optional[float] = None) -> dict:
        """PCA line fit on XY positions.

        Returns ``{axis, residuals, max_residual, ordering, ok}`` where
        *ok* is True when max perpendicular residual < *tol*.
        """
        if tol is None:
            tol = self._resolve_tolerance()
        positions = np.array([p.body.get_position() for p in props])
        xy = positions[:, :2]
        center = xy.mean(axis=0)
        centered = xy - center
        cov = np.cov(centered.T) if centered.shape[0] > 1 else np.eye(2) * 1e-9
        eigvals, eigvecs = np.linalg.eigh(cov)
        axis = eigvecs[:, -1]  # largest eigenvalue direction
        # Residuals = perpendicular distances
        residuals = np.abs(centered @ np.array([-axis[1], axis[0]]))
        max_residual = residuals.max() if len(residuals) > 0 else 0.0
        # Ordering along the line axis
        projections = centered @ axis
        ordering = np.argsort(projections).tolist()
        ok = max_residual < tol
        return {
            "axis": axis.tolist(),
            "residuals": residuals.tolist(),
            "max_residual": float(max_residual),
            "ordering": ordering,
            "ok": bool(ok),
        }

    @measured_predicate(category="analysis")
    def fit_grid(self, props: Sequence, *, dims: tuple, tol: Optional[float] = None) -> dict:
        """Fit points to a 2D grid of given dims (rows, cols).

        Returns cell assignment via PCA-based axis decomposition.
        """
        if tol is None:
            tol = self._resolve_tolerance()
        positions = np.array([p.body.get_position() for p in props])
        xy = positions[:, :2]
        n_expected = dims[0] * dims[1]
        if len(xy) != n_expected:
            return {"ok": False, "reason": f"expected {n_expected} props, got {len(xy)}"}
        center = xy.mean(axis=0)
        centered = xy - center
        cov = np.cov(centered.T) if centered.shape[0] > 1 else np.eye(2)
        eigvals, eigvecs = np.linalg.eigh(cov)
        u_axis, v_axis = eigvecs[:, -1], eigvecs[:, -2]
        u_coords = centered @ u_axis
        v_coords = centered @ v_axis
        cells = {}
        for idx, p in enumerate(props):
            cells[idx] = (int(u_coords[idx] > 0), int(v_coords[idx] > 0))
        return {"ok": True, "cells": cells, "u_axis": u_axis.tolist(), "v_axis": v_axis.tolist()}

    def fit_lattice_3d(self, props: Sequence, *, dims: tuple, spacing=None, tol: Optional[float] = None) -> dict:
        """Fit points to a 3D lattice of given dims (nx, ny, nz).

        Returns ``{ok, z_levels}`` where z_levels assigns each prop
        to one of *dims[2]* z-buckets via quantile thresholds.
        """
        if tol is None:
            tol = self._resolve_tolerance()
        positions = np.array([p.body.get_position() for p in props])
        n_expected = dims[0] * dims[1] * dims[2]
        if len(positions) != n_expected:
            return {"ok": False, "reason": f"expected {n_expected} props, got {len(positions)}"}
        z_sorted = np.sort(positions[:, 2])
        z_thresholds = [np.quantile(z_sorted, (k + 1) / dims[2]) for k in range(dims[2] - 1)]
        z_level = np.digitize(positions[:, 2], z_thresholds)
        return {"ok": True, "z_levels": z_level.tolist()}

    @measured_predicate(category="analysis")
    def fit_circle(self, props: Sequence, *, tol: Optional[float] = None) -> dict:
        """Fit a circle to XY positions.

        Returns ``{center, radius, residuals, ok}`` where *ok* is True
        when all radial residuals are within *tol*.
        """
        if tol is None:
            tol = self._resolve_tolerance()
        positions = np.array([p.body.get_position() for p in props])
        xy = positions[:, :2]
        center = xy.mean(axis=0)
        radii = np.linalg.norm(xy - center, axis=1)
        r_mean = radii.mean()
        residuals = np.abs(radii - r_mean)
        ok = residuals.max() < tol if len(residuals) > 0 else False
        return {
            "center": center.tolist(),
            "radius": float(r_mean),
            "residuals": residuals.tolist(),
            "ok": bool(ok),
        }

    @measured_predicate(category="analysis")
    def cluster_z_levels(self, props: Sequence, *, num_levels: int) -> list:
        """Partition props into *num_levels* z-buckets.

        Returns a list of lists, where each inner list contains the
        props belonging to that z-level (lowest first).
        """
        positions = np.array([p.body.get_position() for p in props])
        z_values = positions[:, 2]
        thresholds = [np.quantile(z_values, (k + 1) / num_levels) for k in range(num_levels - 1)]
        buckets: list[list] = [[] for _ in range(num_levels)]
        for idx, z in enumerate(z_values):
            bucket = sum(1 for t in thresholds if z > t)
            buckets[bucket].append(props[idx])
        return buckets

    @measured_predicate(category="analysis")
    def infer_support_chain(self, props: Sequence, *, tol: Optional[float] = None) -> list:
        """Infer which props are stacked directly on others.

        Returns a list of chains (each a list of Props from bottom to
        top) built by greedy bottom-up walking using :meth:`is_on`.
        """
        if tol is None:
            tol = self._resolve_tolerance()
        sorted_props = sorted(props, key=lambda p: p.body.get_position()[2])
        chains: list[list] = []
        used: set[int] = set()
        for p in sorted_props:
            if id(p) in used:
                continue
            chain = [p]
            used.add(id(p))
            current = p
            while True:
                next_prop = None
                for q in sorted_props:
                    if id(q) in used:
                        continue
                    if self.is_on(q, current, tol=tol):
                        next_prop = q
                        break
                if next_prop is None:
                    break
                chain.append(next_prop)
                used.add(id(next_prop))
                current = next_prop
            chains.append(chain)
        return chains

    # --- Env placement primitives ---

    def settle_environment(
        self,
        max_steps: int = 200,
        atol: float = 1e-3,
        *,
        past_n: int = None,
        strict: bool = None,
        recover_fallen: bool = True,
    ) -> int:
        """Loop mj_step until all kinematic props are static OR max_steps reached.

        Wave 35.4 (2026-06-07) — past-N-frames rolling stability detector
        + fail-loud option. T3a (2026-06-10) — defaults consolidated
        into :mod:`roboeval.utils.settle_policy`; the prior past_n=1
        "back-compat" default was a NO-OP (single-frame check exits
        after 1 step on any flush-placed scene — empirically proven by
        the 2026-06-10 live E2E where the LLM's batch-place +
        settle_environment(200) pattern settled in 1 step).

        Args:
            max_steps: cap on physics steps.
            atol: per-frame velocity tolerance.
            past_n: declare static only when the LAST ``past_n`` consecutive
                frames had ALL props static. ``None`` →
                ``settle_policy.runtime_past_n()`` (default 3,
                ROBOEVAL_SETTLE_PAST_N override, floored at 2).
            strict: when True, raise ``SettleNonConvergent`` on
                ``max_steps`` exhaustion instead of silently returning
                ``max_steps``. ``None`` → ``settle_policy.default_strict()``.

        Returns:
            Number of physics steps taken (≤ ``max_steps``).

        Raises:
            roboeval.envs.props.prop.SettleNonConvergent: when
                ``strict=True`` and convergence fails. Lazy-imported so
                the mixin stays import-cycle-clean.
        """
        from roboeval.utils import settle_policy
        if past_n is None:
            past_n = settle_policy.runtime_past_n()
        past_n = max(1, min(past_n, max_steps))
        if strict is None:
            strict = settle_policy.default_strict()

        # Flush pending qpos writes from recent set_pose / place_* calls
        # into the kinematics tree so the first step integrates from
        # valid xpos rather than stale state. (T3a-2: hoisted from the
        # deleted RoboEvalEnv.settle_environment override, which
        # MRO-shadowed this detector with a fixed-step loop — the
        # past-N path was dead code on real envs until 2026-06-10.)
        try:
            self._mojo.physics.forward()
        except Exception:
            pass

        props = self._get_kinematic_props() if hasattr(self, "_get_kinematic_props") else []

        # #409 — articulated FIXTURE props (a tall/heavy ModularArticulateObject
        # with a freejoint base, e.g. a desk lamp or microwave) must be held
        # PINNED during the whole-scene settle, not just their own placement
        # settle. Otherwise a movable object settling against them bumps the free
        # base → the tall mesh topples → NaN/Inf in the solver (mjWARN_BADQACC),
        # which used to surface as an unfixable "runtime_error". Capture each
        # fixture's placed pose once, then re-pin after every step below.
        # Articulated FIXTURES (a freejoint-base ModularArticulateObject like a
        # desk lamp / microwave) are CollidableProps, NOT KinematicProps, so they
        # are absent from ``props`` above (#409 followup — the lamp was being
        # shoved 0.4 m because it was neither settled nor pinned). Scan instance
        # attributes directly for anything that exposes the fixture-pin contract.
        fixtures = self._get_articulated_fixtures()

        def _pin(fx):
            # Prefer the WHOLE-articulation pin (base + arm joints, #409 followup);
            # fall back to base-only for older fixtures.
            (getattr(fx, "_pin_fixture", None) or fx._pin_base)()

        # Unseen-asset WRAPPERS (2026-07-02): a ModularArticulateObject around
        # a movable scan (YCB banana/box) carries a root freejoint but is a
        # CollidableProp — absent from ``props`` above AND (correctly) not
        # pinned when unsettled. It was therefore INVISIBLE to the window
        # below: the scene declared all-static in past_n frames while these
        # props hung mid-fall (live YCB: banana left 18 mm airborne with 3
        # frames of gravity in its qvel; every scatter round re-judged a
        # phantom layout). Include every unpinned freejoint placement-prop in
        # the audited set. Measured membership: root freejoint + the
        # placement contract, no class names.
        props = list(props)
        _pinned_ids = {id(fx) for fx in fixtures}
        _seen_ids = {id(p) for p in props}

        def _collect_free(obj) -> None:
            try:
                if (id(obj) not in _pinned_ids and id(obj) not in _seen_ids
                        and hasattr(obj, "is_stably_settled")
                        and getattr(getattr(getattr(obj, "body", None),
                                            "mjcf", None),
                                    "freejoint", None) is not None):
                    _seen_ids.add(id(obj))
                    props.append(obj)
            except Exception:
                pass

        for attr in list(vars(self).values()):
            _collect_free(attr)
            if isinstance(attr, (list, tuple)):
                for item in attr:
                    _collect_free(item)
            elif isinstance(attr, dict):
                for item in attr.values():
                    _collect_free(item)

        for fx in fixtures:
            try:
                # Always re-capture at settle entry so the arm is held at its
                # CURRENT rest pose, not a stale one.
                fx._capture_fixture_pose()
                _pin(fx)
            except Exception:
                pass

        # Rolling window — "all props static for past_n consecutive frames".
        # ``last_static`` remembers each prop's most-recent is_static result so
        # the non-convergent diagnostic (G2a) can report which prop was the
        # holdout (``settling`` flag) without re-stepping.
        # C1 (2026-06-21) — CONVERGE-TO-STATIC: for a genuine settle budget the
        # caller's max_steps is a FLOOR and the real ceiling scales with the live
        # body count so a DENSE scene gets the steps it needs to reach past-N
        # static before capture (sparse scenes still return early — see
        # settle_policy.converge_ceiling). Without this a dense scene was captured
        # MID-SETTLE at the 200 cap → non-reproducible. A manual fixed-step caller
        # (``max_steps <= past_n``, e.g. the per-step success-trajectory loop that
        # calls settle_environment(max_steps=1)) is respected EXACTLY — a past-N
        # window cannot even be satisfied in fewer than past_n steps, so extending
        # there would be meaningless and would break the single-step contract.
        eff_max = (
            settle_policy.converge_ceiling(len(props), max_steps)
            if max_steps > past_n else max_steps
        )
        # Contact gate (2026-07-02): early free fall from rest is SLOW — |v|
        # after 3 frames (~0.06 m/s) passes a loose velocity atol, so the
        # window declared a whole scene static while props hung mid-drop
        # (live YCB: banana left 18 mm airborne with 3 frames of gravity in
        # its qvel). A freejoint prop with ZERO contacts is falling, never
        # static. Geom-id sets are built once; per-frame cost is one
        # mjData.contact scan.
        prop_gids: dict[int, set] = {}
        for p in props:
            try:
                if getattr(getattr(p.body, "mjcf", None), "freejoint", None) is not None:
                    from roboeval.utils.support import _geom_ids
                    prop_gids[id(p)] = _geom_ids(p, self._mojo.physics)
            except Exception:
                continue

        window: list[bool] = []
        last_static: dict[int, bool] = {}
        diverged = False  # SAGE divergence-abort
        # #490 — POSE-STATIONARY early-exit state. A slow/finite/contact-chattering
        # scene is pose-stationary long before the VELOCITY window fills, yet the
        # loop used to grind all eff_max (~800) steps at EVERY probe settle site —
        # burning the goal-probe's sandbox CPU rlimit (SIGXCPU, mislabeled a
        # resource error) before the goal-validity gate could even judge it. Reuse
        # quiesce_rest_state's own drift+contact rest test (below) as a loop
        # terminator so a heavy/unstable goal reaches the existing stability
        # verdict FAST + interpretably instead of grinding.
        pose_hist: dict[int, list] = {id(p): [] for p in props}
        pose_window: list[bool] = []
        _DRIFT_TOL = 2e-3  # matches quiesce_rest_state's rest threshold
        for i in range(eff_max):
            try:
                self._mojo.physics.step()
            except Exception:
                # A NaN/Inf solver blow-up makes dm_control's check_invalid_state
                # RAISE (mjWARN_BADQVEL/BADQACC) from inside step() — BEFORE the
                # finite-velocity check below can see it. Catch it, mark diverged,
                # and fall through to the recovery branch so the orchestration
                # layer REPAIRS the instability (re-place + re-settle) instead of
                # letting the exception hard-fail the phase (#418, SAGE repair).
                diverged = True
                break
            # Hold articulated fixtures (base + arm) at their placed pose every
            # step so a settling neighbour cannot topple or swing them (#409).
            for fx in fixtures:
                try:
                    _pin(fx)
                except Exception:
                    pass
            # Divergence-abort: a body whose velocity has gone non-finite has
            # EXPLODED (penetration eject / solver blow-up). Stepping further
            # only burns the (now larger) budget and risks NaN poisoning the
            # capture — bail immediately and let the goal-validity gate fail it
            # honestly. Parameter-free (NaN/Inf is not a tunable threshold).
            try:
                if any(not np.all(np.isfinite(np.asarray(p.get_velocities())))
                       for p in props if hasattr(p, "get_velocities")):
                    diverged = True
                    break
            except Exception:
                pass
            contact_ids: set = set()
            try:
                _d = self._mojo.physics.data
                for _k in range(int(_d.ncon)):
                    contact_ids.add(int(_d.contact[_k].geom1))
                    contact_ids.add(int(_d.contact[_k].geom2))
            except Exception:
                contact_ids = set()
            statics = [
                bool(p.is_static(atol_pos=atol))
                and (id(p) not in prop_gids
                     or bool(prop_gids[id(p)] & contact_ids))
                for p in props
            ]
            for p, s in zip(props, statics):
                last_static[id(p)] = s
            all_static_now = all(statics)
            window.append(all_static_now)
            if len(window) > past_n:
                window.pop(0)
            if len(window) >= past_n and all(window):
                # Converged to static — but a prop may have come to rest OFF its
                # support surface (ejected onto the FLOOR, which IS static, so the
                # window is satisfied). #418 settle-aware recovery: re-place any
                # such prop toward the surface interior + re-settle. No-op (cheap
                # scan) when nothing recorded a support surface or nothing fell, so
                # a genuinely-stable scene is unaffected.
                if recover_fallen and not strict:
                    try:
                        self._recover_ejected_props(props, atol=atol, past_n=past_n)
                    except Exception as exc:
                        print(
                            f"[settle][recover] aborted ({type(exc).__name__}: {exc})",
                            file=__import__("sys").stderr, flush=True,
                        )
                return i + 1

            # #490 — POSE-STATIONARY early-exit (SAGE adopt-settled, hoisted from
            # the post-grind finalizer at :quiesce into the loop). Track per-prop
            # position drift over the trailing past_n frames using the SAME
            # drift+contact test quiesce_rest_state applies; once every movable
            # prop is pose-stationary (< _DRIFT_TOL) AND touching for past_n
            # consecutive frames — even if velocity still chatters — adopt the rest
            # now instead of grinding to eff_max. A genuinely toppling prop is NOT
            # pose-stationary while falling, so it steps to rest first (no false
            # mid-topple adopt). ponytail: drift_tol + a sustained past_n window +
            # the contact gate guard the zero-crossing; drift_tol is the one knob.
            pose_static_now = True
            for p in props:
                h = pose_hist[id(p)]
                try:
                    h.append(np.asarray(p.body.get_position(), float))
                except Exception:
                    pose_static_now = False
                    continue
                if len(h) > past_n + 1:
                    h.pop(0)
                touch_ok = (id(p) not in prop_gids
                            or bool(prop_gids[id(p)] & contact_ids))
                if len(h) <= past_n:
                    pose_static_now = False          # drift window not full yet
                elif not touch_ok:
                    pose_static_now = False           # contactless freejoint = falling
                elif float(np.linalg.norm(h[-1] - h[0])) >= _DRIFT_TOL:
                    pose_static_now = False
            pose_window.append(pose_static_now)
            if len(pose_window) > past_n:
                pose_window.pop(0)
            if (len(pose_window) >= past_n and all(pose_window)
                    and any(id(p) in prop_gids for p in props)):
                if not diverged:
                    try:
                        from roboeval.utils.support import quiesce_rest_state
                        adopted = quiesce_rest_state(props, self._mojo.physics)
                        if adopted:
                            print(f"[settle][pose_static] adopted rest at step "
                                  f"{i + 1}/{eff_max}: {adopted}")
                    except Exception:
                        pass
                if recover_fallen and not strict:
                    try:
                        self._recover_ejected_props(props, atol=atol, past_n=past_n)
                    except Exception:
                        pass
                return i + 1

        # G1a/G2a (2026-06-18) — non-convergence is NOT silent. Build the
        # per-prop diagnostic list once and use it on BOTH paths:
        #   strict=True  → raise SettleNonConvergent carrying it (snapshot /
        #                  dev-iteration fail-loud).
        #   strict=False → log a structured [settle][non_convergent] line and
        #                  return max_steps so the scene proceeds to be judged
        #                  on its merits (SAGE divergence-abort, the runtime
        #                  default — see prop.py design note).
        diagnostics = self._build_settle_diagnostics(props, last_static)
        reason = "diverged" if diverged else "non_convergent"
        if strict:
            from roboeval.envs.props.prop import SettleNonConvergent
            raise SettleNonConvergent(
                env_props=tuple(type(p).__name__ for p in props),
                max_steps=eff_max,
                past_n=past_n,
                last_window=tuple(window),
                prop_diagnostics=diagnostics,
            )
        worst = (
            max(diagnostics, key=lambda d: d.get("qvel_norm", 0.0))
            if diagnostics else None
        )
        print(
            f"[settle][{reason}] env({len(props)} props) did not reach "
            f"{past_n}-frame stability within ceiling={eff_max} (floor={max_steps}); "
            f"proceeding (strict=False). "
            + (
                f"worst={worst['name']} qvel_norm={worst['qvel_norm']:.4g} "
                f"pos={worst['pos']} settling={worst['settling']}; "
                if worst else ""
            )
            + f"diagnostics={diagnostics}"
        )
        # CONTACT-CHATTER ADOPTION (2026-07-02, SAGE zero-velocity fixed point,
        # env level): nonconvex scanned meshes ROCK in place indefinitely —
        # pose stationary to sub-mm while qvel jitters — so the whole-scene
        # window above never fills (live YCB: the banana resting ON the box
        # kept 0.5 rad/s of rocking, is_stably_settled honestly refused).
        # SIMULTANEOUS adoption for all pose-stationary supported bodies —
        # per-prop settles re-excite each other (see quiesce_rest_state).
        if not diverged:
            try:
                from roboeval.utils.support import quiesce_rest_state
                adopted = quiesce_rest_state(props, self._mojo.physics)
                if adopted:
                    print(f"[settle][quiesce] adopted rest state: {adopted}")
            except Exception:
                pass

        # #418 — SETTLE-AWARE RECOVERY (SAGE repair loop / robocasa rejection-and-
        # retry). The env did NOT converge — some prop was EJECTED (placed over a
        # bbox region that the visual extent reports as surface but whose collision
        # geometry does not stably support it, e.g. a compound table's overhang).
        # Predicting that stable region a-priori is brittle for compound geometry,
        # so instead we DETECT the failure empirically and re-place the ejected
        # prop toward the surface's STABLE interior (deterministic: pull its
        # intended XY toward the support-surface centre by increasing fractions),
        # then re-settle. This only runs on the NON-convergent path — a stable
        # scene converges and returns early above, so this adds ZERO cost there.
        if recover_fallen and not strict:
            try:
                self._recover_ejected_props(props, atol=atol, past_n=past_n)
            except Exception as exc:  # recovery is best-effort, never fatal
                print(
                    f"[settle][recover] aborted ({type(exc).__name__}: {exc})",
                    file=__import__("sys").stderr, flush=True,
                )
        return eff_max

    def _recover_ejected_props(
        self, props: Sequence, *, atol: float = 1e-3, past_n: int = 3,
    ) -> bool:
        """Re-place props EJECTED or BLOWN-UP during a non-convergent/diverged
        settle, toward their support surface's stable interior, and re-settle
        (#418 — SAGE repair-on-instability / robocasa rejection-and-retry). The
        orchestration layer REPAIRS physics instability instead of hard-failing.
        Self-contained + bounded: each round pulls a prop's recorded intended XY a
        LARGER deterministic fraction toward the support-surface centre (the
        empirically most-stable point — never random, so reproducible), zeroes its
        velocity, and re-settles (``recover_fallen=False`` → no recursion). Stops
        as soon as nothing is unstable.

        A prop is a candidate when it recorded a support (``place_on``/``stack_on``)
        AND it is EITHER (a) at rest off that support (``_has_fallen``) OR (b)
        NUMERICALLY UNSTABLE — non-finite position/velocity (a NaN/Inf solver
        blow-up, mjWARN_BADQACC). (b) is the key case: ``_has_fallen`` alone CANNOT
        flag a NaN prop because ``abs(NaN - z) > tol`` is always False, so a
        diverged scene used to yield zero candidates and the instability hard-failed
        the phase. Measured, no asset identity. Returns True iff it re-placed
        anything.
        """
        def _is_unstable(p) -> bool:
            try:
                pos = np.asarray(p.body.get_position(), dtype=float)
                if not np.all(np.isfinite(pos)):
                    return True
                if hasattr(p, "get_velocities"):
                    v = np.asarray(p.get_velocities(), dtype=float)
                    if v.size and not np.all(np.isfinite(v)):
                        return True
            except Exception:
                return False
            return False

        def _overlaps_any(p):
            # True iff p's footprint circle overlaps another recorded prop's
            # beyond a small tolerance — a separation violation that SETTLED
            # (the csp_collision-that-settles case the fall/NaN check misses).
            # Matches audit_pairwise_separation's XY-circle test; the small
            # tolerance avoids flagging merely-touching props.
            try:
                pp = np.asarray(p.body.get_position())
                rp = float(getattr(p, "footprint_radius", 0.0) or 0.0)
            except Exception:
                return False
            for q in props:
                if q is p or getattr(q, "_support_surface", None) is None:
                    continue
                # A RECORDED support relation (place_on/stack_on seated one on
                # the other) is intended nesting, never an overlap violation —
                # the z-origin heuristic below misses a mug nested in a
                # RECESSED tray interior (origins ~1.3 cm apart), which flagged
                # a VALID goal state and re-scattered its own support (live
                # phase5: the tray re-sampled around its pinned mug, no pose).
                if (getattr(p, "_support_surface", None) is q
                        or getattr(q, "_support_surface", None) is p):
                    continue
                try:
                    pq = np.asarray(q.body.get_position())
                    rq = float(getattr(q, "footprint_radius", 0.0) or 0.0)
                except Exception:
                    continue
                # Skip a genuine vertical stack (one resting on the other).
                if abs(float(pp[2]) - float(pq[2])) > 0.02:
                    continue
                # Rect-aware first (live per-axis AABB halves): the circle
                # test over-claims a long tray ~4x and flagged LEGAL rect
                # packings, re-scattering a valid goal into a deadlock.
                try:
                    from roboeval.utils.support import _world_aabb as _wab
                    abp, abq = _wab(p), _wab(q)
                except Exception:
                    abp = abq = None
                # Yawed-row fix (2026-08-13): the AABB/circle tests below are
                # broad-phase GUESSES — a camera-yawed box (~45° about Z)
                # inflates its world AABB ~41%, so a legally-touching rotated
                # row read as interpenetration here and the recovery scattered
                # the authored goal. Confirm any positive geometric claim
                # against MuJoCo's own contact penetration (measured truth);
                # the threshold scales with the smaller footprint, no literal.
                def _confirmed_overlap() -> bool:
                    from roboeval.utils.physics_utils import pair_penetration
                    pen = pair_penetration(
                        self._mojo.physics, p.colliders, q.colliders)
                    if pen < 0.0:  # measurement unavailable → trust the claim
                        return True
                    return pen > 0.25 * max(min(rp, rq), 1e-3)
                if abp is not None and abq is not None:
                    if (abs(float(pp[0]) - float(pq[0]))
                            < (abp[1][0] - abp[0][0]) / 2.0
                            + (abq[1][0] - abq[0][0]) / 2.0 - 5e-3
                            and abs(float(pp[1]) - float(pq[1]))
                            < (abp[1][1] - abp[0][1]) / 2.0
                            + (abq[1][1] - abq[0][1]) / 2.0 - 5e-3
                            and _confirmed_overlap()):
                        return True
                    continue
                if (float(np.hypot(pp[0] - pq[0], pp[1] - pq[1]))
                        < (rp + rq - 5e-3) and _confirmed_overlap()):
                    return True
            return False

        def _fallen():
            out = []
            for p in props:
                surf = getattr(p, "_support_surface", None)
                xy = getattr(p, "_placed_xy", None)
                if surf is None or xy is None:
                    continue
                try:
                    top_z = self._resolve_surface_top_z(surf, [p])
                except Exception:
                    continue
                # #418/GAP-4: re-place a prop that is ejected/NaN (fallen),
                # OR settled-but-OVERLAPPING a neighbour (separation violation).
                # The collision-free re-sampler below de-overlaps it on its
                # support against the fixed neighbours.
                # B2 (2026-06-24, SAGE pose-delta): ALSO re-place a prop that came
                # to rest velocity-static + Z-correct but CREPT/SLID far from where
                # it was seated — the planar drift the Z-only _has_fallen + is_static
                # checks both miss (slid to the surface edge, nudged by a neighbour).
                # Threshold is MEASURED from the prop's own footprint (drift > 2×
                # footprint_radius), not a literal. The baseline _placed_xy is reset
                # after each recovery re-seat (below) so this cannot oscillate.
                crept = False
                try:
                    d_xy, _d_ang = p._settle_displacement()
                    fr = float(getattr(p, "footprint_radius", 0.0) or 0.0)
                    crept = (d_xy is not None and fr > 0.0 and d_xy > 2.0 * fr)
                except Exception:
                    crept = False
                if (_is_unstable(p) or self._has_fallen(p, top_z)
                        or _overlaps_any(p) or crept):
                    out.append((p, surf, xy, top_z))
            return out

        candidates = _fallen()
        if not candidates:
            return False
        # A NaN/Inf blow-up can poison the shared solver state; zero EVERY prop's
        # velocity (not just candidates) so the re-settle restarts from rest and
        # the next mj_step recomputes finite dynamics from (finite qpos, 0 qvel).
        for p in props:
            try:
                self._mojo.physics.bind(p.body.mjcf.freejoint).qvel[:] = 0.0
            except Exception:
                pass
        moved_any = False
        rng = getattr(self, "np_random", None)

        def _zero_vel(pr):
            try:
                self._mojo.physics.bind(pr.body.mjcf.freejoint).qvel[:] = 0.0
            except Exception:
                pass

        for round_i in range(3):
            # Re-place fallen props by PER-OBJECT COLLISION-FREE RE-SAMPLING against
            # the FIXED stable neighbours — the pattern robosuite / robocasa / SAGE /
            # iGibson converge on. (The prior "pull toward the support centre" is the
            # documented anti-pattern: it converges a whole cluster onto one point →
            # mutual interpenetration → re-collision/re-fall. Independent free-region
            # re-sampling against fixed neighbours is the convergent fix.) Reuses the
            # existing sample_placement_poses (occupied-aware rejection sampler proven
            # by scatter_on); deterministic via the env's seeded rng.
            by_surface = {}
            for (p, surf, xy, top_z) in candidates:
                by_surface.setdefault(id(surf), (surf, top_z, []))[2].append(p)
            for surf, top_z, fallen_props in by_surface.values():
                fallen_ids = {id(fp) for fp in fallen_props}
                # Stable neighbours recorded on THIS surface → their footprint
                # circles are obstacles the re-sample must avoid.
                stable = [
                    q for q in props
                    if getattr(q, "_support_surface", None) is surf
                    and id(q) not in fallen_ids
                ]
                occupied = [
                    (float(np.asarray(q.body.get_position())[0]),
                     float(np.asarray(q.body.get_position())[1]),
                     float(getattr(q, "footprint_radius", 0.0) or 0.0))
                    for q in stable
                ]
                region = None
                try:
                    # F1-runtime-ws: recovery re-samples into workspace∩free so a
                    # re-placed prop lands inside the manifest-declared bench, not
                    # merely back on the (wider) table.
                    region = self._resolve_placement_region(surf, surface_z=top_z)
                except Exception:
                    region = None
                placed = False
                if region is not None:
                    try:
                        new_poses = self.sample_placement_poses(
                            surf, fallen_props, region=region,
                            occupied=occupied, rng=rng,
                        )
                        for fp, pt in zip(fallen_props, new_poses):
                            pt = np.asarray(pt)
                            fp.set_pose(position=pt, quat=fp.body.get_quaternion())
                            _zero_vel(fp)
                            _placed = np.asarray(fp.body.get_position(), dtype=float)
                            fp._placed_xy = (float(_placed[0]), float(_placed[1]))
                            fp._placed_z = float(_placed[2])
                            fp._placed_quat = tuple(float(v) for v in fp.body.get_quaternion())
                            fp._support_surface = surf
                            fp._support_surfaces = [surf] if surf is not None else []
                        placed = True
                        moved_any = True
                        print(
                            f"[settle][recover] re-sampled {len(fallen_props)} fallen "
                            f"prop(s) collision-free on {type(surf).__name__} "
                            f"(round {round_i + 1}, {len(occupied)} fixed neighbours)",
                            file=__import__("sys").stderr, flush=True,
                        )
                    except Exception as exc:
                        print(
                            f"[settle][recover] re-sample on {type(surf).__name__} "
                            f"aborted ({type(exc).__name__}); centre-reseat fallback",
                            file=__import__("sys").stderr, flush=True,
                        )
                if not placed:
                    # Fallback (support is a stacked OBJECT with no placeable
                    # region, or the surface is too dense to sample): re-seat each
                    # at the workspace∩free region CENTRE + zero velocity. F1-
                    # runtime-ws: a recovered prop must land inside the declared
                    # bench, so seat at the placement-region centre (which IS the
                    # workspace centre once intersected) rather than the surface
                    # centre, which can sit outside a narrow workspace. Falls back
                    # to the surface centre when no region is resolvable.
                    cx, cy = np.asarray(surf.body.get_position())[:2]
                    try:
                        (cx0, cx1), (cy0, cy1) = self._resolve_placement_region(
                            surf, surface_z=top_z
                        )
                        cx, cy = (cx0 + cx1) / 2.0, (cy0 + cy1) / 2.0
                    except Exception:
                        pass
                    for fp in fallen_props:
                        seat_z = float(top_z) + float(fp._seat_offset_z())
                        try:
                            fp.set_pose(position=np.array([float(cx), float(cy), seat_z]),
                                        quat=fp.body.get_quaternion())
                            _zero_vel(fp)
                            moved_any = True
                            _placed = np.asarray(fp.body.get_position(), dtype=float)
                            fp._placed_xy = (float(_placed[0]), float(_placed[1]))
                            fp._placed_z = float(_placed[2])
                            fp._placed_quat = tuple(float(v) for v in fp.body.get_quaternion())
                            fp._support_surface = surf
                            fp._support_surfaces = [surf] if surf is not None else []
                        except Exception:
                            continue
            self.settle_environment(
                atol=atol, past_n=past_n, strict=False, recover_fallen=False,
            )
            candidates = _fallen()
            if not candidates:
                print(
                    f"[settle][recover] all re-placed props settled (round {round_i + 1})",
                    file=__import__("sys").stderr, flush=True,
                )
                break
        return moved_any

    @staticmethod
    def _build_settle_diagnostics(props: Sequence, last_static: dict) -> tuple:
        """Per-prop SettleNonConvergent diagnostics (G2a), shared by the
        strict-raise and non-strict warn paths so the shape never drifts.

        Delegates each entry to ``prop._prop_diagnostic`` analog in prop.py
        (lazy-imported to keep the mixin import-cycle-clean)."""
        from roboeval.envs.props.prop import _prop_diagnostic
        return tuple(
            _prop_diagnostic(p, last_static.get(id(p), False)) for p in props
        )

    def _get_kinematic_props(self) -> list:
        """Override point for the host class to provide its list of kinematic props."""
        return getattr(self, "_kinematic_props", [])

    def _get_articulated_fixtures(self) -> list:
        """Articulated FIXTURE props in the scene (#409 followup) — anything that
        exposes the fixture-pin contract (``_capture_fixture_pose`` +
        ``_pin_fixture``/``_pin_base``), e.g. a ModularArticulateObject desk lamp
        or microwave. These are CollidableProps, so ``_get_kinematic_props``
        (KinematicProp-only) misses them; without pinning, a settling neighbour
        shoves/topples them into a solver blow-up. Walks INSTANCE attributes only
        (one container level), mirroring ``_get_kinematic_props``' discipline."""
        found: list = []
        seen: set = set()

        def _measured_pinned(obj) -> bool:
            # Pin = FREEZE the current pose while a NEIGHBOUR settles. That is
            # only correct when the pose being frozen is a VERIFIED-STABLE rest
            # pose — the seated lamp/microwave a shove would topple (#409).
            # A prop that is NOT stably settled (a YCB scan floating mid-build,
            # a body still falling) must keep its freedom: pinning it preserves
            # the bad pose for the env's whole life (live goal-layout float,
            # 2026-07-02). The previous gate — a 150-step lift-and-drop role
            # probe — was contact-contaminated for exactly the props it had to
            # discriminate (it launched the lamp sideways and read neighbour
            # repulsion as dynamism), and both the lamp and the scans are free
            # bodies under a CLEAN probe, so no drop-test separates them. The
            # stability read does, is measured per call (qvel + tilt + support
            # contact — no stepping), and needs no memo.
            try:
                return bool(obj.is_stably_settled())
            except Exception:
                return True  # conservative: pin when physics is unreadable

        def _collect(obj) -> None:
            if (hasattr(obj, "_capture_fixture_pose")
                    and (hasattr(obj, "_pin_fixture") or hasattr(obj, "_pin_base"))
                    and id(obj) not in seen
                    and _measured_pinned(obj)):
                seen.add(id(obj))
                found.append(obj)

        for attr in list(vars(self).values()):
            _collect(attr)
            if isinstance(attr, (list, tuple)):
                for item in attr:
                    _collect(item)
            elif isinstance(attr, dict):
                for item in attr.values():
                    _collect(item)
        return found

    def _robot_occupancy_circles(self, surface=None) -> list:
        """XY occupancy circles [(x, y, r)] for the robot's end-effector(s) —
        the PARKED GRIPPER hovers over the bench and a placement (or a stack
        growing upward) that lands under it penetrates the hand and destroys
        the scene (live YCB: banana 3cm inside the Panda gripper at 'table
        center'). Measured from arm.end_effector_position; framework-duck-
        typed (robot/_arms optional, fail-open empty).
        ponytail: r=0.15 m is a hand+clearance knob, not a measured hull —
        replace with the hand geoms' AABB radius if a real miss shows up."""
        circles: list = []
        robot = getattr(self, "robot", None)
        if robot is None:
            return circles
        arms = getattr(robot, "_arms", None) or getattr(robot, "arms", None)
        if isinstance(arms, dict):
            arms = list(arms.values())
        if not arms:
            arms = [robot] if hasattr(robot, "end_effector_position") else []
        for arm in arms:
            try:
                pos = np.asarray(arm.end_effector_position, dtype=float)
                circles.append((float(pos[0]), float(pos[1]), 0.15))
            except Exception:
                continue
        return circles

    def _resolve_surface_top_z(self, surface, props: Sequence = ()) -> float:
        """Surface-Z resolution chain (Pillar A — no hardcoded literals):
          1. ``surface.get_affordance("top_surface")[2]`` (XML-encoded site)
          2. ``surface.surface_z`` (calibrated / bbox-derived top)
          3. ``props[0].base_z`` (asset-registered resting height)
          4. live runtime fall-back: any prop currently colliding with
             ``surface.table_top`` (post-init state probe)

        Raises:
            ValueError: when ALL resolution strategies fail. Pre-Wave-35.4
                this hardcoded 0.97 as last resort — a Pillar A violation
                that silently produced incorrect Z on novel surfaces.
        """
        # Sanity ceiling: a surface's resting plane can never sit ABOVE its own
        # measured (forward-consistent) AABB top. A declared site/surface_z
        # exceeding it is a STALE read — the tray bug where surface_z reported
        # 1.286 vs a settled AABB top of ~1.02, dropping scattered items 0.3 m.
        measured_top = None
        try:
            from roboeval.utils.support import _world_aabb
            _ab = _world_aabb(surface)
            if _ab is not None:
                measured_top = float(_ab[1][2])
        except Exception:
            pass

        def _sane(z: float) -> bool:
            return measured_top is None or z <= measured_top + 0.01

        if hasattr(surface, "get_affordance"):
            try:
                top_site = surface.get_affordance("top_surface")
                if top_site is not None and len(top_site) >= 3 \
                        and _sane(float(top_site[2])):
                    return float(top_site[2])
            except Exception:
                pass
        surface_z = getattr(surface, "surface_z", None)
        if surface_z is not None and _sane(float(surface_z)):
            return float(surface_z)
        if measured_top is not None:
            # Declared chain absent or insane → the measured top IS the
            # resting plane (rim top for a shallow tray; settle relaxes the
            # small drop into the recess).
            return measured_top
        if props:
            base_z = getattr(props[0], "base_z", None)
            if base_z is not None:
                return float(base_z)
        table_top = getattr(surface, "table_top", None)
        if table_top is not None:
            for p in props:
                if hasattr(p, "is_colliding") and p.is_colliding(table_top):
                    return float(p.body.get_position()[2])
        raise ValueError(
            f"cannot resolve surface top Z for "
            f"{type(surface).__name__}. Register surface_z, expose a "
            f"'top_surface' affordance site, or pass props with base_z. "
            f"(Pre-Wave-35.4 this fell back to a hardcoded 0.97 — that "
            f"was a Pillar A violation; this raise surfaces the gap.)"
        )

    def _resolve_surface_region(self, surface) -> tuple:
        """((x_min, x_max), (y_min, y_max)) of the support surface from
        LIVE geometry (surface.bbox world-space AABB) — the robocasa
        ``get_reset_regions`` analog without authored region metadata.

        Raises ValueError when the surface exposes no bbox (Pillar A:
        no literal-extent fallback)."""
        # Prefer the forward-consistent, rotation-aware geom-union AABB — the
        # cached ``surface.bbox`` object can read STALE (pre-settle) state for
        # a movable surface (the tray scatter-region bug: bbox reported
        # x=[-0.184,0.839] for a 0.34 m tray). Fall back to bbox for props
        # whose geoms are not measurable (keeps prior behavior).
        try:
            from roboeval.utils.support import _world_aabb
            ab = _world_aabb(surface)
        except Exception:
            ab = None
        if ab is not None:
            mn, mx = ab
            return (
                (float(mn[0]), float(mx[0])),
                (float(mn[1]), float(mx[1])),
            )
        bbox = getattr(surface, "bbox", None)
        if bbox is None:
            raise ValueError(
                f"{type(surface).__name__} exposes no bbox; pass an "
                f"explicit region=((x_min,x_max),(y_min,y_max)) instead."
            )
        try:
            bbox.update()
        except Exception:
            pass
        bb_max = np.array(bbox.max).reshape(-1, 3).max(axis=0)
        bb_min = np.array(bbox.min).reshape(-1, 3).min(axis=0)
        return (
            (float(bb_min[0]), float(bb_max[0])),
            (float(bb_min[1]), float(bb_max[1])),
        )

    def _resolve_free_placement_region(self, surface, *, surface_z=None) -> tuple:
        """The MEASURED flat placeable region of ``surface`` — the raw bbox
        (``_resolve_surface_region``) REFINED to exclude walls / rims / the
        backsplash band the bbox includes (#418, robocasa get_reset_regions).

        Falls back to the raw bbox when the measurement is unavailable
        (offline / no MuJoCo / degenerate / surface centre not flat) so it is
        strictly additive — a wall-less table (bbox == tabletop) is unchanged.
        Cached on the surface (static geometry → constant free region)."""
        region = self._resolve_surface_region(surface)
        cached = getattr(surface, "_free_region_cache", None)
        if cached is not None:
            return cached
        free = region
        try:
            from roboeval.utils.support import measure_free_placement_region
            sz = surface_z if surface_z is not None else self._resolve_surface_top_z(surface)
            mojo = getattr(self, "_mojo", None) or getattr(surface, "_mojo", None)
            phys = getattr(mojo, "physics", None) if mojo is not None else None
            if phys is not None:
                measured = measure_free_placement_region(phys, region, float(sz))
                if measured is not None:
                    free = measured
        except Exception:
            free = region
        try:
            surface._free_region_cache = free
        except Exception:
            pass
        return free

    def _resolve_placement_region(self, surface, *, surface_z=None) -> tuple:
        """F1-runtime-ws (KEYSTONE) — the placement region EVERY entry point
        should sample within: the MEASURED free surface region
        (:meth:`_resolve_free_placement_region`) INTERSECTED with the
        manifest-declared reachable workspace (``self._workspace_bounds``, set
        via the env's ``workspace=`` kwarg or
        :meth:`~roboeval.roboeval_env.RoboEvalEnv.set_workspace_bounds`).

        ROOT CAUSE this closes: the free region clamps to the LIVE table bbox,
        which is WIDER than the reachable/declared workspace, so an on-table
        collision-free pose can legitimately land OUTSIDE the manifest
        workspace. Intersecting the two means a randomized distribution always
        lands + settles inside the declared bench.

        Fail-OPEN: when no bounds are set the free region is returned UNCHANGED
        (existing tasks are byte-identical). If the intersection is empty /
        degenerate (workspace and surface do not overlap — a misconfiguration),
        we log a warning and fall back to the free region rather than crash.

        Intersection per axis: ``(max(lo), min(hi))``. Both regions are in the
        same WORLD/table-top XY frame — Pillar A: no literals, the surface side
        is measured and the workspace side is manifest-declared config.
        """
        free = self._resolve_free_placement_region(surface, surface_z=surface_z)
        bounds = getattr(self, "_workspace_bounds", None)
        if bounds is None:
            return free
        (fx0, fx1), (fy0, fy1) = free
        (wx0, wx1), (wy0, wy1) = bounds
        ix0, ix1 = max(fx0, wx0), min(fx1, wx1)
        iy0, iy1 = max(fy0, wy0), min(fy1, wy1)
        if not (ix1 > ix0 and iy1 > iy0):
            print(
                f"[placement][workspace] free region "
                f"x=[{fx0:.3f},{fx1:.3f}] y=[{fy0:.3f},{fy1:.3f}] does not "
                f"overlap workspace x=[{wx0:.3f},{wx1:.3f}] "
                f"y=[{wy0:.3f},{wy1:.3f}] → falling back to free region "
                f"(check manifest.workspace frame)",
                file=__import__("sys").stderr, flush=True,
            )
            return free
        return ((float(ix0), float(ix1)), (float(iy0), float(iy1)))

    def sample_placement_poses(
        self,
        surface,
        props: Sequence,
        *,
        region: Optional[tuple] = None,
        margin: float = 0.0,
        clearance: float = 0.005,
        max_attempts: int = 2000,
        rng=None,
        occupied: Optional[list] = None,
    ) -> list:
        """T3c (2026-06-10) — collision-free, footprint-inset placement
        sampling (the robosuite ``UniformRandomSampler`` analog).

        Randomization that is settleable BY CONSTRUCTION: each prop's XY
        is sampled within the surface region INSET by its own
        ``footprint_radius`` (+ ``margin``) so the whole footprint stays
        on-surface (no settle-then-slide-off), and rejected while its
        footprint circle overlaps any previously-accepted prop's circle
        (+ ``clearance``). Z is the precise resting height
        (surface top + ``footprint_radius_z``) so physics only relaxes,
        it never has to discover the pose.

        Args:
            surface: support prop (Table etc.).
            props: props to place — each needs footprint_radius{,_z}.
            region: explicit ((x_min,x_max),(y_min,y_max)) override;
                default derives from live ``surface.bbox``.
            margin: extra inset from the region edge (meters).
            clearance: minimum gap between footprint circles (meters).
            max_attempts: per-prop rejection-sampling cap (robosuite
                uses 5000; 2000 is ample for tabletop densities).
            rng: ``numpy.random.Generator``; default uses the global
                ``np.random`` so env-level seeding applies.

        Returns:
            List of np.ndarray [x, y, z] — one accepted pose per prop,
            in input order.

        Raises:
            PlacementSamplingError: a prop found no collision-free pose
                within ``max_attempts`` (scene too dense for the region)
                — fail-loud, never a silent overlap.
            ValueError: region unresolvable or prop footprint exceeds
                the region.
        """
        if region is None:
            # F1-runtime-ws: default to the workspace∩free region (not the raw
            # surface bbox) so a randomized distribution always lands inside the
            # manifest-declared reachable bench. An explicit region= override
            # (e.g. arrange_on's escalating sub-region) is respected as-is — it
            # is already derived from the workspace-intersected region.
            region = self._resolve_placement_region(surface)
        (x_min, x_max), (y_min, y_max) = region
        top_z = self._resolve_surface_top_z(surface, props)

        def _uniform(lo: float, hi: float) -> float:
            if rng is not None:
                return float(rng.uniform(lo, hi))
            return float(np.random.uniform(lo, hi))

        # #395: pre-occupied footprint circles (x, y, r) the new samples must
        # avoid — used by settle-aware re-sampling to re-place only the fallen
        # props while keeping clear of the ones that settled fine.
        seed_accepted = [(float(x), float(y), top_z) for (x, y, _r) in (occupied or [])]
        seed_radii = [float(r) for (_x, _y, r) in (occupied or [])]
        n_seed = len(seed_accepted)
        # #418 — RESTART ROUNDS (cross-prop backtracking). Props are placed in
        # order with rejection sampling; an unlucky EARLY draw (a tray landing
        # mid-region) can leave a later large prop with no feasible pose even
        # though a joint arrangement EXISTS (tray at the edge + plate opposite).
        # Per-prop retries cannot fix that — only redrawing the earlier props
        # can. On failure, discard THIS call's accepted poses (keep the seeded
        # occupied) and redraw the whole set. First-round success consumes
        # exactly the draws it does today → passing tasks stay byte-identical.
        # ponytail: uniform redraw, no proposal bias — if 40 rounds ever prove
        # insufficient for a REAL feasible scene, place largest-first instead.
        # Rect-aware footprints (2026-07-02): the circumscribed CIRCLE
        # over-claims ~4x area for long/flat props (BreakfastTray 0.40x0.28
        # became an r=0.279 disc; a knife r=0.106) — live KC2b: the tray found
        # "no collision-free pose" on a bench that holds the whole set
        # trivially as rectangles. Poses are sampled WITHOUT yaw change, so
        # each prop's live world AABB per-axis half-extents ARE its exact
        # axis-aligned bounds; the circle radius stays the fallback when the
        # AABB is unavailable/degenerate. Computed once per prop (nothing
        # moves during sampling).
        prop_bounds = []
        for prop in props:
            r = float(getattr(prop, "footprint_radius", 0.0) or 0.0)
            r_z = float(getattr(prop, "footprint_radius_z", 0.0) or 0.0)
            hx = hy = r
            try:
                bb = None
                aabb_fn = getattr(prop, "_forward_consistent_aabb", None)
                if aabb_fn is not None:
                    bb = aabb_fn()
                if bb is None:
                    # machine-written wrappers (unseen-asset ingress) may not
                    # expose _forward_consistent_aabb — the generic measured
                    # read covers any prop (live: YCB fork sampled as a 0.2 m
                    # SQUARE off the circle fallback).
                    from roboeval.utils.support import _world_aabb
                    bb = _world_aabb(prop)
                if bb is not None:
                    ext = np.asarray(bb[1], float) - np.asarray(bb[0], float)
                    if np.all(np.isfinite(ext[:2])) and ext[0] > 0 and ext[1] > 0:
                        hx, hy = float(ext[0]) / 2.0, float(ext[1]) / 2.0
            except Exception:
                pass
            # Edge insets are the TRUE per-axis halves: that is exactly the
            # keep-the-footprint-on-surface guarantee (a knife lying along x
            # needs only its 2 cm y-half inset). The old circle radius inset
            # was over-conservative for elongated props (live KC2c: the tray's
            # x-strip shrank to 9 cm under max(half, r)); the cm-scale drift
            # it incidentally absorbed came from interpenetrating fallback
            # seats, fixed at the root below (collision-aware escape).
            prop_bounds.append((prop, hx, hy, hx, hy, r_z))

        # Largest-first: sequential rejection sampling starves the BIGGEST
        # prop when it draws last into the leftovers (live: the tray, sampled
        # 6th of 6, found no pose in 40 rounds of a feasible scene — the
        # upgrade path the #418 restart-rounds comment named). Sample by
        # descending footprint area; poses return in INPUT order.
        order = sorted(range(len(prop_bounds)),
                       key=lambda i: prop_bounds[i][1] * prop_bounds[i][2],
                       reverse=True)
        last_fail = ""
        for _round in range(40):
            accepted = list(seed_accepted)
            halves = [(r, r) for r in seed_radii]
            slot_of = {}
            failed = False
            for _oi in order:
                prop, hx, hy, ex, ey, r_z = prop_bounds[_oi]
                lo_x, hi_x = x_min + ex + margin, x_max - ex - margin
                lo_y, hi_y = y_min + ey + margin, y_max - ey - margin
                # Snug-fit degeneration: an item marginally WIDER than the
                # target region on an axis (live: a 0.368 m plate onto a
                # 0.362 m tray span) is a legitimate 'on' — support contact,
                # not containment; a centered seat overhangs mm-scale and is
                # stable. Degenerate that axis to the deterministic CENTER
                # when the region still spans the item's HALF extent (support
                # covers the middle half); a truly oversized prop (region
                # narrower than half the item) still raises.
                if lo_x > hi_x:
                    if (x_max - x_min) >= ex:
                        lo_x = hi_x = (x_min + x_max) / 2.0
                    else:
                        raise ValueError(
                            f"sample_placement_poses: {type(prop).__name__} "
                            f"edge_insets=({ex:.3f},{ey:.3f}) "
                            f"(+margin={margin:.3f}) exceeds region "
                            f"x=[{x_min:.3f},{x_max:.3f}] "
                            f"y=[{y_min:.3f},{y_max:.3f}]"
                        )
                if lo_y > hi_y:
                    if (y_max - y_min) >= ey:
                        lo_y = hi_y = (y_min + y_max) / 2.0
                    else:
                        raise ValueError(
                            f"sample_placement_poses: {type(prop).__name__} "
                            f"edge_insets=({ex:.3f},{ey:.3f}) "
                            f"(+margin={margin:.3f}) exceeds region "
                            f"x=[{x_min:.3f},{x_max:.3f}] "
                            f"y=[{y_min:.3f},{y_max:.3f}]"
                        )
                placed = False
                # Graceful densification (#381 G1): a dense scene (a large plate
                # beside a tray) may have NO pose at the requested clearance. Relax
                # the inter-prop gap toward TOUCHING before failing — the error's own
                # "lower clearance" remedy, automated. Placements stay collision-free
                # (touching is r+pr exactly, not overlapping); only raise if the prop
                # cannot fit even touching (truly infeasible). Sparse scenes succeed
                # on the first level and never relax → no behaviour change.
                for clr in (clearance, clearance * 0.5, clearance * 0.25, 0.0):
                    for _ in range(max_attempts):
                        x, y = _uniform(lo_x, hi_x), _uniform(lo_y, hi_y)
                        ok = True
                        for (px, py, _pz), (phx, phy) in zip(accepted, halves):
                            if (abs(x - px) <= hx + phx + clr
                                    and abs(y - py) <= hy + phy + clr):
                                ok = False
                                break
                        if ok:
                            slot_of[_oi] = len(accepted)
                            # DROP CLEARANCE (place_on parity): spawning AT
                            # rest z interpenetrates scanned meshes whose
                            # true bottom != AABB bottom — repulsion launched
                            # a plate 10 m (live KC2e). Seat slightly above;
                            # settle closes the gap in a few steps.
                            accepted.append((x, y, top_z + r_z + 0.005))
                            halves.append((hx, hy))
                            placed = True
                            break
                    if placed:
                        break
                if not placed:
                    last_fail = (
                        f"{type(prop).__name__} found no collision-free pose "
                        f"after {max_attempts} attempts even TOUCHING "
                        f"(placed={len(accepted)}/{n_seed + len(props)}, "
                        f"region x=[{x_min:.3f},{x_max:.3f}] "
                        f"y=[{y_min:.3f},{y_max:.3f}], "
                        f"half_extents=({hx:.3f},{hy:.3f}))"
                    )
                    failed = True
                    break
            if not failed:
                # Return newly-placed poses in INPUT order (seeds skipped).
                return [np.array(accepted[slot_of[i]])
                        for i in range(len(prop_bounds))]
        raise PlacementSamplingError(
            f"{last_fail} — no placement found after 40 full redraw rounds; "
            f"try another layout or a larger region."
        )

    def _has_fallen(self, prop, top_z: float, *, tol: Optional[float] = None) -> bool:
        """True iff ``prop`` did NOT settle resting on the surface (#395).

        A fallen / tipped / slid-off prop sits at a Z far from its expected
        resting height. The RECORDED seat (``_placed_z``, written by the
        placement primitive — which may have refined the plane to a recess
        floor below the rim site, or lifted it off the support's contact
        hull) is the ground truth when present; the rim-plane estimate
        (surface top + vertical half-extent) is the fallback for props never
        intentionally seated. Measured, asset-agnostic. Used by settle-aware
        re-sampling to decide what to re-place.
        """
        r_z = float(getattr(prop, "footprint_radius_z", 0.02) or 0.02)
        expected_z = getattr(prop, "_placed_z", None)
        if expected_z is None:
            expected_z = top_z + r_z
        if tol is None:
            tol = max(0.02, r_z)
        z = float(np.asarray(prop.body.get_position())[2])
        return abs(z - float(expected_z)) > tol

    def _seat_solo_on_receptacle(self, surface, prop) -> bool:
        """#490 — a LONE prop that DOMINATES its support (footprint ≥ half the
        support's measured free half-span: apple on a plate, ratio 0.60) has ONE
        stable seat: the support interior center at the prop's measured stable
        orientation. DELEGATE that to ``place_on`` — the canonical seat primitive
        already does the orientation-first ``_seat_offset_z`` seat + free-region
        clamp + settle-aware audit records (``_placed_xy``/``_placed_quat``/
        rest-orientation). The default scatter path instead seats position-only at
        the rim top, letting a near-spherical apple settle TUMBLED (26-40deg vs
        its single stable pose) → the >8deg stability gate rejects an otherwise-
        correct goal on EVERY seed (seed-invariant, so IR_DELTA can't fix it).
        ``place_on`` defaults its seat quat to bare identity, so we pass the
        measured ``stable_orientations[0]``; ``settle=False`` defers to
        ``scatter_on``'s env settle.

        Returns False (→ the randomized sampler, byte-identical) for a prop with
        room to move — a small item on a broad table, or a mug in a wide tray
        (ratio 0.40): its sampler seat is already stable, and re-centering a tall
        prop deep in a shallow cavity made it marginally-stable and tipped it.
        A measured shape-ratio, not a placement literal.
        # ponytail: 0.5 ratio gate; derive from rim height vs prop COM if a
        # future receptacle needs a different cut. This is a thin gate over
        # place_on — do NOT re-inline place_on's seat here (dedup #490).
        """
        try:
            (x0, x1), (y0, y1) = self._resolve_placement_region(surface)
        except Exception:
            return False
        reg_half = min(float(x1 - x0), float(y1 - y0)) / 2.0
        fr = float(getattr(prop, "footprint_radius", 0.0) or 0.0)
        if not (reg_half > 0.0 and fr >= 0.5 * reg_half):
            return False  # room to move → let the sampler run (byte-identical)
        # Interior center: the measured cavity center when the support has one,
        # else the free-region midpoint (place_on's None-default is the body
        # origin, which only coincides with the interior center for a symmetric
        # support — pass it explicitly; the #418 clamp is a safe no-op).
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        try:
            cav = surface.interior_cavity()
            if cav is not None:
                c = np.asarray(cav["center"], float)
                cx, cy = float(c[0]), float(c[1])
        except Exception:
            pass
        q = None
        try:
            so = list(getattr(prop, "stable_orientations", []) or [])
            if so:
                q = np.asarray(so[0]["quat"] if isinstance(so[0], dict) else so[0],
                               float)
        except Exception:
            q = None
        prop.place_on(surface, position=[cx, cy], quat=q, settle=False)
        return True

    @measured_predicate(category="placement")
    def scatter_on(self, surface, props: Sequence, *, gap: str = "safe",
                   within_radius: Optional[float] = None, settle: bool = True,
                   resample_on_fall: bool = True,
                   max_resample_rounds: int = 3) -> None:
        """Scatter props on a surface — randomized but settleable by
        construction (T3c rewrite on :meth:`sample_placement_poses`).

        Replaces the pre-T3c implementation that sampled within
        HARDCODED extents [0.3, 0.5] around [0.5, 0.0] (Pillar A
        violation) with no footprint inset and no collision rejection.

        ``within_radius`` shrinks the sampling region to a square of
        that half-width centered on the surface center.

        #395 (settle-aware RE-sampling, the gap neither SAGE nor robocasa
        closes): collision-free sampling makes objects settleable by
        construction, but a dense scene can still tip/slide one. When
        ``resample_on_fall`` is set, after settling we DETECT props that did
        not come to rest on the surface and re-sample a FRESH pose for just
        those (avoiding the ones that settled fine), then re-settle — up to
        ``max_resample_rounds`` rounds. SAGE deletes unstable objects and
        robocasa tolerates them; this re-places them so a complex goal-state
        snapshot is actually valid.
        """
        region = None
        if within_radius is not None:
            cx, cy = np.asarray(surface.body.get_position())[:2]
            region = (
                (float(cx - within_radius), float(cx + within_radius)),
                (float(cy - within_radius), float(cy + within_radius)),
            )
            # F1-runtime-ws: clip the requested within_radius box to the
            # workspace∩free region so scatter never spills outside the
            # manifest-declared bench. Fail-open (region unchanged) when no
            # bounds are set, so existing scatter behavior is byte-identical.
            try:
                pr = self._resolve_placement_region(surface)
                (px0, px1), (py0, py1) = region
                (rx0, rx1), (ry0, ry1) = pr
                clipped = (
                    (max(px0, rx0), min(px1, rx1)),
                    (max(py0, ry0), min(py1, ry1)),
                )
                if clipped[0][1] > clipped[0][0] and clipped[1][1] > clipped[1][0]:
                    region = clipped
            except Exception:
                pass
        # #490 — a LONE prop on a RECEPTACLE-like support (a dished plate, a
        # rimmed tray: the prop dominates its support, or the support has a
        # measured interior cavity) has ONE stable seat. The randomized
        # position-only scatter seat (rim-top Z, footprint_radius_z, no
        # orientation) lets a rounded/asymmetric prop settle TUMBLED — apple on
        # a plate came to rest ~26-40deg vs its stable pose and the stability
        # audit rejected an otherwise-correct goal on EVERY seed (seed-invariant,
        # so IR_DELTA's re-roll could not fix it). Seat it deterministically at
        # the measured interior center + stable orientation instead. Falls
        # through to the sampler for a small item on a broad table (byte-
        # identical), so only the receptacle case changes.
        if len(props) == 1 and self._seat_solo_on_receptacle(surface, props[0]):
            if settle:
                self.settle_environment()
            return
        # Idempotent 'on' (mirror of the raw path's initial-block filter): a
        # prop ALREADY resting on this surface keeps its settled pose — the
        # goal stage re-asserts 'tray on table' after the initial stage
        # seated it, and a re-scatter lands ON TOP of siblings the very next
        # ops relocate (live phase5: plate re-placed onto the mug, settle
        # scrambled the whole goal). Fail-open: unreadable → keep scattering.
        try:
            _kept = [p for p in props if not self.is_on(p, surface)]
        except Exception:
            _kept = list(props)
        if not _kept:
            if settle:
                self.settle_environment()
            return
        props = _kept
        # gap token → extra clearance between footprint circles.
        clearance = 0.005
        if props and hasattr(props[0], "_resolve_gap"):
            try:
                clearance = max(
                    0.005,
                    float(props[0]._resolve_gap(gap, props[0]))
                    - 2.0 * float(getattr(props[0], "footprint_radius", 0.0)),
                )
            except Exception:
                clearance = 0.005
        # Seed pre-existing scene props (NOT in this scatter set) as occupied
        # obstacles so items never land ON a tray / placed appliance already
        # resting on the surface. sample_placement_poses only dedups among the
        # props it is placing; without this, scatter_on([plate,mug,apple])
        # ignores a previously place_on'd tray and interpenetrates it
        # (kitchen csp_collision → NaN). Measured footprints, no literals.
        obstacles: list = []
        try:
            others = list(self._get_kinematic_props())
            try:
                others += list(self._get_articulated_fixtures())
            except Exception:
                pass
            # The SURFACE itself is never an obstacle: scattering ONTO a
            # movable surface (a tray) must not reject every sample against
            # the surface's own footprint circle — it covers the whole
            # landing region. A base Table never hit this (not a kinematic
            # prop), but a movable-surface target is one.
            scatter_ids = {id(p) for p in props} | {id(surface)}
            seen_ids: set = set()
            for op in others:
                if id(op) in scatter_ids or id(op) in seen_ids:
                    continue
                seen_ids.add(id(op))
                try:
                    oxy = np.asarray(op.body.get_position())[:2]
                    obstacles.append((float(oxy[0]), float(oxy[1]),
                                      float(getattr(op, "footprint_radius", 0.0) or 0.0)))
                except Exception:
                    pass
        except Exception:
            obstacles = []
        # Native proposal avoidance covers parked end-effectors only.
        # Full robot collision acceptance belongs to the consuming validator.
        obstacles += self._robot_occupancy_circles(surface)
        poses = self.sample_placement_poses(
            surface, props, region=region, clearance=clearance,
            occupied=obstacles or None,
            rng=getattr(self, "np_random", None),  # seed-reproducible (was global np.random leak)
        )
        for prop, pt in zip(props, poses):
            prop.set_pose(position=np.asarray(pt), quat=prop.body.get_quaternion())
            _placed = np.asarray(prop.body.get_position(), dtype=float)
            prop._placed_xy = (float(_placed[0]), float(_placed[1]))
            prop._placed_z = float(_placed[2])
            prop._placed_quat = tuple(float(v) for v in prop.body.get_quaternion())
            prop._support_surface = surface
            prop._support_surfaces = [surface] if surface is not None else []
        if not settle:
            return
        self.settle_environment()
        if not resample_on_fall:
            return
        # #395 — settle-aware re-sampling: re-place props that didn't rest.
        top_z = self._resolve_surface_top_z(surface, props)

        def _piled_on_sibling(p) -> bool:
            # A prop that slid ONTO a sibling (a mug into a dish-shaped
            # plate's center) passes the Z check when the sibling is thin —
            # expected-z tolerance cannot see it. The unambiguous MEASURED
            # signal is XY containment: p's center inside a sibling's
            # footprint means p rests on the sibling, not the surface.
            for q in props:
                if q is p:
                    continue
                try:
                    if self.is_within_footprint(p, q, frac=0.9):
                        return True
                except Exception:
                    continue
            return False

        def _unstable(p) -> bool:
            # Stability audit beyond the Z/footprint checks: tilted off every
            # measured stable orientation (a box leaning on a rim is STATIC
            # but not stably placed — the live YCB tilted-cracker-box hole)
            # or not resting on the intended support. Fail-open for props
            # without the predicate.
            try:
                return not p.is_stably_settled()
            except Exception:
                return False

        for round_i in range(max_resample_rounds):
            # Promote measured rests BEFORE judging: a prop genuinely at rest
            # (static + supported) whose trimesh stable set is systematically
            # off (YCB banana: ~8° mesh-vs-collision offset even FLAT on the
            # table) would otherwise be re-flagged by the tilt fact every
            # round — the loop then endlessly disturbs the very rest pose
            # that corrects the reference. Recording first lets round N+1
            # judge against ground truth. (Tilt is deliberately not a
            # recording precondition — see _record_rest_orientation.)
            for p in props:
                if hasattr(p, "_record_rest_orientation"):
                    p._record_rest_orientation()
            fallen = [p for p in props
                      if self._has_fallen(p, top_z) or _piled_on_sibling(p)
                      or _unstable(p)]
            if not fallen:
                break
            stable = [p for p in props if p not in fallen]
            occupied = obstacles + [
                (
                    float(np.asarray(p.body.get_position())[0]),
                    float(np.asarray(p.body.get_position())[1]),
                    float(getattr(p, "footprint_radius", 0.0) or 0.0),
                )
                for p in stable
            ]
            try:
                new_poses = self.sample_placement_poses(
                    surface, fallen, region=region, clearance=clearance,
                    occupied=occupied, rng=getattr(self, "np_random", None),
                )
            except Exception as exc:  # dense — leave as-is, do not crash
                print(
                    f"[scatter_on][resample] round={round_i + 1} aborted "
                    f"({type(exc).__name__}); leaving {len(fallen)} as settled",
                    file=__import__("sys").stderr, flush=True,
                )
                break
            for prop, pt in zip(fallen, new_poses):
                prop.set_pose(position=np.asarray(pt), quat=prop.body.get_quaternion())
                _placed = np.asarray(prop.body.get_position(), dtype=float)
                prop._placed_xy = (float(_placed[0]), float(_placed[1]))
                prop._placed_z = float(_placed[2])
                prop._placed_quat = tuple(float(v) for v in prop.body.get_quaternion())
                prop._support_surface = surface
                prop._support_surfaces = [surface] if surface is not None else []
            self.settle_environment()
            print(
                f"[scatter_on][resample] round={round_i + 1} "
                f"re-placed={len(fallen)} of {len(props)}",
                file=__import__("sys").stderr, flush=True,
            )
        # Promote each genuinely-settled fixture rest into the prop's measured
        # stable set (corrects the trimesh mesh-vs-collision tilt offset;
        # no-op for props that ended unsettled or rest on movable siblings).
        for p in props:
            if hasattr(p, "_record_rest_orientation"):
                p._record_rest_orientation()

    def _discover_support_surface(self, props: Sequence):
        """Best-effort support surface for a placement primitive that takes no
        explicit ``surface=`` (F1-runtime-ws — for ``place_in_grid`` default
        origin + region clamp). Resolution chain (Pillar A — measured/recorded,
        no literals): a prop's recorded ``_support_surface`` (set by place_on /
        place_beside / arrange_on) → any peer's recorded support → the host
        env's ``self.table`` if present. Returns ``None`` when nothing is
        discoverable (caller then clamps against ``self._workspace_bounds``
        alone, or falls back to the marched origin)."""
        for p in props:
            surf = getattr(p, "_support_surface", None)
            if surf is not None:
                return surf
        for q in self._get_kinematic_props():
            surf = getattr(q, "_support_surface", None)
            if surf is not None:
                return surf
        return getattr(self, "table", None)

    @measured_predicate(category="placement")
    def place_in_grid(self, props: Sequence, *, dims: tuple, origin=None,
                      axis_u: str = "+x", axis_v: str = "+y",
                      spacing: str = "touching", settle: bool = True) -> None:
        """Place props in a dims[0] x dims[1] grid.

        F1-runtime-ws: the default origin is DERIVED from the support surface
        centre (surface body world pos + measured top Z) — never the former
        ``[0.5, 0, 0.97]`` Pillar-A-violating literal. Each marched cell is
        clamped through :meth:`_resolve_placement_region` (the workspace∩free
        region) inset by the prop's footprint_radius so the whole footprint
        stays inside the manifest-declared bench. If the grid cannot fit inside
        the region (it is wider than the workspace), a typed
        :class:`PlacementError` is raised — the robosuite ``RandomizationError``
        analog the orchestrator can catch — rather than emitting an
        out-of-bounds layout.
        """
        surface = self._discover_support_surface(props)
        # Resolve the placement region (workspace∩free) once, if a surface is
        # discoverable; otherwise clamp against the bare workspace bounds.
        region = None
        if surface is not None:
            try:
                region = self._resolve_placement_region(surface)
            except Exception:
                region = None
        if region is None:
            region = getattr(self, "_workspace_bounds", None)

        if origin is None:
            # Derive the default origin from the surface centre (Pillar A: no
            # literal). XY from the surface body world pos; Z from the measured
            # top + the prop's seat offset so the grid rests ON the surface.
            if surface is None:
                raise PlacementError(
                    "place_in_grid: origin=None but no support surface is "
                    "discoverable (no prop recorded a _support_surface and the "
                    "env exposes no .table). Pass an explicit origin or place a "
                    "prop on a surface first."
                )
            cxy = np.asarray(surface.body.get_position())[:2]
            top_z = self._resolve_surface_top_z(surface, props)
            seat = (props[0]._seat_offset_z()
                    if props and hasattr(props[0], "_seat_offset_z") else 0.0)
            origin = np.array([float(cxy[0]), float(cxy[1]), float(top_z) + float(seat)])

        u_vec = self._resolve_direction(axis_u)
        v_vec = self._resolve_direction(axis_v)
        if props:
            ref = props[0]
            gap_m = ref._resolve_gap(spacing, ref) if hasattr(ref, "_resolve_gap") else 0.04
        else:
            gap_m = 0.04

        # F1-runtime-ws: fail-loud when the FULL marched grid cannot fit inside
        # the placement region. Blindly clamping a too-wide grid would collapse
        # every cell onto the region edge → mutual interpenetration → ejection on
        # settle (out-of-bounds layout). Compute the grid's XY span (centres) and
        # the largest prop footprint, then compare against the region inset by
        # that footprint on each axis. Raise the robosuite-RandomizationError
        # analog so the orchestrator can catch it. Skipped when no region
        # (fail-open) — the march then runs exactly as before this contract.
        if region is not None and props:
            (rx0, rx1), (ry0, ry1) = region
            max_r = max(float(getattr(p, "footprint_radius", 0.0) or 0.0) for p in props)
            n = min(len(props), dims[0] * dims[1])
            i_max = min(dims[0] - 1, n - 1)
            # last filled (i, j) under row-major fill
            i_last = (n - 1) // dims[1] if dims[1] else 0
            j_last = (n - 1) % dims[1] if dims[1] else 0
            span_vec = (i_last * gap_m * np.asarray(u_vec)
                        + j_last * gap_m * np.asarray(v_vec))
            span_x, span_y = abs(float(span_vec[0])), abs(float(span_vec[1]))
            avail_x = (rx1 - rx0) - 2.0 * max_r
            avail_y = (ry1 - ry0) - 2.0 * max_r
            if span_x > avail_x + 1e-9 or span_y > avail_y + 1e-9:
                raise PlacementError(
                    f"place_in_grid: a {dims[0]}x{dims[1]} grid of "
                    f"{type(props[0]).__name__} (footprint_radius={max_r:.3f}, "
                    f"gap={gap_m:.3f}) spans dx={span_x:.3f} dy={span_y:.3f}, "
                    f"exceeding the placement region x=[{rx0:.3f},{rx1:.3f}] "
                    f"y=[{ry0:.3f},{ry1:.3f}] (avail dx={avail_x:.3f} "
                    f"dy={avail_y:.3f}). The grid is wider than the workspace — "
                    f"reduce dims/spacing or widen the manifest workspace."
                )

        idx = 0
        for i in range(dims[0]):
            for j in range(dims[1]):
                if idx >= len(props):
                    break
                pos = origin + i * gap_m * u_vec + j * gap_m * v_vec
                # F1-runtime-ws: clamp the marched XY into the placement region,
                # inset by THIS prop's footprint_radius so the footprint stays
                # in-bounds (robosuite ensure_object_boundary_in_range). The
                # upfront extent check above guarantees the grid fits, so this is
                # a translation of the whole grid back inside the region (the
                # relative cell offsets are preserved). When no region is
                # resolvable (fail-open, no workspace set), the pose is unchanged
                # — byte-identical to the pre-contract march.
                if region is not None:
                    from roboeval.utils.support import clamp_xy_into_region
                    r = float(getattr(props[idx], "footprint_radius", 0.0) or 0.0)
                    cx, cy = clamp_xy_into_region((pos[0], pos[1]), region, r)
                    pos = np.array([cx, cy, pos[2]])
                props[idx].set_pose(position=pos, quat=props[idx].body.get_quaternion())
                _placed = np.asarray(props[idx].body.get_position(), dtype=float)
                props[idx]._placed_xy = (float(_placed[0]), float(_placed[1]))
                props[idx]._placed_z = float(_placed[2])
                props[idx]._placed_quat = tuple(float(v) for v in props[idx].body.get_quaternion())
                props[idx]._support_surface = surface
                props[idx]._support_surfaces = [surface] if surface is not None else []
                idx += 1
        if settle:
            self.settle_environment()

    @measured_predicate(category="placement")
    def place_in_line(self, props: Sequence, *, origin=None, direction: str = "+y",
                      spacing: str = "touching", settle: bool = True) -> None:
        """Place props in a 1D line."""
        self.place_in_grid(props, dims=(len(props), 1), origin=origin,
                           axis_u=direction, axis_v="+z", spacing=spacing, settle=settle)

    @measured_predicate(category="placement")
    def arrange_on(self, surface, placements: Sequence, *, seed=None,
                   clearance: float = 0.005, tol_factor: float = 1.0,
                   settle: bool = True) -> None:
        """Intent-preserving, collision-free goal-layout solver (#418/#358 — GAP-4).

        The dense-layout failure: an LLM authors a goal as independent
        ``place_on(position=hand_offset)`` calls (e.g. "plate centre, mug to its
        right, bin away"); the hand-picked offsets OVERLAP → the settled scene
        trips the pairwise-separation audit (``csp_collision``). A blind re-sample
        would destroy the authored intent. ``arrange_on`` resolves this with the
        pattern Holodeck / robosuite / robocasa / SAGE converge on: place objects
        SEQUENTIALLY, each constrained to a per-object SUB-REGION around its
        authored anchor (absolute XY or a relational ``(reference, direction,
        gap)``), re-using the occupied-aware rejection sampler
        (:meth:`sample_placement_poses`) against the ALREADY-placed neighbours.
        Intent is preserved (each object can only land in its authored
        neighbourhood — "mug right of plate" cannot be sampled to the left);
        overlap is impossible (the sampler rejects any footprint-circle conflict).
        The sub-region grows by a deterministic escalation only if the tight box
        cannot be satisfied, so intent degrades GRACEFULLY (stays on the right)
        rather than jumping. Deterministic/reproducible: all sampling flows through
        the env's seeded ``np_random`` (or an explicit ``seed``). Pillar A: anchors
        are authored/relational, distances from MEASURED footprints
        (:meth:`_resolve_gap`), region from MEASURED free surface
        (:meth:`_resolve_free_placement_region`), no asset names, no literals.

        Args:
            surface: the support prop all placements share.
            placements: ordered list of dicts, each ``{"prop": Prop}`` plus EITHER
                ``"anchor": (x, y)`` (absolute; omit → surface centre) OR
                ``"reference": Prop, "direction": token, "gap": token`` (relational).
            seed: explicit rng seed; ``None`` → the env's per-reset seeded Generator.
            clearance: min gap between footprint circles (m).
            tol_factor: initial sub-region half-width as a multiple of footprint.
            settle: settle the env once after arranging (the recovery net stays on).
        """
        if not placements:
            return
        from roboeval.utils.support import clamp_xy_into_region
        rng = (np.random.default_rng(seed) if seed is not None
               else getattr(self, "np_random", None))
        props = [pl["prop"] for pl in placements]
        # F1-runtime-ws: bound every authored anchor + escalating sub-region by
        # the manifest workspace (∩ free surface). An anchor authored outside the
        # bench is clamped in (below), and each sub-region is already a subset of
        # this region, so the whole layout stays in-workspace.
        region = self._resolve_placement_region(surface)
        (rx0, rx1), (ry0, ry1) = region
        top_z = self._resolve_surface_top_z(surface, props)
        accepted: list = []  # (x, y, r) footprint circles to avoid
        for pl in placements:
            prop = pl["prop"]
            r = float(getattr(prop, "footprint_radius", 0.0) or 0.0)
            # 1) Resolve the authored anchor — relational or absolute.
            ref = pl.get("reference")
            direction = pl.get("direction")
            if ref is not None and direction is not None:
                ref_xy = np.asarray(ref.body.get_position())[:2]
                dvec = np.asarray(self._resolve_direction(direction))[:2]
                gap_m = (prop._resolve_gap(pl.get("gap", "safe"), ref)
                         if hasattr(prop, "_resolve_gap")
                         else r + float(getattr(ref, "footprint_radius", 0.0) or 0.0))
                ax = float(ref_xy[0]) + float(dvec[0]) * float(gap_m)
                ay = float(ref_xy[1]) + float(dvec[1]) * float(gap_m)
            else:
                anchor = pl.get("anchor")
                if anchor is None:
                    cxy = np.asarray(surface.body.get_position())[:2]
                    ax, ay = float(cxy[0]), float(cxy[1])
                else:
                    ax, ay = float(anchor[0]), float(anchor[1])
            ax, ay = clamp_xy_into_region((ax, ay), region, r)
            # 2) Sample collision-free within an escalating sub-region around the
            #    anchor, avoiding the already-placed neighbours.
            placed = False
            for factor in (tol_factor, tol_factor * 1.5, tol_factor * 2.25,
                           tol_factor * 3.0):
                t = max(r, r * factor)
                sub = ((max(rx0, ax - t), min(rx1, ax + t)),
                       (max(ry0, ay - t), min(ry1, ay + t)))
                try:
                    poses = self.sample_placement_poses(
                        surface, [prop], region=sub, clearance=clearance,
                        occupied=accepted, rng=rng,
                    )
                except Exception:
                    continue
                pt = np.asarray(poses[0])
                prop.set_pose(position=pt, quat=prop.body.get_quaternion())
                accepted.append((float(pt[0]), float(pt[1]), r))
                placed = True
                break
            if not placed:
                # Last resort: seat at the clamped anchor — but NEVER inside a
                # neighbour. Seating blindly at the anchor interpenetrated the
                # reference prop (live: two cubes 7 mm apart = 1.3 cm overlap;
                # settle repulsion flung both out of the workspace). Push away
                # from the nearest overlapping accepted prop to touching
                # distance, then re-clamp into the region; a corner squeeze
                # that re-overlaps is accepted honestly (settle + recovery
                # judge it) rather than crashing.
                def _overlaps(cx, cy):
                    return any(abs(cx - px) < r + pr and abs(cy - py) < r + pr
                               for (px, py, pr) in accepted)
                if _overlaps(ax, ay):
                    from roboeval.utils.support import clamp_xy_into_region
                    # Push to touching distance in each axis direction and
                    # keep the first CLAMPED candidate that clears every
                    # neighbour — the clamp can collapse a push straight back
                    # into the corner squeeze, so the escape is validated
                    # post-clamp (live: +y push re-clamped onto the reference;
                    # -x was the free direction).
                    step = max(r + pr + clearance
                               for (_px, _py, pr) in accepted) if accepted else r
                    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        cx, cy = clamp_xy_into_region(
                            (ax + dx * step, ay + dy * step), region, r)
                        if not _overlaps(cx, cy):
                            ax, ay = cx, cy
                            break
                seat_z = float(top_z) + float(prop._seat_offset_z())
                prop.set_pose(position=np.array([ax, ay, seat_z]),
                              quat=prop.body.get_quaternion())
                accepted.append((ax, ay, r))
            _placed = np.asarray(prop.body.get_position(), dtype=float)
            prop._placed_xy = (float(_placed[0]), float(_placed[1]))
            prop._placed_z = float(_placed[2])
            prop._placed_quat = tuple(float(v) for v in prop.body.get_quaternion())
            prop._support_surface = surface
            prop._support_surfaces = [surface] if surface is not None else []
        if settle:
            self.settle_environment()

    @measured_predicate(category="placement")
    def arrange_clusters(self, surface, groups, *, seed=None, gap: str = "safe",
                         clearance: float = 0.005, settle: bool = True) -> None:
        """Goal-layout for "sort into separate piles by <dim>" (#465): place each
        GROUP as a compact bunch, the bunches SEPARATED across the measured surface.

        ``groups`` is an ordered sequence of prop-lists — typically
        ``self._partition_by_<dim>().values()`` (one list per distinct color /
        letter / size). The caller owns the PARTITION (which prop is in which pile);
        this primitive owns the SPATIAL LAYOUT and guarantees BY CONSTRUCTION the
        two relations a pile-sorting task is judged on:

          * within-pile compactness — every member is sampled tightly around its
            own pile anchor, so ``is_clustered(group)`` holds; and
          * between-pile separation — the pile anchors are spread as far apart as
            the MEASURED free surface allows (a grid spanning the region), so the
            closest cross-pile pair clears ``are_separated``'s gap.

        Reuses :meth:`arrange_on` as the collision-free sequential placer (no
        overlap is possible, the settle / recovery net stays on). Pillar A/D:
        anchors derive from the measured placement region + measured footprints,
        spread deterministically — no coordinate literals, no asset names. When the
        surface physically cannot fit N separated compact piles, the layout still
        maximizes separation and the measured check reports the shortfall honestly
        (rather than a hidden overlap)."""
        groups = [list(g) for g in groups if g]
        if not groups:
            return
        region = self._resolve_placement_region(surface)
        (rx0, rx1), (ry0, ry1) = region

        def _pile_radius(members):
            fps = [float(getattr(p, "footprint_radius", 0.02) or 0.02)
                   for p in members]
            mean_fp = float(np.mean(fps)) if fps else 0.02
            # mirrors is_clustered's default radius (mean footprint * count factor)
            return mean_fp * max(2.0, len(members) ** 0.5)

        r_max = max((_pile_radius(m) for m in groups), default=0.05)
        _mfp_all = float(np.mean([float(getattr(p, "footprint_radius", 0.02) or 0.02)
                                  for grp in groups for p in grp])) or 0.02
        # Spread G pile anchors on a grid spanning the region, inset by the pile
        # radius PLUS a drift margin (#418): a pile placed AT the inset-by-r_max edge
        # had its outermost cube pushed off the table during settle (corner pile at
        # x≈0.32, 0.02m from the 0.30 workspace edge → slid to 0.256, fell off → the
        # measured "explosion"). The extra 2·footprint keeps every member, and any
        # outward settle drift, safely on the measured surface.
        g = len(groups)
        ncols = max(1, int(np.ceil(np.sqrt(g))))
        nrows = int(np.ceil(g / ncols))
        inset = r_max + 2.0 * _mfp_all
        x0, x1 = rx0 + inset, rx1 - inset
        y0, y1 = ry0 + inset, ry1 - inset
        if x1 <= x0:
            x0 = x1 = (rx0 + rx1) / 2.0
        if y1 <= y0:
            y0 = y1 = (ry0 + ry1) / 2.0
        xs = np.linspace(x0, x1, ncols) if ncols > 1 else np.array([(x0 + x1) / 2.0])
        ys = np.linspace(y0, y1, nrows) if nrows > 1 else np.array([(y0 + y1) / 2.0])
        placements = []
        for i, members in enumerate(groups):
            anchor = (float(xs[i % ncols]), float(ys[i // ncols]))
            # Each member gets a DISTINCT sub-anchor on a compact grid centred on
            # the pile anchor, spaced by the non-overlap pitch (2·footprint +
            # clearance). The old form gave EVERY member the SAME anchor, so when
            # arrange_on's tight-box sampler failed for ≥2 members (a crowded pile
            # near a neighbour), each fell to its "seat at the clamped anchor" last
            # resort and landed at the IDENTICAL point → 100% overlap → the contact
            # solver injected energy and the pile EXPLODED across the table during
            # settle (measured: min_pairwise=0.000 → maxdist 0.03→0.85, #418). Distinct
            # sub-anchors keep the pile compact (within is_clustered's radius) AND
            # guarantee non-coincident placement that settles stably.
            mfp = float(np.mean([float(getattr(p, "footprint_radius", 0.02) or 0.02)
                                 for p in members])) if members else 0.02
            pitch = 2.0 * mfp + max(clearance, 0.0) + 0.002
            mcols = max(1, int(np.ceil(len(members) ** 0.5)))
            mrows = int(np.ceil(len(members) / mcols))
            cx = (mcols - 1) * pitch / 2.0
            cy = (mrows - 1) * pitch / 2.0
            for j, p in enumerate(members):
                dx = (j % mcols) * pitch - cx
                dy = (j // mcols) * pitch - cy
                placements.append({"prop": p, "anchor": (anchor[0] + dx, anchor[1] + dy)})
        # tol_factor=1.0 packs each member tightly around its DISTINCT sub-anchor;
        # arrange_on escalates + settles to recover any tight-box misses, and even
        # the last-resort seat is now non-coincident (distinct sub-anchors).
        self.arrange_on(surface, placements, seed=seed, clearance=clearance,
                        tol_factor=1.0, settle=settle)
