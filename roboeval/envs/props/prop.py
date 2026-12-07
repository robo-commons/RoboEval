"""Abstract prop."""
import os
from abc import abstractmethod, ABC
from pathlib import Path
from typing import Union, Iterable, Optional, Any

import numpy as np
from dm_control import mjcf
from mojo import Mojo
from mojo.elements import Body, Geom, Site, MujocoElement
from pyquaternion import Quaternion

from roboeval.utils.physics_utils import has_collided_collections, get_colliders
from roboeval.utils.bounding_box import IBoundingBox, SiteBoundingBox, BodyBoundingBox
from roboeval.utils.errors import PrimitiveResolutionError
from roboeval.utils.measured import (
    collect_affordances,
    measured_affordance,
    measured_predicate,
)


class SettleNonConvergent(RuntimeError):
    """Raised when a settle loop exhausts ``max_steps`` without past-N-frames
    stability AND the caller asked for fail-loud mode (``strict=True``).

    Carries diagnostic info so G4 snapshot harness + G5 lineage commit
    gate can route the failure into ``render_ok=False`` telemetry instead
    of silently capturing a mid-fall snapshot.

    Wave 35.4 (2026-06-07) — closes the silent placement-failure class.
    Mirrors the SAGE past-N stability detector + RoboCasa explicit-raise
    failure model. Default mode remains silent-return for corpus-task
    back-compat; ROBOEVAL_SETTLE_STRICT=1 OR per-call ``strict=True``
    flips to fail-loud (used at snapshot sites + dev iteration).
    """

    def __init__(
        self,
        *,
        prop_name: str = "",
        env_props: tuple = (),
        max_steps: int = 0,
        past_n: int = 0,
        final_qvel: tuple = (),
        last_window: tuple = (),
        prop_diagnostics: tuple = (),
    ) -> None:
        self.prop_name = prop_name
        self.env_props = env_props
        self.max_steps = max_steps
        self.past_n = past_n
        self.final_qvel = final_qvel
        self.last_window = last_window
        # G2a (2026-06-18) — per-prop diagnostics so a fix-agent can localize
        # the offending prop. Each entry:
        #   {"name": str, "pos": [x,y,z], "qvel_norm": float, "settling": bool}
        # OPTIONAL/defaulted so existing prop-level + test constructors that
        # never pass it still work.
        self.prop_diagnostics = prop_diagnostics
        # One-line summary suitable for an error chain + telemetry. When
        # per-prop diagnostics are present, name the WORST offender (highest
        # qvel_norm) + its qvel in the message so the log line alone localizes
        # the bad prop without re-deriving from the structured payload.
        scope = prop_name or f"env({len(env_props)} props)"
        worst = ""
        if prop_diagnostics:
            offender = max(prop_diagnostics, key=lambda d: d.get("qvel_norm", 0.0))
            worst = (
                f"; worst={offender.get('name', '?')} "
                f"qvel_norm={offender.get('qvel_norm', 0.0):.4g} "
                f"pos={offender.get('pos')}"
            )
        super().__init__(
            f"SettleNonConvergent: {scope} did not reach {past_n}-frame "
            f"stability within max_steps={max_steps}; "
            f"last_window={last_window}; final_qvel={final_qvel}{worst}"
        )


# Compact one-line telemetry markers for placement primitives. Defaults ON so
# regressions surface in benchmark logs without a flag flip. Set
# ROBOEVAL_PHYSICS_TRACE=0 to silence (e.g. inside tight unit tests).
_PHYSICS_TRACE = os.environ.get("ROBOEVAL_PHYSICS_TRACE", "1") != "0"


def _phys_log(line: str) -> None:
    if _PHYSICS_TRACE:
        print(line)


def _prop_diagnostic(prop, settling: bool) -> dict:
    """Build one ``prop_diagnostics`` entry for SettleNonConvergent (G2a).

    Shared by the prop-level strict raise (KinematicProp.settle_until_static)
    and the env-level strict-raise + non-strict warn paths
    (GeometryMixin.settle_environment) so the diagnostic shape never drifts.

    Reads the SAME velocity source ``is_static`` uses (``get_velocities()``)
    and the body world position. ``qvel_norm`` is the norm of the linear
    velocity (first 3 components). ``settling`` carries the prop's last
    is_static result so a fix-agent sees whether THIS prop was the holdout.
    """
    try:
        pos = [float(c) for c in prop.body.get_position()]
    except Exception:
        pos = []
    try:
        vel = prop.get_velocities()
        qvel_norm = float(np.linalg.norm(vel[:3])) if len(vel) >= 3 else 0.0
    except Exception:
        qvel_norm = 0.0
    return {
        "name": type(prop).__name__,
        "pos": pos,
        "qvel_norm": qvel_norm,
        "settling": bool(settling),
    }


class Prop(ABC):
    """Base prop."""

    _KINEMATIC = False
    _CACHE_COLLIDERS = False
    _CACHE_SITES = False

    __HIDDEN_POSITION = np.array([0, 0, -100])

    def __init__(
        self,
        mojo: Mojo,
        kinematic: Optional[bool] = None,
        cache_colliders: Optional[bool] = None,
        cache_sites: Optional[bool] = None,
        parent: Optional[MujocoElement] = None,
        **kwargs,
    ):
        """Init."""
        self._parse_kwargs(kwargs or {})
        kinematic = kinematic or self._KINEMATIC
        cache_colliders = cache_colliders or self._CACHE_COLLIDERS
        cache_sites = cache_sites or self._CACHE_SITES

        self._mojo = mojo
        self.body: Body = self._mojo.load_model(
            str(self._model_path),
            on_loaded=self._on_loaded,
            parent=parent,
        )
        self.aabb: Optional[Site] = self.get_boundary_aabb(self.body, self._mojo)
        self.bbox: IBoundingBox = self.get_bounding_box(self.body, self._mojo)

        # Cache colliders
        self.colliders: list[Geom] = []
        if cache_colliders:
            self.colliders = self.get_body_colliders(self.body)
        # Cache sites
        self.sites: list[Site] = []
        if cache_sites:
            self.sites = self.get_body_sites(self.body, self._mojo)
        # Set kinematic state
        self.kinematic = kinematic
        if self.kinematic:
            self.body.set_kinematic(True)
        # Cache original geom settings
        self._geoms = self.body.geoms
        self._geoms_settings_cache: dict[mjcf.Element, (int, int)] = {}
        for geom in self._geoms:
            self._geoms_settings_cache[geom.mjcf] = (
                self._mojo.physics.bind(geom.mjcf).contype,
                self._mojo.physics.bind(geom.mjcf).conaffinity,
            )
        self._post_init()

    @property
    @abstractmethod
    def _model_path(self) -> Path:
        raise NotImplementedError

    def _parse_kwargs(self, kwargs: dict[str, Any]):
        """Process initialization kwargs."""
        pass

    def _on_loaded(self, model: mjcf.RootElement):
        """Callback to customize prop model."""
        pass

    def _post_init(self):
        """Customize prop initialization."""
        pass

    def get_pose(self) -> np.ndarray:
        """Returns a 1-D ndarray of shape (7,): [x, y, z, qw, qx, qy, qz].

        Position + quaternion CONCATENATED, not a (pos, quat) tuple.
        Index [0..2] is xyz; index [3..6] is the quaternion.
        For just the 3-D position use get_position() instead.
        """
        return np.concatenate(
            (self.body.get_position(), self.body.get_quaternion()),
            axis=-1,
        )

    def set_pose(
        self,
        position: np.ndarray = np.zeros(3),
        quat: np.ndarray = Quaternion().elements,
        position_bounds: np.ndarray = np.zeros(3),
        rotation_bounds: np.ndarray = np.zeros(3),
    ):
        """Set pose in the world space."""
        # Route jitter draws through the env's seeded generator (#438). The
        # global ``np.random`` stream is shared process-wide; consuming it here
        # — on the hot path of nearly every task — desyncs the seeded
        # ``self._env.np_random`` and the ``_next_seed`` advance, breaking
        # reproducibility at a fixed start_seed. Skip the draw entirely when
        # bounds are zero (the default) so a no-jitter placement consumes NO
        # randomness from any stream and stays byte-identical.
        env = getattr(self, "_env", None)
        rng = getattr(env, "np_random", None) if env is not None else None
        if rng is None:
            rng = np.random

        if np.any(position_bounds):
            offset_pos = rng.uniform(-position_bounds, position_bounds)
        else:
            offset_pos = np.zeros(3)
        pos = position + offset_pos

        if np.any(rotation_bounds):
            offset_rot = rng.uniform(-rotation_bounds, rotation_bounds)
        else:
            offset_rot = np.zeros(3)
        quat = (
            Quaternion(quat)
            * Quaternion(axis=[1, 0, 0], angle=offset_rot[0])
            * Quaternion(axis=[0, 1, 0], angle=offset_rot[1])
            * Quaternion(axis=[0, 0, 1], angle=offset_rot[2])
        )

        # Invalidate the intrinsic-footprint memo ONLY on a real ORIENTATION
        # change (extents are translation-invariant; the memo is deliberately
        # canonical — test_apple_footprint_stable_across_pose_change pins it).
        # A bbox measured TILTED poisons every subsequent seat computation
        # (the live YCB seat_off drift, 2026-07-02), so a re-orientation must
        # drop it; a pure move must NOT re-measure (stale-read hazard).
        try:
            _q0 = np.asarray(self.body.get_quaternion(), float)
            # cos(10°/2): settle wiggle (a settled prop sits a degree or two
            # off canonical) is NOT an orientation change; a re-seat to a
            # different stable orientation (≥90°) decisively is.
            if abs(float(np.dot(_q0, np.asarray(quat.elements, float)))) < 0.9962:
                self._fp_cache = None
        except Exception:
            pass
        self.body.set_position(pos, True)
        self.body.set_quaternion(quat.elements, True)
        # Flush qpos -> xpos so subsequent body.get_position() reads return
        # the latest pose. mj_forward is O(kinematic-tree-depth) and runs
        # no integration; chained place_* primitives need this to avoid
        # reading stale neighbor xpos.
        self._mojo.physics.forward()
        after = self.body.get_position()
        _phys_log(
            f"[physics][set_pose] {type(self).__name__} "
            f"target=[{pos[0]:+.3f},{pos[1]:+.3f},{pos[2]:+.3f}] "
            f"post_forward=[{after[0]:+.3f},{after[1]:+.3f},{after[2]:+.3f}]"
        )

    def set_position(self, position: np.ndarray, quat: np.ndarray = None):
        """Alias for set_pose — LLM-generated code commonly uses this name."""
        if quat is None:
            quat = Quaternion().elements
        self.set_pose(position=position, quat=quat)

    set_pos = set_position

    def get_position(self) -> np.ndarray:
        """Returns a 1-D ndarray of shape (3,): [x, y, z] world position.

        Alias for body.get_position() — LLM-generated code commonly uses
        this name. For pose including quaternion use get_pose() (7-vec).
        """
        return self.body.get_position()

    def set_quaternion(self, quat: np.ndarray):
        """Alias for body.set_quaternion — LLM-generated code commonly uses this name."""
        self.body.set_quaternion(quat, True)
        self._fp_cache = None  # orientation changed → world-AABB memo stale

    def settle_until_static(self, max_steps: int = 50):
        """No-op settle — MuJoCo physics settles via env.settle_environment() or _mojo.step() loop."""
        pass

    def disable(self):
        """Disable prop."""
        for geom in self._geoms:
            geom = self._mojo.physics.bind(geom.mjcf)
            geom.contype = 0
            geom.conaffinity = 0
        if self.body.is_kinematic():
            freejoint = self._mojo.physics.bind(self.body.mjcf.freejoint)
            freejoint.damping = 10e6
        self.body.set_position(self.__HIDDEN_POSITION, True)

    def enable(self):
        """Enable prop."""
        for geom in self._geoms:
            contype, conaffinity = self._geoms_settings_cache[geom.mjcf]
            geom = self._mojo.physics.bind(geom.mjcf)
            geom.contype = contype
            geom.conaffinity = conaffinity

        if self.body.is_kinematic():
            freejoint = self._mojo.physics.bind(self.body.mjcf.freejoint)
            freejoint.damping = 0

    def get_velocities(self) -> np.ndarray:
        """Get velocities of the free body.

        Reads the root freejoint DIRECTLY when one exists — the ``kinematic``
        flag is NOT a reliable proxy for it: unseen-asset wrappers
        (ModularArticulateObject subclasses) carry an injected root freejoint
        while ``kinematic`` stays False, which made this return an EMPTY
        vector → ``is_static()`` vacuously True → settle loops + the
        settled-audit qvel gate silently BLIND for every generated wrapper
        (the live tilted-cracker-box hole, 2026-07-02)."""
        fj = getattr(self.body.mjcf, "freejoint", None)
        if fj is not None:
            return np.array(self._mojo.physics.bind(fj).qvel)
        return np.zeros(0)

    def is_static(self, atol_pos: float = 1.0e-3):
        """Check if the free body is static — FULL 6-DoF freejoint velocity.

        Linear-only ([:3]) missed pivoting-in-place: an object tipping about
        a resting edge has near-zero linear velocity at the body origin while
        its angular velocity is large — it reads "static" mid-tip and the
        settle loop stops one frame before it falls over. Angular rows use
        the same tolerance (rad/s ~ m/s at these scales)."""
        velocities = self.get_velocities()
        return np.allclose(velocities, 0, atol=atol_pos)

    def is_colliding(self, other: Union[Geom, Iterable[Geom], "Prop"]) -> bool:
        """Check collision between two props."""
        other_colliders = get_colliders(other)
        return has_collided_collections(
            self._mojo.physics, self.colliders, other_colliders
        )

    @staticmethod
    def get_body_colliders(body: Body) -> list[Geom]:
        """Get all colliders of the body."""
        return [g for g in body.geoms if g.is_collidable()]

    @staticmethod
    def get_body_sites(body: Body, mojo: Mojo) -> list[Site]:
        """Get all sites of the body."""
        sites = body.mjcf.find_all("site")
        return [Site(mojo, site_mjcf) for site_mjcf in sites]

    @property
    def affordance_sites(self) -> dict:
        """Map of site-name -> WORLD position for every named site on this prop.

        Excludes the framework-internal ``boundary`` site (the AABB marker).
        Reads sites lazily so XML edits to add new affordances surface here
        without code changes.
        """
        # Forward-consistent read: after place_on/settle the site world pose
        # is stale until mj_forward runs (same reason _world_aabb forwards).
        # Without this a movable prop's top_surface site reports its
        # PRE-settle position — the tray scatter-region staleness bug.
        try:
            self._mojo.physics.forward()
        except Exception:
            pass
        out = {}
        for site in Prop.get_body_sites(self.body, self._mojo):
            name = site.mjcf.name
            if name and name != "boundary":
                out[name] = np.asarray(site.get_position())
        return out

    @measured_affordance("interior_cavity")
    def interior_cavity(self) -> Optional[dict]:
        """The largest MEASURED interior free cavity in this prop's CURRENT
        pose, or None if it encloses no free volume (#367, 2026-06-18).

        Mirrors the DECLARED-affordance chain (``get_affordance``) for a
        MEASURED affordance: delegates to
        ``roboeval.utils.cavity.measure_interior_cavity`` (the OBB-sampling
        free-space measurement ported from gensim's probe_runner). Returns
        ``{"center": [x,y,z] WORLD, "half_extents": [hx,hy,hz],
        "frame": "world"}``. Pillar A: measured, never asset-specific —
        works for ANY enclosing asset (microwave, drawer, box, oven).
        """
        from roboeval.utils.cavity import measure_interior_cavity
        return measure_interior_cavity(self)

    @measured_affordance("base_contact")
    def base_contact(self) -> Optional[dict]:
        """The MEASURED bottom-centre contact point of this prop (WORLD frame),
        or None (#401). ``{"center": [cx, cy, min_z], "frame": "world"}`` — the
        XY centroid of the world AABB at its lowest z, i.e. where the prop meets
        the surface it rests on. Counterpart to ``support_region`` (the top
        face): the place to align bases / target a "tuck under" placement.
        Measured from the same world AABB as support — works for any asset."""
        from roboeval.utils.support import _world_aabb
        ab = _world_aabb(self)
        if ab is None:
            return None
        mn, mx = ab
        return {
            "center": [float((mn[0] + mx[0]) / 2.0),
                       float((mn[1] + mx[1]) / 2.0),
                       float(mn[2])],
            "frame": "world",
        }

    @measured_affordance("support_region")
    def support_region(self) -> Optional[dict]:
        """The MEASURED top-surface region this prop offers as support, in the
        WORLD frame, or None (#392, SAGE support-rays).

        Returns ``{"center": [cx, cy, top_z], "half_extents": [hx, hy, 0.0],
        "frame": "world"}`` — the flat top face of the prop's world AABB.
        General MEASURED counterpart to a DECLARED ``top_surface`` site: any
        asset that lacks the authored site still exposes a support region by
        measurement (Pillar A — works for box, mesh, or articulated alike).
        """
        from roboeval.utils.support import measure_support_region
        return measure_support_region(self)

    @classmethod
    def measured_affordances(cls) -> dict:
        """``{affordance_name: method_name}`` auto-collected from every method
        tagged ``@measured_affordance`` on this class (and its bases).

        Replaces the old hand-kept ``_MEASURED_AFFORDANCES`` dict (#400): a new
        measured affordance is added by writing ONE decorated method — it joins
        the dispatch automatically, no second registration. Result is cached
        per concrete class. Pillar A / open-vocabulary: the catalogue is the set
        of measurement methods that exist, nothing more to maintain.
        """
        cached = cls.__dict__.get("_measured_affordances_cache")
        if cached is None:
            cached = collect_affordances(cls)
            cls._measured_affordances_cache = cached
        return cached

    def get_affordance(self, name):
        """World-frame position of one named affordance site, or None.

        Examples (asset-encoded):
          mug.get_affordance("pour_site")        -> rim opening
          tray.get_affordance("top_surface")     -> placement zone for items
          plate.get_affordance("top_surface")    -> dish top where food rests
          cutlery_tray.get_affordance("slot_3")  -> indexed utensil slot

        MEASURED affordances (#367/#392/#400): names registered by any
        ``@measured_affordance`` method (e.g. ``"interior_cavity"``,
        ``"support_region"``) return the WORLD center of the corresponding
        measurement (same shape as ``top_surface`` — a 3-vector world point)
        when no XML site of that name exists, so existing get_affordance
        consumers interoperate. XML sites stay authoritative if one shares a
        name with a measured affordance.
        """
        site = self.affordance_sites.get(name)
        if site is not None:
            return site
        meth = self.measured_affordances().get(name)
        if meth is not None:
            measured = getattr(self, meth)()
            if measured is not None:
                return np.asarray(measured["center"])
        return None

    @staticmethod
    def get_boundary_aabb(body: Body, mojo: Mojo) -> Optional[Site]:
        """Get an AABB site if any"""
        sites = Prop.get_body_sites(body, mojo)
        for site in sites:
            if site.mjcf.name == "boundary":
                return site
        return None

    @staticmethod
    def get_bounding_box(body: Body, mojo: Mojo) -> IBoundingBox:
        aabb = Prop.get_boundary_aabb(body, mojo)
        if aabb is not None:
            return SiteBoundingBox(mojo, aabb)
        return BodyBoundingBox(mojo, body)


class PlacementMixin:
    """Relational placement primitives shared by ALL placeable props.

    #379 (2026-06-18): these primitives (``place_on`` / ``place_beside`` /
    ``stack_on`` / ``drop_from`` / ``place_at_pose`` + ``_resolve_gap``) used
    to live on ``KinematicProp`` only, so ``ModularArticulateObject`` (which
    extends ``CollidableProp``, not ``KinematicProp``) never inherited them —
    pipeline-authored code calling ``microwave.place_on(table)`` raised
    AttributeError. They depend ONLY on the placement contract every placeable
    prop exposes (``footprint_radius`` / ``footprint_radius_z`` / ``surface_z``
    / ``set_pose`` / ``settle_until_static``), so they belong on a mixin that
    both kinematic and articulated props share. Each consumer keeps its OWN
    implementation of those properties (KinematicProp: ``_ASSET_DIMENSIONS``
    calibration; ModularArticulateObject: forward-consistent measured AABB),
    resolved via MRO — the primitives are agnostic to how the contract is met.
    """

    # Default so ``place_beside`` works on props that never set an env
    # back-reference (overridden by ``_parse_kwargs`` when ``env=`` is passed).
    _env = None

    #: The COMPLETE gap-token vocabulary (single source of truth). ``_resolve_gap``
    #: validates against this set; the SceneCompiler's IR validator imports it so
    #: the authored-vocabulary and the runtime-accepted vocabulary can never drift.
    GAP_TOKENS = frozenset({
        "touching", "gripper_clearance", "one_footprint", "two_footprints", "safe",
    })

    def _resolve_gap(self, token: str, other=None, *, other_radius=None) -> float:
        """Resolve a gap token to a distance in meters.

        'touching': r_self + r_other (surfaces touching for cubes)
        'gripper_clearance': touching + 0.02 (2cm gripper opening buffer)
        'one_footprint': 2 * (r_self + r_other) -- one full footprint of separation
        'two_footprints': 4 * (r_self + r_other)
        'safe': touching + 0.04 (one cube-height buffer)

        ``other_radius`` overrides ``other.footprint_radius`` — used by
        place_beside to substitute the reference's MEASURED footprint at the
        placed object's z-band (H1b), so a tall articulated reference's arm-span
        doesn't inflate the gap.
        """
        r_self = self.footprint_radius
        if other_radius is not None:
            r_other = float(other_radius)
        else:
            r_other = other.footprint_radius if other is not None else 0.0
        touching = r_self + r_other
        if token == "touching":
            return touching
        elif token == "gripper_clearance":
            return touching + 0.02
        elif token == "one_footprint":
            return 2 * touching
        elif token == "two_footprints":
            return 4 * touching
        elif token == "safe":
            return touching + 0.04
        else:
            raise ValueError(
                f"Unknown gap token '{token}'; "
                "expected touching|gripper_clearance|one_footprint|two_footprints|safe"
            )

    def _seat_offset_z(self) -> float:
        """Distance from this prop's placement ORIGIN down to its LOWEST
        collision point — i.e. how high above a surface the origin must sit
        for the prop to rest ON that surface.

        Measured DIRECTLY from the live geom world AABB at the CURRENT
        orientation (Pillar A: measured, never declared; forward-consistent
        via ``_world_aabb``). ``place_on`` sets the seat orientation BEFORE
        reading the seat, so the current orientation IS the seated one.

        NOT memoized: the origin→lowest offset is orientation-DEPENDENT for
        any body whose origin is off its geometric centre — the old
        origin-centre-dz memo captured the SPAWN orientation, so a prop
        scattered lying at initial layout poisoned every later upright seat
        (YCB cracker box seated 15 mm high at goal → floated → gates refused;
        emitted envs scatter before goal place_on, scratch envs never did,
        which is why only emitted envs showed it). A SiteBoundingBox fallback
        is also gone for the same reason it was demoted in #472: it can sit at
        the body origin and miss offset geoms.

        Negative offsets are valid: an origin BELOW the lowest geom (Toaster,
        0.23 m under the mesh, #472) must seat its origin UNDER the surface.
        Falls back to ``footprint_radius_z`` when the AABB is unavailable or
        degenerate, so it can never regress a working asset.
        """
        # Canonical half-height fallback (also warms the _measured_extents
        # memo at the SAME caller timing footprint_radius_z always had).
        f = float(self.footprint_radius_z)
        try:
            origin_z = float(self.body.get_position()[2])
            from roboeval.utils.support import _world_aabb
            ab = _world_aabb(self)
            if ab is not None:
                off = origin_z - float(ab[0][2])
                if np.isfinite(off):
                    return float(off)
        except Exception:
            pass
        return f

    def _xy_over_support(self, x: float, y: float, surface_z: float) -> bool:
        """True iff a surface exists directly below (x, y) at ~``surface_z`` —
        i.e. an object seated here would rest ON a surface rather than fall into
        the void. Measured by a single DOWNWARD ray from just above the surface;
        the placement is supported when the nearest hit is within tolerance of
        the expected surface height (a real support near the seated plane), not
        the distant floor or empty space.

        Framework-agnostic: no surface metadata, workspace bounds, or asset names
        — pure ray geometry against whatever the live MuJoCo scene contains.
        Fail-OPEN (returns True) on any error so it can never wrongly block a
        valid placement.
        """
        try:
            import mujoco
            phys = self._mojo.physics
            m = phys.model.ptr if hasattr(phys.model, "ptr") else phys.model
            d = phys.data.ptr if hasattr(phys.data, "ptr") else phys.data
            try:
                phys.forward()
            except Exception:
                pass
            origin_z = float(surface_z) + 0.10
            pnt = np.array([float(x), float(y), origin_z], dtype=np.float64)
            vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            gid = np.zeros(1, dtype=np.int32)
            # geomgroup=None (all), flg_static=1 (include the table/fixtures),
            # bodyexclude=-1 (exclude none — the prop being placed is elsewhere).
            dist = mujoco.mj_ray(m, d, pnt, vec, None, 1, -1, gid)
            if dist is None or dist < 0 or int(gid[0]) < 0:
                return False  # nothing below → unsupported (would fall)
            hit_z = origin_z - float(dist)
            return abs(hit_z - float(surface_z)) <= 0.12
        except Exception:
            return True  # fail-open

    def place_on(self, surface, *, position=None, gap: str = "safe",
                 settle: bool = True, quat=None) -> None:
        """Place this prop on a surface (table or other prop).

        If position is provided, use its XY; z is always computed from surface.
        If position is None, use surface's XY center.
        ``quat`` seats the prop in that orientation (e.g. a measured stable
        orientation); None keeps today's identity default.

        Z-resolution priority (most authoritative first):
            1. surface.get_affordance("top_surface") — XML-encoded site,
               preferred when present (Plate, Table, BreakfastTray, etc).
            2. surface.surface_z — calibrated rest_z fallback.
        """
        if position is not None:
            xy = np.asarray(position)[:2]
        else:
            xy = np.asarray(surface.body.get_position())[:2]

        # Resolve placement Z: prefer the XML-encoded "top_surface" affordance
        # site (asset-derived, no calibration JSON needed) over the calibrated
        # surface_z constant.
        top_site = (
            surface.get_affordance("top_surface")
            if hasattr(surface, "get_affordance")
            else None
        )
        if top_site is not None:
            surface_top_z = float(top_site[2])
            z_src = "top_surface"
        else:
            surface_top_z = float(surface.surface_z)
            z_src = "surface_z"

        # #418 — KEEP THE WHOLE FOOTPRINT ON THE FLAT PLACEABLE SURFACE (measured,
        # robocasa "place within the reset region"; the place_on analog of the
        # #414 place_beside clamp). When the caller hands an explicit XY (e.g.
        # "plate at center, mug to the RIGHT, apple to the LEFT") the requested
        # point can land over a WALL / RIM / backsplash that the surface bbox
        # includes — the workspace/separation gates only check robot-reach +
        # inter-object distance, never whether the object sits on FLAT supporting
        # geometry. An object placed over a wall penetrates it and is EJECTED on
        # settle (a single object alone — empirically verified, see
        # tools/oracle/repro_418_place_on_edge_clamp.py), invalidating the goal
        # snapshot. Resolve the MEASURED free placement region (bbox refined to
        # exclude walls via downward-ray classification) and deterministically
        # clamp the requested XY into it, inset by this prop's footprint_radius so
        # the ENTIRE footprint stays on flat surface. No RNG → reproducible.
        # Engages ONLY when the request is outside the free region (a centred /
        # in-bounds placement on a wall-less surface is left byte-identical);
        # fail-open on any resolution gap (never blocks a valid placement).
        # Intent-direction is preserved — clamping pulls to the nearest in-region
        # point, so "to the right" stays on the +y side.
        if position is not None:
            env = getattr(self, "_env", None)
            region = None
            # F1-runtime-ws: prefer the workspace∩free region so an explicit XY
            # is clamped INSIDE the manifest-declared bench (not merely onto the
            # wider table). Falls back to the free region when the env predates
            # the workspace contract.
            if env is not None and hasattr(env, "_resolve_placement_region"):
                try:
                    region = env._resolve_placement_region(
                        surface, surface_z=surface_top_z
                    )
                except Exception:
                    region = None
            elif env is not None and hasattr(env, "_resolve_free_placement_region"):
                try:
                    region = env._resolve_free_placement_region(
                        surface, surface_z=surface_top_z
                    )
                except Exception:
                    region = None
            if region is not None:
                from roboeval.utils.support import clamp_xy_into_region
                r = float(getattr(self, "footprint_radius", 0.0) or 0.0)
                clamped_x, clamped_y = clamp_xy_into_region(xy, region, r)
                if (clamped_x, clamped_y) != (float(xy[0]), float(xy[1])):
                    _phys_log(
                        f"[physics][place_on][clamp] {type(self).__name__} on="
                        f"{type(surface).__name__} requested XY "
                        f"[{float(xy[0]):+.3f},{float(xy[1]):+.3f}] was off the flat "
                        f"placeable region → clamped into measured free region "
                        f"(inset r={r:.3f}) at [{clamped_x:+.3f},{clamped_y:+.3f}]"
                    )
                    xy = np.array([clamped_x, clamped_y])

        # Orientation FIRST so the seat offset is measured in the SEATED
        # orientation (a lying box has a different origin→bottom than an
        # upright one) — set_pose invalidates the AABB memo. Must also run
        # for the DEFAULT identity re-seat: a scattered/tipped prop otherwise
        # had its seat read at the TIPPED orientation while the final
        # set_pose forced it upright — seated ~0.1 m off for negative-offset
        # assets (live K3: toaster origin below floor, 26.8° settle tilt).
        seat_quat = (np.asarray(quat, float) if quat is not None
                     else np.asarray(Quaternion().elements, float))
        self.set_pose(position=np.asarray(self.body.get_position(), float),
                      quat=seat_quat)
        seat_off = self._seat_offset_z()
        target_z = surface_top_z + seat_off
        target_pos = np.array([xy[0], xy[1], target_z])
        # #418 — record the support surface + intended resting XY so the env-level
        # settle-aware recovery (SAGE repair loop / robocasa rejection-retry) can,
        # if the whole-scene settle EJECTS this prop, re-place it toward the
        # surface's stable interior and re-settle. Measured anchor, no asset names.
        self._support_surface = surface
        self._placed_xy = (float(xy[0]), float(xy[1]))
        self.set_pose(position=target_pos, quat=seat_quat)
        # B1 (2026-06-24) — record the seated orientation (after the position-only
        # seat) so settle-aware recovery can detect a prop that TOPPLED onto a face
        # (rotation delta) even when it ends velocity-static. Measured read.
        self._placed_quat = tuple(float(v) for v in np.asarray(self.body.get_quaternion(), float))
        steps = self.settle_until_static() if settle else 0
        self._record_rest_orientation()
        final = self.body.get_position()
        _phys_log(
            f"[physics][place_on] {type(self).__name__} on={type(surface).__name__} "
            f"z_src={z_src} surface_top_z={surface_top_z:.4f} seat_off={seat_off:.4f} fpr_z={self.footprint_radius_z:.4f} "
            f"target=[{target_pos[0]:+.3f},{target_pos[1]:+.3f},{target_pos[2]:+.3f}] "
            f"final=[{final[0]:+.3f},{final[1]:+.3f},{final[2]:+.3f}] "
            f"dz={final[2]-target_pos[2]:+.4f} settle_steps={steps}"
        )



    def _settle_displacement(self):
        """B2 (2026-06-24) — measured drift between this prop's SEATED pose
        (``_placed_xy`` / ``_placed_quat``, recorded at intentional placement) and
        its CURRENT pose. Returns ``(d_xy, d_ang)``: planar distance in metres and
        the quaternion geodesic angle in radians, or ``(None, None)`` when the prop
        was never intentionally seated. Pure measured read of the live model →
        reproducible (no RNG, pose-invariant). Lets settle-aware recovery catch a
        prop that crept/slid off or toppled onto a face while ending velocity-static
        — the failure mode the Z-only ``_has_fallen`` + ``is_static`` checks miss."""
        xy = getattr(self, "_placed_xy", None)
        if xy is None:
            return (None, None)
        try:
            pos = np.asarray(self.body.get_position(), dtype=float)
            d_xy = float(np.hypot(pos[0] - float(xy[0]), pos[1] - float(xy[1])))
        except Exception:
            return (None, None)
        d_ang = None
        q0 = getattr(self, "_placed_quat", None)
        if q0 is not None:
            try:
                q1 = np.asarray(self.body.get_quaternion(), dtype=float)
                q0a = np.asarray(q0, dtype=float)
                denom = float(np.linalg.norm(q0a) * np.linalg.norm(q1)) + 1e-12
                dot = min(1.0, max(0.0, abs(float(np.dot(q0a, q1))) / denom))
                d_ang = float(2.0 * np.arccos(dot))
            except Exception:
                d_ang = None
        return (d_xy, d_ang)

    def place_inside(self, container, *, settle: bool = True) -> None:
        """Place this prop INSIDE ``container``'s measured interior cavity
        (#367, 2026-06-18) — the MEASURED-affordance analog of ``place_on``.

        Reads ``container.interior_cavity()`` (the OBB-sampled free volume in
        the container's CURRENT pose) and seats this prop at the cavity center.
        Pillar A: measured, never asset-specific — works for ANY enclosing
        asset whose door/lid is open enough to expose an interior cavity.

        NON-FIT CONTRACT (chosen, documented): if this prop's footprint
        half-extents exceed the cavity half-extents on ANY axis, the object
        does NOT fit. We still place it at the cavity center but log a
        ``[physics][place_inside] FIT_FAIL`` line so the failure is OBSERVABLE
        downstream (the settle/render + ``is_inside`` predicate will then show
        the object spilling out, rather than the placement silently lying).
        This mirrors ``place_on``'s "place then let physics judge" philosophy
        and keeps the primitive total (never raises on a too-big object), while
        a MISSING cavity (closed door, non-container) is a hard
        ``PrimitiveResolutionError`` because there is no target at all.

        Raises:
            PrimitiveResolutionError: ``container`` has no measured interior
                cavity (closed/non-openable, or not an enclosing asset).
        """
        cavity = (
            container.interior_cavity()
            if hasattr(container, "interior_cavity")
            else None
        )
        if cavity is None:
            raise PrimitiveResolutionError(
                f"{type(container).__name__} has no measured interior cavity; "
                "is it open/openable? (place_inside needs an enclosed free "
                "volume — open the door/lid first, e.g. set_state(1.0), or use "
                "place_on for a non-container surface.)"
            )
        center = np.asarray(cavity["center"], dtype=float)
        cav_half = np.asarray(cavity["half_extents"], dtype=float)

        # Self footprint half-extents (XY radius on x/y, height-half on z).
        self_half = np.array([
            self.footprint_radius,
            self.footprint_radius,
            self.footprint_radius_z,
        ])
        margin = cav_half - self_half  # >=0 on every axis ⇒ fits
        fits = bool(np.all(margin >= 0.0))

        # Seat on the cavity FLOOR (place_on philosophy: seat, don't drop).
        # Placing at the VOLUME center left the prop mid-air at cavity
        # mid-height — it fell ~half the cavity, bounced, and slid out the
        # open mouth (live A2: plate placed at cavity y=+0.075 settled at
        # y=-0.136, resting ON THE OPEN DOOR while centroid-is_inside still
        # passed). Same seat arithmetic as place_on: floor + seat offset +
        # the house drop clearance.
        floor_z = float(center[2]) - float(cav_half[2])
        _drop_clearance = 0.005
        target = np.array([
            float(center[0]), float(center[1]),
            floor_z + float(self._seat_offset_z()) + _drop_clearance,
        ])
        self.set_pose(position=target)
        # Record the seated pose as the creep baseline (same reason as place_on /
        # place_beside): a prop moved into a cavity from an earlier place_on /
        # scatter seat would otherwise keep its STALE _placed_xy, read a large
        # false displacement, and be re-sampled out of the container by the
        # settle-aware recovery. We record _placed_xy/_placed_quat (so drift is
        # measured from the cavity center) but DELIBERATELY leave _support_surface
        # unchanged — the recovery's surface-top-Z resolution is a flat-surface
        # regime, not a cavity one, so a contained prop must not be re-seated as if
        # on a table top. Strictly safer: it can only REDUCE spurious re-sampling.
        self._placed_xy = (float(center[0]), float(center[1]))
        self._placed_quat = tuple(
            float(v) for v in np.asarray(self.body.get_quaternion(), float)
        )
        steps = self.settle_until_static() if settle else 0
        final = self.body.get_position()
        tag = "place_inside" if fits else "place_inside] FIT_FAIL"
        _phys_log(
            f"[physics][{tag} {type(self).__name__} in={type(container).__name__} "
            f"cavity_center=[{center[0]:+.3f},{center[1]:+.3f},{center[2]:+.3f}] "
            f"cavity_half=[{cav_half[0]:.3f},{cav_half[1]:.3f},{cav_half[2]:.3f}] "
            f"self_half=[{self_half[0]:.3f},{self_half[1]:.3f},{self_half[2]:.3f}] "
            f"fit_margin=[{margin[0]:+.3f},{margin[1]:+.3f},{margin[2]:+.3f}] fits={fits} "
            f"final=[{final[0]:+.3f},{final[1]:+.3f},{final[2]:+.3f}] settle_steps={steps}"
        )

    @measured_predicate(category="relation")
    def is_inside(self, container, *, tol: float = 0.0) -> bool:
        """True iff this prop's MEASURED EXTENT lies within ``container``'s
        measured interior cavity OBB (center ± half_extents, expanded by
        ``tol``) — the containment PREDICATE authored ``_success()`` bodies
        call (#367, 2026-06-18; extent-aware since 2026-07-02).

        Returns False (never raises) when the container exposes no measured
        cavity, so a closed/non-container reads as "nothing is inside it"
        rather than crashing a success check.
        """
        cavity = (
            container.interior_cavity()
            if hasattr(container, "interior_cavity")
            else None
        )
        if cavity is None:
            return False
        center = np.asarray(cavity["center"], dtype=float)
        half = np.asarray(cavity["half_extents"], dtype=float) + tol
        pos = np.asarray(self.body.get_position(), dtype=float)
        # Containment is EXTENT-in-region horizontally, centroid vertically.
        # The old pure-centroid test passed a plate whose center sat AT the
        # cavity boundary with half its body hanging out the open door (live
        # A2, |dy|=0.211 vs half_y=0.215) — horizontal spill-out through the
        # mouth/walls is exactly what "not inside" means, so the XY check
        # requires the circle-conservative footprint to fit around the
        # position. The z axis stays centroid: an apple seated in an open-top
        # bin legitimately pokes above the measured cavity top (live #464,
        # +1.2 cm), and a closed shell physically bounds z anyway.
        r = float(getattr(self, "footprint_radius", 0.0) or 0.0)
        d = np.abs(pos - center)
        return bool(d[0] + r <= half[0] and d[1] + r <= half[1]
                    and d[2] <= half[2])

    @measured_predicate(category="relation")
    def is_above(self, other, *, tol: float = 0.0) -> bool:
        """True iff this prop is vertically ABOVE ``other`` — its center is
        higher AND their XY footprints overlap — WITHOUT requiring resting
        contact (#393). Distinct from ``is_on`` (which requires contact at the
        stacking increment): ``is_above`` answers the looser "is it overhead".
        Measured from positions + footprint radii; works for any asset.
        """
        sp = np.asarray(self.body.get_position(), dtype=float)
        op = np.asarray(other.body.get_position(), dtype=float)
        if not (sp[2] - op[2] > tol):
            return False
        reach = (getattr(self, "footprint_radius", 0.02)
                 + getattr(other, "footprint_radius", 0.02))
        return bool(float(np.linalg.norm(sp[:2] - op[:2])) <= reach)

    @measured_predicate(category="relation")
    def is_under(self, other, *, tol: float = 0.0) -> bool:
        """True iff this prop is vertically UNDER ``other`` (mirror of
        ``is_above``) (#393)."""
        return bool(other.is_above(self, tol=tol)) if hasattr(other, "is_above") else False

    @measured_predicate(category="relation")
    def is_near(self, other, *, dist: Optional[float] = None) -> bool:
        """True iff this prop is within ``dist`` (3D centre distance) of
        ``other`` (#393). Default ``dist`` = 2× the sum of footprint radii —
        derived from MEASURED footprints, never a hardcoded literal."""
        sp = np.asarray(self.body.get_position(), dtype=float)
        op = np.asarray(other.body.get_position(), dtype=float)
        if dist is None:
            dist = 2.0 * (getattr(self, "footprint_radius", 0.02)
                          + getattr(other, "footprint_radius", 0.02))
        return bool(float(np.linalg.norm(sp - op)) <= dist)

    # MOVED from KinematicProp (2026-07-02): resting orientations describe
    # ANY placeable prop — unseen-asset wrappers (ModularArticulateObject =
    # PlacementMixin + CollidableProp) never inherited it, silently blinding
    # the tilt audit for exactly the machine-written assets.
    @property
    def stable_orientations(self) -> list:
        """Body-frame resting proposals from native compiled geometry.

        Explicit body-frame registrations win. Before compilation, an explicit
        mesh_path must itself be body-frame geometry; otherwise use identity.
        Physical settling remains the verifier of every proposed orientation.
        """
        from roboeval.utils.stable_poses import (
            IDENTITY_ORIENTATION, compute_stable_orientations,
            compute_body_stable_orientations,
        )
        dims = getattr(self, "_ASSET_DIMENSIONS", None) or {}
        if dims.get("stable_orientations"):
            return list(dims["stable_orientations"])
        try:
            physics, body = self._mojo.physics, self.body
        except AttributeError:
            physics = body = None
        if physics is not None and body is not None:
            return compute_body_stable_orientations(physics, body)
        if dims.get("mesh_path"):
            return compute_stable_orientations(dims["mesh_path"])
        return [dict(IDENTITY_ORIENTATION)]

    @measured_predicate(category="analysis")
    def tilt_from_rest_deg(self) -> float:
        """Angle (degrees) between this prop's settled UP direction and the
        nearest measured stable orientation's UP direction — yaw-invariant
        (rotation about world Z is free on a horizontal support, so full
        quaternion distance would false-flag every yawed-but-flat pose).

        Measured chain: live body quaternion (MuJoCo) vs the asset's
        ``stable_orientations`` (trimesh stable poses / registry-declared).
        Returns 0.0 when no stable orientations are known (fail-open — an
        asset without a measured rest set cannot be tilt-audited)."""
        try:
            stables = list(self.stable_orientations or [])
        except Exception:
            stables = []
        # MEASURED rest promotion (2026-07-02): quats recorded when this prop
        # GENUINELY settled on a fixture (static + supported after a real
        # settle) are empirical stable orientations — strictly better ground
        # truth than trimesh estimates, which carry a mesh-vs-collision offset
        # (a cracker box physically FLAT on the table read 2.3° "tilt", and
        # that systematic error pushed a banana genuinely at rest on it to
        # 8.07° vs the 8° gate). Probe-verified promotion, same pattern as the
        # predicate learning loop (#402).
        stables += list(getattr(self, "_measured_rest_quats", ()) or ())
        if not stables:
            return 0.0
        from scipy.spatial.transform import Rotation as _R

        def _up_in_body(quat_wxyz) -> np.ndarray:
            w, x, y, z = [float(v) for v in quat_wxyz]
            # World up expressed in the BODY frame: R^T @ z_hat.
            return _R.from_quat([x, y, z, w]).inv().apply([0.0, 0.0, 1.0])

        u_now = _up_in_body(self.body.get_quaternion())
        best = 180.0
        for entry in stables:
            q = entry.get("quat") if isinstance(entry, dict) else entry
            if q is None or len(q) != 4:
                continue
            u_ref = _up_in_body(q)
            cosang = float(np.clip(np.dot(u_now, u_ref), -1.0, 1.0))
            best = min(best, float(np.degrees(np.arccos(cosang))))
        return best

    def _record_rest_orientation(self) -> None:
        """Promote the CURRENT quat into ``_measured_rest_quats`` when this
        prop is at genuine rest ON A FIXTURE — measured facts only:

          - its recorded ``_support_surface`` is world-rooted (NO root
            freejoint: table/counter/stove/tray-on-fixture — never another
            movable prop, so a prop can't self-certify a pose by leaning on
            a sibling),
          - it is static and in contact with that support.

        The tilt fact is deliberately NOT required (it is what this record
        CORRECTS — trimesh stable-pose estimates carry a mesh-vs-collision
        offset). Deduped by quaternion proximity, capped small.
        """
        try:
            support = getattr(self, "_support_surface", None)
            if support is None:
                return
            s_body = getattr(support, "body", None)
            if getattr(getattr(s_body, "mjcf", None), "freejoint", None) is not None:
                return
            if not self.is_static() or not self.is_colliding(support):
                return
            q = np.asarray(self.body.get_quaternion(), float)
            recorded = list(getattr(self, "_measured_rest_quats", ()) or ())
            for r in recorded:
                if abs(float(np.dot(q, np.asarray(r, float)))) > 0.99985:
                    return  # within ~2° — already known
            if len(recorded) >= 8:
                return  # ponytail: cap; LRU eviction if a real asset needs it
            recorded.append(tuple(float(v) for v in q))
            self._measured_rest_quats = recorded
        except Exception:
            pass

    @measured_predicate(category="analysis")
    def is_stably_settled(self, *, tilt_tol_deg: float = 8.0,
                          atol_vel: float = 1.0e-3) -> bool:
        """True iff this prop is at PHYSICAL REST in a STABLE pose — the
        general grounding any authored predicate/goal audit can call:

          1. STATIC — full 6-DoF freejoint velocity ≈ 0 (a prop pivoting
             about a resting edge is NOT settled even if its origin is).
          2. STABLE ORIENTATION — within ``tilt_tol_deg`` of the nearest
             measured stable orientation (SAGE's 8° rotation-drift
             convention); skipped when the asset has no measured rest set.
          3. SUPPORTED — in contact with its RECORDED intended support
             (``_support_surface``, set by place_on/stack_on/scatter_on/
             place_inside — whatever fixture the placement chose: table,
             counter, tray, another prop); skipped when none was recorded.

        Framework-neutral by construction: freejoint qvel + contact pairs +
        measured stable orientations — no asset names, no fixture literals."""
        if not self.is_static(atol_pos=atol_vel):
            return False
        if self.tilt_from_rest_deg() > tilt_tol_deg:
            return False
        support = getattr(self, "_support_surface", None)
        if support is not None:
            try:
                if not self.is_colliding(support):
                    return False
            except Exception:
                pass  # support handle unusable → skip, never crash a check
        return True

    def stack_on(self, below, *, gap: str = "touching", settle: bool = True) -> None:
        """Stack this prop on top of ``below``.

        ``below`` is EITHER a single prop (centred stack — same XY as ``below``)
        OR a list/tuple of props (a SADDLE/NESTED stack — seat at the centroid of
        the supports' XY, resting on the highest support's top). The multi-support
        form is the measured primitive for a PYRAMID's upper tiers (a cube
        straddling the groove between two lower cubes) — use
        ``upper.stack_on([lower_a, lower_b])`` instead of hand-computing the
        midpoint, which over/under-shoots and interpenetrates a neighbour.

        Key formula (GEO-01, zero-clearance): target_z = ref_top + self seat +
        gap_extra, where ref = the tallest support and gap_extra =
        _resolve_gap(gap, ref) - (self.footprint_radius + ref.footprint_radius).
        For a single support this is byte-identical to the prior behaviour.
        """
        supports = list(below) if isinstance(below, (list, tuple)) else [below]
        if not supports:
            raise PrimitiveResolutionError("stack_on: no support prop(s) given")

        def _top_z(p) -> float:
            # MEASURED current top (world AABB max-z), not origin + canonical
            # half-height: footprint_radius_z memoizes the SPAWN orientation,
            # so a support re-seated lying reads its upright half-height and
            # seats the top ~8 cm in the air (live YCB escalated stack — the
            # banana floated above the lying box and the gates refused).
            try:
                from roboeval.utils.support import _world_aabb
                ab = _world_aabb(p)
                if ab is not None:
                    return float(ab[1][2])
            except Exception:
                pass
            return float(p.body.get_position()[2]) + float(getattr(p, "footprint_radius_z", 0.0) or 0.0)

        # Seat on the HIGHEST support; centre over the supports' XY centroid (=
        # the single support's XY when len==1, so single-support is unchanged).
        ref = max(supports, key=_top_z)
        ref_pos = ref.body.get_position()
        cx = float(np.mean([float(p.body.get_position()[0]) for p in supports]))
        cy = float(np.mean([float(p.body.get_position()[1]) for p in supports]))
        gap_dist = self._resolve_gap(gap, ref) - (self.footprint_radius + ref.footprint_radius)
        # self term is the origin→bottom seat offset (= footprint_radius_z for a
        # centered origin; correct for off-center origins). ref term stays the
        # half-height (origin→top) as before.
        # DROP CLEARANCE (2026-07-02): bbox-derived seat arithmetic carries a
        # few mm of error for scanned/nonconvex meshes; a negative error means
        # spawning INTERPENETRATED, and mesh-mesh penetration repulsion
        # launches the support (live: banana seated 5 mm inside the cracker
        # box ejected it off the table). Place slightly ABOVE and let settle
        # close the gap — the drop-test convention (SAGE/robocasa); a few mm
        # of fall settles in a handful of steps for any asset.
        _drop_clearance = 0.005
        target_z = (_top_z(ref) + self._seat_offset_z()
                    + gap_dist + _drop_clearance)
        target_pos = np.array([cx, cy, target_z])
        # #418 — record the support + intended XY so the env-level settle-aware
        # recovery can re-stack this prop toward the support if the whole-scene
        # settle ejects it. Mirrors place_on. Measured, no asset identity.
        self._support_surface = ref
        self._placed_xy = (cx, cy)
        self.set_pose(position=target_pos)
        # B1 (2026-06-24) — seated orientation for the topple-detection recovery.
        self._placed_quat = tuple(float(v) for v in np.asarray(self.body.get_quaternion(), float))
        steps = self.settle_until_static() if settle else 0
        # STABILITY CONFIRMATION (SAGE two-stage, 2026-07-02): dropping the top
        # can destabilize the SUPPORTS (the live YCB case: the box tipped when
        # the banana landed). After settle, audit top + supports via the
        # measured is_stably_settled (static + tilt-vs-stable-rest + resting on
        # the recorded support); on failure, restore each support to its placed
        # pose, re-seat the top at the target, and settle again — bounded.
        if settle:
            def _unstable_set():
                try:
                    return [p for p in [self] + supports
                            if hasattr(p, "is_stably_settled")
                            and not p.is_stably_settled()]
                except Exception:
                    return []

            for _attempt in range(3):
                unstable = _unstable_set()
                if not unstable:
                    break
                _phys_log(
                    f"[physics][stack_on][restabilize] attempt={_attempt + 1} "
                    f"unstable={[type(p).__name__ for p in unstable]}"
                )
                for p in supports:
                    pq = getattr(p, "_placed_quat", None)
                    pxy = getattr(p, "_placed_xy", None)
                    if pxy is not None:
                        pz = float(p.body.get_position()[2])
                        p.set_pose(
                            position=np.array([pxy[0], pxy[1], pz]),
                            quat=np.asarray(pq, float) if pq is not None else None,
                        )
                self.set_pose(position=target_pos,
                              quat=np.asarray(self._placed_quat, float))
                # Supports FIRST, self LAST: every settle steps the shared
                # physics, so whoever settles last is the only prop whose
                # zero-velocity rest state (chatter adoption) survives to the
                # audit — settling the box AFTER the banana re-excited the
                # banana's rocking every round (live YCB EXHAUSTED loop).
                for p in supports:
                    if hasattr(p, "settle_until_static"):
                        steps += int(p.settle_until_static() or 0)
                steps += self.settle_until_static()
            else:
                # ESCALATE once: re-seating at the SAME spot cannot fix a
                # doomed placement (base next to a rim/edge tips every time
                # the top lands). Move the base to its support fixture's
                # CENTER — the measured safest region, maximally far from
                # edges — re-stack, settle. Fixture-general: uses the base's
                # RECORDED support, whatever it is. ponytail: center is one
                # deterministic fresh sample; a full candidate loop over
                # sampled positions is the upgrade path if center collides.
                base_support = getattr(ref, "_support_surface", None)
                if _unstable_set() and base_support is not None:
                    _phys_log(
                        "[physics][stack_on][restabilize] ESCALATE: re-seating "
                        f"{type(ref).__name__} at {type(base_support).__name__} center"
                    )
                    try:
                        # Seat the base at the support's center in its
                        # most-probable MEASURED stable orientation (place_on
                        # quat= — its default identity would silently undo
                        # any reset; identity is often NOT a stable pose for
                        # a scanned mesh).
                        _rest = []
                        try:
                            _rest = ref.stable_orientations or []
                        except Exception:
                            _rest = []
                        _rq = (_rest[0].get("quat")
                               if _rest and isinstance(_rest[0], dict)
                               else (_rest[0] if _rest else None))
                        # Escalation target: a FREE pose — center is often
                        # exactly under the parked gripper (live YCB: the
                        # banana ended 3cm inside the Panda hand at 'table
                        # center'). Sample via the env's collision-aware
                        # sampler seeded with the robot's occupancy; center
                        # only as the env-less fallback.
                        _esc_pos = None
                        _envh = getattr(self, "_env", None) or getattr(ref, "_env", None)
                        if _envh is not None and hasattr(_envh, "sample_placement_poses"):
                            try:
                                _occ = list(_envh._robot_occupancy_circles(base_support))
                                _esc_pos = _envh.sample_placement_poses(
                                    base_support, [ref], occupied=_occ or None,
                                    rng=getattr(_envh, "np_random", None),
                                )[0]
                            except Exception:
                                _esc_pos = None
                        ref.place_on(base_support, settle=True, quat=_rq,
                                     position=_esc_pos)
                        rp = ref.body.get_position()
                        # Re-derive the seat arithmetic in the base's NEW
                        # orientation — footprint half-height and gap both
                        # change when the base re-seats lying vs upright
                        # (stale values seated the top 6 cm high; it slid off).
                        _fresh_gap = (self._resolve_gap(gap, ref)
                                      - (self.footprint_radius
                                         + ref.footprint_radius))
                        target_pos = np.array([
                            float(rp[0]), float(rp[1]),
                            _top_z(ref) + self._seat_offset_z()
                            + _fresh_gap + _drop_clearance,
                        ])
                        self._placed_xy = (float(rp[0]), float(rp[1]))
                        self.set_pose(position=target_pos,
                                      quat=np.asarray(self._placed_quat, float))
                        # Supports first, self last — see the restabilize loop.
                        for p in supports:
                            if hasattr(p, "settle_until_static"):
                                steps += int(p.settle_until_static() or 0)
                        steps += self.settle_until_static()
                    except Exception as exc:
                        _phys_log(
                            f"[physics][stack_on][restabilize] escalation "
                            f"failed ({type(exc).__name__}: {exc})"
                        )
            # FINAL ACT — simultaneous rest adoption: sequential settles step
            # the shared physics and re-excite whichever chatterer was zeroed
            # last (see quiesce_rest_state). Runs after every settle path,
            # converged or not; a truly static stack is a no-op.
            try:
                from roboeval.utils.support import quiesce_rest_state
                quiesce_rest_state([self] + supports, self._mojo.physics)
            except Exception:
                pass
            if _unstable_set():
                _phys_log(
                    "[physics][stack_on][restabilize] EXHAUSTED — stack "
                    "remains unstable; goal audit will flag it"
                )
        final = self.body.get_position()
        _phys_log(
            f"[physics][stack_on] {type(self).__name__} "
            f"supports={[type(p).__name__ for p in supports]} gap={gap} "
            f"target=[{target_pos[0]:+.3f},{target_pos[1]:+.3f},{target_pos[2]:+.3f}] "
            f"final=[{final[0]:+.3f},{final[1]:+.3f},{final[2]:+.3f}] "
            f"dz={final[2]-target_pos[2]:+.4f} settle_steps={steps}"
        )

    def place_beside(
        self,
        reference,
        direction,
        *,
        gap: str = "touching",
        settle: bool = True,
        inherit_quat: bool = False,
        region: tuple | None = None,
    ) -> None:
        """Place this prop beside 'reference' along 'direction' (world or robot-frame token).

        If direction is a string token, resolves via self._env._resolve_direction().
        If direction is a raw np.ndarray, uses it directly (allows test usage without env).
        Raises PrimitiveResolutionError when self._env is None and a string direction is requested.

        Optional, back-compatible kwargs (GAP #357, robocasa placement-sampler pattern):
          inherit_quat: when True, this prop's quaternion is set to the reference's
            CURRENT (post-settle) runtime quaternion, so B inherits A's settled
            orientation. Default False preserves the prior behavior exactly.
          region: ((x_min, x_max), (y_min, y_max)). When provided, the XY target is
            sampled uniformly within that caller-supplied region (via the env RNG when
            available, else numpy) INSTEAD of the directional offset; Z is still taken
            from the reference. When None, the directional behavior is unchanged.
        """
        if isinstance(direction, str):
            if self._env is None and region is None:
                raise PrimitiveResolutionError(
                    f"place_beside direction token '{direction}' requires an env reference; "
                    "pass env=self when constructing the prop inside _initialize_env."
                )
            direction_vec = (
                np.asarray(self._env._resolve_direction(direction))
                if self._env is not None
                else np.zeros(3)
            )
        else:
            direction_vec = np.asarray(direction, dtype=float)
        ref_pos = reference.body.get_position()

        # Seat BESIDE the reference ON THE SAME SURFACE the reference rests on —
        # NOT at the reference's origin Z. The reference's bottom (the surface it
        # sits on) is ``ref_z - reference._seat_offset_z()``; this prop's origin
        # then seats at ``surface_z + self._seat_offset_z()``. For two same-height
        # props (cube beside cube) this EQUALS ref_z (no behavior change); for a
        # TALL reference (a lamp whose origin sits 0.47 m above the table) the old
        # "preserve reference z" floated the beside-prop 0.47 m in the air, where
        # it overlapped the reference and was ejected (never settled). Measured,
        # never declared — uses the same seat offset as place_on/stack_on.
        try:
            ref_seat = float(reference._seat_offset_z())
        except Exception:
            ref_seat = 0.0
        try:
            self_seat = float(self._seat_offset_z())
        except Exception:
            self_seat = 0.0
        # surface_z is ALWAYS defined (fallbacks to ref origin Z when neither
        # prop exposes a seat offset — e.g. a duck-typed test prop).
        surface_z = float(ref_pos[2]) - ref_seat
        seated_z = surface_z + self_seat

        # H1b (2026-06-22) — use the reference's MEASURED footprint AT THE PLACED
        # OBJECT'S Z-BAND for the gap + clamp, not its global footprint_radius. A
        # tall articulated reference's footprint_radius is its arm-span high up
        # (a lamp arm ~0.26 m); an object placed beside it at table level must
        # clear only the reference geometry in its OWN thin z-band (the lamp's
        # small ~0.1 m base). Using the arm-span pushed the object off-surface or
        # into the reference's convex hull → contact ejection on settle. Falls
        # back to footprint_radius when the band can't be measured (offline /
        # duck-typed test prop). Measured, asset-agnostic.
        eff_ref_r = float(getattr(reference, "footprint_radius", 0.0) or 0.0)
        try:
            from roboeval.utils.support import measure_footprint_radius_in_band
            _self_fpr_z = float(getattr(self, "footprint_radius_z", 0.02) or 0.02)
            _band = measure_footprint_radius_in_band(
                reference, surface_z - 1e-3, seated_z + _self_fpr_z,
            )
            if _band is not None and _band < eff_ref_r:
                eff_ref_r = _band
        except Exception:
            pass
        gap_dist = self._resolve_gap(gap, reference, other_radius=eff_ref_r)

        if region is not None:
            # Region-constrained sampling: caller supplies the bounds; the only
            # values consumed are the reference-surface seated Z + the caller-
            # provided box (no hardcoded coordinate literals).
            (x_min, x_max), (y_min, y_max) = region
            rng = getattr(self._env, "np_random", None) or getattr(self._env, "rng", None)
            if rng is None:
                rng = np.random
            sx = float(rng.uniform(x_min, x_max))
            sy = float(rng.uniform(y_min, y_max))
            target_pos = np.array([sx, sy, seated_z])
        else:
            target_pos = ref_pos + direction_vec * gap_dist
            target_pos[2] = seated_z  # seat on the reference's surface, not its origin

        # #414 — KEEP ON THE SUPPORTING SURFACE (measured, pre-settle so it holds
        # even when settle=False and the caller runs its own env-wide settle). If
        # the chosen XY is over the void (no surface near surface_z directly below
        # — e.g. a large gap or a 'behind'-the-edge direction overshot a small
        # table), pull the prop in to just TOUCHING the reference along the SAME
        # direction. Touching the reference is guaranteed supported (the reference
        # rests on that surface), so the prop stays "beside" AND on the surface.
        _support_check = getattr(self, "_xy_over_support", None)
        if (
            isinstance(direction_vec, np.ndarray)
            and float(np.linalg.norm(direction_vec)) > 1e-9
            and callable(_support_check)
            # Only clamp when the REFERENCE itself sits over a real surface — so a
            # scene with no support surface (offline/duck-typed prop, or a
            # deliberately floating reference) never spuriously clamps.
            and _support_check(float(ref_pos[0]), float(ref_pos[1]), float(surface_z))
            and not _support_check(float(target_pos[0]), float(target_pos[1]), float(surface_z))
        ):
            dir_unit = direction_vec / float(np.linalg.norm(direction_vec))
            touch = float(self.footprint_radius) + float(eff_ref_r)
            clamped = np.array([
                float(ref_pos[0]) + float(dir_unit[0]) * touch,
                float(ref_pos[1]) + float(dir_unit[1]) * touch,
                float(seated_z),
            ])
            _phys_log(
                f"[physics][place_beside][clamp] {type(self).__name__} target XY "
                f"[{target_pos[0]:+.3f},{target_pos[1]:+.3f}] was off-surface → "
                f"pulled to touching {type(reference).__name__} at "
                f"[{clamped[0]:+.3f},{clamped[1]:+.3f},{clamped[2]:+.3f}]"
            )
            target_pos = clamped

        if inherit_quat:
            # Inherit the neighbor's RUNTIME settled orientation — never a literal.
            inherited_quat = np.asarray(reference.body.get_quaternion(), dtype=float)
            self.set_pose(position=target_pos, quat=inherited_quat)
        else:
            inherited_quat = None
            self.set_pose(position=target_pos)
        # Record the support surface + seated pose so the env-level settle-aware
        # recovery measures CREEP from THIS placement — not a STALE prior one
        # (the _place_scattered / earlier place_on baseline). Without this, a
        # place_beside'd prop reads a large FALSE displacement (it "moved" from
        # its initial-scatter XY → _settle_displacement > 2×footprint_radius →
        # crept=True) and the recovery re-samples it collision-free, scattering
        # a PRECISE relational arrangement (a spelled word / pyramid / any
        # oriented layout) before it is ever evaluated. Mirrors place_on:702-708
        # and stack_on. Measured anchor, asset-agnostic.
        self._support_surface = getattr(reference, "_support_surface", None)
        self._placed_xy = (float(target_pos[0]), float(target_pos[1]))
        self._placed_quat = tuple(
            float(v) for v in np.asarray(self.body.get_quaternion(), float)
        )
        steps = self.settle_until_static() if settle else 0
        final = self.body.get_position()
        _phys_log(
            f"[physics][place_beside] {type(self).__name__} ref={type(reference).__name__} "
            f"dir={direction if isinstance(direction, str) else tuple(float(c) for c in direction_vec)} "
            f"gap={gap} ref_pos=[{ref_pos[0]:+.3f},{ref_pos[1]:+.3f},{ref_pos[2]:+.3f}] "
            f"target=[{target_pos[0]:+.3f},{target_pos[1]:+.3f},{target_pos[2]:+.3f}] "
            f"final=[{final[0]:+.3f},{final[1]:+.3f},{final[2]:+.3f}] "
            f"inherit_quat={inherit_quat} region={repr(region) if region is not None else 'none'} "
            + (
                f"copied_quat={tuple(round(float(c), 4) for c in inherited_quat)} "
                if inherited_quat is not None
                else ""
            )
            + f"dz={final[2]-target_pos[2]:+.4f} settle_steps={steps}"
        )

    def drop_from(self, height=None, *, surface=None, settle: bool = True) -> None:
        """Lift to drop_height_safe above current XY, then settle.

        If height is None, uses drop_height_safe from asset_dimensions (default 0.04).
        """
        if height is None:
            dims = getattr(self, "_ASSET_DIMENSIONS", None)
            if dims:
                height = dims.get("drop_height_safe", 0.04)
            else:
                height = 0.04
        current_pos = self.body.get_position()
        target_pos = np.array([current_pos[0], current_pos[1], current_pos[2] + height])
        self.set_pose(position=target_pos)
        steps = self.settle_until_static() if settle else 0
        final = self.body.get_position()
        _phys_log(
            f"[physics][drop_from] {type(self).__name__} height={height:.4f} "
            f"target=[{target_pos[0]:+.3f},{target_pos[1]:+.3f},{target_pos[2]:+.3f}] "
            f"final=[{final[0]:+.3f},{final[1]:+.3f},{final[2]:+.3f}] "
            f"dz={final[2]-target_pos[2]:+.4f} settle_steps={steps}"
        )

    def place_at_pose(self, pose_ref, *, settle: bool = True) -> None:
        """Set pose from a PoseRef (from pose_algebra module)."""
        pos = np.asarray(pose_ref.position)
        quat = pose_ref.quaternion
        quat_array = np.array([quat.w, quat.x, quat.y, quat.z])
        self.set_pose(position=pos, quat=quat_array)
        steps = self.settle_until_static() if settle else 0
        final = self.body.get_position()
        _phys_log(
            f"[physics][place_at_pose] {type(self).__name__} "
            f"target=[{pos[0]:+.3f},{pos[1]:+.3f},{pos[2]:+.3f}] "
            f"final=[{final[0]:+.3f},{final[1]:+.3f},{final[2]:+.3f}] "
            f"dz={final[2]-pos[2]:+.4f} settle_steps={steps}"
        )

    # ------------------------------------------------------------------
    # Settle (bounded contact-gated static window). Lifted onto the SHARED
    # PlacementMixin (#379) so BOTH KinematicProp and ModularArticulateObject
    # inherit ONE body; the articulate fixture override delegates here via
    # super() for a contactless base. KinematicProp resolves this via MRO
    # (PlacementMixin precedes Prop), so its behavior is byte-identical.
    # ------------------------------------------------------------------
    def settle_until_static(
        self,
        max_steps: int = None,
        atol: float = 1e-3,
        *,
        past_n: int = None,
        strict: bool = None,
    ) -> int:
        """Step physics until this prop is static OR max_steps reached.

        Wave 35.4 (2026-06-07) — closes silent-on-failure class + adds
        past-N-frames rolling stability detector. Defaults preserve
        pre-Wave-35.4 behavior (past_n=3, strict=False); env vars and
        per-call kwargs let callers tighten.

        Args:
            max_steps: cap on physics steps. ``None`` → ``settle_steps_estimate``.
            atol: per-frame velocity tolerance for ``is_static``.
            past_n: declare static only when the LAST ``past_n`` consecutive
                ``is_static`` checks all returned True. ``None`` defaults to
                env var ``ROBOEVAL_SETTLE_PAST_N`` (or 3 for back-compat).
                ``past_n=1`` is single-frame check; ``past_n>=5`` catches
                slow gravitational drift / oscillation around zero qvel
                (SAGE-style stability detector).
            strict: when True, raise ``SettleNonConvergent`` on
                ``max_steps`` exhaustion instead of silently returning
                ``max_steps``. ``None`` defaults to env var
                ``ROBOEVAL_SETTLE_STRICT`` (or False for back-compat).
                Set True at snapshot-capture sites + dev iteration; keep
                False at corpus-task runtime for graceful degradation.

        Returns:
            Number of physics steps taken (≤ ``max_steps``).

        Raises:
            SettleNonConvergent: when ``strict=True`` and convergence
                fails within ``max_steps``. Carries diagnostic info
                (final qvel, last past_n is_static window) for G4/G5
                telemetry routing.
        """
        # T3a (2026-06-10) — defaults consolidated into settle_policy
        # (single source of truth across env-level + prop-level + all
        # snapshot/probe sites).
        from roboeval.utils import settle_policy
        if max_steps is None:
            max_steps = self.settle_steps_estimate
        if past_n is None:
            past_n = settle_policy.runtime_past_n()
        past_n = max(1, min(past_n, max_steps))
        if strict is None:
            strict = settle_policy.default_strict()

        # H1b (2026-06-22) — PIN articulated fixtures during this prop's settle,
        # exactly as the env-level settle_environment does (#409). Without this, a
        # small object settling BESIDE a tall freejoint reference (a desk lamp)
        # steps physics with the lamp UNPINNED → solver noise / contact launches
        # the lamp (observed: lamp origin shot to z=2.65, cube ejected to floor).
        # Measured + framework-agnostic: discovered via the env's fixture contract,
        # never by asset name. Excludes self (a prop settling itself is not its own
        # fixture). No-op when no env / no fixtures (offline duck-typed props).
        _fixtures = []
        _env = getattr(self, "_env", None)
        if _env is not None and hasattr(_env, "_get_articulated_fixtures"):
            try:
                _fixtures = [fx for fx in _env._get_articulated_fixtures() if fx is not self]
            except Exception:
                _fixtures = []

        def _pin_fx(fx):
            (getattr(fx, "_pin_fixture", None) or getattr(fx, "_pin_base", lambda: None))()

        for fx in _fixtures:
            try:
                fx._capture_fixture_pose()
                _pin_fx(fx)
            except Exception:
                pass

        def _has_contact() -> bool:
            # A body with a gravity DOF and ZERO contacts is in free fall, and
            # free fall from rest is SLOW: |v| after 3 frames is ~0.06 m/s,
            # under the static atol — the velocity window read the first 3
            # frames of a drop as 'settled' and froze the banana 4 mm above
            # the box (live YCB goal). Contact is the measured discriminator.
            try:
                from roboeval.utils.support import _geom_ids
                _phys = self._mojo.physics
                gids = _geom_ids(self, _phys)
                d = _phys.data
                return any(
                    int(d.contact[k].geom1) in gids
                    or int(d.contact[k].geom2) in gids
                    for k in range(int(d.ncon))
                )
            except Exception:
                return True  # unreadable physics: keep velocity-only gate

        _root_fj = getattr(
            getattr(getattr(self, "body", None), "mjcf", None),
            "freejoint", None,
        )  # getattr chain: duck-typed test stubs have no .body

        # Rolling window — only declare static when ALL past_n frames are True.
        # Replaces the previous "3-step floor + single-frame early-exit" pattern.
        window: list[bool] = []
        pose_window: list[np.ndarray] = []
        for i in range(max_steps):
            self._mojo.physics.step()
            for fx in _fixtures:
                try:
                    _pin_fx(fx)
                except Exception:
                    pass
            static_now = bool(self.is_static(atol_pos=atol)) and (
                _root_fj is None or _has_contact()
            )
            window.append(static_now)
            try:
                pose_window.append(np.asarray(self.body.get_position(), float))
            except Exception:
                pass  # duck-typed test stubs without .body — chatter path off
            if len(window) > past_n:
                window.pop(0)
                if len(pose_window) > past_n:
                    pose_window.pop(0)
            if len(window) >= past_n and all(window):
                return i + 1

        # CONTACT-CHATTER FIXED-POINT (2026-07-02, SAGE convention: adopted
        # settled poses are ZERO-VELOCITY fixed points). Nonconvex mesh-mesh
        # contacts (scanned assets) can vibrate in place indefinitely — pose
        # stationary to sub-mm while qvel jitters at tens of units — so the
        # velocity gate never converges even though the POSE has. When the
        # pose window is stationary, hard-zero the root freejoint velocity
        # and declare converged: the recorded scene is then a true rest state
        # instead of a snapshot of chatter.
        if len(pose_window) >= min(past_n, 2):
            drift = float(max(
                np.linalg.norm(p - pose_window[0]) for p in pose_window
            ))
            if drift < 2.0e-3:
                # Chatter is a CONTACT phenomenon — a contactless stationary
                # window is early free fall, never a rest state to adopt.
                fj = getattr(self.body.mjcf, "freejoint", None)
                if fj is not None and _has_contact():
                    try:
                        self._mojo.physics.bind(fj).qvel[:] = 0.0
                        self._mojo.physics.forward()
                        _phys_log(
                            f"[physics][settle] {type(self).__name__} "
                            f"pose-stationary chatter (drift={drift:.2g} m) — "
                            f"zeroed root qvel, adopting rest state"
                        )
                        return max_steps
                    except Exception:
                        pass

        # max_steps exhausted without past_n consecutive stable frames.
        final_qvel = (
            tuple(float(v) for v in self.get_velocities()[:3]) if self.kinematic else ()
        )
        if strict:
            raise SettleNonConvergent(
                prop_name=type(self).__name__,
                max_steps=max_steps,
                past_n=past_n,
                final_qvel=final_qvel,
                last_window=tuple(window),
                # Single-prop scope: one diagnostic entry for this prop so the
                # env-level and prop-level payloads share the same shape (G2a).
                prop_diagnostics=(_prop_diagnostic(self, window[-1] if window else False),),
            )
        return max_steps


class CollidableProp(Prop, ABC):
    """Collidable prop."""

    _CACHE_COLLIDERS = True


class KinematicProp(PlacementMixin, Prop, ABC):
    """Kinematic collidable prop."""

    _KINEMATIC = True
    _CACHE_COLLIDERS = True

    # Subclasses may override to provide formula-derived asset dimensions
    # (footprint_radius, footprint_radius_z, base_z, settle_steps_estimate, drop_height_safe).
    # When None, properties fall back to live bbox measurements.
    _ASSET_DIMENSIONS: dict | None = None

    def _parse_kwargs(self, kwargs: dict):
        """Pull the optional env back-reference for direction/gap resolution (Phase 31.5 D6 Option 2).

        If env is passed, primitive methods like place_beside, stack_on can resolve direction
        tokens ('+x', 'forward', ...) via self._env._resolve_direction(...). If env is None
        (existing task files that don't pass it), primitive methods raise PrimitiveResolutionError.
        """
        self._env = kwargs.pop("env", None)
        super()._parse_kwargs(kwargs)

    # ------------------------------------------------------------------
    # Properties (Phase 31.5 Plan 05)
    # ------------------------------------------------------------------

    def _forward_consistent_aabb(self) -> tuple[np.ndarray, np.ndarray]:
        """(min, max) world AABB, forward-consistent (#378 rationale, G4).

        The bbox is only valid once forward kinematics have propagated the
        latest qpos into ``geom_xpos``. The intrinsic footprint properties are
        evaluated to BUILD placement targets (e.g. ``place_on``'s target Z) —
        i.e. BEFORE any settle/step — so a bare ``bbox.update()`` read the prop
        from a STALE kinematics tree (default spawn spread), yielding absurd
        values (a ~4cm apple measuring footprint_radius_z=0.56). Forcing
        ``physics.forward()`` first makes the measurement deterministic
        regardless of WHEN in the lifecycle it is called. Mirrors
        ModularArticulateObject._world_aabb.
        """
        try:
            self._mojo.physics.forward()
        except Exception:
            pass
        self.bbox.update()
        bb_max = np.array(self.bbox.max).reshape(-1, 3).max(axis=0)
        bb_min = np.array(self.bbox.min).reshape(-1, 3).min(axis=0)
        return bb_min, bb_max

    def _measured_footprint(self) -> np.ndarray:
        """Canonical intrinsic extents ``(dx, dy, dz)`` from the forward-
        consistent bbox, memoized on first access (G4).

        Footprint dimensions are an INTRINSIC, canonical property — a prop's
        size for placement arithmetic does not change with world pose. The
        first access happens at the canonical spawn pose; measure there and
        cache so re-placement during a goal reset reuses the same footprint
        instead of re-reading a pose-drifted bbox. Mirrors
        ModularArticulateObject._measured_extents' ``_extents_cache`` rationale.
        ``_measured_surface_z`` stays LIVE (it tracks the current world top).
        """
        cached = getattr(self, "_fp_cache", None)
        if cached is not None:
            return cached
        bb_min, bb_max = self._forward_consistent_aabb()
        extents = bb_max - bb_min
        self._fp_cache = extents
        return extents

    @property
    def footprint_radius(self) -> float:
        """Asset-dimensions-derived circumscribed-circle radius on XY footprint.

        Resolution priority (most authoritative first):
          1. explicit ``footprint_radius`` key
          2. derived from ``half_extents[0:2]`` (Pillar A: same calibration
             source as ``surface_z``/``rest_z``)
          3. live bbox fallback
        """
        if self._ASSET_DIMENSIONS and "footprint_radius" in self._ASSET_DIMENSIONS:
            return self._ASSET_DIMENSIONS["footprint_radius"]
        if self._ASSET_DIMENSIONS and "half_extents" in self._ASSET_DIMENSIONS:
            he = self._ASSET_DIMENSIONS["half_extents"]
            return float(max(he[0], he[1]))
        # Forward-consistent + memoized bbox fallback (G4) — see
        # _measured_footprint. A bare bbox.update() here read a stale
        # kinematics tree before placement, producing absurd footprints.
        extents = self._measured_footprint()
        return float(max(extents[0], extents[1]) / 2.0)

    @property
    def footprint_radius_z(self) -> float:
        """Vertical half-height for stacking arithmetic.

        Resolution priority (most authoritative first):
          1. explicit ``footprint_radius_z`` key
          2. derived from ``half_extents[2]`` (Pillar A: same calibration
             source as ``surface_z``/``rest_z``)
          3. live bbox fallback

        Empirical motivation (V33, 2026-05-15): the bbox fallback returned
        ~0.50 for ColoredCube placed at z=0.97 because BodyBoundingBox.update
        reads geom.xpos / geom.xmat across the body including any sub-elements;
        the resulting span doesn't reflect the calibrated half-extent (0.02).
        Falling through ``half_extents`` removes the bbox-stale-read failure
        mode whenever calibration is present.
        """
        if self._ASSET_DIMENSIONS and "footprint_radius_z" in self._ASSET_DIMENSIONS:
            return self._ASSET_DIMENSIONS["footprint_radius_z"]
        if self._ASSET_DIMENSIONS and "half_extents" in self._ASSET_DIMENSIONS:
            return float(self._ASSET_DIMENSIONS["half_extents"][2])
        # Forward-consistent + memoized bbox fallback (G4) — kills the stale
        # ~0.56 read for a 4cm apple measured before kinematics were current.
        return float(self._measured_footprint()[2] / 2.0)

    def _measured_surface_z(self, semantic: str) -> float:
        """Measured surface-Z fallback for the UNCALIBRATED path (Pillar A).

        Replaces the legacy ``0.95`` standard-table literal. When an asset
        has no ``base_z`` calibration the height is *measured*, never a
        table-specific constant — so swapping the table for a counter/shelf
        stays correct.

        Resolution chain (mirrors ``place_on``'s ``_resolve_surface_top_z``
        and ``footprint_radius``'s bbox fallback):
          1. a ``top_surface`` affordance site Z, if the asset exposes one.
          2. the measured live-AABB top Z (``bbox.update()`` -> max-Z).
          3. RAISE — surface the calibration gap rather than guess 0.95.
        """
        top_site = self.get_affordance("top_surface")
        if top_site is not None:
            return float(top_site[2])
        # Forward-consistent live bbox fallback (G4): force forward so the
        # read reflects current kinematics, but do NOT cache — surface_z
        # tracks the LIVE world top, which is intentionally pose-aware.
        _, bb_max = self._forward_consistent_aabb()
        top_z = float(bb_max[2])
        if np.isfinite(top_z):
            return top_z
        raise PrimitiveResolutionError(
            f"{type(self).__name__}.{semantic}: no 'base_z' calibration, no "
            f"'top_surface' affordance site, and bbox produced no finite "
            f"top-Z. Cannot infer placement height without a table-specific "
            f"literal — calibrate _ASSET_DIMENSIONS['base_z'] or add a "
            f"'top_surface' site."
        )

    @property
    def surface_z(self) -> float:
        """Table-surface z.

        1. ``_ASSET_DIMENSIONS['base_z']`` — calibrated primary (UNCHANGED).
        2. else measured/affordance fallback (no 0.95 literal).
        """
        if self._ASSET_DIMENSIONS and "base_z" in self._ASSET_DIMENSIONS:
            return self._ASSET_DIMENSIONS["base_z"]
        return self._measured_surface_z("surface_z")

    @property
    def settle_steps_estimate(self) -> int:
        """Conservative number of physics.step() calls needed to settle."""
        if self._ASSET_DIMENSIONS:
            return self._ASSET_DIMENSIONS.get("settle_steps_estimate", 50)
        return 50

    @property
    def rest_z(self) -> float:
        """Semantic #2 — Z where I rest when placed on the default table.

        Alias for the existing :pyattr:`surface_z` semantic-#2 reading,
        added in Phase 13 Plan 01 so the KINEMATIC capability contract
        (``gensim/asset_registry/capability_interfaces.py``) can require
        ``rest_z`` by name. The split between *rest_z* (semantic #2 — "where
        I rest") and PLACEABLE_SURFACE classes' *surface_z* (semantic #1 —
        "Z of MY top surface where other props rest") closes the long-
        standing naming ambiguity documented in 13-CONTEXT.md "Semantic
        disambiguation".

        Returns ``_ASSET_DIMENSIONS["base_z"]`` from the per-class
        calibration dict when populated (UNCHANGED primary); else the
        measured/affordance fallback (Pillar A — no 0.95 literal).
        """
        if self._ASSET_DIMENSIONS and "base_z" in self._ASSET_DIMENSIONS:
            return self._ASSET_DIMENSIONS["base_z"]
        return self._measured_surface_z("rest_z")

    @property
    def half_extent(self) -> list[float]:
        """Half-extents ``[x_half, y_half, z_half]`` from calibration or live bbox.

        Added in Phase 13 Plan 01 so the KINEMATIC capability contract can
        require ``half_extent`` by name. Source priority mirrors
        :pyattr:`footprint_radius`:

        1. ``_ASSET_DIMENSIONS["half_extents"]`` when populated (calibrated).
        2. Live bbox fallback via ``self.bbox.update()`` — handles
           multi-geom bodies the same way ``footprint_radius`` does
           (flatten ``bb.max`` / ``bb.min`` then aggregate).
        """
        if self._ASSET_DIMENSIONS and "half_extents" in self._ASSET_DIMENSIONS:
            return list(self._ASSET_DIMENSIONS["half_extents"])
        # Forward-consistent + memoized bbox fallback (G4) — shares the same
        # canonical extents as footprint_radius{,_z}.
        extents = self._measured_footprint()
        return [float(extents[i] / 2.0) for i in range(3)]

