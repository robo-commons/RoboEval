"""Modular class"""
from abc import ABC
from pathlib import Path
from typing import Any, Dict, List, Optional
import re

import numpy as np
from dm_control import mjcf
from mojo.elements import Body, MujocoElement, Joint, Site

from roboeval.const import ASSETS_PATH
from roboeval.envs.props.prop import CollidableProp, PlacementMixin
from roboeval.utils.physics_utils import set_joint_position, get_joint_position


class ModularArticulateObject(PlacementMixin, CollidableProp, ABC):
    '''
    Given an imported XML file, we want to import any articulated object into this modular class.
    The modular class should enable the following
    1. Define the joints after initialization
    2. Have setters and getters to the set the state of the joints
    3. Have options to ennable and disable specified parts based on args
    '''

    @property
    def _model_path(self) -> Path:
        return ASSETS_PATH / self.asset_path

    def _post_init(self):
        # ── positionability contract (#373, 2026-06-18) ───────────────────
        # PartNet / articulated assets attach to worldbody WELDED: their root
        # body carries NO freejoint (only child articulation joints — door
        # hinge, tray slides). mojo's MujocoElement.set_position walks up via
        # _find_freejoint; with none present it falls back to writing the
        # body's *relative* .pos, which does NOT relocate a welded attachment
        # frame → place_on(table) silently left the microwave at world-z 0.0
        # (floor) instead of ~0.945 (table top). This blocked every "place an
        # articulated object on a surface" task (confirmed empirically).
        #
        # Fix (freejoint-add, preferred option): give the ROOT body a freejoint
        # IF absent, exactly the mechanism KinematicProp uses via
        # set_kinematic(True). set_position then writes a world-frame free-joint
        # qpos so place_on actually moves the asset. The freejoint lives only
        # on the root attachment frame; every child articulation joint is left
        # untouched, so the door hinge / slides keep working and the asset
        # still settles under gravity. We deliberately do NOT mark the whole
        # prop kinematic (that would weld it against gravity); a bare freejoint
        # keeps it dynamic + repositionable.
        #
        # ORDER MATTERS: snapshot the ARTICULATION joints BEFORE adding the
        # freejoint, so set_state / get_state / self._joints operate only on
        # the door hinge + slides. A freejoint binds to a size-7 qpos; if it
        # leaked into self._joints, get_joint_position()'s .item() would raise
        # ("can only convert an array of size 1 to a Python scalar").
        self._joints = self.body.joints
        if not self.body.is_kinematic():
            self.body.set_kinematic(True)

    # ── fixture-stability contract (#374, 2026-06-18) ───────────────────────
    # #374 gave the root body a freejoint so place_on can REPOSITION it (world-z
    # 0 → table top). But a freejoint base is DYNAMIC: the tall PartNet mesh
    # (Microwave ~0.62 m, high COM) TIPS OVER under gravity during
    # settle_until_static → a tipped microwave can't host an apple. A real
    # microwave is a FIXTURE: it stays upright where placed; only its door
    # hinge / tray slides move.
    #
    # Reconciliation with #374 (positionable AND non-toppling): we KEEP the
    # freejoint (so set_pose still writes a world-frame qpos and place_on works
    # exactly as before), then HOLD THE BASE STATIC by clamping that freejoint's
    # 7-DOF qpos back to its placed pose and zeroing its 6-DOF qvel/qacc on
    # EVERY physics step. This makes the base gravity-immune at its placed pose
    # — it cannot fall or topple — while every CHILD articulation joint (door
    # hinge, tray slides) occupies its own separate qpos slots and integrates
    # normally, so set_state / get_state are untouched. This is the freejoint
    # analogue of a world weld: positioned, then pinned.
    def _base_freejoint(self):
        """The bound root freejoint (size-7 qpos / size-6 qvel), or None."""
        fj = getattr(self.body.mjcf, "freejoint", None)
        if fj is None:
            return None
        return self._mojo.physics.bind(fj)

    def _pin_base(self):
        """Re-clamp the base freejoint to its captured placed pose and kill its
        velocity/acceleration. Child articulation joints are NOT touched."""
        target = getattr(self, "_fixture_pose", None)
        fj = self._base_freejoint()
        if target is None or fj is None:
            return
        fj.qpos[:7] = target
        fj.qvel *= 0
        fj.qacc *= 0

    def _capture_fixture_pose(self):
        """Snapshot the current base freejoint qpos AND every child articulation
        joint qpos as the held fixture pose (#409 follow-up). The child captures
        let ``_pin_fixture`` hold the ARM rigid too — pinning only the base lets a
        settling neighbour swing the arm into a NaN solver blow-up."""
        fj = self._base_freejoint()
        if fj is not None:
            self._fixture_pose = np.array(fj.qpos[:7]).copy()
        self._fixture_joint_qpos = []
        for j in (getattr(self, "_joints", None) or []):
            try:
                b = self._mojo.physics.bind(j.mjcf)
                self._fixture_joint_qpos.append((j, np.array(b.qpos).copy()))
            except Exception:
                continue

    def _pin_fixture(self):
        """Hold the WHOLE articulation rigid at its captured placed pose — base
        freejoint AND child joints — so a settling neighbour cannot perturb the
        arm into a solver blow-up. Used during env-wide settle of OTHER objects;
        an articulation task still moves the asset via set_state, separately."""
        self._pin_base()
        for j, qpos0 in (getattr(self, "_fixture_joint_qpos", None) or []):
            try:
                b = self._mojo.physics.bind(j.mjcf)
                b.qpos[:] = qpos0
                b.qvel *= 0
                b.qacc *= 0
            except Exception:
                continue

    def settle_until_static(self, max_steps: int = None):
        """Fixture settle: hold the base pinned at its placed pose every step so
        the tall mesh cannot topple, while child joints settle normally.

        Captures the placed pose on entry (the base is wherever set_pose left
        it), then re-pins after each physics step. Returns the step count, like
        the base implementation.
        """
        from roboeval.utils import settle_policy

        if max_steps is None:
            max_steps = self.settle_steps_estimate

        # SUPPORT GATE (2026-07-02): pin-settling is only honest when the base
        # is actually RESTING on something — pinning captures "wherever
        # placement left it", and for a base released in FREE SPACE that
        # freezes it mid-air as a fake rest state (live YCB: the banana held
        # 4 mm above the cracker box, declared static in past_n steps, goal
        # gates refused). A contactless base with a gravity DOF must settle
        # under REAL physics (the PlacementMixin contact-gated window), not
        # by construction. Measured: one mjData contact scan.
        if self._base_freejoint() is not None:
            try:
                from roboeval.utils.support import _geom_ids
                phys = self._mojo.physics
                phys.forward()
                gids = _geom_ids(self, phys)
                d = phys.data
                touching = any(
                    int(d.contact[k].geom1) in gids
                    or int(d.contact[k].geom2) in gids
                    for k in range(int(d.ncon))
                )
            except Exception:
                touching = True  # unreadable physics: keep fixture behaviour
            if not touching:
                # Contactless base with a gravity DOF must settle under REAL
                # physics, not by construction — delegate to the shared
                # contact-gated window lifted onto PlacementMixin (#379). super()
                # resolves it via MRO (PlacementMixin → CollidableProp → Prop).
                return super().settle_until_static(max_steps=max_steps)

        # Pin to wherever placement left the base (post set_pose).
        self._capture_fixture_pose()
        # Re-assert the pin BEFORE stepping so the first integration sees v=0.
        self._pin_base()

        past_n = max(1, min(settle_policy.runtime_past_n(), max_steps))
        window: list[bool] = []
        for i in range(max_steps):
            self._mojo.physics.step()
            # Hold the base at its placed pose; let child joints settle.
            self._pin_base()
            # A pinned base is static by construction; declare static once the
            # rolling window fills (child joints have had time to settle too).
            window.append(True)
            if len(window) > past_n:
                window.pop(0)
            if len(window) >= past_n:
                return i + 1
        return max_steps

    # ── placement contract (#373, 2026-06-17) ──────────────────────────────
    # Articulated objects extend CollidableProp (not KinematicProp), so the
    # footprint geometry the place_* primitives require was absent →
    # AttributeError: 'Microwave' object has no attribute 'footprint_radius'
    # (surfaced by the provider A/B). Derive it from the LIVE MEASURED AABB —
    # Pillar A: measured, never declared. Articulated assets carry no
    # _ASSET_DIMENSIONS calibration, so the runtime bbox is authoritative
    # (same fallback KinematicProp uses when calibration is absent).
    def _world_aabb(self) -> tuple[np.ndarray, np.ndarray]:
        """(min, max) world AABB of this asset, forward-consistent.

        #378 (2026-06-18): a multi-body articulated mesh's ``bbox`` is only
        valid once forward kinematics have propagated the freejoint + child
        joint qpos into ``geom_xpos``. ``footprint_radius_z`` is evaluated to
        BUILD the ``place_on`` target Z — i.e. BEFORE any settle/step — so the
        bbox was read from a STALE kinematics tree (default spawn spread),
        yielding a ~1.87 m phantom height (dz/2 ≈ 0.9) instead of the true
        ~0.62 m (dz/2 ≈ 0.31). The microwave then placed floating at z≈1.85
        and the live cavity measurement (relative to that wrong pose) put the
        apple inside the mesh → contact explosion (empty goal render). Forcing
        ``physics.forward()`` before ``bbox.update()`` makes the measurement
        deterministic regardless of WHEN in the lifecycle it is called.
        """
        try:
            self._mojo.physics.forward()
        except Exception:
            pass
        self.bbox.update()
        bb_max = np.array(self.bbox.max).reshape(-1, 3).max(axis=0)
        bb_min = np.array(self.bbox.min).reshape(-1, 3).min(axis=0)
        return bb_min, bb_max

    def _measured_extents(self) -> np.ndarray:
        # #378: footprint extents are an INTRINSIC, canonical dimension — a
        # rigid appliance's overall size for placement arithmetic does not
        # change with world pose, and for an articulated asset it must be the
        # CLOSED/rest configuration, not whatever transient (door-open,
        # mid-settle) pose it is in when a later caller asks. The first access
        # happens at the initial reset in the canonical spawn pose (door
        # closed) — measure there and memoize, so re-placement during a goal
        # reset reuses the same footprint instead of re-reading a drifted
        # bbox (which produced a ~1.87 m phantom height → microwave floating
        # at z≈1.85 → apple inside mesh → empty goal render). surface_z stays
        # LIVE (it tracks the current world top, intentionally pose-aware).
        cached = getattr(self, "_extents_cache", None)
        if cached is not None:
            return cached
        bb_min, bb_max = self._world_aabb()
        extents = bb_max - bb_min  # (dx, dy, dz)
        self._extents_cache = extents
        return extents

    @property
    def footprint_radius(self) -> float:
        """Circumscribed-circle radius of the XY footprint (measured AABB)."""
        e = self._measured_extents()
        return float(max(e[0], e[1]) / 2.0)

    @property
    def footprint_radius_z(self) -> float:
        """Vertical half-height for stacking arithmetic (measured AABB)."""
        return float(self._measured_extents()[2] / 2.0)

    @property
    def surface_z(self) -> float:
        """Top-surface height of THIS object in the LIVE world frame — the Z
        an item placed *on* it should rest above. Measured from the current
        AABB (Pillar A: never a table-specific literal), so it adapts to
        wherever the object is placed AND to its actual height. The old
        ``0.95`` was doubly wrong: a table constant, and far below the
        microwave's real top — it would have placed items at table level.
        #378: forward-consistent (see ``_world_aabb``).
        """
        return float(self._world_aabb()[1][2])

    @property
    def settle_steps_estimate(self) -> int:
        return 50

    def set_state(self, state: Optional[float] = None, target_state: Optional[Dict[str, float]] = None):
        """
        Set the state of the joints.

        Args:
            state (Optional[float]): A single normalized value to set all joints to. If None, `target_state` must be provided.
            target_state (Optional[Dict[str, float]]): A dictionary mapping joint names to their desired normalized values.
        """
        if not self._joints:
            if state is not None or (target_state and len(target_state) > 0):
                print("[WARNING] set_state called but no joints available.")
            return

        if target_state:
            for joint_name, value in target_state.items():
                # Fetch the joint reference
                joint = (Joint.get(self._mojo, joint_name, self.body))
                print(f'{joint_name} is being loaded')
                if joint and hasattr(joint.mjcf, 'range'):
                    set_joint_position(joint, value, True)
                else:
                    print(f"[WARNING] Joint '{joint_name}' not found in {self.asset_path}")
        elif state is not None:
            for joint in self.all_joints:
                if joint.range is None:
                    continue

                parent = joint.root.model
                print(joint.root.model)
                joint_name = f'{parent}/{joint.name}'

                joint_obj = (Joint.get(self._mojo, joint_name, self.body))
                if joint_obj and hasattr(joint_obj.mjcf, 'range') and len(joint.range) > 0:
                    print(joint.range)
                    print(f'{joint_name} is being loaded')
                    set_joint_position(joint_obj, state, True)
        else:
            print("[WARNING] set_state called with neither 'state' nor 'target_state'. Nothing to do.")

    def get_state(self) -> np.ndarray[float]:
        """Get normalized state of joints."""
        if not self._joints:
            return np.array([])
        return np.array([get_joint_position(joint, True) for joint in self._joints])

    def _parse_kwargs(self, kwargs: dict[str, Any]):
        # #379: capture the env back-reference so the inherited PlacementMixin
        # primitives (place_beside direction-token / region resolution) work
        # for articulated assets exactly as they do for KinematicProp. pop (not
        # get) so the key never reaches the mojo model loader.
        self._env = kwargs.pop("env", None)
        self.asset_path =  kwargs.get("asset_path", "props/box/box.xml") # specify the customizable asset path as input
        self.bodies_to_disable: list[str] = kwargs.get("bodies_to_disable", [])
        self.target_joints: list[str] = kwargs.get("target_joints", [])

    def _on_loaded(self, model): 
        object = MujocoElement(self._mojo, model)   
          # Disable (remove) specific bodies if requested
        for body_name in self.bodies_to_disable:
            body_elem = model.find("body", body_name)
            if body_elem is not None:
                body_elem.remove()

        # Collect references to *all* bodies, joints, and sites
        self.all_bodies = model.find_all("body")
        self.all_joints = model.find_all("joint")
        self.all_sites  = model.find_all("site")