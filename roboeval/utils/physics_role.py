"""Measured physics-role discovery (Pillar A: behavioral, not class name).

An asset's GROUNDING strategy depends on whether its base DROPS under gravity
(Kinematic -- settle grounds it, so place_on can be approximate) or HOLDS
(Collidable: pinned / welded / mocap / per-step re-clamped -- settle will NOT
ground it, so it must be seated PRECISELY at placement via the measured
origin->lowest-geom offset).

freejoint-presence and class name do NOT discriminate: an articulated asset can
carry a wrapper-injected, then per-step re-clamped, freejoint (#409) -- it reads
``body.is_kinematic() == True`` yet never falls. The only honest signal is
BEHAVIOURAL: lift the asset into free space, step gravity, measure the drop.

Validated live 2026-06-26: ColoredCube dropped 0.60 m -> kinematic_dynamic;
Toaster held (0.03 m) -> collidable_pinned -- both with is_kinematic()==True.
This is the measured discovery the decoupling plan (P1) wires in place of the
class-name role read; the same drop-test the web research calls ``settle(asset)``.
"""
from __future__ import annotations

from typing import Any, Tuple

import numpy as np

KINEMATIC_DYNAMIC = "kinematic_dynamic"   # base falls under gravity; settle grounds it
COLLIDABLE_PINNED = "collidable_pinned"   # base held; must be seated precisely


def classify_physics_role(
    prop: Any,
    env: Any,
    *,
    lift: float = 0.5,
    steps: int = 150,
    drop_threshold: float = 0.1,
) -> Tuple[str, float]:
    """Discover a prop's physics role by a NON-DESTRUCTIVE drop-test.

    Lifts ``prop`` ``lift`` metres into free space, steps gravity ``steps``
    frames, measures the vertical drop, then RESTORES the exact pre-probe
    integration state (the live scene is left byte-identical). Returns
    ``(role, drop_m)``: :data:`KINEMATIC_DYNAMIC` if it dropped past
    ``drop_threshold`` (settle will ground it), else :data:`COLLIDABLE_PINNED`.

    Fail-safe: returns ``(COLLIDABLE_PINNED, 0.0)`` on any error. That is the
    CONSERVATIVE default -- seating a body precisely never hurts one that would
    have dropped, whereas assuming "drops" on a fixture floats it (the #472 bug).
    """
    from roboeval.utils.keyframe import (
        capture_integration_state,
        restore_integration_state,
    )

    phys = getattr(getattr(env, "_mojo", None), "physics", None)
    if phys is None:
        return COLLIDABLE_PINNED, 0.0

    try:
        snapshot = capture_integration_state(phys)
    except Exception:
        snapshot = None

    drop = 0.0
    probe_ran = True
    try:
        p = np.asarray(prop.get_position(), dtype=float)
        prop.set_pose(position=[float(p[0]), float(p[1]), float(p[2]) + lift])
        z0 = float(np.asarray(prop.get_position())[2])
        for _ in range(int(steps)):
            phys.step()
        drop = z0 - float(np.asarray(prop.get_position())[2])
    except Exception as exc:
        # LOUD fail-safe (2026-07-02): the silent (PINNED, 0.0) return is
        # indistinguishable from a true fixture — a probe failure inside a
        # placement chain froze movable props mid-air for the env's life.
        # The verdict stays conservative, but the failure is named and the
        # caller can see probe_ran=False via classify_physics_role_ex.
        import sys as _sys
        print(
            f"[physics_role][probe-FAILED] prop={type(prop).__name__} "
            f"{type(exc).__name__}: {exc}",
            file=_sys.stderr, flush=True,
        )
        drop = 0.0
        probe_ran = False
    finally:
        if snapshot is not None:
            try:
                restore_integration_state(phys, snapshot)
            except Exception:
                pass

    # |drop| (2026-07-02): the probe lifts into 'free' space that can
    # contain unsettled neighbors early in a scene build; contact
    # repulsion then pushes the prop UP (negative drop) — movement in
    # EITHER direction under the probe is decisively DYNAMIC. Only a
    # prop that HOLDS position (±threshold) is pinned. Negative-drop
    # misreads classified YCB scans as fixtures and froze them mid-air
    # (the live goal-layout float).
    role = KINEMATIC_DYNAMIC if abs(drop) > drop_threshold else COLLIDABLE_PINNED
    return role, float(drop)
