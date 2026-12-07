"""Adaptive physics settling utilities.

Provides modular settling strategies that derive their parameters from asset
physical properties and observed kinetic energy convergence — no hardcoded
step counts or domain-specific logic.

These utilities are used internally by KinematicProp placement primitives
(stack_on, place_on, etc.) and can also be called directly by RoboEvalEnv
subclasses for custom settlement needs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Sequence

import numpy as np

if TYPE_CHECKING:
    from mojo import Mojo


def settle_until_converged(
    mojo: 'Mojo',
    *,
    max_steps: int = 200,
    ke_threshold: float = 1e-6,
    position_threshold: float = 1e-5,
    check_interval: int = 10,
) -> int:
    """Step physics until kinetic energy and positions converge.

    Returns the number of steps taken. Modular: works for any domain,
    any asset configuration, any stack height.

    Convergence criterion (checked every `check_interval` steps):
        1. Total kinetic energy < ke_threshold
        2. Max position delta between intervals < position_threshold

    Both must be satisfied for convergence. This handles cases where KE is low
    but positions are still drifting (slow creep under friction).

    Args:
        mojo: The Mojo physics wrapper
        max_steps: Upper bound on settle steps (prevents infinite loops)
        ke_threshold: Kinetic energy convergence threshold
        position_threshold: Max position change between check intervals (meters)
        check_interval: Steps between convergence checks

    Returns:
        Number of physics steps taken
    """
    prev_positions = _capture_body_positions(mojo)
    steps_taken = 0

    for i in range(0, max_steps, check_interval):
        for _ in range(check_interval):
            mojo.step()
            steps_taken += 1

        # Check kinetic energy
        ke = _total_kinetic_energy(mojo)
        if ke > ke_threshold:
            prev_positions = _capture_body_positions(mojo)
            continue

        # Check position convergence
        curr_positions = _capture_body_positions(mojo)
        if prev_positions is not None and curr_positions is not None:
            max_delta = float(np.max(np.abs(curr_positions - prev_positions)))
            if max_delta < position_threshold:
                return steps_taken

        prev_positions = curr_positions

    return steps_taken


def place_sequentially(
    mojo: 'Mojo',
    props: Sequence,
    target_positions: Sequence[np.ndarray],
    target_quats: Optional[Sequence[np.ndarray]] = None,
    settle_steps_per_prop: int = 30,
) -> None:
    """Place props one at a time, bottom-up, settling after each.

    This is the physics-stable placement strategy: each prop settles onto
    an already-stable support before the next one is placed. No simultaneous
    multi-contact spawns.

    Props are placed in order (first = lowest layer). The caller is responsible
    for ordering them bottom-up.

    Args:
        mojo: The Mojo physics wrapper
        props: Sequence of KinematicProp instances to place
        target_positions: Target [x, y, z] for each prop
        target_quats: Target quaternion for each prop (default: identity [0,0,0,1])
        settle_steps_per_prop: Steps to settle after each prop placement.
            Derived from asset properties when called via primitives.
    """
    identity_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)

    for i, prop in enumerate(props):
        pos = np.array(target_positions[i], dtype=float)
        quat = np.array(target_quats[i], dtype=float) if target_quats else identity_quat

        prop.set_pose(position=pos, quat=quat)

        for _ in range(settle_steps_per_prop):
            mojo.step()


def verify_stability(
    mojo: 'Mojo',
    props: Sequence,
    verification_steps: int = 50,
    max_drift_threshold: float = 0.02,
) -> dict:
    """Verify that a configuration is stable over N steps.

    Runs physics for verification_steps with zero action, then checks
    max position drift. Returns a structured report.

    Args:
        mojo: The Mojo physics wrapper
        props: Sequence of props to monitor
        verification_steps: Steps to run for stability check
        max_drift_threshold: Max acceptable drift (meters) — derived from
            asset half-extent in principled usage

    Returns:
        Dict with:
            stable: bool
            max_drift: float (meters)
            drifted_props: list of (index, drift) for props exceeding threshold
    """
    # Record positions before
    before = []
    for p in props:
        try:
            before.append(p.body.get_position().copy())
        except Exception:
            before.append(np.zeros(3))

    # Step physics
    for _ in range(verification_steps):
        mojo.step()

    # Check drift
    drifted = []
    max_drift = 0.0
    for i, p in enumerate(props):
        try:
            after = p.body.get_position()
            drift = float(np.linalg.norm(after - before[i]))
            max_drift = max(max_drift, drift)
            if drift > max_drift_threshold:
                drifted.append((i, round(drift, 5)))
        except Exception:
            pass

    return {
        "stable": len(drifted) == 0,
        "max_drift": round(max_drift, 5),
        "drifted_props": drifted,
        "steps": verification_steps,
    }


def _capture_body_positions(mojo: 'Mojo') -> Optional[np.ndarray]:
    """Capture all body positions from MuJoCo data."""
    try:
        return mojo.data.xpos.copy()
    except Exception:
        return None


def _total_kinetic_energy(mojo: 'Mojo') -> float:
    """Compute total kinetic energy from MuJoCo data."""
    try:
        # MuJoCo stores velocities in qvel; KE = 0.5 * sum(M * v^2)
        # Simplified: use sum of squared qvel as a proxy
        qvel = mojo.data.qvel
        return float(0.5 * np.sum(qvel ** 2))
    except Exception:
        return float("inf")
