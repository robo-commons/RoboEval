"""G-δ — MuJoCo full-integration keyframe capture / restore (2026-06-23).

Before this module the settled goal scene was THROWN AWAY and re-settled
on every render/validation pass (``snapshot_rendering.py`` does
``env.reset() → _on_reset(stage="goal") → settle_environment()`` each
time). Re-settling is both slow and NOT bit-reproducible across runs once
any sampler entropy or solver warm-start differs.

This persists a *settled* scene so it can be restored bit-exactly instead
of re-settled.

Why the FULL integration state (and not a plain MJCF ``<key>``):
    MuJoCo determinism for *continued* physics requires the full
    integration state ``mjSTATE_INTEGRATION``
    (= mjSTATE_FULLPHYSICS | mjSTATE_USER | mjSTATE_WARMSTART). A plain
    MJCF ``<key>`` stores only qpos / qvel / act / ctrl / mpos / mquat —
    it CANNOT store ``qacc_warmstart``. The constraint solver is seeded
    from ``qacc_warmstart``; with a different warm-start the very next
    ``mj_step`` integrates a (microscopically) different acceleration, so
    a continued rollout from a ``<key>``-restored scene diverges from the
    original bit-for-bit. Capturing ``mjSTATE_INTEGRATION`` via
    ``mj_getState`` / ``mj_setState`` includes the warm-start (and all
    user state), so a restored scene resumes physics *bit-identically*.

Dependency-light: only ``mujoco`` + ``numpy``. RoboEval-side module; the
gensim pipeline MAY import it (one-way invariant D-21A-1 — roboeval never
imports gensim).
"""
from __future__ import annotations

from typing import Any, Tuple

import numpy as np


def _model_data_ptrs(physics: Any) -> Tuple[Any, Any]:
    """Resolve the raw ``mjModel`` / ``mjData`` C-struct pointers.

    dm_control wraps them as ``physics.model`` / ``physics.data`` and
    exposes the underlying ``mujoco`` structs via ``.ptr``. Mirror the
    fallback used in ``roboeval/utils/camera_geometry.py`` so a bare
    ``mujoco`` Model/Data (already the raw struct) also works.
    """
    model = physics.model
    data = physics.data
    model = model.ptr if hasattr(model, "ptr") else model
    data = data.ptr if hasattr(data, "ptr") else data
    return model, data


def integration_state_size(physics: Any) -> int:
    """Length of the ``mjSTATE_INTEGRATION`` state vector for this model."""
    import mujoco

    model, _ = _model_data_ptrs(physics)
    return int(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))


def capture_integration_state(physics: Any) -> np.ndarray:
    """Capture the full ``mjSTATE_INTEGRATION`` vector from a live scene.

    Returns a freshly-allocated ``float64`` ``np.ndarray`` — a SNAPSHOT,
    safe to keep while physics continues to step. Includes
    ``qacc_warmstart`` (see module docstring) so a continued rollout from
    a restored copy is bit-identical.
    """
    import mujoco

    model, data = _model_data_ptrs(physics)
    size = int(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
    buf = np.empty(size, dtype=np.float64)
    mujoco.mj_getState(model, data, buf, mujoco.mjtState.mjSTATE_INTEGRATION)
    return buf


def restore_integration_state(physics: Any, state: np.ndarray) -> None:
    """Restore a captured ``mjSTATE_INTEGRATION`` vector into a live scene.

    Writes the full integration state then runs ``mj_step1`` to refresh the
    position- and velocity-dependent derived quantities (xpos/xquat,
    geom_xpos, contacts, position/velocity sensors) so the restored scene is
    immediately consistent for rendering and geometric success checks.

    Why ``mj_step1`` and NOT ``mj_forward``:
        ``mj_forward`` re-runs the constraint solver, which RECOMPUTES
        ``qacc_warmstart`` from scratch — overwriting the bit-exact
        warm-start that ``mj_setState`` just restored. The next ``mj_step``
        would then integrate from a perturbed warm-start and the continued
        rollout would diverge from the original at the ~1e-13 level (and
        grow). ``mj_step1`` performs exactly the forward computation that
        MuJoCo leaves ``mjData`` in *between* steps — it stops BEFORE the
        acceleration/warm-start stage — so it refreshes everything a render
        or success check reads while leaving the restored warm-start
        untouched. This is what makes a continued rollout from a restored
        keyframe BYTE-IDENTICAL (empirically verified, maxdiff 0.0) —
        the whole point of capturing ``mjSTATE_INTEGRATION`` over a plain
        ``<key>``. ``qacc`` (accelerations) is not computed, but no renderer
        or geometric predicate reads it, and the next ``mj_step`` produces
        it anyway.
    """
    import mujoco

    model, data = _model_data_ptrs(physics)
    state = np.ascontiguousarray(state, dtype=np.float64)
    expected = int(
        mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION)
    )
    if state.shape != (expected,):
        raise ValueError(
            f"integration state size mismatch: got {state.shape}, "
            f"model expects ({expected},) — wrong model for this keyframe?"
        )
    mujoco.mj_setState(model, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    # Refresh position/velocity-dependent derived fields WITHOUT touching the
    # restored warm-start (see docstring) — does NOT advance time / integrate.
    mujoco.mj_step1(model, data)


def save_keyframe(path: str, state: np.ndarray) -> None:
    """Persist a captured integration-state vector to a ``.npy`` file.

    ``np.save`` records the shape + dtype, so ``load_keyframe`` recovers an
    exact copy and the size can be validated against the target model on
    restore (see ``restore_integration_state``).
    """
    np.save(path, np.ascontiguousarray(state, dtype=np.float64))


def load_keyframe(path: str) -> np.ndarray:
    """Load an integration-state vector previously written by
    ``save_keyframe``. Returns a contiguous ``float64`` 1-D array."""
    state = np.load(path)
    return np.ascontiguousarray(state, dtype=np.float64)


__all__ = [
    "capture_integration_state",
    "restore_integration_state",
    "save_keyframe",
    "load_keyframe",
    "integration_state_size",
]
