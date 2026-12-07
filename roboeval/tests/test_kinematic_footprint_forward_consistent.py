"""G4 (2026-06-18) — KinematicProp footprint measurement must be
forward-consistent + canonical (memoized).

Regression guard for the confirmed diagnosis: a ``KinematicProp`` with NO
``_ASSET_DIMENSIONS`` calibration (e.g. ``Apple``) fell through to a bare
``self.bbox.update()`` read WITHOUT first forcing ``physics.forward()``. When
``footprint_radius_z`` was evaluated BEFORE kinematics were current (e.g. to
build a ``place_on`` target Z right after load), the bbox reflected a stale
spawn spread, producing absurd values — a live run measured a ~4cm/12cm apple
at ``footprint_radius_z=0.5626``.

The fix (mirroring ModularArticulateObject's #378 ``_world_aabb`` +
``_extents_cache``): the bbox-FALLBACK paths now force ``physics.forward()``
first, and the intrinsic footprint dimensions are memoized on first canonical
measurement so they do not drift with pose. The ``_ASSET_DIMENSIONS``
calibration path stays PRIMARY and untouched.

Requires a live MuJoCo build:
    ROBOEVAL_REPO_ROOT=/path/to/RoboEval \
    PYTHONPATH=thirdparty/SimGen python -m pytest \
    roboeval/tests/test_kinematic_footprint_forward_consistent.py -q
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gensim")
pytest.importorskip("mujoco")


def _probe_apple():
    from gensim.idioms.probe_runner import _build_scratch_env
    from roboeval.envs.props.kitchen_items import Apple

    env = _build_scratch_env(Apple)
    return env, env.probe_asset


def test_apple_footprint_radius_z_in_sane_range():
    """A ~12cm apple's half-height must be ~0.06, decisively NOT the stale
    ~0.56 the bare-bbox-read produced before kinematics were current."""
    _env, apple = _probe_apple()
    fpr_z = apple.footprint_radius_z
    assert 0.01 <= fpr_z <= 0.1, (
        f"Apple.footprint_radius_z={fpr_z:.4f} outside sane range [0.01, 0.1] "
        "— forward-consistency regressed (stale bbox read)"
    )


def test_apple_footprint_stable_across_pose_change():
    """Intrinsic footprint is canonical — memoized on first access, it must
    NOT drift when the prop is later moved to a new world pose."""
    _env, apple = _probe_apple()
    fpr_z_before = apple.footprint_radius_z
    fpr_before = apple.footprint_radius
    he_before = list(apple.half_extent)

    apple.set_pose(position=np.array([0.5, 0.1, 1.3]))

    assert apple.footprint_radius_z == pytest.approx(fpr_z_before, abs=1e-9), (
        "footprint_radius_z drifted with pose — not memoized"
    )
    assert apple.footprint_radius == pytest.approx(fpr_before, abs=1e-9), (
        "footprint_radius drifted with pose — not memoized"
    )
    assert he_before == pytest.approx(list(apple.half_extent), abs=1e-9), (
        "half_extent drifted with pose — not memoized"
    )


def test_measured_surface_z_is_live_not_cached():
    """_measured_surface_z forces forward (consistent) but must NOT cache —
    it tracks the LIVE world top, which is intentionally pose-aware: lifting
    the apple raises its measured top-Z."""
    _env, apple = _probe_apple()
    apple.set_pose(position=np.array([0.5, 0.0, 1.0]))
    z_low = apple._measured_surface_z("surface_z")
    apple.set_pose(position=np.array([0.5, 0.0, 1.5]))
    z_high = apple._measured_surface_z("surface_z")
    assert z_high > z_low + 0.4, (
        f"_measured_surface_z did not track the live world top "
        f"(low={z_low:.4f}, high={z_high:.4f}) — it must stay LIVE, not cached"
    )
