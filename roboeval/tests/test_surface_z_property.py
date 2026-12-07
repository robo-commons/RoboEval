"""Plan 13-04 — empirical surface_z property tests.

Phase 12 v3 benchmark exposed: codegen LLM emits `target_z = surface.surface_z + ...`
but `Table` doesn't expose `surface_z` (inherits CollidableProp, not KinematicProp).
Result: AttributeError → fix specialist regenerates broken code → loop spins.

This plan adds `surface_z` as a `@property` on Table, SmallTable, and BreakfastTray
returning the Z of their TOP SURFACE (semantic #1: "Z OF my top surface where things
rest"), distinct from KinematicProp.surface_z which returns rest_z (semantic #2:
"Z where I rest when placed on the default table").

These tests verify:
1. Table.surface_z exists, returns ~0.95 (calibrated default-table top)
2. BreakfastTray.surface_z exists, returns rest_z + top half-thickness ~0.956
3. KinematicProp.surface_z (Cube) is unchanged — returns base_z=0.97 (backward compat)

References:
- table_surface_z = 0.95 (calibrated; lives in roboeval/envs/props/tables.py)
- BreakfastTray rest_z = 0.953, half_height = 0.003 (per gensim/domains/
  kitchen/data/calibrated_rest_points.json)
- ColoredCube.base_z = 0.97 (calibrated; inlined in
  roboeval/envs/props/items.py:_COLORED_CUBE_DIMS as of Phase 21A-A1)
"""
from __future__ import annotations

import numpy as np
import pytest


# Shared mojo fixture: lightweight — the full RoboEvalEnv requires a robot,
# action mode, observation config, etc. For these property tests we only
# need a Mojo physics root + the Prop class; we instantiate props directly.
@pytest.fixture
def mojo():
    from mojo import Mojo
    from roboeval.const import WORLD_MODEL
    return Mojo(str(WORLD_MODEL))


def test_table_surface_z_property_exists_and_returns_calibrated_z(mojo):
    """Table.surface_z is a @property returning the table-top Z (semantic #1).

    Calibrated value: 0.95 (per gensim/asset_registry/calibration.json's
    `table_surface_z` field). Tolerance ±0.01 accommodates physics jitter
    and bbox-extent rounding (the empirical bbox-top-Z is 0.945 — within
    the 0.94-0.96 acceptance window).
    """
    from roboeval.envs.props.tables import Table

    table = Table(mojo)
    mojo.physics.forward()  # populate xpos for any geom-Z-based readout

    # Property must exist (currently AttributeError on Table — this is the
    # narrowest unblock for Phase 12 criterion #8).
    assert hasattr(Table, "surface_z"), (
        "Table.surface_z @property is missing — Phase 12 v3 benchmark "
        "AttributeError reproducer. Plan 13-04 adds the property."
    )
    assert isinstance(type(Table).__dict__.get("surface_z", None) or
                      type(Table).__mro__[0].__dict__.get("surface_z", None),
                      property) or isinstance(
        getattr(type(table), "surface_z", None), property
    ), "surface_z must be a @property, not an instance attribute"

    z = table.surface_z
    assert isinstance(z, float), f"Table.surface_z must return float, got {type(z).__name__}"
    assert 0.94 <= z <= 0.96, (
        f"Table.surface_z = {z:.4f} is outside calibrated tolerance "
        f"0.94-0.96 (calibrated table_surface_z = 0.95)"
    )


def test_breakfast_tray_surface_z_property_exists_and_returns_top_z(mojo):
    """BreakfastTray.surface_z returns Z of top surface (semantic #1).

    Override KinematicProp.surface_z (which returns base_z=0.95) with
    "Z of the tray's top plate where placed objects rest". Calibrated:
        rest_z = 0.953   (per kitchen calibrated_rest_points.json)
        half_height = 0.003 (from same source)
        → top_surface_z ≈ rest_z + half_height = 0.956

    Test places the tray at calibrated rest position then reads surface_z.
    Tolerance 0.95-0.97 covers the rest_z + small-thickness range.
    """
    from roboeval.envs.props.items import BreakfastTray

    tray = BreakfastTray(mojo)

    # Place tray at calibrated rest_z (deterministic — avoids settling
    # which is unreliable without the full physics arena setup).
    tray.body.set_position(np.array([0.5, 0.0, 0.953]), reset_dynamics=True)
    mojo.physics.forward()

    # Property must exist as a @property AND be DIFFERENT from the
    # inherited KinematicProp.surface_z (which would return base_z=0.95).
    assert hasattr(BreakfastTray, "surface_z"), "BreakfastTray.surface_z missing"
    descriptor = type(tray).__mro__[0].__dict__.get("surface_z")
    assert descriptor is not None, (
        "BreakfastTray.surface_z must be defined ON BreakfastTray class "
        "(overriding the inherited KinematicProp.surface_z). It's missing "
        "from BreakfastTray's __dict__ — currently inherits semantic #2 "
        "(rest_z), not semantic #1 (top surface)."
    )
    assert isinstance(descriptor, property), "surface_z must be a @property"

    z = tray.surface_z
    assert isinstance(z, float), f"BreakfastTray.surface_z must return float, got {type(z).__name__}"
    assert 0.95 <= z <= 0.97, (
        f"BreakfastTray.surface_z = {z:.4f} is outside expected window "
        f"0.95-0.97 (rest_z=0.953 + half_height=0.003 → ~0.956)"
    )


def test_kinematic_prop_surface_z_unchanged(mojo):
    """ColoredCube.surface_z still returns base_z=0.97 (KinematicProp unchanged).

    REGRESSION GUARD. KinematicProp.surface_z returns
    `_ASSET_DIMENSIONS["base_z"]` for kinematic props. ColoredCube wires
    `_ASSET_DIMENSIONS = _COLORED_CUBE_DIMS` from gensim's
    BLOCKS_VALIDATOR_CONFIG (base_z=0.97). This test pins that contract:
    Plan 13-04 must NOT change KinematicProp.surface_z behavior — we
    ONLY add NEW surface_z @property to Table/SmallTable/BreakfastTray.
    """
    from roboeval.envs.props.items import ColoredCube

    cube = ColoredCube(mojo)
    z = cube.surface_z

    assert isinstance(z, float), f"ColoredCube.surface_z must return float, got {type(z).__name__}"
    # ColoredCube wires _ASSET_DIMENSIONS to inline calibration in
    # items.py (_COLORED_CUBE_DIMS, base_z=0.97) — Phase 21A-A1
    # restored RoboEval's one-way independence from SimGen.
    assert z == 0.97, (
        f"ColoredCube.surface_z = {z} is not the calibrated base_z=0.97 — "
        f"KinematicProp.surface_z behavior changed (regression) OR "
        f"items.py:_COLORED_CUBE_DIMS was edited away from base_z=0.97."
    )


# ---------------------------------------------------------------------------
# 2026-06-18 — Pillar A: the 0.95 standard-table literal fallback is GONE.
# The calibrated path (asset WITH base_z) is UNCHANGED; only the uncalibrated
# fallback now MEASURES (affordance / live bbox) or RAISES, never 0.95.
# ---------------------------------------------------------------------------


def test_calibrated_surface_z_still_returns_base_z_constant(mojo):
    """KEEP-calibration guard: an asset WITH base_z returns it verbatim.

    Pins that swapping the 0.95 literal for a measured fallback did NOT
    perturb the calibrated branch — a class whose _ASSET_DIMENSIONS carries
    an arbitrary base_z must return that exact constant from BOTH surface_z
    and rest_z (no measurement, no rounding).
    """
    from roboeval.envs.props.items import ColoredCube

    cube = ColoredCube(mojo)
    # Inject a deliberately non-table base_z to prove the calibrated constant
    # flows through untouched (not coerced to 0.95 nor measured).
    sentinel = dict(cube._ASSET_DIMENSIONS)
    sentinel["base_z"] = 0.123456
    cube._ASSET_DIMENSIONS = sentinel

    assert cube.surface_z == 0.123456, "calibrated surface_z must return base_z verbatim"
    assert cube.rest_z == 0.123456, "calibrated rest_z must return base_z verbatim"


def test_uncalibrated_surface_z_no_longer_returns_095_literal(mojo):
    """LITERAL-GONE guard: an UNCALIBRATED asset must not return 0.95.

    Drives the uncalibrated fallback by clearing base_z. The result must be
    a MEASURED value (affordance 'top_surface' site or live-AABB top-Z), or a
    clear PrimitiveResolutionError — never the legacy 0.95 standard-table
    literal. Either outcome proves the literal is gone.
    """
    from roboeval.utils.errors import PrimitiveResolutionError
    from roboeval.envs.props.items import ColoredCube

    cube = ColoredCube(mojo)
    cube.body.set_position(np.array([0.5, 0.0, 0.30]), reset_dynamics=True)
    mojo.physics.forward()
    # Strip calibration → force the uncalibrated branch.
    cube._ASSET_DIMENSIONS = None

    try:
        z = cube.surface_z
    except PrimitiveResolutionError:
        return  # acceptable terminal outcome — gap surfaced, not guessed
    assert isinstance(z, float)
    assert abs(z - 0.95) > 1e-6, (
        f"uncalibrated surface_z = {z} fell back to the 0.95 literal — the "
        f"table-specific constant was NOT removed."
    )
    # Measured value should track the prop's actual placed height (~0.30),
    # not the standard-table 0.95.
    assert z < 0.6, (
        f"uncalibrated surface_z = {z} does not reflect the measured "
        f"placement (~0.30); fallback is not measuring the live AABB."
    )
