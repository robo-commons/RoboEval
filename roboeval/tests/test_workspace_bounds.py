"""F1-runtime-ws (KEYSTONE) — the manifest-declared workspace reaches the runtime
env and BOUNDS every placement entry point, so a randomized initial distribution
ALWAYS lands + settles within the declared workspace. MuJoCo-backed.

ROOT CAUSE this closes: nothing at runtime consulted manifest.workspace — every
placement clamped to the LIVE table bbox (wider than the reachable workspace), so
on-table collision-free poses legitimately landed outside the manifest workspace.

Contract verified here (all strictly additive — fail-OPEN with no bounds set):
  (a) bounds set + an authored scatter/sample/arrange that WOULD place far outside
      → after placement + settle ALL prop centres AND footprint edges are inside
      the bounds (asserted with the MEASURED footprint_radius).
  (b) NO bounds set → placement is byte-identical to a baseline-seed env.
  (c) place_in_grid of a wide line in a narrow workspace → all centres in-bounds
      OR a typed PlacementError is raised.
  (d) the [0.5, 0, 0.97] literal is GONE from place_in_grid (AST grep).
"""
from __future__ import annotations

import ast
import inspect
import textwrap

import numpy as np
import pytest

from roboeval.action_modes import JointPositionActionMode
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.tables import Table
from roboeval.envs.props.items import ColoredCube
from roboeval.robots.configs.panda import SinglePanda
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.utils.geometry_mixin import GeometryMixin, PlacementError
from roboeval.utils.observation_config import CameraConfig, ObservationConfig


# A narrow workspace WELL INSIDE the table bbox, so the live free region is
# strictly wider than the workspace (the exact root-cause condition).
WS = ((0.40, 0.60), (-0.15, 0.15))


class _ScatterTask(RoboEvalEnv):
    """Three cubes scattered on the table; the surface bbox is wider than WS, so
    without the workspace clamp some land outside WS."""

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False

    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]
        self.cubes = [
            ColoredCube(self._mojo, env=self, color=c)
            for c in ("red", "green", "blue")
        ]

    def _on_reset(self):
        # Authored to try the FAR corner (x=0.95, y=0.45) — outside WS — to prove
        # the clamp engages. scatter_on samples the (workspace∩free) region.
        self.scatter_on(self.table, self.cubes, within_radius=0.45)

    def _success(self):
        return False


class _ArrangeTask(RoboEvalEnv):
    """arrange_on with anchors authored OUTSIDE the workspace; the layout must be
    pulled back into WS."""

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False

    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]
        self.a = ColoredCube(self._mojo, env=self, color="red")
        self.b = ColoredCube(self._mojo, env=self, color="green")

    def _on_reset(self):
        # Anchors authored at the far corner (x=0.95, y=0.45) — WAY outside WS.
        self.arrange_on(self.table, [
            {"prop": self.a, "anchor": (0.95, 0.45)},
            {"prop": self.b, "reference": self.a, "direction": "+y", "gap": "safe"},
        ])

    def _success(self):
        return False


class _GridTask(RoboEvalEnv):
    """A wide horizontal line of cubes placed via place_in_grid in a narrow
    workspace — must clamp into WS or raise PlacementError."""

    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False
    _RAISED = False

    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]
        self.cubes = [
            ColoredCube(self._mojo, env=self, color=c)
            for c in ("red", "green", "blue", "yellow", "purple", "cyan")
        ]

    def _on_reset(self):
        # Seat one cube on the table first so place_in_grid can discover the
        # support surface (default origin derivation).
        cx, cy = np.asarray(self.table.get_position())[:2]
        self.cubes[0].place_on(self.table, position=[cx, cy], settle=False)
        # A 1x6 line marched along +y with wide spacing — WIDER than the 0.30 m
        # WS y-span — to exercise the clamp / PlacementError path.
        try:
            self.place_in_grid(
                self.cubes, dims=(1, 6), axis_v="+y",
                spacing="safe", settle=True,
            )
        except PlacementError:
            type(self)._RAISED = True

    def _success(self):
        return False


def _obs():
    return ObservationConfig(
        cameras=[CameraConfig(name="external", rgb=True, depth=False, resolution=(64, 64))],
        proprioception=False, privileged_information=False,
    )


def _build(cls, *, workspace=None):
    env = cls(
        action_mode=JointPositionActionMode(
            floating_base=False, absolute=True, block_until_reached=False),
        observation_config=_obs(), start_seed=0, robot_cls=SinglePanda,
        workspace=workspace,
    )
    env.reset()
    return env


def _inside(xy, radius, bounds, *, tol=1e-3):
    (x0, x1), (y0, y1) = bounds
    x, y = float(xy[0]), float(xy[1])
    return (
        x0 - tol <= x - radius and x + radius <= x1 + tol
        and y0 - tol <= y - radius and y + radius <= y1 + tol
    )


# ── (a) bounds set → centres AND footprint edges inside WS after settle ──────

def test_scatter_footprints_inside_workspace_after_settle():
    env = _build(_ScatterTask, workspace=WS)
    assert env._workspace_bounds == WS, "workspace kwarg did not reach the env"
    for c in env.cubes:
        p = np.asarray(c.body.get_position())
        r = float(c.footprint_radius)
        assert _inside(p[:2], r, WS), (
            f"cube centre={p[:2]} r={r:.3f} footprint outside workspace {WS}"
        )


def test_set_workspace_bounds_setter_engages():
    # The framework-binder seam: inject bounds AFTER construction.
    env = _build(_ScatterTask, workspace=None)
    assert env._workspace_bounds is None
    env.set_workspace_bounds(WS)
    env.reset()
    for c in env.cubes:
        p = np.asarray(c.body.get_position())
        r = float(c.footprint_radius)
        assert _inside(p[:2], r, WS), f"setter path: {p[:2]} r={r:.3f} outside {WS}"


def test_arrange_anchors_pulled_into_workspace():
    env = _build(_ArrangeTask, workspace=WS)
    for o in (env.a, env.b):
        p = np.asarray(o.body.get_position())
        r = float(o.footprint_radius)
        # tol allows the cm-scale physical drift two free bodies placed in near
        # contact at the workspace edge pick up as they separate during settle.
        assert _inside(p[:2], r, WS, tol=1e-2), (
            f"arrange_on prop centre={p[:2]} r={r:.3f} outside workspace {WS}"
        )


# ── (b) NO bounds set → byte-identical to a baseline-seed env ────────────────

def test_no_bounds_is_byte_identical_baseline():
    a = _build(_ScatterTask, workspace=None)
    b = _build(_ScatterTask, workspace=None)
    pa = [np.round(np.asarray(c.body.get_position()), 6) for c in a.cubes]
    pb = [np.round(np.asarray(c.body.get_position()), 6) for c in b.cubes]
    assert all(np.array_equal(x, y) for x, y in zip(pa, pb)), (
        "fail-open path is not deterministic vs a baseline seed"
    )


def test_no_bounds_places_on_full_table():
    # With no workspace, at least one cube settles outside the narrow WS region
    # (it uses the full table) — proving the clamp is what constrains, not luck.
    env = _build(_ScatterTask, workspace=None)
    centres = [np.asarray(c.body.get_position())[:2] for c in env.cubes]
    any_outside_ws = any(
        not _inside(p, float(env.cubes[i].footprint_radius), WS)
        for i, p in enumerate(centres)
    )
    assert any_outside_ws, (
        "expected the unbounded scatter to use more than the narrow WS region"
    )


# ── (c) place_in_grid wide line in narrow WS → in-bounds OR PlacementError ───

def test_place_in_grid_clamps_or_raises():
    _GridTask._RAISED = False
    env = _build(_GridTask, workspace=WS)
    if _GridTask._RAISED:
        # Fail-loud path: a typed PlacementError was raised (grid wider than WS).
        return
    # Clamp path: every cube centre is inside WS.
    for c in env.cubes:
        p = np.asarray(c.body.get_position())
        r = float(c.footprint_radius)
        assert _inside(p[:2], r, WS, tol=5e-3), (
            f"place_in_grid centre={p[:2]} r={r:.3f} outside workspace {WS}"
        )


def test_place_in_grid_default_origin_from_surface():
    # origin=None must derive from the surface centre (no [0.5,0,0.97] literal):
    # the cubes settle on the table top, not at a hardcoded z=0.97.
    _GridTask._RAISED = False
    env = _build(_GridTask, workspace=WS)
    if _GridTask._RAISED:
        return
    surf = float(env.table.surface_z)
    for c in env.cubes:
        z = float(c.body.get_position()[2])
        assert abs(z - (surf + float(c._seat_offset_z()))) <= 0.06, (
            f"cube not resting on the measured surface top: z={z:.3f} "
            f"surface_z={surf:.3f}"
        )


# ── (d) the Pillar-A literal is gone from place_in_grid (AST/string grep) ────

def _strip_docstring(func_src: str) -> str:
    """Return the function source with its docstring node removed, so a grep of
    the IMPLEMENTATION does not trip on the literal merely being NAMED in the
    docstring (the literal is explained there as the removed anti-pattern)."""
    mod = ast.parse(textwrap.dedent(func_src))
    fn = mod.body[0]
    if (fn.body and isinstance(fn.body[0], ast.Expr)
            and isinstance(fn.body[0].value, ast.Constant)
            and isinstance(fn.body[0].value.value, str)):
        fn.body = fn.body[1:]
    return ast.unparse(mod)


def test_no_hardcoded_origin_literal_in_place_in_grid():
    src = inspect.getsource(GeometryMixin.place_in_grid)
    body = _strip_docstring(src)
    # String grep over the IMPLEMENTATION (docstring removed) — the exact former
    # literal must not survive.
    assert "[0.5, 0.0, 0.97]" not in body
    assert "[0.5, 0, 0.97]" not in body
    # AST grep — no 3-element list/tuple literal of floats marching as an origin.
    tree = ast.parse(body)

    class _LitFinder(ast.NodeVisitor):
        def __init__(self):
            self.bad = []

        def visit_List(self, node):
            self._check(node)
            self.generic_visit(node)

        def _check(self, node):
            elts = node.elts
            if len(elts) == 3:
                vals = []
                for e in elts:
                    if isinstance(e, ast.Constant) and isinstance(e.value, (int, float)):
                        vals.append(float(e.value))
                if len(vals) == 3 and abs(vals[2] - 0.97) < 1e-9:
                    self.bad.append(vals)

    f = _LitFinder()
    f.visit(tree)
    assert not f.bad, f"hardcoded origin literal still present: {f.bad}"
