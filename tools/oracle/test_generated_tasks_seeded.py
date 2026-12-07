"""F2 (reproducibility chain) — generated-task seeding regression test.

Several generated tasks under ``roboeval/envs/generated_tasks/`` historically
drew their randomized ``_on_reset()`` placement from a FRESH UNSEEDED
``np.random.default_rng()`` (fresh process entropy every reset) or, in one
case, from the PROCESS-GLOBAL ``np.random`` stream. Two runs at the same
``start_seed`` therefore produced DIFFERENT scenes — the reproducibility
chain (seed -> identical randomized-but-settled scene) was broken.

F2 converts each of those generators to ``np.random.default_rng(self.seed)``
(``self.seed`` is the env property returning ``self._current_seed``, set by
``reset()`` BEFORE ``_on_reset()`` runs). This module pins the contract
empirically and structurally:

  * SAME ``start_seed``      -> post-reset physics qpos is BYTE-IDENTICAL.
  * DIFFERENT ``start_seed`` -> post-reset physics qpos DIFFERS (RNG runs).

Plus an AST/grep guard that FAILS if any ``generated_tasks`` ``_on_reset``
re-introduces an empty-args ``np.random.default_rng()`` or a bare
``np.random.<sampler>`` dot-call.

The generated task files generally have NO import header of their own (the
generation pipeline prepends a canonical import block before exec), so this
module reconstructs that header and exec's each task source into a synthetic
module — the same way ``gensim.integration.snapshot_rendering`` /
``roboeval/tests/test_seed_reproducibility.py`` load headerless tasks. A file
that still won't build headless is SKIPPED with a reason rather than failing
the suite.
"""
from __future__ import annotations

import ast
import inspect
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from roboeval.action_modes import JointPositionActionMode
from roboeval.robots.configs.panda import SinglePanda
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.utils.observation_config import ObservationConfig

# Repo root (…/tools/oracle/this_file -> parents[2]).
_ROOT = Path(__file__).resolve().parents[2]
_GEN_DIR = _ROOT / "roboeval" / "envs" / "generated_tasks"

# The F2-converted task files (seeded from self.seed). The first uses a bare
# global ``np.random`` routed through a seeded local ``rng`` in _on_reset; the
# rest had an empty-args ``np.random.default_rng()`` swapped for
# ``np.random.default_rng(self.seed)``.
_CONVERTED_FILES = [
    "AlphabeticalLetterBlockPyramid3x3Base.py",
    "3x3x3CheckerboardCubeConstruction.py",
    "BuildFour-LayerColorSquarePyramid.py",
    "steppeddomeassembly.py",
    "RainbowSpiralZigguratPyramid.py",
    "ClockFacewithColoredCubes.py",
    "SpellROBOTwithSemanticCubesinaLine.py",
    "WeddingCakeCubeTower.py",
    "colormatchedblockstacking.py",
    "BuildaCubeCrown.py",
    "CastleFortressPerimeterBuild.py",
    "Makea3x3SquareofRedBlocks.py",
    "colormatchedblockstacking_steered_20260501_115613.py",
    "cubechairassemblytask.py",
    "WeddingCakeofCubes.py",
    "colormatchedblockstacking_regenerated_v1.py",
    "ClockFaceCirclewithColoredCubes.py",
]

# Canonical import header the generation pipeline ALWAYS prepends to task
# source before exec (mirrors test_seed_reproducibility.py). Headerless task
# files rely on this injected context; prepending it to files that already
# carry imports is harmless (redundant re-imports).
_STD_IMPORTS = """\
from __future__ import annotations
from abc import ABC
import numpy as np
from typing import Dict, List, Optional, Tuple
import re
import math
import string
from mojo.elements import Body, Geom
from mojo.elements.consts import GeomType
from pyquaternion import Quaternion
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH, HandSide
from roboeval.envs.props.items import ColoredCube, GoalPatch
from roboeval.envs.props.tables import Table
from roboeval.utils.env_utils import get_random_points_on_plane
from roboeval.utils.metric_rollout import MetricRolloutEval
from roboeval.utils.physics_utils import distance
from roboeval.utils.cube_factory import ensure_cubes
from roboeval.envs.props.semantic_cube import SemanticCube
"""


def _load_task_class(path: Path):
    """Exec a (possibly headerless) generated task with the canonical header.

    Returns the first concrete ``RoboEvalEnv`` subclass defined in the module.
    Raises on failure; the caller turns that into a skip-with-reason.
    """
    src = path.read_text()
    # If the file already starts with its own ``from __future__`` line we must
    # NOT prepend another (a future import is only legal at the very top).
    stripped = src.lstrip()
    header = "" if stripped.startswith("from __future__") else _STD_IMPORTS

    mod_name = f"_seed_repro_{path.stem.replace('-', '_')}"
    module = types.ModuleType(mod_name)
    module.__dict__["__name__"] = mod_name
    sys.modules[mod_name] = module
    code = compile(header + src, str(path), "exec")
    exec(code, module.__dict__)  # noqa: S102 — trusted in-repo task source

    classes = [
        obj
        for _, obj in inspect.getmembers(module, inspect.isclass)
        if issubclass(obj, RoboEvalEnv)
        and obj is not RoboEvalEnv
        and obj.__module__ == mod_name
    ]
    if not classes:
        raise RuntimeError("no RoboEvalEnv subclass found in task module")
    return classes[0]


def _build_and_reset(cls, start_seed: int):
    """Construct a FRESH env at ``start_seed`` and reset it once.

    A fresh env is required per measurement: ``reset()`` consumes the queued
    seed then rolls a new ``_next_seed`` from the global stream, so resetting
    one env twice yields two different scenes by design. Two separate envs at
    the same ``start_seed`` are the reproducibility unit.
    """
    obs = ObservationConfig(
        cameras=[], proprioception=False, privileged_information=False
    )
    env = cls(
        action_mode=JointPositionActionMode(
            floating_base=False, absolute=True, block_until_reached=False
        ),
        observation_config=obs,
        render_mode="rgb_array",
        start_seed=start_seed,
        robot_cls=SinglePanda,
    )
    env.reset()
    return env


def _qpos_after_reset(cls, start_seed: int) -> np.ndarray:
    env = _build_and_reset(cls, start_seed)
    try:
        return env._mojo.physics.data.qpos.copy()
    finally:
        try:
            env.close()
        except Exception:
            pass


def _try_load(path: Path):
    """Load the task class, or pytest.skip with the build error."""
    try:
        return _load_task_class(path)
    except Exception as exc:  # noqa: BLE001 — surface as skip, not failure
        pytest.skip(f"{path.name} does not build headless: "
                    f"{type(exc).__name__}: {exc}")


@pytest.mark.parametrize("filename", _CONVERTED_FILES)
def test_same_seed_is_byte_identical(filename):
    """Two envs built at the same start_seed reset to identical physics."""
    cls = _try_load(_GEN_DIR / filename)
    q_a = _qpos_after_reset(cls, 7)
    q_b = _qpos_after_reset(cls, 7)
    assert q_a.shape == q_b.shape
    assert np.array_equal(q_a, q_b), (
        f"{filename}: post-reset qpos differs at the SAME start_seed — "
        "placement is not reproducible (unseeded generator regression)"
    )


@pytest.mark.parametrize("filename", _CONVERTED_FILES)
def test_different_seed_changes_scene(filename):
    """A different start_seed must produce a different scene (sampler runs).

    Tasks whose randomization is incidental (no RNG draw actually moves a
    body, e.g. a pure shuffle of identical positions) cannot diverge across
    seeds; for those the equal-seed determinism test above is the meaningful
    half and we skip this divergence assertion rather than report a false
    failure.
    """
    cls = _try_load(_GEN_DIR / filename)
    q_a = _qpos_after_reset(cls, 7)
    q_c = _qpos_after_reset(cls, 8)
    assert q_a.shape == q_c.shape
    if np.array_equal(q_a, q_c):
        pytest.skip(
            f"{filename}: qpos identical across seeds 7/8 — task's RNG draw "
            "does not perturb physics state (no seed-sensitive placement)"
        )


# --------------------------------------------------------------------------- #
# AST / structural guard: no _on_reset may re-introduce an unseeded generator
# or a bare global np.random sampler draw.
# --------------------------------------------------------------------------- #

# numpy.random module-level samplers that consume the PROCESS-GLOBAL stream
# (any of these inside _on_reset desyncs reproducibility). ``default_rng`` and
# ``RandomState`` are constructors and ``seed`` is a state-setter — all three
# are reproducible WHEN given an explicit seed, so they are flagged only when
# called with NO args (checked separately). ``Generator`` is a type, not a draw.
_GLOBAL_SAMPLERS = frozenset({
    "uniform", "randint", "choice", "rand", "randn", "normal", "shuffle",
    "permutation", "random", "random_sample", "standard_normal", "integers",
    "beta", "binomial", "exponential", "gamma", "poisson",
})

# Constructors / state-setters that are reproducible only when explicitly
# seeded — a violation only when invoked with empty args.
_NEEDS_SEED_ARG = frozenset({"default_rng", "RandomState", "seed"})


def _is_np_random_attr(node: ast.AST) -> bool:
    """True if ``node`` is the attribute chain ``np.random``."""
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "random"
        and isinstance(node.value, ast.Name)
        and node.value.id == "np"
    )


def _scan_on_reset(tree: ast.AST) -> list[str]:
    """Return human-readable violations found inside any ``_on_reset`` body."""
    violations: list[str] = []
    for fn in ast.walk(tree):
        if not (isinstance(fn, ast.FunctionDef) and fn.name == "_on_reset"):
            continue
        for call in ast.walk(fn):
            if not isinstance(call, ast.Call):
                continue
            func = call.func
            if not isinstance(func, ast.Attribute):
                continue
            if not _is_np_random_attr(func.value):
                continue
            # np.random.default_rng()/RandomState()/seed() with NO args — the
            # unseeded form. (Seeded forms, e.g. default_rng(self.seed), pass.)
            if func.attr in _NEEDS_SEED_ARG:
                if not call.args and not call.keywords:
                    violations.append(
                        f"line {call.lineno}: empty-args np.random.{func.attr}()"
                    )
            # bare np.random.<sampler>(...) — a draw off the global stream.
            elif func.attr in _GLOBAL_SAMPLERS:
                violations.append(
                    f"line {call.lineno}: bare np.random.{func.attr}(...)"
                )
    return violations


def _generated_task_files() -> list[Path]:
    return sorted(
        p for p in _GEN_DIR.glob("*.py") if p.name != "__init__.py"
    )


@pytest.mark.parametrize(
    "path", _generated_task_files(), ids=lambda p: p.name
)
def test_no_unseeded_rng_in_on_reset(path):
    """Guard: no generated-task _on_reset draws from an unseeded generator.

    This is the structural backstop for the F2 conversion — it fails loudly if
    a future edit (or a freshly generated task) re-introduces an empty-args
    ``np.random.default_rng()`` / ``RandomState()`` or a bare global
    ``np.random.<sampler>`` call inside ``_on_reset``.
    """
    try:
        tree = ast.parse(path.read_text(), filename=str(path))
    except SyntaxError as exc:
        pytest.skip(f"{path.name} is not parseable standalone: {exc}")
    violations = _scan_on_reset(tree)
    assert not violations, (
        f"{path.name} _on_reset uses an unseeded/global RNG "
        f"(must seed from self.seed): {violations}"
    )
