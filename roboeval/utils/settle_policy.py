"""T3a (2026-06-10) — single source of truth for physics-settling policy.

Before this module, five call sites carried divergent settle params:

  - ``GeometryMixin.settle_environment``      past_n default 1 (NO-OP:
    a flush-placed scene reads static on frame 1 → exits after 1 step)
  - ``KinematicProp.settle_until_static``     past_n default 3
  - ``gensim …/snapshot_rendering.py``        past_n=5, strict=False
  - ``gensim …/phase29_artifact_callbacks``   past_n=5, strict=True
  - ``snapshot_corpus.py``                    hardcoded 20 raw steps

The 2026-06-10 live E2E proved the no-op class: LLM-authored tasks
batch placements with ``settle=False`` + one final
``settle_environment(max_steps=200)`` (the efficient robocasa-style
pattern) — but past_n=1 declared the scene settled after ONE frame.
Randomized / non-flush placement can never be trusted under a
single-frame check.

Policy (RoboCasa + SAGE convergent design):
  - RUNTIME past_n = 3   — placement primitives + env-level settle.
  - SNAPSHOT past_n = 5  — anything that captures state (PNG render,
    artifact probe, validation endpoint probes) uses the stricter
    window to catch slow drift before the picture is taken.

Env overrides (both consumed here, nowhere else):
  - ``ROBOEVAL_SETTLE_PAST_N``  — overrides the RUNTIME default.
  - ``ROBOEVAL_SETTLE_STRICT``  — "1" → SettleNonConvergent on
    non-convergence everywhere.

RoboEval-side module: gensim MAY import this (one-way invariant
D-21A-1 — roboeval never imports gensim).
"""
from __future__ import annotations

import os

# Canonical constants — change HERE, never at call sites.
RUNTIME_PAST_N = 3
SNAPSHOT_PAST_N = 5
RUNTIME_MAX_STEPS = 200
SNAPSHOT_MAX_STEPS = 60

# C1 (2026-06-21) — settle is CONVERGE-TO-STATIC, not fixed-budget. The past-N
# detector already exits the instant the scene reads static for past_n frames;
# the bug was the fixed ceiling (200/60), too small for DENSE scenes which then
# captured MID-SETTLE (residual qvel ~0.2) → non-reproducible verdicts while
# sparse scenes converged. The fix: treat the caller's max_steps as a FLOOR and
# raise the ceiling in proportion to the live object COUNT — a MEASURED scene
# property (more bodies → more contacts → longer to reach past-N static), NOT a
# per-domain or per-asset constant (Pillar A). Convergent scenes still return
# early, so the larger ceiling costs wall-time ONLY on scenes that genuinely
# need it (or that diverge — caught by the loop's NaN/Inf abort). [SAGE step-
# until-static + divergence-abort; robocasa bounded retry.]
SETTLE_CEILING_PER_PROP = 150


def runtime_past_n() -> int:
    """Rolling-window width for runtime settling (placement primitives +
    env-level settle_environment). ≥ 2 by construction — a single-frame
    check is the no-op class this module exists to kill."""
    raw = int(os.environ.get("ROBOEVAL_SETTLE_PAST_N", str(RUNTIME_PAST_N)))
    return max(2, raw)


def snapshot_past_n() -> int:
    """Rolling-window width for state-capture sites (snapshots, probes).
    Never below the runtime window."""
    return max(runtime_past_n(), SNAPSHOT_PAST_N)


def converge_ceiling(n_props: int, floor: int) -> int:
    """Effective step ceiling for a converge-to-static settle (C1).

    The caller's ``floor`` (its old fixed max_steps) is honoured as a MINIMUM;
    the ceiling is raised by ``SETTLE_CEILING_PER_PROP`` per live body so a dense
    scene gets the steps it needs to reach past-N static before capture. Scaling
    is on the MEASURED object count only — no per-domain/per-asset value enters.
    A convergent scene returns long before this; it bounds non-convergent ones.
    """
    try:
        n = max(0, int(n_props))
    except Exception:
        n = 0
    return max(int(floor), int(floor) + SETTLE_CEILING_PER_PROP * n)


def default_strict() -> bool:
    """Fail-loud default — ROBOEVAL_SETTLE_STRICT=1 turns silent
    non-convergence into SettleNonConvergent everywhere."""
    return os.environ.get("ROBOEVAL_SETTLE_STRICT", "0") == "1"


__all__ = [
    "RUNTIME_PAST_N",
    "SNAPSHOT_PAST_N",
    "RUNTIME_MAX_STEPS",
    "SNAPSHOT_MAX_STEPS",
    "SETTLE_CEILING_PER_PROP",
    "runtime_past_n",
    "snapshot_past_n",
    "converge_ceiling",
    "default_strict",
]
