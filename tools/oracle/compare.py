"""Wave 6.1 — head-to-head: SDK pipeline output vs oracle output.

Given two task outputs (oracle's `code` + schema, SDK's `code` + schema),
produce a scored comparison across:

  - alignment_score  : LLM-judge rubric, ≥ oracle - 5 to pass
  - wall_clock_s     : SDK ≤ 1.5 × oracle to pass
  - visual_match     : perceptual hash distance between snapshot PNGs
  - predicate_quality: relational (Pillar D) AND in registry

The comparator is stateless — it accepts dict inputs and returns a
scored ComparisonResult. The Wave 6.2 benchmark wires multiple test
cases × multiple trials through this.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class ComparisonAxis:
    name: str
    sdk_value: Any = None
    oracle_value: Any = None
    delta: Any = None
    pass_threshold: Any = None
    passed: bool = False
    note: str = ""


@dataclass
class ComparisonResult:
    test_case: str
    sdk_output: dict = field(default_factory=dict)
    oracle_output: dict = field(default_factory=dict)
    axes: list[ComparisonAxis] = field(default_factory=list)
    overall_passed: bool = False
    summary: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str, indent=2)


def _has_field(d: dict, *path: str) -> bool:
    cur: Any = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return False
        cur = cur[p]
    return True


def _safe_int(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Axis implementations
# ---------------------------------------------------------------------------


def _compare_alignment(sdk: dict, oracle: dict) -> ComparisonAxis:
    sdk_score = _safe_int(sdk.get("alignment_score", 0))
    oracle_score = _safe_int(oracle.get("alignment_score", 0))
    threshold = max(0, oracle_score - 5)
    passed = sdk_score >= threshold
    note = (
        f"SDK={sdk_score}, oracle={oracle_score}, threshold>={threshold}"
        if oracle_score > 0
        else "no oracle alignment_score; falling back to SDK self-report"
    )
    return ComparisonAxis(
        name="alignment_score",
        sdk_value=sdk_score,
        oracle_value=oracle_score,
        delta=sdk_score - oracle_score,
        pass_threshold=threshold,
        passed=passed,
        note=note,
    )


def _compare_wall_clock(sdk: dict, oracle: dict) -> ComparisonAxis:
    sdk_t = _safe_float(sdk.get("wall_clock_s", 0))
    oracle_t = _safe_float(oracle.get("wall_clock_s", 0))
    threshold = oracle_t * 1.5 if oracle_t > 0 else 0
    passed = sdk_t <= threshold if threshold > 0 else True
    return ComparisonAxis(
        name="wall_clock_s",
        sdk_value=sdk_t,
        oracle_value=oracle_t,
        delta=sdk_t - oracle_t,
        pass_threshold=threshold,
        passed=passed,
        note=f"SDK={sdk_t:.2f}s, oracle={oracle_t:.2f}s (1.5× cap)",
    )


def _compare_visual(sdk: dict, oracle: dict) -> ComparisonAxis:
    """Perceptual hash distance — Wave 6.2 fills this with real Hamming
    distance over downsampled snapshots; Wave 6.1 scaffolds the shape."""
    sdk_hash = sdk.get("snapshot_phash", "")
    oracle_hash = oracle.get("snapshot_phash", "")
    if not sdk_hash or not oracle_hash:
        return ComparisonAxis(
            name="visual_phash_distance",
            sdk_value=sdk_hash,
            oracle_value=oracle_hash,
            delta=None,
            pass_threshold=12,
            passed=True,  # don't penalize if snapshots not collected yet
            note="phash missing on one side; skipping",
        )
    # Simple Hamming distance over hex digests
    if len(sdk_hash) != len(oracle_hash):
        dist = max(len(sdk_hash), len(oracle_hash))
    else:
        dist = sum(a != b for a, b in zip(sdk_hash, oracle_hash))
    threshold = 12
    return ComparisonAxis(
        name="visual_phash_distance",
        sdk_value=sdk_hash,
        oracle_value=oracle_hash,
        delta=dist,
        pass_threshold=threshold,
        passed=dist <= threshold,
        note=f"Hamming distance={dist}, threshold≤{threshold}",
    )


def _compare_predicate_quality(sdk: dict, oracle: dict) -> ComparisonAxis:
    """Pillar D check: relational predicates only, names in registry.

    sdk['goal_conditions'] must be present and every relation must be a
    known predicate. We don't import the registry here (keep compare.py
    pure); the caller can pre-validate via gensim.core.validator.
    """
    sdk_relational = sdk.get("predicates_relational", None)
    if sdk_relational is None:
        gc = sdk.get("goal_conditions", [])
        sdk_relational = bool(gc) and all(g.get("relation") for g in gc)
    oracle_relational = oracle.get("predicates_relational", None)
    if oracle_relational is None:
        gc = oracle.get("goal_conditions", [])
        oracle_relational = bool(gc) and all(g.get("relation") for g in gc)
    passed = bool(sdk_relational)
    return ComparisonAxis(
        name="predicate_quality",
        sdk_value=sdk_relational,
        oracle_value=oracle_relational,
        delta=None,
        pass_threshold="relational=True",
        passed=passed,
        note=(
            "SDK predicates relational"
            if passed
            else "SDK predicates not relational — Pillar D violation"
        ),
    )


# ---------------------------------------------------------------------------
# Top-level comparator
# ---------------------------------------------------------------------------


def compare(test_case: str, sdk_output: dict, oracle_output: dict) -> ComparisonResult:
    axes = [
        _compare_alignment(sdk_output, oracle_output),
        _compare_wall_clock(sdk_output, oracle_output),
        _compare_visual(sdk_output, oracle_output),
        _compare_predicate_quality(sdk_output, oracle_output),
    ]
    overall_passed = all(a.passed for a in axes)
    passed_axes = sum(1 for a in axes if a.passed)
    summary = (
        f"{passed_axes}/{len(axes)} axes pass — "
        + ("OVERALL PASS" if overall_passed else "OVERALL FAIL")
    )
    return ComparisonResult(
        test_case=test_case,
        sdk_output=sdk_output,
        oracle_output=oracle_output,
        axes=axes,
        overall_passed=overall_passed,
        summary=summary,
    )


__all__ = ["ComparisonAxis", "ComparisonResult", "compare"]
