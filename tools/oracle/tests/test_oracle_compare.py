"""Wave 6.1 — oracle harness + comparator tests.

Tests run offline (no Anthropic API) — invoke_oracle is exercised with
the API-key-missing path; comparator is exercised with synthetic dicts.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from oracle.compare import compare
from oracle.run_oracle import (
    OracleTrial,
    _extract_json_object,
    get_test_case,
    invoke_oracle,
    list_test_cases,
    load_trial,
    save_trial,
)


# ---------------------------------------------------------------------------
# Test-case catalog
# ---------------------------------------------------------------------------


def test_list_test_cases_returns_ten():
    cases = list_test_cases()
    assert len(cases) == 10
    assert "pile_sorting" in cases
    assert "pyramid_construction" in cases


def test_get_test_case_returns_prompt_and_domain():
    c = get_test_case("pile_sorting")
    assert "prompt" in c
    assert "domain" in c
    assert c["domain"] == "blocks"


def test_get_test_case_unknown_raises():
    with pytest.raises(KeyError, match="unknown test case"):
        get_test_case("nonexistent")


# ---------------------------------------------------------------------------
# JSON extraction from oracle response
# ---------------------------------------------------------------------------


def test_extract_json_from_fenced_block():
    text = (
        "Some reasoning here.\n"
        "```json\n"
        '{"task_name": "X", "assets_used": ["ColoredCube"]}\n'
        "```\n"
        "Trailing prose."
    )
    obj = _extract_json_object(text)
    assert obj["task_name"] == "X"
    assert obj["assets_used"] == ["ColoredCube"]


def test_extract_json_from_raw_text():
    text = 'Reasoning\n{"task_name": "Y"}\nMore reasoning'
    obj = _extract_json_object(text)
    assert obj == {"task_name": "Y"}


def test_extract_json_falls_back_to_raw_on_unparseable():
    text = "no json here"
    obj = _extract_json_object(text)
    assert "_raw" in obj


# ---------------------------------------------------------------------------
# invoke_oracle — API-key-missing path
# ---------------------------------------------------------------------------


def test_invoke_oracle_missing_claude_binary_returns_error(monkeypatch):
    """When `claude` is not on PATH, invoke_oracle returns a structured
    error without raising. This is the Wave 6.1-revised contract — the
    oracle is a subprocess call against the user's Claude Code CLI,
    not an Anthropic API call."""
    trial = invoke_oracle(
        "pile_sorting", trial_id=1, claude_bin="/nonexistent/claude_bin_xyz",
    )
    assert trial.error
    assert "not found" in trial.error.lower() or "claude" in trial.error.lower()
    assert trial.test_case == "pile_sorting"
    assert trial.trial_id == 1


# ---------------------------------------------------------------------------
# Trial save/load round-trip
# ---------------------------------------------------------------------------


def test_save_and_load_trial_roundtrip(tmp_path, monkeypatch):
    from oracle import run_oracle as ro
    monkeypatch.setattr(ro, "REPORTS_DIR", tmp_path)
    trial = OracleTrial(
        test_case="pile_sorting",
        trial_id=42,
        prompt="sort blocks",
        model="claude-opus-4-7",
        elapsed_s=3.14,
        output={"task_name": "X"},
    )
    path = save_trial(trial)
    assert path.exists()
    loaded = load_trial("pile_sorting", 42)
    assert loaded is not None
    assert loaded.test_case == "pile_sorting"
    assert loaded.elapsed_s == 3.14
    assert loaded.output["task_name"] == "X"


def test_load_trial_missing_returns_none(tmp_path, monkeypatch):
    from oracle import run_oracle as ro
    monkeypatch.setattr(ro, "REPORTS_DIR", tmp_path)
    assert load_trial("pile_sorting", 999) is None


# ---------------------------------------------------------------------------
# Comparator
# ---------------------------------------------------------------------------


def test_compare_all_axes_pass():
    sdk = {
        "alignment_score": 78,
        "wall_clock_s": 90,
        "snapshot_phash": "abcdef01" * 4,  # 32 hex chars
        "goal_conditions": [{"relation": "is_red"}],
    }
    oracle = {
        "alignment_score": 80,
        "wall_clock_s": 60,
        "snapshot_phash": "abcdef01" * 4,
        "goal_conditions": [{"relation": "is_red"}],
    }
    result = compare("pile_sorting", sdk, oracle)
    assert result.overall_passed is True
    assert "OVERALL PASS" in result.summary
    # Each axis populated
    names = [a.name for a in result.axes]
    assert "alignment_score" in names
    assert "wall_clock_s" in names
    assert "visual_phash_distance" in names
    assert "predicate_quality" in names


def test_compare_alignment_fails_when_sdk_too_low():
    sdk = {"alignment_score": 50, "goal_conditions": [{"relation": "is_red"}]}
    oracle = {"alignment_score": 80, "goal_conditions": [{"relation": "is_red"}]}
    result = compare("pile_sorting", sdk, oracle)
    align = next(a for a in result.axes if a.name == "alignment_score")
    assert align.passed is False
    assert result.overall_passed is False


def test_compare_wall_clock_fails_when_sdk_too_slow():
    sdk = {"alignment_score": 80, "wall_clock_s": 200, "goal_conditions": [{"relation": "x"}]}
    oracle = {"alignment_score": 80, "wall_clock_s": 60, "goal_conditions": [{"relation": "x"}]}
    result = compare("p", sdk, oracle)
    wc = next(a for a in result.axes if a.name == "wall_clock_s")
    assert wc.passed is False  # 200 > 60 * 1.5 = 90
    assert result.overall_passed is False


def test_compare_predicate_quality_fails_on_empty_goals():
    sdk = {"alignment_score": 80, "goal_conditions": []}
    oracle = {"alignment_score": 80, "goal_conditions": [{"relation": "x"}]}
    result = compare("p", sdk, oracle)
    pq = next(a for a in result.axes if a.name == "predicate_quality")
    assert pq.passed is False


def test_compare_visual_phash_hamming_distance():
    """Two snapshots identical → distance 0 → passes."""
    sdk = {
        "alignment_score": 80,
        "snapshot_phash": "abcd1234",
        "goal_conditions": [{"relation": "x"}],
    }
    oracle = {
        "alignment_score": 80,
        "snapshot_phash": "abcd5678",  # differs in last 4 hex chars
        "goal_conditions": [{"relation": "x"}],
    }
    result = compare("p", sdk, oracle)
    vis = next(a for a in result.axes if a.name == "visual_phash_distance")
    assert vis.delta == 4  # 4 hex positions differ
    assert vis.passed is True  # 4 < 12 threshold


def test_compare_visual_phash_missing_does_not_fail():
    """When phash unavailable, axis returns passed=True (don't block)."""
    sdk = {"alignment_score": 80, "goal_conditions": [{"relation": "x"}]}
    oracle = {"alignment_score": 80, "goal_conditions": [{"relation": "x"}]}
    result = compare("p", sdk, oracle)
    vis = next(a for a in result.axes if a.name == "visual_phash_distance")
    assert vis.passed is True
    assert "phash missing" in vis.note


def test_compare_summary_counts_passed_axes():
    sdk = {
        "alignment_score": 50,  # fails
        "wall_clock_s": 30,     # passes (<60*1.5)
        "goal_conditions": [{"relation": "x"}],
    }
    oracle = {
        "alignment_score": 80,
        "wall_clock_s": 60,
        "goal_conditions": [{"relation": "x"}],
    }
    result = compare("p", sdk, oracle)
    # 3/4 axes pass (alignment fails)
    assert "3/4" in result.summary
    assert "OVERALL FAIL" in result.summary


def test_compare_to_json_roundtrip():
    sdk = {"alignment_score": 80, "goal_conditions": [{"relation": "x"}]}
    oracle = {"alignment_score": 80, "goal_conditions": [{"relation": "x"}]}
    result = compare("pile_sorting", sdk, oracle)
    s = result.to_json()
    parsed = json.loads(s)
    assert parsed["test_case"] == "pile_sorting"
    assert "axes" in parsed
    assert len(parsed["axes"]) == 4
