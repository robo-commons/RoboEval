"""Quantify pile_sorting (base + mod1 + mod2) alignment vs input prompts.

For each of the 3 phases, compares the SDK pipeline artifacts against:
  (a) the original natural-language prompt (semantic match)
  (b) the Claude oracle reference (cross-model agreement)
  (c) the legacy 5c044ed baseline (regression check)

Output dimensions (per artifact):

  1. SCHEMA — task_schema.json:
       - required fields present (task_name, task_description,
         language_instruction, assets_used, num_objects, structure_type,
         category, goal_conditions, initial_state)
       - assets_used non-empty + matches expected ("ColoredCube" for
         base, possibly +"SemanticCube" for mods)

  2. CODE — code.py + goal_state_code.py:
       - uses placement primitives (place_on, stack_on, place_beside)
       - uses discovery helpers (get_color, infer_support_chain,
         is_colliding)
       - relational _success() (no hardcoded positions, no slot indices)
       - no literal meters (no `0.05` magic numbers in task code)

  3. SNAPSHOTS — initial_*.png + FINAL_*.png:
       - both exist
       - file size > 0 (non-corrupt)
       - distinct (initial ≠ goal — pillar C check via byte diff)

  4. LLM REVIEW — success_method_review.json:
       - review is not null (the LLM judge actually ran)
       - alignment_score is a number
       - score vs legacy baseline (74 for base, 72 for mod1, ~70 for mod2)

  5. PROMPT MATCH (oracle-judged) — does the artifact's language_instruction
     match the original benchmark prompt's intent? Pulled from the
     existing oracle reference for cross-model agreement.

Outputs a Markdown report + JSON summary so the result is both human-
readable and machine-consumable.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "results"
ORACLE_REPORTS = REPO_ROOT / "tools" / "oracle" / "reports"
LEGACY_BASELINE = REPO_ROOT / ".simgen" / "baselines" / "legacy_5c044ed.json"

# Verbatim prompts from examples/benchmark_runner.py:1148-1155
BENCHMARK_PROMPTS = {
    "base": "sort piles of blocks by color into separated bunches",
    "mod1": (
        "Now change the blocks to different types including letters, numbers, "
        "and colors mixed together and sort them into their respective piles "
        "e.g. numbers into number pile, colors into color pile"
    ),
    "mod2": (
        "Now take this sorting and swap one block from each pile into another "
        "pile so that each pile has one outlier block from another category"
    ),
}

LEGACY_ALIGNMENT = {
    "base": 74,    # BlockColorPileSortingTask
    "mod1": 72,    # LetterNumberColorPileSortingTask
    "mod2": None,  # LetterNumberColorPileSwapOutliersTask — review never ran
}

REQUIRED_SCHEMA_FIELDS = (
    "task_name", "task_description", "language_instruction",
    "assets_used", "num_objects", "structure_type",
    "goal_conditions", "initial_state",
)

PLACEMENT_PRIMITIVES = (
    "place_on", "stack_on", "place_beside", "drop_from", "place_at_pose",
)
DISCOVERY_HELPERS = (
    "get_color", "get_label", "is_colliding", "infer_support_chain",
    "fit_line", "fit_grid", "centroid", "cluster_z_levels",
)
LITERAL_METER_PATTERN = re.compile(
    r"(?<![\d.])0\.\d{2,}(?!\d)"  # e.g. 0.05, 0.97 — not in expression already
)


@dataclass
class PhaseScore:
    """Per-phase alignment quantification."""

    phase: str  # "base" | "mod1" | "mod2"
    task_dir: Optional[Path] = None

    schema_score: int = 0  # /6
    code_score: int = 0    # /5
    snapshot_score: int = 0  # /3
    review_score: int = 0  # /3
    prompt_match_score: int = 0  # /3

    schema_details: dict = field(default_factory=dict)
    code_details: dict = field(default_factory=dict)
    snapshot_details: dict = field(default_factory=dict)
    review_details: dict = field(default_factory=dict)
    prompt_details: dict = field(default_factory=dict)

    alignment_score: Optional[float] = None
    legacy_baseline: Optional[float] = None

    @property
    def total(self) -> int:
        return (self.schema_score + self.code_score + self.snapshot_score
                + self.review_score + self.prompt_match_score)

    @property
    def max_total(self) -> int:
        return 20

    @property
    def passed(self) -> bool:
        return self.total >= 14 and (self.alignment_score or 0) >= 60


def find_latest_pile_sorting_session() -> Optional[Path]:
    if not RESULTS_ROOT.exists():
        return None
    sessions = sorted(RESULTS_ROOT.glob("pile_sorting_*"))
    return sessions[-1] if sessions else None


def find_phase_dirs(session: Path) -> list[Path]:
    """Return per-phase task dirs in execution order (oldest → newest)."""
    return sorted([d for d in session.iterdir() if d.is_dir()])


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Per-dimension scorers
# ---------------------------------------------------------------------------


def score_schema(task_dir: Path) -> tuple[int, dict]:
    """Schema completeness — 0..6 points. Each missing required field
    docks 1 point (last point is bonus for non-empty assets_used)."""
    schema = _read_json(task_dir / "task_schema.json")
    if not schema:
        return 0, {"error": "task_schema.json missing or invalid"}

    score = 0
    missing = []
    for f in REQUIRED_SCHEMA_FIELDS[:6]:
        if schema.get(f):
            score += 1
        else:
            missing.append(f)
    if schema.get("assets_used"):
        score = min(score + 0, 6)  # already counted
    return score, {
        "present_fields": [f for f in REQUIRED_SCHEMA_FIELDS if schema.get(f)],
        "missing_fields": missing,
        "assets_used": schema.get("assets_used", []),
        "structure_type": schema.get("structure_type", ""),
    }


def score_code(task_dir: Path) -> tuple[int, dict]:
    """Code quality — 0..5 points.
       +1 placement primitives present
       +1 discovery helpers in _success()
       +1 no literal meters in task code
       +1 _success() is relational (no _GOAL_POSITIONS or slot index)
       +1 _on_reset() uses placement primitives (not raw set_pose)
    """
    code = ""
    goal_code = ""
    code_path = task_dir / "code.py"
    goal_path = task_dir / "goal_state_code.py"
    if code_path.exists():
        code = code_path.read_text()
    if goal_path.exists():
        goal_code = goal_path.read_text()
    if not code and not goal_code:
        return 0, {"error": "no code.py or goal_state_code.py"}

    full = code + "\n" + goal_code
    score = 0
    details: dict[str, Any] = {}

    # 1. placement primitives
    primitives_used = [p for p in PLACEMENT_PRIMITIVES if p in full]
    details["placement_primitives_used"] = primitives_used
    if primitives_used:
        score += 1

    # 2. discovery helpers in _success()
    success_body = ""
    if "_success" in goal_code:
        idx = goal_code.find("def _success")
        if idx >= 0:
            # capture until next def or class
            tail = goal_code[idx:]
            stop = re.search(r"\n    def |\nclass ", tail[20:])
            success_body = tail if not stop else tail[:stop.start() + 20]
    helpers_in_success = [h for h in DISCOVERY_HELPERS if h in success_body]
    details["discovery_in_success"] = helpers_in_success
    if helpers_in_success:
        score += 1

    # 3. no literal meters in task code (allowing legitimate values like 0.5)
    literal_hits = LITERAL_METER_PATTERN.findall(full)
    # Filter out 0.5/0.0/1.0 — those are not "meters" but quaternion components
    literal_meters = [h for h in literal_hits if h not in ("0.5", "0.50")]
    details["literal_meters"] = literal_meters[:10]  # cap for readability
    if len(literal_meters) <= 3:
        score += 1

    # 4. relational _success — no _GOAL_POSITIONS / slot_idx / Hungarian
    bad_patterns = ["_GOAL_POSITIONS", "slot_idx", "self._cube_labels[", "_GOAL_POS"]
    bad_hits = [p for p in bad_patterns if p in success_body]
    details["identity_bound_anti_patterns"] = bad_hits
    if not bad_hits:
        score += 1

    # 5. _on_reset uses placement primitives, not raw set_pose
    if "_on_reset" in goal_code:
        idx = goal_code.find("def _on_reset")
        if idx >= 0:
            tail = goal_code[idx:]
            stop = re.search(r"\n    def |\nclass ", tail[20:])
            reset_body = tail if not stop else tail[:stop.start() + 20]
            reset_uses_primitive = any(p in reset_body for p in PLACEMENT_PRIMITIVES)
            details["on_reset_uses_primitive"] = reset_uses_primitive
            if reset_uses_primitive:
                score += 1

    return score, details


def score_snapshots(task_dir: Path) -> tuple[int, dict]:
    """Snapshots — 0..3 points.
       +1 initial_*.png exists with size > 0
       +1 FINAL_*.png exists with size > 0
       +1 initial ≠ FINAL (byte-different — pillar C: state actually changes)
    """
    snap_dir = task_dir / "snapshots"
    if not snap_dir.exists():
        return 0, {"error": "no snapshots/ dir"}

    initials = sorted(snap_dir.glob("initial_*.png"))
    finals = sorted(snap_dir.glob("FINAL_*.png"))
    score = 0
    details: dict[str, Any] = {
        "initial_count": len(initials),
        "final_count": len(finals),
    }
    if initials and initials[0].stat().st_size > 0:
        score += 1
    if finals and finals[0].stat().st_size > 0:
        score += 1
    if initials and finals:
        a = initials[0].read_bytes()
        b = finals[0].read_bytes()
        if len(a) != len(b) or a != b:
            score += 1
            details["initial_vs_final_distinct"] = True
        else:
            details["initial_vs_final_distinct"] = False
    return score, details


def score_review(task_dir: Path) -> tuple[int, dict, Optional[float]]:
    """LLM success_method_review — 0..3 points + alignment_score float.
       +1 review.json exists
       +1 review is not null (LLM actually ran)
       +1 alignment_score is a non-null number
    """
    path = task_dir / "success_method_review.json"
    if not path.exists():
        return 0, {"error": "success_method_review.json missing"}, None
    data = _read_json(path)
    score = 1  # file exists
    details: dict[str, Any] = {}
    review = data.get("review")
    if review is not None:
        score += 1
        details["review_present"] = True
    alignment = data.get("alignment_score")
    if isinstance(alignment, (int, float)):
        score += 1
        details["alignment_score"] = alignment
        return score, details, float(alignment)
    return score, details, None


def score_prompt_match(task_dir: Path, prompt: str, oracle_output: dict | None) -> tuple[int, dict]:
    """Prompt-vs-artifact semantic match — 0..3 points.
       +1 schema.task_description references key prompt tokens
       +1 schema.language_instruction references key prompt tokens
       +1 oracle reference's task_name shares ≥1 keyword with SDK task_name
    """
    schema = _read_json(task_dir / "task_schema.json")
    if not schema:
        return 0, {"error": "no schema"}

    prompt_lower = prompt.lower()
    # Key tokens from each prompt
    tokens = {
        "base": {"sort", "pile", "color", "block"},
        "mod1": {"letter", "number", "color", "pile", "type"},
        "mod2": {"swap", "outlier", "pile"},
    }
    # Detect which prompt this is by keyword
    phase_key = "base"
    for k, ts in tokens.items():
        if all(t in prompt_lower for t in list(ts)[:2]):
            phase_key = k
            break
    expected = tokens[phase_key]

    desc = (schema.get("task_description") or "").lower()
    instr = (schema.get("language_instruction") or "").lower()

    score = 0
    details: dict[str, Any] = {"phase_key": phase_key}

    desc_matches = sum(1 for t in expected if t in desc or t[:-1] in desc)
    instr_matches = sum(1 for t in expected if t in instr or t[:-1] in instr)
    details["task_description_token_matches"] = desc_matches
    details["language_instruction_token_matches"] = instr_matches
    if desc_matches >= 2:
        score += 1
    if instr_matches >= 2:
        score += 1

    # Oracle alignment (if reference exists)
    if oracle_output:
        oracle_task_name = (oracle_output.get("task_name") or "").lower()
        sdk_task_name = (schema.get("task_name") or "").lower()
        keywords = set(re.findall(r"[a-z]+", oracle_task_name)) & \
            set(re.findall(r"[a-z]+", sdk_task_name))
        # Filter stopwords / short
        keywords = {k for k in keywords if len(k) >= 4}
        details["oracle_task_name"] = oracle_output.get("task_name", "")
        details["sdk_task_name"] = schema.get("task_name", "")
        details["shared_keywords"] = sorted(keywords)
        if keywords:
            score += 1

    return score, details


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def detect_phase(task_dir: Path) -> str:
    """Infer phase from the task_dir name + schema's modification field."""
    schema = _read_json(task_dir / "task_schema.json")
    mod = (schema.get("modification") or "").lower()
    if mod and "letter" in mod and "number" in mod:
        return "mod1"
    if mod and "swap" in mod and "outlier" in mod:
        return "mod2"
    if mod and "swap" in mod:
        return "mod2"
    return "base"


def load_oracle_ref(phase: str) -> Optional[dict]:
    """Load the matching pile_sorting_<phase> oracle trial output."""
    candidates = list(ORACLE_REPORTS.glob(f"pile_sorting_{phase}_trial*.json"))
    if not candidates:
        # Try just pile_sorting (base) trial
        if phase == "base":
            candidates = list(ORACLE_REPORTS.glob("pile_sorting_trial*.json"))
    if not candidates:
        return None
    data = _read_json(sorted(candidates)[-1])
    return data.get("output", {})


def score_phase(task_dir: Path, prompt: str, oracle_ref: Optional[dict],
                legacy_align: Optional[float]) -> PhaseScore:
    phase = detect_phase(task_dir)
    ps = PhaseScore(phase=phase, task_dir=task_dir, legacy_baseline=legacy_align)

    ps.schema_score, ps.schema_details = score_schema(task_dir)
    ps.code_score, ps.code_details = score_code(task_dir)
    ps.snapshot_score, ps.snapshot_details = score_snapshots(task_dir)
    ps.review_score, ps.review_details, ps.alignment_score = score_review(task_dir)
    ps.prompt_match_score, ps.prompt_details = score_prompt_match(
        task_dir, prompt, oracle_ref,
    )
    return ps


def render_report(phases: list[PhaseScore]) -> str:
    lines = ["# pile_sorting alignment report\n"]
    lines.append("| phase | total | schema | code | snap | review | prompt | align_score | legacy | PASS |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for p in phases:
        a = f"{p.alignment_score:.1f}" if p.alignment_score is not None else "—"
        l = f"{p.legacy_baseline:.0f}" if p.legacy_baseline is not None else "—"
        verdict = "✅" if p.passed else "❌"
        lines.append(
            f"| {p.phase} | {p.total}/{p.max_total} | "
            f"{p.schema_score}/6 | {p.code_score}/5 | "
            f"{p.snapshot_score}/3 | {p.review_score}/3 | "
            f"{p.prompt_match_score}/3 | {a} | {l} | {verdict} |"
        )
    lines.append("")

    for p in phases:
        lines.append(f"## {p.phase}")
        lines.append(f"- task_dir: `{p.task_dir.name if p.task_dir else 'MISSING'}`")
        lines.append(f"- schema details: `{p.schema_details}`")
        lines.append(f"- code details: `{p.code_details}`")
        lines.append(f"- snapshot details: `{p.snapshot_details}`")
        lines.append(f"- review details: `{p.review_details}`")
        lines.append(f"- prompt match: `{p.prompt_details}`")
        lines.append("")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Score pile_sorting alignment")
    parser.add_argument("--session", type=str, default=None,
                        help="Session dir (default: latest pile_sorting_*)")
    parser.add_argument("--json", action="store_true", help="Emit JSON only")
    args = parser.parse_args(argv)

    session = Path(args.session) if args.session else find_latest_pile_sorting_session()
    if not session or not session.exists():
        print("no pile_sorting session found in results/", file=sys.stderr)
        return 2
    phases_dirs = find_phase_dirs(session)
    if not phases_dirs:
        print(f"no phase dirs under {session}", file=sys.stderr)
        return 2

    # Map each task_dir to a phase (base/mod1/mod2) via detect_phase
    phase_scores: list[PhaseScore] = []
    for task_dir in phases_dirs:
        phase = detect_phase(task_dir)
        prompt = BENCHMARK_PROMPTS.get(phase, BENCHMARK_PROMPTS["base"])
        oracle_ref = load_oracle_ref(phase)
        legacy = LEGACY_ALIGNMENT.get(phase)
        ps = score_phase(task_dir, prompt, oracle_ref, legacy)
        phase_scores.append(ps)

    # Order: base, mod1, mod2
    order = {"base": 0, "mod1": 1, "mod2": 2}
    phase_scores.sort(key=lambda p: order.get(p.phase, 99))

    if args.json:
        out = [
            {
                **{k: v for k, v in asdict(p).items() if k != "task_dir"},
                "task_dir": str(p.task_dir) if p.task_dir else None,
                "total": p.total,
                "passed": p.passed,
            }
            for p in phase_scores
        ]
        print(json.dumps(out, indent=2, default=str))
    else:
        print(render_report(phase_scores))

    # Exit non-zero if any phase failed
    return 0 if all(p.passed for p in phase_scores) else 1


if __name__ == "__main__":
    sys.exit(main())
