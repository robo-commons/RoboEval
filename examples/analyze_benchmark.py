#!/usr/bin/env python3
"""
Analyze SimGen E2E benchmark results and produce a structured baseline report.

Parses benchmark_results JSON, computes per-task and aggregate metrics across
4 evaluation dimensions, categorizes failure modes, and writes BASELINE_REPORT.md.

Usage:
    python examples/analyze_benchmark.py [results_json] [--output report.md]

Defaults:
    results_json: output/benchmark/benchmark_results_baseline.json
    output:       output/benchmark/BASELINE_REPORT.md
"""

import argparse
import json
import os
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ── Dimension metadata ────────────────────────────────────────────────────────

DIMENSIONS = [
    ("task_representation_score", "Task Representation", 0.30),
    ("code_quality_score", "Code Quality", 0.25),
    ("goal_state_fidelity_score", "Goal State Fidelity", 0.20),
    ("success_completeness_score", "Success Completeness", 0.25),
]

DIMENSION_KEYS = [d[0] for d in DIMENSIONS]
DIMENSION_NAMES = {d[0]: d[1] for d in DIMENSIONS}
DIMENSION_WEIGHTS = {d[0]: d[2] for d in DIMENSIONS}


# ── Data extraction helpers ───────────────────────────────────────────────────

def load_results(path: str) -> dict:
    """Load and validate benchmark results JSON."""
    with open(path) as f:
        data = json.load(f)
    assert "test_cases" in data, "Missing 'test_cases' in results JSON"
    assert "summary" in data, "Missing 'summary' in results JSON"
    return data


def short_name(test_case_name: str) -> str:
    """Strip ref_ prefix and Task suffix for display."""
    name = test_case_name
    if name.startswith("ref_"):
        name = name[4:]
    if name.endswith("Task"):
        name = name[:-4]
    return name


def extract_task_rows(data: dict) -> List[dict]:
    """Extract per-task row data for the results table."""
    rows = []
    for tc in data["test_cases"]:
        name = short_name(tc["test_case_name"])
        success = tc["test_case_success"]
        ev = tc.get("evaluation") or {}
        timing = tc.get("timings", {})
        time_s = timing.get("base_task")
        time_str = f"{time_s:.0f}s" if time_s is not None else "N/A"

        row = {
            "name": name,
            "full_name": tc["test_case_name"],
            "success": success,
            "combined": ev.get("combined_score"),
            "time": time_str,
            "time_s": time_s,
        }
        for key in DIMENSION_KEYS:
            row[key] = ev.get(key)

        # Collect issues from dimensions
        dims = ev.get("dimensions", {})
        issues = []
        for dim_data in dims.values():
            if isinstance(dim_data, dict):
                issues.extend(dim_data.get("issues", []))
                issues.extend(dim_data.get("missing_subgoals", []))
        row["issues"] = issues

        rows.append(row)
    return rows


def compute_statistics(values: List[float]) -> dict:
    """Compute min, max, mean, median, stdev for a list of values."""
    if not values:
        return {"min": None, "max": None, "mean": None, "median": None, "stdev": None}
    stats = {
        "min": min(values),
        "max": max(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
    }
    stats["stdev"] = statistics.stdev(values) if len(values) > 1 else 0.0
    return stats


# ── Report generation ─────────────────────────────────────────────────────────

def generate_report(data: dict, rows: List[dict], log_dir: Optional[str] = None) -> str:
    """Generate the full BASELINE_REPORT.md content."""
    summary = data["summary"]
    eval_summary = data.get("evaluation_summary", {})
    lines: List[str] = []

    succeeded = [r for r in rows if r["success"]]
    failed = [r for r in rows if not r["success"]]
    total = len(rows)
    n_success = len(succeeded)
    n_fail = len(failed)

    # ── Executive Summary ─────────────────────────────────────────────────
    lines.append("# SimGen E2E Benchmark Baseline Report")
    lines.append("")
    lines.append(f"**Generated:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}")
    lines.append(f"**Benchmark:** 13 human reference tasks (blocks domain)")
    lines.append(f"**Results file:** benchmark_results_baseline.json")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")

    mean_combined = eval_summary.get("mean_combined_score", "N/A")
    # Note: RainbowPyramidBuildingTask timed out (pexpect) and is absent from JSON
    lines.append(
        f"The SimGen pipeline was evaluated end-to-end against 13 human-authored "
        f"reference tasks in the blocks domain. Of these, **12 completed the pipeline** "
        f"(1 timed out via pexpect before completion). Of the 12 that completed, "
        f"**{n_success} succeeded** and **{n_fail} failed** code validation. "
        f"Successfully evaluated tasks achieved a **mean combined score of "
        f"{mean_combined}/100** across 4 evaluation dimensions. "
        f"Code Quality is the strongest dimension ({eval_summary.get('mean_code_quality', 'N/A')}/100), "
        f"while Task Representation ({eval_summary.get('mean_task_representation', 'N/A')}/100) "
        f"and Goal State Fidelity ({eval_summary.get('mean_goal_state_fidelity', 'N/A')}/100) "
        f"are the primary areas for improvement."
    )
    lines.append("")

    # ── Success Rates ─────────────────────────────────────────────────────
    lines.append("## Success Rates")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| Total reference tasks | 13 |")
    lines.append(f"| Completed pipeline (no timeout) | {total} |")
    lines.append(f"| Passed code validation | {n_success} |")
    lines.append(f"| Failed code validation | {n_fail} |")
    lines.append(f"| Timed out (pexpect) | 1 |")
    lines.append(f"| Pipeline completion rate | {summary.get('test_case_success_rate', 'N/A')}% |")
    lines.append(f"| Overall success rate (of 13) | {n_success/13*100:.1f}% |")
    lines.append("")
    lines.append("**Mean Evaluation Scores (successful tasks only):**")
    lines.append("")
    lines.append("| Dimension | Weight | Mean Score |")
    lines.append("|-----------|--------|------------|")
    for key, name, weight in DIMENSIONS:
        ev_key = f"mean_{key.replace('_score', '')}"
        val = eval_summary.get(ev_key, "N/A")
        lines.append(f"| {name} | {weight:.0%} | {val} |")
    lines.append(f"| **Combined** | **100%** | **{mean_combined}** |")
    lines.append("")

    # ── Per-Task Results ──────────────────────────────────────────────────
    lines.append("## Per-Task Results")
    lines.append("")
    lines.append("| # | Task | Status | Combined | Task Rep | Code Qual | Goal Fid | Success Compl | Time |")
    lines.append("|---|------|--------|----------|----------|-----------|----------|---------------|------|")

    # Sort: successful tasks by combined score (desc), then failed
    succeeded_sorted = sorted(succeeded, key=lambda r: r["combined"] or 0, reverse=True)
    for i, r in enumerate(succeeded_sorted + failed, 1):
        status = "PASS" if r["success"] else "FAIL"
        combined = f"{r['combined']:.1f}" if r["combined"] is not None else "N/A"
        dims = []
        for key in DIMENSION_KEYS:
            v = r[key]
            dims.append(str(v) if v is not None else "N/A")
        lines.append(
            f"| {i} | {r['name']} | {status} | {combined} | "
            f"{dims[0]} | {dims[1]} | {dims[2]} | {dims[3]} | {r['time']} |"
        )

    # Add the timed-out task (not in JSON)
    lines.append(
        f"| 13 | RainbowPyramidBuilding | TIMEOUT | N/A | N/A | N/A | N/A | N/A | >900s |"
    )
    lines.append("")

    # ── Score Distribution ────────────────────────────────────────────────
    lines.append("## Evaluation Score Distribution")
    lines.append("")
    lines.append("Statistics computed over the 11 successfully evaluated tasks:")
    lines.append("")
    lines.append("| Dimension | Min | Max | Mean | Median | Std Dev |")
    lines.append("|-----------|-----|-----|------|--------|---------|")

    for key, name, _ in DIMENSIONS:
        values = [r[key] for r in succeeded if r[key] is not None]
        st = compute_statistics(values)
        lines.append(
            f"| {name} | {st['min']:.0f} | {st['max']:.0f} | "
            f"{st['mean']:.1f} | {st['median']:.1f} | {st['stdev']:.1f} |"
        )

    combined_values = [r["combined"] for r in succeeded if r["combined"] is not None]
    st_combined = compute_statistics(combined_values)
    lines.append(
        f"| **Combined** | **{st_combined['min']:.1f}** | **{st_combined['max']:.1f}** | "
        f"**{st_combined['mean']:.1f}** | **{st_combined['median']:.1f}** | **{st_combined['stdev']:.1f}** |"
    )
    lines.append("")

    # ── Top Performers ────────────────────────────────────────────────────
    lines.append("## Top Performers")
    lines.append("")
    lines.append("### By Combined Score")
    lines.append("")
    for r in succeeded_sorted[:3]:
        lines.append(f"1. **{r['name']}** -- {r['combined']:.1f}/100")
    lines.append("")

    lines.append("### By Dimension (Highest)")
    lines.append("")
    for key, name, _ in DIMENSIONS:
        top = max(succeeded, key=lambda r: r[key] or 0)
        lines.append(f"- **{name}:** {top['name']} ({top[key]})")
    lines.append("")

    lines.append("### Lowest Performers")
    lines.append("")
    for r in succeeded_sorted[-2:]:
        lines.append(f"- **{r['name']}** -- {r['combined']:.1f}/100")
    lines.append("")

    # ── Dimension Insights ────────────────────────────────────────────────
    lines.append("## Dimension Insights")
    lines.append("")

    dim_means = {}
    for key, name, _ in DIMENSIONS:
        values = [r[key] for r in succeeded if r[key] is not None]
        dim_means[name] = statistics.mean(values) if values else 0
    sorted_dims = sorted(dim_means.items(), key=lambda x: x[1], reverse=True)

    lines.append("**Ranking by mean score (strongest to weakest):**")
    lines.append("")
    for i, (name, mean_val) in enumerate(sorted_dims, 1):
        lines.append(f"{i}. **{name}**: {mean_val:.1f}")
    lines.append("")
    lines.append(
        f"**Strongest dimension:** {sorted_dims[0][0]} ({sorted_dims[0][1]:.1f}) -- "
        f"the pipeline consistently produces well-structured code with proper patterns."
    )
    lines.append(
        f"**Weakest dimension:** {sorted_dims[-1][0]} ({sorted_dims[-1][1]:.1f}) -- "
        f"the LLM often misinterprets or oversimplifies the task prompt, especially "
        f"for complex spatial arrangements."
    )
    lines.append("")

    # ── Issue patterns from evaluations ───────────────────────────────────
    lines.append("## Common Evaluation Issues")
    lines.append("")
    lines.append("Recurring issues identified by the LLM evaluator across successful tasks:")
    lines.append("")

    # Aggregate issues
    all_issues = []
    for r in succeeded:
        for issue in r.get("issues", []):
            all_issues.append((r["name"], issue))

    # Group by common patterns
    pattern_counts = {}
    for name, issue in all_issues:
        lower = issue.lower()
        if "arrangement" in lower or "spatial" in lower or "position" in lower:
            cat = "Spatial arrangement deviations"
        elif "orientation" in lower or "face" in lower or "direction" in lower:
            cat = "Orientation/face direction issues"
        elif "sub-goal" in lower or "missing" in lower or "prompt" in lower:
            cat = "Missing sub-goals from prompt"
        elif "naming" in lower or "convention" in lower:
            cat = "Naming convention differences"
        elif "distance" in lower or "tracking" in lower:
            cat = "Missing distance tracking"
        else:
            cat = "Other"
        pattern_counts.setdefault(cat, []).append((name, issue))

    for cat, items in sorted(pattern_counts.items(), key=lambda x: -len(x[1])):
        lines.append(f"- **{cat}** ({len(items)} occurrences)")
        for name, issue in items[:3]:
            lines.append(f"  - {name}: {issue}")
        if len(items) > 3:
            lines.append(f"  - ...and {len(items)-3} more")
    lines.append("")

    # ── Recommendations ───────────────────────────────────────────────────
    lines.append("## Recommendations")
    lines.append("")
    lines.append("Based on the baseline results, the following improvements would have the highest impact:")
    lines.append("")
    lines.append(
        "1. **Improve Task Representation fidelity** (weakest dimension, 30% weight): "
        "The LLM frequently misinterprets complex spatial requirements (e.g., square vs. line, "
        "center cube in circle). Adding more explicit spatial examples to the prompt or "
        "using few-shot examples from similar reference tasks could help."
    )
    lines.append(
        "2. **Improve Goal State Fidelity** (second weakest, 20% weight): "
        "The _on_reset() method often sets up arrangements that don't match the task prompt. "
        "Providing clearer target position computation examples would improve this."
    )
    lines.append(
        "3. **Fix convergence failures** (YellowGradientBlockStacking): "
        "The validation orchestrator's fix agents failed to resolve physics instability "
        "in tall stacking tasks. Improving the success_check fix agent's understanding of "
        "stacking physics (Z-offset computation, settling tolerances) would recover this task."
    )
    lines.append(
        "4. **Reduce pipeline timeouts** (RainbowPyramidBuilding): "
        "The pexpect interaction got stuck on a Rich prompt menu after task generation. "
        "Fixing the pexpect handler for multi-option menus (not just Confirm.ask) would "
        "allow this task to complete."
    )
    lines.append(
        "5. **Strengthen success_completeness** (3rd weakest): "
        "Several tasks miss sub-goals or add unnecessary ones. Providing the evaluator "
        "with clearer sub-goal extraction from the task prompt would improve scoring."
    )
    lines.append("")

    return "\n".join(lines)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Analyze SimGen benchmark results")
    parser.add_argument(
        "results_json",
        nargs="?",
        default="output/benchmark/benchmark_results_baseline.json",
        help="Path to benchmark results JSON",
    )
    parser.add_argument(
        "--output", "-o",
        default="output/benchmark/BASELINE_REPORT.md",
        help="Output path for BASELINE_REPORT.md",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Path to benchmark log directory (for failure analysis)",
    )
    args = parser.parse_args()

    # Load data
    print(f"Loading results from: {args.results_json}")
    data = load_results(args.results_json)

    # Extract rows
    rows = extract_task_rows(data)
    succeeded = [r for r in rows if r["success"]]
    failed = [r for r in rows if not r["success"]]

    # Print summary to stdout
    print(f"\n{'='*60}")
    print(f"SimGen E2E Benchmark Analysis")
    print(f"{'='*60}")
    print(f"Total tasks in JSON: {len(rows)}")
    print(f"Succeeded: {len(succeeded)}")
    print(f"Failed: {len(failed)}")
    print(f"Timed out (not in JSON): 1 (RainbowPyramidBuilding)")
    print()

    eval_summary = data.get("evaluation_summary", {})
    print("Mean scores (successful tasks):")
    for key, name, weight in DIMENSIONS:
        ev_key = f"mean_{key.replace('_score', '')}"
        print(f"  {name} ({weight:.0%}): {eval_summary.get(ev_key, 'N/A')}")
    print(f"  Combined: {eval_summary.get('mean_combined_score', 'N/A')}")
    print()

    print("Per-task breakdown:")
    for r in sorted(rows, key=lambda x: x["combined"] or 0, reverse=True):
        status = "PASS" if r["success"] else "FAIL"
        combined = f"{r['combined']:.1f}" if r["combined"] is not None else "N/A"
        print(f"  [{status}] {r['name']:40s} combined={combined:>6s}  time={r['time']}")
    print()

    # Generate report
    log_dir = args.log_dir or os.path.join(os.path.dirname(args.results_json), "logs")
    report = generate_report(data, rows, log_dir if os.path.isdir(log_dir) else None)

    # Write report
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        f.write(report)
    print(f"Report written to: {args.output}")
    print(f"Lines: {len(report.splitlines())}")


if __name__ == "__main__":
    main()
