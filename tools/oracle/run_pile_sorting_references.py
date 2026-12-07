"""Generate Claude oracle references for the 3 pile_sorting prompts.

Runs base + mod1 + mod2 through `claude -p` (subscription auth) to
produce reference task definitions the SDK output is compared against.

Prompts mirror examples/benchmark_runner.py:1148-1155 verbatim.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from oracle.run_oracle import (
    OracleTrial,
    _build_user_message,
    _fetch_context_blocks,
    _load_system_prompt,
    invoke_oracle,
    save_trial,
)

# Pile_sorting prompts — verbatim from examples/benchmark_runner.py:1148
PROMPTS = {
    "pile_sorting_base": (
        "sort piles of blocks by color into separated bunches"
    ),
    "pile_sorting_mod1": (
        "Now change the blocks to different types including letters, numbers, "
        "and colors mixed together and sort them into their respective piles "
        "e.g. numbers into number pile, colors into color pile"
    ),
    "pile_sorting_mod2": (
        "Now take this sorting and swap one block from each pile into another "
        "pile so that each pile has one outlier block from another category"
    ),
}


def _patch_test_case(case_name: str, prompt: str) -> None:
    """Inject a prompt into the _TEST_CASES catalog at runtime so the
    standard invoke_oracle code path works unchanged."""
    from oracle import run_oracle as ro
    ro._TEST_CASES[case_name] = {"prompt": prompt, "domain": "blocks"}


def _run_one(case_name: str, prompt: str, trial_id: int,
             timeout_s: int = 480) -> dict:
    _patch_test_case(case_name, prompt)
    t0 = time.perf_counter()
    trial = invoke_oracle(case_name, trial_id=trial_id, timeout_s=timeout_s)
    elapsed = time.perf_counter() - t0
    save_trial(trial)
    return {
        "case": case_name,
        "trial_id": trial_id,
        "ok": trial.ok,
        "error": trial.error,
        "elapsed_s": round(elapsed, 2),
        "has_code": bool(trial.output.get("code")),
        "task_name": trial.output.get("task_name", ""),
        "alignment_signals": {
            "has_task_description": bool(trial.output.get("task_description")),
            "has_language_instruction": bool(trial.output.get("language_instruction")),
            "has_goal_conditions": bool(trial.output.get("goal_conditions")),
            "has_initial_state": bool(trial.output.get("initial_state")),
            "assets_used": trial.output.get("assets_used", []),
        },
    }


def main() -> int:
    print("[oracle][pile_sorting] launching 3 prompts in parallel...", file=sys.stderr)
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {
            pool.submit(_run_one, name, prompt, 1): name
            for name, prompt in PROMPTS.items()
        }
        for fut in as_completed(futures):
            name = futures[fut]
            try:
                r = fut.result()
                results.append(r)
                print(
                    f"[oracle][done] {r['case']} ok={r['ok']} "
                    f"elapsed_s={r['elapsed_s']} task_name={r['task_name']!r}",
                    file=sys.stderr,
                )
            except Exception as exc:
                results.append({
                    "case": name, "ok": False, "error": str(exc),
                })
                print(f"[oracle][fail] {name}: {exc}", file=sys.stderr)

    # Ordered output
    order = list(PROMPTS.keys())
    results.sort(key=lambda r: order.index(r["case"]) if r["case"] in order else 99)
    print(json.dumps(results, indent=2, default=str))
    return 0 if all(r.get("ok") for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
