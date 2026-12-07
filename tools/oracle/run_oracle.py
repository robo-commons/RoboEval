"""Wave 6.1 — oracle harness: Claude via Claude Code subprocess.

The oracle's job is to be the **gold-standard baseline** that the SDK
pipeline competes against. We give Claude the same test-case prompt + the
same MCP tool surface description (5-tier hydration), and grade the
resulting task code by the same validation pipeline.

Bump-gate: SDK output matches oracle on ≥80% of test cases × 10 trials.

CLI:
    python tools/oracle/run_oracle.py pile_sorting
    python tools/oracle/run_oracle.py pile_sorting --trials 3
    python tools/oracle/run_oracle.py --list-cases

Per D-28O-15 (REVISED 2026-05-19): `claude -p` subprocess against the
user's Claude Code subscription auth (Pro/Max plan). The prior version
of D-28O-15 used the Anthropic API directly via `anthropic` Python SDK;
this required ANTHROPIC_API_KEY and pay-per-token billing. The
subprocess path uses subscription OAuth (auth source verified via
``claude auth status`` — ``authMethod: claude.ai``, ``subscriptionType:
max``) so billing is absorbed by the existing subscription.

Contamination control: ``--tools "" --disable-slash-commands
--strict-mcp-config --no-session-persistence`` strips skills/tools/MCP/
disk-write surface area. ``--bare`` is INTENTIONALLY NOT used — that
flag forces ANTHROPIC_API_KEY-only auth and would defeat the
subscription-billing migration.

Safety: ``--max-budget-usd`` per-call cap protects against runaway
spend on the off-chance a future Anthropic billing change reroutes
headless calls (e.g. post-2026-06-15 Agent SDK credit pool exhaustion).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("oracle")

ORACLE_ROOT = Path(__file__).parent
PROMPTS_DIR = ORACLE_ROOT / "oracle_prompts"
REPORTS_DIR = ORACLE_ROOT / "reports"


@dataclass
class OracleTrial:
    """Single oracle invocation result."""

    test_case: str
    trial_id: int
    prompt: str
    model: str
    elapsed_s: float
    output: dict = field(default_factory=dict)
    error: Optional[str] = None
    cached: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.output)


# ---------------------------------------------------------------------------
# Test-case catalog (the 10 benchmark cases)
# ---------------------------------------------------------------------------


_TEST_CASES = {
    "pile_sorting": {
        "prompt": "Sort piles of blocks by color into separated bunches.",
        "domain": "blocks",
    },
    "pyramid_construction": {
        "prompt": "Stack 4 cubes into a 2-2 pyramid (2 on bottom, 2 on top).",
        "domain": "blocks",
    },
    "stack_and_modify": {
        "prompt": "Stack 3 cubes by color; then modify the goal to swap top two.",
        "domain": "blocks",
    },
    "progressive_tower": {
        "prompt": "Build a 4-cube tower one block at a time.",
        "domain": "blocks",
    },
    "block_stacking_to_pyramid_building": {
        "prompt": "Start with stacked blocks; rearrange into a pyramid.",
        "domain": "blocks",
    },
    "semantic_spelling": {
        "prompt": "Arrange labeled cubes to spell 'CAT' left to right.",
        "domain": "blocks",
    },
    "circle_test": {
        "prompt": "Arrange 4 cubes in a circular pattern around a center point.",
        "domain": "blocks",
    },
    "block_alignment": {
        "prompt": "Align 3 cubes in a straight line, evenly spaced.",
        "domain": "blocks",
    },
    "multiple_stacks": {
        "prompt": "Build two separate 2-cube stacks at different table positions.",
        "domain": "blocks",
    },
    "evolution_revert_and_extend": {
        "prompt": "Stack blocks, then revert to base, then extend with one more.",
        "domain": "blocks",
    },
}


def list_test_cases() -> list[str]:
    return sorted(_TEST_CASES.keys())


def get_test_case(name: str) -> dict:
    if name not in _TEST_CASES:
        raise KeyError(
            f"unknown test case {name!r}. Known: {list_test_cases()}"
        )
    return dict(_TEST_CASES[name])


# ---------------------------------------------------------------------------
# Oracle invocation — Anthropic API
# ---------------------------------------------------------------------------


def _load_system_prompt() -> str:
    path = PROMPTS_DIR / "oracle_system.md"
    return path.read_text() if path.exists() else ""


def _build_user_message(prompt: str, domain: str, context_blocks: dict) -> str:
    """Render the user-side message with 5-tier hydration sections."""
    sections = [f"<task_prompt>\n{prompt}\n</task_prompt>"]
    sections.append(f"<domain>{domain}</domain>")
    for name, content in context_blocks.items():
        if content:
            sections.append(f"<{name}>\n{content}\n</{name}>")
    return "\n\n".join(sections)


def _fetch_context_blocks(domain: str) -> dict:
    """Pull the same 5-tier blocks the SDK pipeline gives codegen.

    Returns a dict mapping section-name → string content. Sections present
    only when the underlying source is importable in this env.
    """
    out: dict[str, str] = {}
    try:
        from gensim.adapters.mcp.tools import _list_assets_handler
        assets = _list_assets_handler(domain=domain)
        out["asset_facts"] = json.dumps(assets, default=str, indent=2)
    except Exception:
        pass
    try:
        from gensim.adapters.mcp.tools import _query_available_conditionals_handler
        preds = _query_available_conditionals_handler(domain=domain)
        out["predicate_facts"] = json.dumps(preds, default=str, indent=2)
    except Exception:
        pass
    try:
        from gensim.adapters.mcp.resources import _read_canonical_idioms_for_domain
        idioms = _read_canonical_idioms_for_domain(domain)
        out["canonical_idioms"] = idioms.get("idioms_text", "")
    except Exception:
        pass
    return out


def invoke_oracle(
    test_case: str,
    *,
    trial_id: int = 1,
    model: str = "claude-sonnet-4-6",
    max_budget_usd: float = 1.50,
    timeout_s: int = 600,
    claude_bin: str = "claude",
    mcp_mounted: bool = True,
) -> OracleTrial:
    """Invoke Claude (via Claude Code subprocess) as oracle for one test case.

    Uses ``claude -p`` against the user's Claude Code subscription auth.
    No ANTHROPIC_API_KEY required when the user is logged in via
    ``claude auth login`` (authMethod=claude.ai). Per-call billing is
    absorbed by the subscription on Pro/Max plans (pre-2026-06-15) or
    drawn from the monthly Agent SDK credit pool (post-2026-06-15).

    Two operating modes:

      mcp_mounted=True (default, D-28O-15 REVISED 2026-05-19):
        Claude has access to the RoboEval MCP server (11 tools + 5
        resources). The oracle can call list_assets, query_asset_properties,
        query_available_conditionals, inspect_roboeval_module,
        probe_predicate_scenarios, render_snapshot — the SAME tool
        surface the SDK pipeline uses internally. This is the
        "headless Claude Code with RoboEval mounted" mode that
        actually exercises the agent's value-add.

      mcp_mounted=False:
        Single-shot reference baseline. Claude is given the 5-tier
        hydration as injected context but cannot tool-call. Useful
        for cheap A/B against the agentic path.

    Common flags either mode:
      --disable-slash-commands    no skills (no /commands)
      --no-session-persistence    no disk session writes
      --max-budget-usd <N>        hard per-call dollar cap
      --output-format json        structured response

    Returns OracleTrial with output dict (parsed from Claude's JSON
    response.result field) or error if the subprocess fails.
    """
    case = get_test_case(test_case)
    prompt = case["prompt"]
    domain = case["domain"]
    context_blocks = _fetch_context_blocks(domain)
    system = _load_system_prompt()
    user = _build_user_message(prompt, domain, context_blocks)

    trial = OracleTrial(
        test_case=test_case,
        trial_id=trial_id,
        prompt=prompt,
        model=model,
        elapsed_s=0.0,
    )

    cmd = [
        claude_bin, "-p", user,
        "--model", model,
        "--output-format", "json",
        "--system-prompt", system or "You are an expert RoboEval task author.",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--max-budget-usd", str(max_budget_usd),
    ]
    if mcp_mounted:
        # MCP-mounted mode (default) — let Claude call the RoboEval
        # MCP server's tools (list_assets, query_asset_properties,
        # query_available_conditionals, probe_predicate_scenarios,
        # inspect_roboeval_module, render_snapshot, …).
        #
        # CRITICAL: --permission-mode bypassPermissions is REQUIRED for
        # MCP tool calls to execute in headless (-p) mode. Without it,
        # Claude's tool dispatch is gated by an interactive permission
        # prompt that can't be satisfied without a TTY, so tool calls
        # silently no-op and Claude answers from system prompt + injected
        # context alone (defeating the whole point of MCP mounting).
        # Safe here because: subscription auth (no API escape),
        # --max-budget-usd hard cap, --strict-mcp-config (only roboeval),
        # --disable-slash-commands (no skills), and the roboeval MCP
        # tools are read-only or sandboxed against the local repo.
        mcp_config = json.dumps({
            "mcpServers": {
                "roboeval": {
                    "command": str(Path(__file__).resolve().parents[2] /
                                   "scripts" / "start_mcp.sh"),
                    "args": [],
                }
            }
        })
        cmd.extend([
            "--mcp-config", mcp_config,
            "--strict-mcp-config",
            "--permission-mode", "bypassPermissions",
        ])
    else:
        # Stripped single-shot mode — no tools at all.
        cmd.extend([
            "--tools", "",
            "--strict-mcp-config",
        ])

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        trial.elapsed_s = time.perf_counter() - t0
    except FileNotFoundError:
        trial.elapsed_s = time.perf_counter() - t0
        trial.error = (
            f"`{claude_bin}` not found on PATH. "
            "Install Claude Code (https://docs.claude.com/en/docs/claude-code) "
            "and run `claude auth login`."
        )
        return trial
    except subprocess.TimeoutExpired:
        trial.elapsed_s = time.perf_counter() - t0
        trial.error = f"claude -p timed out after {timeout_s}s"
        return trial
    except Exception as exc:
        trial.elapsed_s = time.perf_counter() - t0
        trial.error = f"{type(exc).__name__}: {exc}"
        return trial

    if proc.returncode != 0:
        trial.error = (
            f"claude -p exited code={proc.returncode} "
            f"stderr={(proc.stderr or '')[:240]!r}"
        )
        return trial

    raw_stdout = proc.stdout or ""
    try:
        outer = json.loads(raw_stdout)
    except json.JSONDecodeError as exc:
        trial.error = f"claude -p stdout not JSON: {exc}; head={raw_stdout[:200]!r}"
        return trial

    if outer.get("is_error"):
        trial.error = f"claude -p api_error: {outer.get('api_error_status')!r}"
        return trial

    # outer["result"] is the model's response text; extract JSON payload
    text = outer.get("result", "")
    trial.output = _extract_json_object(text)

    # Carry cost telemetry so callers can audit subscription absorption
    # vs API-rate billing. On subscription auth, total_cost_usd is the
    # MODELED API-rate equivalent — actual billing is absorbed by the
    # subscription. Useful for monthly Agent SDK credit budget tracking.
    if "total_cost_usd" in outer:
        trial.output.setdefault("_oracle_cost_usd", outer["total_cost_usd"])
    if "session_id" in outer:
        trial.output.setdefault("_oracle_session_id", outer["session_id"])
    if "duration_ms" in outer:
        trial.output.setdefault("_oracle_duration_ms", outer["duration_ms"])

    return trial


def _extract_json_object(text: str) -> dict:
    """Extract the first top-level JSON object from raw response text.

    Handles fenced ```json ... ``` blocks AND raw JSON. Tolerates trailing
    prose (reasoning chains) before/after.
    """
    # Try fenced code block first
    if "```json" in text:
        start = text.find("```json") + len("```json")
        end = text.find("```", start)
        if end > start:
            candidate = text[start:end].strip()
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass
    # Try first '{' to last '}'
    s = text.find("{")
    e = text.rfind("}")
    if s >= 0 and e > s:
        candidate = text[s:e + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            return {"_raw": candidate}
    return {"_raw": text}


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def _report_path(test_case: str, trial_id: int) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    return REPORTS_DIR / f"{test_case}_trial{trial_id:02d}.json"


def save_trial(trial: OracleTrial) -> Path:
    path = _report_path(trial.test_case, trial.trial_id)
    path.write_text(json.dumps(asdict(trial), default=str, indent=2))
    return path


def load_trial(test_case: str, trial_id: int) -> Optional[OracleTrial]:
    path = _report_path(test_case, trial_id)
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return OracleTrial(**data)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="RoboEval oracle (Claude via Anthropic)")
    parser.add_argument("test_case", nargs="?", help="Test case name (e.g., pile_sorting)")
    parser.add_argument("--trials", type=int, default=1, help="Trials per test case")
    parser.add_argument("--list-cases", action="store_true", help="List known test cases and exit")
    parser.add_argument("--model", default="claude-sonnet-4-6",
                        help="Claude model alias (sonnet/opus) or full id")
    parser.add_argument("--max-budget-usd", type=float, default=0.50,
                        help="Per-call dollar cap (safety belt; subscription absorbs actual)")
    parser.add_argument("--timeout-s", type=int, default=600,
                        help="Per-call subprocess timeout in seconds (default 600 — MCP-mounted Claude does multi-turn tool calls)")
    parser.add_argument("--no-mcp", action="store_true",
                        help="Disable MCP mount — runs Claude as a single-shot reference baseline with no tool access")
    parser.add_argument("--cached-only", action="store_true",
                        help="Don't call API; only re-read cached trials")
    args = parser.parse_args(argv)

    if args.list_cases:
        print(json.dumps(list_test_cases(), indent=2))
        return 0

    if not args.test_case:
        parser.print_help()
        return 1

    results = []
    for n in range(1, args.trials + 1):
        if args.cached_only:
            cached = load_trial(args.test_case, n)
            if cached:
                cached.cached = True
                results.append(cached)
                continue
            print(f"[oracle] no cached trial {n} for {args.test_case}", file=sys.stderr)
            continue
        trial = invoke_oracle(
            args.test_case, trial_id=n, model=args.model,
            max_budget_usd=args.max_budget_usd, timeout_s=args.timeout_s,
            mcp_mounted=not args.no_mcp,
        )
        save_trial(trial)
        results.append(trial)
        print(
            f"[oracle][trial] test_case={args.test_case} trial={n} "
            f"ok={trial.ok} elapsed_s={trial.elapsed_s:.2f} model={args.model}"
            + (f" error={trial.error}" if trial.error else ""),
            file=sys.stderr,
        )
    print(json.dumps([asdict(t) for t in results], default=str, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "OracleTrial",
    "list_test_cases",
    "get_test_case",
    "invoke_oracle",
    "save_trial",
    "load_trial",
    "main",
]
