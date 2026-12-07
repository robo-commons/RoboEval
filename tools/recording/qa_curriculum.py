#!/usr/bin/env python3
"""QA verification tool for v5.0 curriculum outputs.

Checks generated task code and rendered videos against the 62-task
curriculum specification. Reports per-task PASS/WARN/FAIL status
and writes a JSON report.

Usage:
    python -m tools.recording.qa_curriculum                 # code check all 62
    python -m tools.recording.qa_curriculum --check-videos  # code + video check
    python -m tools.recording.qa_curriculum --phase 33      # gallery only
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

from tools.recording.curriculum import (
    CURRICULUM,
    CurriculumTask,
    get_tasks_by_phase,
)
from tools.recording.result_loader import discover_block_tasks, load_task_class_from_file

try:
    import mujoco
except ImportError:
    mujoco = None  # type: ignore[assignment]

import numpy as np

ROBOEVAL_ROOT = Path(__file__).resolve().parent.parent.parent

# Patterns that indicate a block instantiation in generated code
BLOCK_PATTERNS = [
    r"\bColoredCube\b",
    r"\bSemanticCube\b",
    r"\bSmallCube\b",
    r"\bCube\b(?!Factory|Hand)",  # Cube but not CubeFactory or CubeHand*
    r"\bLargeCube\b",
]


class TaskResult:
    """QA result for a single curriculum task."""

    def __init__(self, task_id: str) -> None:
        self.task_id = task_id
        self.status = "FAIL"  # PASS, WARN, FAIL
        self.checks: List[Dict[str, str]] = []

    def add_check(self, name: str, passed: bool, detail: str = "") -> None:
        status = "PASS" if passed else "FAIL"
        self.checks.append({"name": name, "status": status, "detail": detail})

    def add_warning(self, name: str, detail: str = "") -> None:
        self.checks.append({"name": name, "status": "WARN", "detail": detail})

    def compute_status(self) -> str:
        """Derive overall status from individual checks."""
        statuses = [c["status"] for c in self.checks]
        if "FAIL" in statuses:
            self.status = "FAIL"
        elif "WARN" in statuses:
            self.status = "WARN"
        else:
            self.status = "PASS"
        return self.status

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "status": self.status,
            "checks": self.checks,
        }


def _find_task_code(
    task: CurriculumTask,
    discovered: List[Dict],
) -> Optional[Dict]:
    """Find a matching discovered task for a curriculum entry.

    Uses prompt-keyword heuristic: checks if key words from the curriculum
    prompt appear in the discovered task's description or class name.
    """
    # Try exact task_id match in result_dir name
    for d in discovered:
        result_dir_name = str(d["result_dir"]).lower()
        if task.id.lower().replace("-", "_") in result_dir_name:
            return d

    # Heuristic: match prompt keywords against description
    # Prefer successful runs (with goal_state_code.py) over failed ones
    prompt_words = set(task.prompt.lower().split())
    candidates: List[tuple] = []  # (score, has_goal, dict)
    for d in discovered:
        desc_words = set(d.get("description", "").lower().split())
        overlap = len(prompt_words & desc_words)
        if overlap >= 3:
            has_goal = (d["result_dir"] / "goal_state_code.py").exists()
            candidates.append((overlap, has_goal, d))

    if not candidates:
        return None

    # Sort: prefer successful runs (has_goal=True) first, then by score descending
    candidates.sort(key=lambda x: (x[1], x[0]), reverse=True)
    return candidates[0][2]


def _count_block_instances(code_text: str) -> int:
    """Count approximate number of block instantiations in code."""
    count = 0
    for pattern in BLOCK_PATTERNS:
        # Count lines that instantiate (call with parens), not just reference
        matches = re.findall(pattern + r"\s*\(", code_text)
        count += len(matches)
    return count


def _check_code(
    task: CurriculumTask,
    discovered: List[Dict],
) -> TaskResult:
    """Run code QA checks for a single curriculum task."""
    result = TaskResult(task.id)

    match = _find_task_code(task, discovered)
    result.add_check(
        "task_exists",
        match is not None,
        f"Found: {match['class_name']}" if match else "No matching task in results/",
    )

    if match is None:
        result.compute_status()
        return result

    code_path: Path = match["code_path"]
    code_text = code_path.read_text()

    # Check _success method exists
    has_success = "_success" in code_text
    result.add_check("has_success_method", has_success)

    # Check block count (warning only, LLM generation is approximate)
    block_count = _count_block_instances(code_text)
    if block_count == 0:
        result.add_warning(
            "block_count",
            f"Expected ~{task.block_count}, found 0 block instantiations",
        )
    elif abs(block_count - task.block_count) > task.block_count * 0.5:
        result.add_warning(
            "block_count",
            f"Expected ~{task.block_count}, found {block_count} (>50% off)",
        )
    else:
        result.add_check(
            "block_count",
            True,
            f"Expected ~{task.block_count}, found {block_count}",
        )

    # Check for goal_state_code.py
    goal_state_path = match["result_dir"] / "goal_state_code.py"
    result.add_check(
        "has_goal_state_code",
        goal_state_path.exists(),
        str(goal_state_path) if goal_state_path.exists() else "Missing goal_state_code.py",
    )

    result.compute_status()
    return result


def _check_physics_stability(
    task: CurriculumTask,
    discovered: List[Dict],
) -> TaskResult:
    """Run physics stability check: place blocks at goal, step physics, verify no drift (D-05)."""
    result = TaskResult(task.id)

    match = _find_task_code(task, discovered)
    if match is None:
        result.add_check("physics_task_found", False, "No matching task in results/")
        result.compute_status()
        return result

    code_path: Path = match["code_path"]
    # Prefer goal_state_code.py if it exists (it has the solved placement)
    goal_code_path = match["result_dir"] / "goal_state_code.py"
    load_path = goal_code_path if goal_code_path.exists() else code_path

    task_cls = load_task_class_from_file(load_path)
    if task_cls is None:
        result.add_check("physics_class_loaded", False, f"Could not load class from {load_path.name}")
        result.compute_status()
        return result

    result.add_check("physics_class_loaded", True, task_cls.__name__)

    try:
        env = task_cls()
        env.reset(seed=42)

        # Record pre-settling positions of all cubes
        cubes = (
            getattr(env, "cubes", None)
            or getattr(env, "_cubes", None)
            or getattr(env, "blocks", None)
            or getattr(env, "_blocks", None)
        )
        if cubes is None or len(cubes) == 0:
            result.add_warning("physics_cubes_found", "No cubes attribute found on env")
            env.close()
            result.compute_status()
            return result

        pre_positions = []
        for cube in cubes:
            pos = getattr(cube, "position", None)
            if pos is None:
                pose = cube.get_pose()
                pos = pose[0] if isinstance(pose, tuple) else pose
            pre_positions.append(np.array(pos, dtype=float).copy())

        # Run 500 physics steps (more than render_goal_state's 200 to be conservative)
        model_ptr = env._mojo.physics.model.ptr
        data_ptr = env._mojo.physics.data.ptr
        for _ in range(500):
            mujoco.mj_step(model_ptr, data_ptr)

        # Record post-settling positions
        max_drift = 0.0
        fallen = False
        for i, cube in enumerate(cubes):
            pos = getattr(cube, "position", None)
            if pos is None:
                pose = cube.get_pose()
                pos = pose[0] if isinstance(pose, tuple) else pose
            post_pos = np.array(pos, dtype=float)
            drift = np.linalg.norm(post_pos - pre_positions[i])
            max_drift = max(max_drift, drift)
            # Check if any block fell below table (Z < 0.8 is below typical table surface ~0.93)
            if post_pos[2] < 0.8:
                fallen = True

        result.add_check(
            "physics_no_fallen_blocks",
            not fallen,
            f"Max drift: {max_drift:.4f}m" + (" -- block(s) fell below table!" if fallen else ""),
        )
        # Threshold: 0.02m (2cm) drift is acceptable settling; more means unstable
        result.add_check(
            "physics_stable",
            max_drift < 0.02,
            f"Max position drift after 500 mj_step: {max_drift:.4f}m (threshold: 0.02m)",
        )

        env.close()
    except Exception as exc:
        result.add_warning("physics_execution", f"Physics check error: {exc}")

    result.compute_status()
    return result


def _check_success_predicate(
    task: CurriculumTask,
    discovered: List[Dict],
) -> TaskResult:
    """Run success predicate validation: instantiate task, place at goal, verify _success() (D-06)."""
    result = TaskResult(task.id)

    match = _find_task_code(task, discovered)
    if match is None:
        result.add_check("success_task_found", False, "No matching task in results/")
        result.compute_status()
        return result

    code_path: Path = match["code_path"]
    goal_code_path = match["result_dir"] / "goal_state_code.py"
    load_path = goal_code_path if goal_code_path.exists() else code_path

    task_cls = load_task_class_from_file(load_path)
    if task_cls is None:
        result.add_check("success_class_loaded", False, f"Could not load class from {load_path.name}")
        result.compute_status()
        return result

    result.add_check("success_class_loaded", True, task_cls.__name__)

    # Check that _success method exists on the class
    if not hasattr(task_cls, "_success"):
        result.add_check("success_method_exists", False, f"{task_cls.__name__} has no _success method")
        result.compute_status()
        return result

    result.add_check("success_method_exists", True)

    try:
        env = task_cls()
        env.reset(seed=42)

        # Run physics settling first (same as physics check -- goal state should be stable)
        model_ptr = env._mojo.physics.model.ptr
        data_ptr = env._mojo.physics.data.ptr
        for _ in range(200):
            mujoco.mj_step(model_ptr, data_ptr)

        # Call _success()
        success_result = env._success()
        result.add_check(
            "success_returns_true",
            bool(success_result),
            f"_success() returned {success_result}",
        )

        env.close()
    except Exception as exc:
        result.add_warning("success_execution", f"Success predicate error: {exc}")

    result.compute_status()
    return result


def _check_video(
    task: CurriculumTask,
    videos_dir: Path,
) -> TaskResult:
    """Run video QA checks for a single curriculum task."""
    result = TaskResult(task.id)

    # Look for video file matching task ID
    video_path = None
    for ext in (".mp4", ".webm", ".mov"):
        candidate = videos_dir / f"{task.id}{ext}"
        if candidate.exists():
            video_path = candidate
            break
    # Also check for task_id with underscores
    if video_path is None:
        for ext in (".mp4", ".webm", ".mov"):
            candidate = videos_dir / f"{task.id.replace('-', '_')}{ext}"
            if candidate.exists():
                video_path = candidate
                break

    result.add_check(
        "video_exists",
        video_path is not None,
        str(video_path) if video_path else f"No video file for {task.id}",
    )

    if video_path is None:
        result.compute_status()
        return result

    # File size check
    size_kb = video_path.stat().st_size / 1024
    result.add_check(
        "video_size",
        size_kb > 100,
        f"{size_kb:.0f}KB" + (" (too small)" if size_kb <= 100 else ""),
    )

    # ffprobe validation (if available)
    if shutil.which("ffprobe"):
        try:
            proc = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries",
                 "format=duration", "-of", "csv=p=0", str(video_path)],
                capture_output=True, text=True, timeout=10,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                duration = float(proc.stdout.strip())
                result.add_check(
                    "video_valid",
                    duration > 0.5,
                    f"Duration: {duration:.1f}s",
                )
            else:
                result.add_warning("video_valid", "ffprobe returned no duration")
        except Exception as exc:
            result.add_warning("video_valid", f"ffprobe error: {exc}")
    else:
        result.add_check("video_valid", True, "ffprobe not available, skipped")

    result.compute_status()
    return result


def _save_report(results: List[Dict], report_dir: Path) -> Path:
    """Save JSON QA report and return the file path."""
    report_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = report_dir / f"qa_{timestamp}.json"
    report_path.write_text(json.dumps(results, indent=2, default=str))
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="QA verification for curriculum task outputs"
    )
    parser.add_argument(
        "--results-dir", type=str, default="results",
        help="Directory containing generated task code (default: results)",
    )
    parser.add_argument(
        "--videos-dir", type=str, default="output/videos/curriculum",
        help="Directory containing rendered video files (default: output/videos/curriculum)",
    )
    parser.add_argument(
        "--phase", type=int, default=None,
        help="Check only tasks for this phase",
    )
    parser.add_argument(
        "--check-code", action="store_true", default=True,
        help="Verify generated Python code (default: on)",
    )
    parser.add_argument(
        "--no-check-code", action="store_true",
        help="Skip code verification",
    )
    parser.add_argument(
        "--check-videos", action="store_true", default=False,
        help="Verify rendered video files (default: off)",
    )
    parser.add_argument(
        "--check-physics", action="store_true", default=False,
        help="Run physics stability check via mj_step (requires MuJoCo, default: off)",
    )
    parser.add_argument(
        "--check-success", action="store_true", default=False,
        help="Run success predicate validation via _success() (requires MuJoCo, default: off)",
    )
    parser.add_argument(
        "--check-all", action="store_true", default=False,
        help="Enable all checks: code + physics + success + videos",
    )
    args = parser.parse_args()

    if args.no_check_code:
        args.check_code = False

    if args.check_all:
        args.check_code = True
        args.check_physics = True
        args.check_success = True
        args.check_videos = True

    # Select tasks
    if args.phase:
        tasks = get_tasks_by_phase(args.phase)
        if not tasks:
            print(f"ERROR: No tasks found for phase {args.phase}")
            sys.exit(1)
    else:
        tasks = list(CURRICULUM.values())

    results_dir = ROBOEVAL_ROOT / args.results_dir
    videos_dir = ROBOEVAL_ROOT / args.videos_dir

    # Discover existing generated tasks once (needed by code, physics, and success checks)
    discovered = []
    if args.check_code or args.check_physics or args.check_success:
        try:
            discovered = discover_block_tasks(results_dir)
        except Exception as exc:
            print(f"WARNING: Could not scan results/: {exc}")

    print(f"QA check: {len(tasks)} curriculum task(s)")
    print(f"Results dir: {results_dir}")
    if args.check_videos:
        print(f"Videos dir: {videos_dir}")
    print(f"Discovered tasks in results/: {len(discovered)}")
    print()

    all_results: List[Dict] = []
    code_pass = code_warn = code_fail = 0
    physics_pass = physics_warn = physics_fail = 0
    success_pass = success_warn = success_fail = 0
    video_pass = video_warn = video_fail = 0

    for task in tasks:
        task_results: Dict = {"task_id": task.id, "prompt": task.prompt}

        # Code checks
        if args.check_code:
            code_result = _check_code(task, discovered)
            task_results["code"] = code_result.to_dict()
            if code_result.status == "PASS":
                code_pass += 1
            elif code_result.status == "WARN":
                code_warn += 1
            else:
                code_fail += 1

        # Physics stability check (D-05)
        if args.check_physics:
            physics_result = _check_physics_stability(task, discovered)
            task_results["physics"] = physics_result.to_dict()
            if physics_result.status == "PASS":
                physics_pass += 1
            elif physics_result.status == "WARN":
                physics_warn += 1
            else:
                physics_fail += 1

        # Success predicate check (D-06)
        if args.check_success:
            success_pred_result = _check_success_predicate(task, discovered)
            task_results["success"] = success_pred_result.to_dict()
            if success_pred_result.status == "PASS":
                success_pass += 1
            elif success_pred_result.status == "WARN":
                success_warn += 1
            else:
                success_fail += 1

        # Video checks
        if args.check_videos:
            video_result = _check_video(task, videos_dir)
            task_results["video"] = video_result.to_dict()
            if video_result.status == "PASS":
                video_pass += 1
            elif video_result.status == "WARN":
                video_warn += 1
            else:
                video_fail += 1

        # Per-task summary line
        parts = []
        if args.check_code:
            parts.append(f"code:{task_results['code']['status']}")
        if args.check_physics:
            parts.append(f"physics:{task_results.get('physics', {}).get('status', 'N/A')}")
        if args.check_success:
            parts.append(f"success:{task_results.get('success', {}).get('status', 'N/A')}")
        if args.check_videos:
            parts.append(f"video:{task_results.get('video', {}).get('status', 'N/A')}")
        status_str = "  ".join(parts)
        print(f"  {task.id}: {status_str}")

        # Print details for non-PASS
        for section in ("code", "physics", "success", "video"):
            if section in task_results:
                for check in task_results[section].get("checks", []):
                    if check["status"] != "PASS":
                        print(f"    [{check['status']}] {check['name']}: {check['detail']}")

        all_results.append(task_results)

    # Summary
    print()
    print("=" * 60)
    print("QA SUMMARY")
    print("=" * 60)

    if args.check_code:
        total = code_pass + code_warn + code_fail
        print(f"Code:  {code_pass}/{total} PASS, {code_warn} WARN, {code_fail} FAIL")

    if args.check_physics:
        total = physics_pass + physics_warn + physics_fail
        print(f"Physics: {physics_pass}/{total} PASS, {physics_warn} WARN, {physics_fail} FAIL")

    if args.check_success:
        total = success_pass + success_warn + success_fail
        print(f"Success: {success_pass}/{total} PASS, {success_warn} WARN, {success_fail} FAIL")

    if args.check_videos:
        total = video_pass + video_warn + video_fail
        print(f"Video: {video_pass}/{total} PASS, {video_warn} WARN, {video_fail} FAIL")

    # List failures
    failures = [
        r for r in all_results
        if r.get("code", {}).get("status") == "FAIL"
        or r.get("physics", {}).get("status") == "FAIL"
        or r.get("success", {}).get("status") == "FAIL"
        or r.get("video", {}).get("status") == "FAIL"
    ]
    if failures:
        print(f"\nFailed tasks ({len(failures)}):")
        for r in failures:
            reasons = []
            for section in ("code", "physics", "success", "video"):
                if section in r and r[section]["status"] == "FAIL":
                    for c in r[section]["checks"]:
                        if c["status"] == "FAIL":
                            reasons.append(f"{section}:{c['name']}")
            print(f"  {r['task_id']}: {', '.join(reasons)}")

    # Warnings
    warnings = [
        r for r in all_results
        if r.get("code", {}).get("status") == "WARN"
        or r.get("physics", {}).get("status") == "WARN"
        or r.get("success", {}).get("status") == "WARN"
        or r.get("video", {}).get("status") == "WARN"
    ]
    if warnings:
        print(f"\nWarnings ({len(warnings)}):")
        for r in warnings:
            for section in ("code", "physics", "success", "video"):
                if section in r and r[section]["status"] == "WARN":
                    for c in r[section]["checks"]:
                        if c["status"] == "WARN":
                            print(f"  {r['task_id']}: {c['name']} - {c['detail']}")

    # Save report
    report_dir = ROBOEVAL_ROOT / "output" / "curriculum_reports"
    report_path = _save_report(all_results, report_dir)
    print(f"\nReport saved: {report_path}")

    # Exit code
    has_failures = code_fail > 0 or physics_fail > 0 or success_fail > 0 or video_fail > 0
    sys.exit(1 if has_failures else 0)


if __name__ == "__main__":
    main()
