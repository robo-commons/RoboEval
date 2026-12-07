"""Click CLI for recording simulation videos.

All 24 storyboard slots are rendered from SimGen-generated goal_state_code.py
files discovered in results/. The camera orbits around blocks in their solved
goal positions.

Usage::

    python -m tools.recording.cli batch --output output/videos/
    python -m tools.recording.cli record --slot hero_01 --output output/videos/hero/
    python -m tools.recording.cli manifest --video-dir output/videos/ --output output/videos/manifest.json
    python -m tools.recording.cli batch-from-results --results-dir results --output output/videos/discovered/
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import click

from tools.recording.camera_paths import orbit_360, arc_sweep, pan_flyby, fixed_view, slow_zoom
from tools.recording.config import (
    RESOLUTION_PRESETS,
    SLOT_ASSIGNMENTS,
    VIDEO_TYPE_CONFIGS,
    RecordingConfig,
)
from tools.recording.scene_renderer import render_from_code_file
from tools.recording.result_loader import discover_block_tasks, load_task_class_from_file

# Map camera name strings to callables
_CAMERA_FACTORIES = {
    "orbit_360": orbit_360,
    "arc_sweep": arc_sweep,
    "pan_flyby": pan_flyby,
    "fixed_view": fixed_view,
    "slow_zoom": slow_zoom,
}

# Default results directory
_RESULTS_DIR = Path("results")


def _build_camera_path(video_type: str, num_frames: int):
    """Create a camera path list for the given video type."""
    cfg = VIDEO_TYPE_CONFIGS[video_type]
    factory = _CAMERA_FACTORIES[cfg["camera"]]
    return factory(num_frames, **cfg.get("camera_kwargs", {}))


def _build_class_index() -> Dict[str, Path]:
    """Scan results/ and build class_name -> code_path mapping."""
    tasks = discover_block_tasks(_RESULTS_DIR, prefer_goal_state=True)
    return {t["class_name"]: t["code_path"] for t in tasks}


@click.group()
def cli():
    """Simulation recording tool -- render MuJoCo block scenes as videos."""


@cli.command()
@click.option("--slot", required=True, help="Slot ID from SLOT_ASSIGNMENTS (e.g. hero_01)")
@click.option("--output", required=True, type=click.Path(), help="Output directory")
@click.option("--seed", default=42, type=int, help="Environment seed")
def record(slot: str, output: str, seed: int):
    """Record a single video for the given slot."""
    if slot not in SLOT_ASSIGNMENTS:
        raise click.BadParameter(
            f"Unknown slot '{slot}'. Available: {', '.join(sorted(SLOT_ASSIGNMENTS))}"
        )

    assignment = SLOT_ASSIGNMENTS[slot]
    class_name = assignment["class_name"]
    video_type = assignment["type"]
    vtc = VIDEO_TYPE_CONFIGS[video_type]

    # Resolve class_name to code path
    index = _build_class_index()
    if class_name not in index:
        raise click.ClickException(
            f"Task '{class_name}' not found in results/. "
            f"Available: {', '.join(sorted(index.keys()))}"
        )

    code_path = index[class_name]
    w, h = RESOLUTION_PRESETS[vtc["resolution"]]
    fps = vtc["fps"]
    duration = vtc["duration"]
    num_frames = int(fps * duration)
    camera_path = _build_camera_path(video_type, num_frames)

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{slot}.mp4"

    click.echo(f"Recording {slot} ({class_name}, {video_type}) -> {out_file}")
    render_from_code_file(
        code_path=code_path,
        camera_path=camera_path,
        width=w,
        height=h,
        fps=fps,
        duration=duration,
        output_path=out_file,
        seed=seed,
        class_name=class_name,
    )
    click.echo(f"Done: {out_file}")


@cli.command()
@click.option("--output", required=True, type=click.Path(), help="Base output directory")
@click.option("--seed", default=42, type=int, help="Environment seed")
def batch(output: str, seed: int):
    """Record all 24 storyboard slot videos from SimGen results."""
    # Build class index once
    index = _build_class_index()
    click.echo(f"Found {len(index)} block tasks in results/")

    missing = []
    for slot_id, assignment in SLOT_ASSIGNMENTS.items():
        if assignment["class_name"] not in index:
            missing.append((slot_id, assignment["class_name"]))
    if missing:
        click.echo(f"WARNING: {len(missing)} slots have missing tasks:")
        for sid, cn in missing:
            click.echo(f"  {sid}: {cn}")

    base = Path(output)
    total = len(SLOT_ASSIGNMENTS)

    for idx, (slot_id, assignment) in enumerate(SLOT_ASSIGNMENTS.items(), 1):
        class_name = assignment["class_name"]
        video_type = assignment["type"]
        vtc = VIDEO_TYPE_CONFIGS[video_type]

        out_dir = base / video_type
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"{slot_id}.mp4"

        if out_file.exists():
            click.echo(f"[{idx}/{total}] SKIP {slot_id} (exists)")
            continue

        if class_name not in index:
            click.echo(f"[{idx}/{total}] SKIP {slot_id} — {class_name} not in results/")
            continue

        code_path = index[class_name]
        w, h = RESOLUTION_PRESETS[vtc["resolution"]]
        fps = vtc["fps"]
        duration = vtc["duration"]
        num_frames = int(fps * duration)
        camera_path = _build_camera_path(video_type, num_frames)

        click.echo(f"[{idx}/{total}] {slot_id} <- {class_name} ({video_type})")
        try:
            render_from_code_file(
                code_path=code_path,
                camera_path=camera_path,
                width=w,
                height=h,
                fps=fps,
                duration=duration,
                output_path=out_file,
                seed=seed,
                class_name=class_name,
            )
            click.echo(f"  -> {out_file}")
        except Exception as exc:
            click.echo(f"  FAILED: {exc}", err=True)

    click.echo("Batch complete.")


@cli.command()
@click.option("--video-dir", required=True, type=click.Path(exists=True),
              help="Directory with rendered videos")
@click.option("--output", required=True, type=click.Path(),
              help="Output manifest.json path")
def manifest(video_dir: str, output: str):
    """Generate manifest.json mapping slot IDs to video file paths and metadata."""
    video_root = Path(video_dir)
    manifest_data = {}

    for slot_id, assignment in SLOT_ASSIGNMENTS.items():
        video_type = assignment["type"]
        vtc = VIDEO_TYPE_CONFIGS[video_type]

        expected = video_root / video_type / f"{slot_id}.mp4"
        if expected.exists():
            manifest_data[slot_id] = {
                "path": f"{video_type}/{slot_id}.mp4",
                "resolution": vtc["resolution"],
                "duration": vtc["duration"],
                "fps": vtc["fps"],
                "class_name": assignment["class_name"],
                "type": video_type,
            }

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(manifest_data, f, indent=2)

    click.echo(f"Manifest written: {out_path} ({len(manifest_data)} slots)")


@cli.command("batch-from-results")
@click.option("--results-dir", default="results", type=click.Path(exists=True),
              help="Results directory to scan for block tasks")
@click.option("--output", required=True, type=click.Path(), help="Base output directory")
@click.option("--video-type", default="gallery", help="Video type config to use")
@click.option("--seed", default=42, type=int, help="Environment seed")
@click.option("--goal-state/--no-goal-state", default=True,
              help="Prefer goal_state_code.py (blocks in solved position)")
def batch_from_results(results_dir: str, output: str, video_type: str, seed: int, goal_state: bool):
    """Discover ALL block tasks from results/ and render one video each."""
    tasks = discover_block_tasks(Path(results_dir), prefer_goal_state=goal_state)
    if not tasks:
        click.echo("No block-domain tasks found in results/")
        return

    click.echo(f"Found {len(tasks)} block tasks in {results_dir}")

    vtc = VIDEO_TYPE_CONFIGS[video_type]
    w, h = RESOLUTION_PRESETS[vtc["resolution"]]
    fps = vtc["fps"]
    duration = vtc["duration"]
    num_frames = int(fps * duration)
    camera_path = _build_camera_path(video_type, num_frames)

    base = Path(output)
    base.mkdir(parents=True, exist_ok=True)

    for idx, task in enumerate(tasks, 1):
        out_file = base / f"{task['class_name']}.mp4"
        if out_file.exists():
            click.echo(f"[{idx}/{len(tasks)}] SKIP {task['class_name']} (exists)")
            continue

        click.echo(f"[{idx}/{len(tasks)}] {task['class_name']} ({task['name']})")
        try:
            render_from_code_file(
                code_path=task["code_path"],
                camera_path=camera_path,
                width=w,
                height=h,
                fps=fps,
                duration=duration,
                output_path=out_file,
                seed=seed,
            )
            click.echo(f"  -> {out_file}")
        except Exception as exc:
            click.echo(f"  FAILED: {exc}", err=True)

    click.echo(f"Batch complete. Videos in {base}")


@cli.command("list-tasks")
def list_tasks():
    """List all available block tasks from results/."""
    tasks = discover_block_tasks(_RESULTS_DIR, prefer_goal_state=True)
    if not tasks:
        click.echo("No block tasks found in results/")
        return

    click.echo(f"{'#':>3}  {'Class Name':<45}  {'Assets':<30}  {'Code File'}")
    click.echo("-" * 110)
    for i, t in enumerate(tasks, 1):
        assets = ", ".join(t["assets"])
        click.echo(f"{i:>3}  {t['class_name']:<45}  {assets:<30}  {t['code_path'].name}")


def main():
    cli()


if __name__ == "__main__":
    main()
