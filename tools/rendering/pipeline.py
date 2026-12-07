"""End-to-end batch rendering pipeline: MuJoCo demo -> USD -> Blender -> MP4.

Orchestrates three stages:
  1. USD Export  -- convert MuJoCo trajectory to per-frame USD files
  2. Blender Render -- render each USD frame via Cycles with lighting & camera
  3. Video Assembly -- combine rendered PNGs into MP4 via ffmpeg

Usage:
    python -m tools.rendering.pipeline render demo.safetensors -o output.mp4
    python -m tools.rendering.pipeline batch demos/ -o rendered_videos/
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import click

from tools.rendering.config import RenderConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core pipeline functions
# ---------------------------------------------------------------------------


def render_single(
    demo_path: Path,
    output_path: Path,
    config: RenderConfig,
) -> Path:
    """Render a single demo trajectory to MP4.

    Stages:
        1. USD Export -- per-frame USD files via usd_exporter
        2. Blender Render -- Cycles rendering via blender_render.py subprocess
        3. Video Assembly -- ffmpeg PNG-to-MP4 encoding
        4. Cleanup -- remove intermediate files if configured

    Args:
        demo_path: Path to a .safetensors demo file.
        output_path: Destination path for the output MP4.
        config: Rendering configuration.

    Returns:
        The output_path on success.

    Raises:
        RuntimeError: If any pipeline stage fails.
    """
    demo_path = Path(demo_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    usd_dir: Optional[Path] = None
    render_dir: Optional[Path] = None

    try:
        # ---- Stage 1: USD Export ----
        logger.info("Stage 1/3: Exporting USD frames from %s", demo_path)
        usd_dir = Path(tempfile.mkdtemp(prefix="render_usd_"))
        usd_paths = _stage_usd_export(demo_path, usd_dir, config)
        logger.info("  Exported %d USD frames", len(usd_paths))

        # ---- Stage 2: Blender Render ----
        logger.info("Stage 2/3: Rendering via Blender Cycles")
        render_dir = Path(tempfile.mkdtemp(prefix="render_png_"))
        _stage_blender_render(usd_dir, render_dir, config)
        rendered_count = len(list(render_dir.glob("*.png")))
        logger.info("  Rendered %d PNG frames", rendered_count)

        # ---- Stage 3: Video Assembly ----
        logger.info("Stage 3/3: Assembling MP4 with ffmpeg")
        _stage_ffmpeg_assemble(render_dir, output_path, config)
        logger.info("  Output: %s", output_path)

    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Pipeline stage failed (return code {exc.returncode}): {exc.cmd}"
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"Pipeline error: {exc}") from exc
    finally:
        # ---- Stage 4: Cleanup ----
        if config.cleanup_intermediates:
            for d in (usd_dir, render_dir):
                if d is not None and d.exists():
                    shutil.rmtree(d, ignore_errors=True)

    return output_path


def batch_render(
    demo_paths: list[Path],
    output_dir: Path,
    config: RenderConfig,
) -> list[Path]:
    """Render multiple demo trajectories to MP4, skipping existing outputs.

    Args:
        demo_paths: List of .safetensors demo file paths.
        output_dir: Directory for output MP4 files.
        config: Rendering configuration.

    Returns:
        List of successfully produced MP4 paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[Path] = []
    failures: list[tuple[Path, str]] = []

    for idx, demo_path in enumerate(demo_paths, 1):
        output_name = demo_path.stem + f".{config.output_format}"
        output_path = output_dir / output_name

        # Idempotent: skip already-existing outputs
        if output_path.exists():
            logger.info("[%d/%d] Skipping %s (already exists)", idx, len(demo_paths), output_name)
            results.append(output_path)
            continue

        logger.info("[%d/%d] Rendering %s", idx, len(demo_paths), demo_path.name)
        try:
            render_single(demo_path, output_path, config)
            results.append(output_path)
        except RuntimeError as exc:
            logger.error("  FAILED: %s", exc)
            failures.append((demo_path, str(exc)))

    # Summary
    logger.info(
        "Batch complete: %d/%d succeeded, %d failed",
        len(results), len(demo_paths), len(failures),
    )
    if failures:
        for path, err in failures:
            logger.error("  %s: %s", path.name, err)

    return results


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------


def _stage_usd_export(
    demo_path: Path, usd_dir: Path, config: RenderConfig
) -> list[Path]:
    """Stage 1: Export demo trajectory to per-frame USD files."""
    from tools.rendering.usd_exporter import export_trajectory_to_usd

    usd_paths = export_trajectory_to_usd(demo_path, usd_dir, frequency=config.fps)

    # Truncate to max_frames if duration is set
    max_frames = config.max_frames()
    if max_frames is not None and len(usd_paths) > max_frames:
        # Remove excess frames from disk
        for excess_path in usd_paths[max_frames:]:
            excess_path.unlink(missing_ok=True)
        usd_paths = usd_paths[:max_frames]

    return usd_paths


def _stage_blender_render(
    usd_dir: Path, render_dir: Path, config: RenderConfig
) -> None:
    """Stage 2: Invoke Blender subprocess to render USD frames."""
    blender_script = Path(__file__).parent / "blender_render.py"

    if not blender_script.exists():
        raise RuntimeError(f"Blender render script not found: {blender_script}")

    blender_bin = config.blender_path
    if shutil.which(blender_bin) is None:
        logger.warning(
            "Blender binary '%s' not found in PATH. "
            "Rendering will likely fail. Install Blender or set --blender-path.",
            blender_bin,
        )

    cmd = [
        blender_bin,
        "--background",
        "--python", str(blender_script),
        "--",
        "--usd-dir", str(usd_dir),
        "--output-dir", str(render_dir),
        "--resolution", config.resolution,
        "--samples", str(config.samples),
    ]

    max_frames = config.max_frames()
    if max_frames is not None:
        cmd.extend(["--end-frame", str(max_frames - 1)])

    subprocess.run(cmd, check=True)


def _stage_ffmpeg_assemble(
    render_dir: Path, output_path: Path, config: RenderConfig
) -> None:
    """Stage 3: Combine rendered PNG frames into MP4 via ffmpeg."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg not found in PATH. Install ffmpeg to assemble videos."
        )

    cmd = [
        "ffmpeg",
        "-y",  # Overwrite output
        "-r", str(config.fps),
        "-pattern_type", "glob",
        "-i", str(render_dir / "*.png"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "medium",
        str(output_path),
    ]

    subprocess.run(cmd, check=True, capture_output=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_config(
    resolution: str,
    duration: Optional[float],
    fps: int,
    samples: int,
    blender_path: str,
    keep_intermediates: bool,
) -> RenderConfig:
    """Build RenderConfig from CLI options."""
    return RenderConfig(
        resolution=resolution,
        duration=duration,
        fps=fps,
        samples=samples,
        blender_path=blender_path,
        cleanup_intermediates=not keep_intermediates,
    )


@click.group()
def cli():
    """MuJoCo rendering pipeline: demo trajectories to polished MP4 videos."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


@cli.command("render")
@click.argument("demo_path", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), required=True, help="Output MP4 path")
@click.option(
    "--resolution", "-r",
    type=click.Choice(["480p", "720p", "1080p"]),
    default="720p",
    help="Output resolution",
)
@click.option("--duration", "-d", type=float, default=None, help="Duration in seconds (3-10)")
@click.option("--fps", type=int, default=30, help="Output framerate")
@click.option("--samples", type=int, default=64, help="Blender Cycles samples")
@click.option("--blender-path", type=str, default=RenderConfig.blender_path, help="Path to Blender binary")
@click.option("--keep-intermediates", is_flag=True, default=False, help="Keep USD/PNG temp files")
def render_cmd(
    demo_path: str,
    output: str,
    resolution: str,
    duration: Optional[float],
    fps: int,
    samples: int,
    blender_path: str,
    keep_intermediates: bool,
):
    """Render a single demo trajectory to MP4."""
    config = _build_config(resolution, duration, fps, samples, blender_path, keep_intermediates)
    result = render_single(Path(demo_path), Path(output), config)
    click.echo(f"Rendered: {result}")


@cli.command("batch")
@click.argument("demo_dir", type=click.Path(exists=True))
@click.option("--output-dir", "-o", type=click.Path(), required=True, help="Output directory")
@click.option(
    "--resolution", "-r",
    type=click.Choice(["480p", "720p", "1080p"]),
    default="720p",
    help="Output resolution",
)
@click.option("--duration", "-d", type=float, default=None, help="Duration in seconds (3-10)")
@click.option("--fps", type=int, default=30, help="Output framerate")
@click.option("--samples", type=int, default=64, help="Blender Cycles samples")
@click.option("--blender-path", type=str, default=RenderConfig.blender_path, help="Path to Blender binary")
@click.option("--keep-intermediates", is_flag=True, default=False, help="Keep USD/PNG temp files")
@click.option(
    "--glob-pattern", default="*.safetensors", help="File pattern for demo files"
)
def batch_cmd(
    demo_dir: str,
    output_dir: str,
    resolution: str,
    duration: Optional[float],
    fps: int,
    samples: int,
    blender_path: str,
    keep_intermediates: bool,
    glob_pattern: str,
):
    """Batch render all demo trajectories in a directory to MP4."""
    config = _build_config(resolution, duration, fps, samples, blender_path, keep_intermediates)
    demo_paths = sorted(Path(demo_dir).glob(glob_pattern))

    if not demo_paths:
        click.echo(f"No files matching '{glob_pattern}' found in {demo_dir}")
        return

    click.echo(f"Found {len(demo_paths)} demo files")
    results = batch_render(demo_paths, Path(output_dir), config)
    click.echo(f"Batch complete: {len(results)}/{len(demo_paths)} videos rendered")


# ---------------------------------------------------------------------------
# Module entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cli()
