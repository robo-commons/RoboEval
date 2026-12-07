"""Pipeline configuration for the MuJoCo-to-USD-to-Blender-to-MP4 rendering workflow.

Provides resolution presets, duration/fps settings, and Blender/ffmpeg
configuration via a single RenderConfig dataclass.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

RESOLUTION_PRESETS = {
    "480p": (854, 480),
    "720p": (1280, 720),
    "1080p": (1920, 1080),
}


@dataclass
class RenderConfig:
    """Configuration for the rendering pipeline.

    Attributes:
        resolution: Output resolution preset (480p, 720p, 1080p).
        duration: Output duration in seconds (3-10). None means full demo length.
        fps: Output video framerate.
        samples: Blender Cycles render samples per frame.
        blender_path: Path to the Blender binary.
        output_format: Output video container format.
        cleanup_intermediates: Whether to remove USD and PNG temp dirs after render.
    """

    resolution: str = "720p"
    duration: Optional[float] = None
    fps: int = 30
    samples: int = 64
    blender_path: str = "/Applications/Blender.app/Contents/MacOS/Blender"
    output_format: str = "mp4"
    cleanup_intermediates: bool = True

    @property
    def width(self) -> int:
        """Output width in pixels."""
        return RESOLUTION_PRESETS[self.resolution][0]

    @property
    def height(self) -> int:
        """Output height in pixels."""
        return RESOLUTION_PRESETS[self.resolution][1]

    def max_frames(self) -> Optional[int]:
        """Maximum number of frames based on duration and fps.

        Returns None when duration is None (render full demo).
        """
        if self.duration is not None:
            return int(self.duration * self.fps)
        return None
