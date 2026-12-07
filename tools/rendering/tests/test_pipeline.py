"""Tests for the rendering pipeline configuration and orchestrator."""
import inspect
from pathlib import Path

import pytest

from tools.rendering.config import RESOLUTION_PRESETS, RenderConfig
from tools.rendering.pipeline import batch_render, render_single


class TestRenderConfig:
    """Tests for the RenderConfig dataclass."""

    def test_defaults_are_valid(self):
        """Default config should use a known resolution preset."""
        config = RenderConfig()
        assert config.resolution in RESOLUTION_PRESETS
        assert config.fps > 0
        assert config.samples > 0
        assert config.duration is None
        assert config.output_format == "mp4"
        assert config.cleanup_intermediates is True

    def test_max_frames_with_duration(self):
        """max_frames() should return fps * duration when duration is set."""
        config = RenderConfig(duration=5.0, fps=30)
        assert config.max_frames() == 150

    def test_max_frames_without_duration(self):
        """max_frames() should return None when duration is not set."""
        config = RenderConfig(duration=None)
        assert config.max_frames() is None

    def test_max_frames_fractional_duration(self):
        """max_frames() should truncate fractional frame counts."""
        config = RenderConfig(duration=3.5, fps=30)
        assert config.max_frames() == 105

    def test_width_and_height(self):
        """width/height properties should match resolution preset."""
        for preset, (expected_w, expected_h) in RESOLUTION_PRESETS.items():
            config = RenderConfig(resolution=preset)
            assert config.width == expected_w
            assert config.height == expected_h


class TestResolutionPresets:
    """Tests for the RESOLUTION_PRESETS dictionary."""

    def test_contains_all_presets(self):
        """Should have 480p, 720p, and 1080p presets."""
        assert "480p" in RESOLUTION_PRESETS
        assert "720p" in RESOLUTION_PRESETS
        assert "1080p" in RESOLUTION_PRESETS

    def test_dimensions_are_tuples(self):
        """Each preset should be a (width, height) tuple of ints."""
        for name, dims in RESOLUTION_PRESETS.items():
            assert isinstance(dims, tuple), f"{name} is not a tuple"
            assert len(dims) == 2, f"{name} does not have 2 elements"
            assert isinstance(dims[0], int), f"{name} width is not int"
            assert isinstance(dims[1], int), f"{name} height is not int"

    def test_480p_dimensions(self):
        assert RESOLUTION_PRESETS["480p"] == (854, 480)

    def test_720p_dimensions(self):
        assert RESOLUTION_PRESETS["720p"] == (1280, 720)

    def test_1080p_dimensions(self):
        assert RESOLUTION_PRESETS["1080p"] == (1920, 1080)


class TestPipelineFunctions:
    """Tests that pipeline functions exist with correct signatures."""

    def test_render_single_signature(self):
        """render_single should accept (demo_path, output_path, config)."""
        sig = inspect.signature(render_single)
        params = list(sig.parameters.keys())
        assert "demo_path" in params
        assert "output_path" in params
        assert "config" in params

    def test_batch_render_signature(self):
        """batch_render should accept (demo_paths, output_dir, config)."""
        sig = inspect.signature(batch_render)
        params = list(sig.parameters.keys())
        assert "demo_paths" in params
        assert "output_dir" in params
        assert "config" in params

    def test_render_single_return_annotation(self):
        """render_single should be annotated to return Path."""
        sig = inspect.signature(render_single)
        ret = sig.return_annotation
        assert ret is Path or ret == "Path"

    def test_batch_render_return_annotation(self):
        """batch_render should be annotated to return list[Path]."""
        sig = inspect.signature(batch_render)
        ret = sig.return_annotation
        assert ret == list[Path] or ret == "list[Path]"
