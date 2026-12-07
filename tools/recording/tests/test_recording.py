"""Unit tests for the recording tool (no MuJoCo required)."""

from __future__ import annotations

import pytest

from tools.recording.camera_paths import orbit_360, arc_sweep, pan_flyby, fixed_view
from tools.recording.config import (
    RESOLUTION_PRESETS,
    SLOT_ASSIGNMENTS,
    VIDEO_TYPE_CONFIGS,
    RecordingConfig,
)


# ---------------------------------------------------------------------------
# Camera paths
# ---------------------------------------------------------------------------

class TestOrbit360:
    def test_correct_count(self):
        path = orbit_360(300)
        assert len(path) == 300

    def test_seamless_loop(self):
        """First and last frame azimuths should be within ~2 degrees
        (360/N apart, which for 300 frames is 1.2 degrees)."""
        path = orbit_360(300)
        diff = abs(path[0]["azimuth"] - path[-1]["azimuth"])
        # Account for wrap-around (e.g. 0 vs 358.8)
        diff = min(diff, 360.0 - diff)
        assert diff < 2.0

    def test_elevation_preserved(self):
        path = orbit_360(10, elevation=-30)
        assert all(f["elevation"] == -30 for f in path)

    def test_empty(self):
        assert orbit_360(0) == []


class TestArcSweep:
    def test_correct_count(self):
        arc = arc_sweep(90, sweep_degrees=45)
        assert len(arc) == 90

    def test_covers_expected_range(self):
        arc = arc_sweep(100, sweep_degrees=45, start_azimuth=100)
        first_az = arc[0]["azimuth"]
        last_az = arc[-1]["azimuth"]
        swept = last_az - first_az
        assert abs(swept - 45.0) < 0.01

    def test_single_frame(self):
        arc = arc_sweep(1, start_azimuth=90)
        assert len(arc) == 1
        assert arc[0]["azimuth"] == 90.0


class TestPanFlyby:
    def test_correct_count(self):
        path = pan_flyby(200)
        assert len(path) == 200

    def test_azimuth_progresses(self):
        path = pan_flyby(100, start_azimuth=90.0, end_azimuth=270.0)
        assert path[0]["azimuth"] == pytest.approx(90.0)
        assert path[-1]["azimuth"] == pytest.approx(270.0)

    def test_elevation_transitions(self):
        path = pan_flyby(100, start_elevation=-10.0, end_elevation=-40.0)
        assert path[0]["elevation"] == pytest.approx(-10.0)
        assert path[-1]["elevation"] == pytest.approx(-40.0)

    def test_distance_transitions(self):
        path = pan_flyby(100, start_distance=3.5, end_distance=2.0)
        assert path[0]["distance"] == pytest.approx(3.5)
        assert path[-1]["distance"] == pytest.approx(2.0)

    def test_single_frame(self):
        path = pan_flyby(1, start_azimuth=45.0)
        assert len(path) == 1
        assert path[0]["azimuth"] == pytest.approx(45.0)

    def test_empty(self):
        assert pan_flyby(0) == []


class TestFixedView:
    def test_all_frames_identical(self):
        fix = fixed_view(60)
        assert all(f["azimuth"] == fix[0]["azimuth"] for f in fix)
        assert all(f["elevation"] == fix[0]["elevation"] for f in fix)
        assert all(f["distance"] == fix[0]["distance"] for f in fix)

    def test_correct_count(self):
        assert len(fixed_view(120)) == 120


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class TestSlotAssignments:
    def test_exactly_24_entries(self):
        assert len(SLOT_ASSIGNMENTS) == 24

    def test_all_have_class_name(self):
        for slot_id, assignment in SLOT_ASSIGNMENTS.items():
            assert "class_name" in assignment, f"{slot_id} missing class_name"

    def test_all_6_video_types_represented(self):
        types = {v["type"] for v in SLOT_ASSIGNMENTS.values()}
        expected = {"hero", "grid", "variations", "gallery", "eval", "validation"}
        assert types == expected

    def test_slot_ids_match_type_prefix(self):
        for slot_id, assignment in SLOT_ASSIGNMENTS.items():
            prefix = slot_id.rsplit("_", 1)[0]
            assert prefix == assignment["type"], (
                f"Slot {slot_id} prefix '{prefix}' != type '{assignment['type']}'"
            )

    def test_correct_distribution(self):
        from collections import Counter
        counts = Counter(v["type"] for v in SLOT_ASSIGNMENTS.values())
        assert counts["hero"] == 1
        assert counts["grid"] == 8
        assert counts["variations"] == 4
        assert counts["gallery"] == 5
        assert counts["eval"] == 5
        assert counts["validation"] == 1


class TestVideoTypeConfigs:
    def test_all_types_present(self):
        expected = {"hero", "grid", "variations", "gallery", "eval", "validation"}
        assert set(VIDEO_TYPE_CONFIGS.keys()) == expected

    def test_each_has_required_keys(self):
        for vtype, cfg in VIDEO_TYPE_CONFIGS.items():
            assert "resolution" in cfg, f"{vtype} missing resolution"
            assert "duration" in cfg, f"{vtype} missing duration"
            assert "fps" in cfg, f"{vtype} missing fps"
            assert "camera" in cfg, f"{vtype} missing camera"


class TestRecordingConfig:
    def test_default_resolution(self):
        cfg = RecordingConfig()
        assert cfg.width == 1280
        assert cfg.height == 720

    def test_1080p(self):
        cfg = RecordingConfig(resolution="1080p")
        assert cfg.width == 1920
        assert cfg.height == 1080

    def test_480p(self):
        cfg = RecordingConfig(resolution="480p")
        assert cfg.width == 854
        assert cfg.height == 480
