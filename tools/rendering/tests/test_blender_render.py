"""Static tests for blender_render.py.

These tests verify the script structure without requiring Blender's Python
interpreter. They parse the script as an AST and check for required
functions, constants, and argument definitions.
"""
from __future__ import annotations

import ast
import re
import textwrap
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "blender_render.py"


@pytest.fixture
def script_source() -> str:
    """Read the blender_render.py source code."""
    return SCRIPT_PATH.read_text()


@pytest.fixture
def script_ast(script_source: str) -> ast.Module:
    """Parse blender_render.py into an AST."""
    return ast.parse(script_source)


# -------------------------------------------------------------------
# Test: Script exists and is valid Python
# -------------------------------------------------------------------


def test_script_exists():
    """blender_render.py must exist."""
    assert SCRIPT_PATH.exists(), f"Script not found at {SCRIPT_PATH}"


def test_script_parses(script_ast: ast.Module):
    """blender_render.py must be valid Python (ast.parse succeeds)."""
    assert isinstance(script_ast, ast.Module)


# -------------------------------------------------------------------
# Test: Required functions are present
# -------------------------------------------------------------------


def test_required_functions(script_ast: ast.Module):
    """Script must define all required scene setup functions."""
    funcs = {
        n.name for n in ast.walk(script_ast) if isinstance(n, ast.FunctionDef)
    }
    required = {
        "setup_renderer",
        "setup_lighting",
        "setup_ground_plane",
        "setup_camera",
        "organize_collections",
        "enhance_materials",
        "import_and_render_frame",
        "parse_args",
        "main",
    }
    missing = required - funcs
    assert not missing, f"Missing functions: {missing}"


# -------------------------------------------------------------------
# Test: Argparse defines expected flags
# -------------------------------------------------------------------


def test_argparse_flags(script_source: str):
    """parse_args must define --usd-dir, --output-dir, --resolution, --samples."""
    required_flags = ["--usd-dir", "--output-dir", "--resolution", "--samples"]
    for flag in required_flags:
        assert flag in script_source, f"Missing argparse flag: {flag}"


def test_argparse_start_end_frame_flags(script_source: str):
    """parse_args must define --start-frame and --end-frame."""
    assert "--start-frame" in script_source
    assert "--end-frame" in script_source


# -------------------------------------------------------------------
# Test: Resolution mapping
# -------------------------------------------------------------------


def test_resolution_map(script_source: str):
    """RESOLUTION_MAP must contain 480p, 720p, and 1080p entries."""
    assert '"480p"' in script_source or "'480p'" in script_source
    assert '"720p"' in script_source or "'720p'" in script_source
    assert '"1080p"' in script_source or "'1080p'" in script_source


def test_resolution_dimensions(script_source: str):
    """Resolution dimensions must be correct."""
    assert "854" in script_source and "480" in script_source
    assert "1280" in script_source and "720" in script_source
    assert "1920" in script_source and "1080" in script_source


# -------------------------------------------------------------------
# Test: Collection name constants
# -------------------------------------------------------------------


def test_collection_names_defined(script_source: str):
    """COLLECTION_NAMES dict must define Robot, Props, Environment, Lights_Camera, Other."""
    assert "COLLECTION_NAMES" in script_source
    for name in ["Robot", "Props", "Environment", "Lights_Camera", "Other"]:
        assert f'"{name}"' in script_source, f"Missing collection: {name}"


# -------------------------------------------------------------------
# Test: 3-point lighting
# -------------------------------------------------------------------


def test_three_point_lighting(script_source: str):
    """Script must define key, fill, and rim lights."""
    assert "Key_Light" in script_source
    assert "Fill_Light" in script_source
    assert "Rim_Light" in script_source


def test_light_energies(script_source: str):
    """Key=500W, Fill=200W, Rim=300W."""
    assert "500" in script_source  # key light energy
    assert "200" in script_source  # fill light energy
    assert "300" in script_source  # rim light energy


# -------------------------------------------------------------------
# Test: Camera orbit
# -------------------------------------------------------------------


def test_camera_orbit_uses_azimuth(script_source: str):
    """Camera setup must compute azimuth for orbit calculation."""
    assert "azimuth" in script_source
    assert "math.cos" in script_source or "cos(" in script_source
    assert "math.sin" in script_source or "sin(" in script_source


# -------------------------------------------------------------------
# Test: Classification regex patterns
# -------------------------------------------------------------------


def test_robot_pattern(script_source: str):
    """Robot classification pattern must include panda, arm, hand, finger, link, joint."""
    for keyword in ["panda", "arm", "hand", "finger", "link", "joint"]:
        assert keyword in script_source.lower()


def test_props_pattern(script_source: str):
    """Props classification pattern must include common prop names."""
    for keyword in ["cube", "plate", "mug", "tray", "apple"]:
        assert keyword in script_source.lower()


def test_env_pattern(script_source: str):
    """Environment classification pattern must include floor, table, cabinet."""
    for keyword in ["floor", "table", "cabinet"]:
        assert keyword in script_source.lower()
