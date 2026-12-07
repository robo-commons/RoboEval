"""Simulation recording tool for MuJoCo task environments.

Renders static MuJoCo scenes with animated camera fly-bys to produce
storyboard video slots (hero, grid, gallery, eval, validation, variations).
"""

from tools.recording.camera_paths import orbit_360, arc_sweep, fixed_view
from tools.recording.scene_renderer import render_scene_video

__all__ = ["render_scene_video", "orbit_360", "arc_sweep", "fixed_view"]
