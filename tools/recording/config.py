"""Video type configs and task-to-slot assignments for simulation recordings.

All 24 storyboard slots are sourced from SimGen-generated block tasks in
results/. Each slot references a goal_state_code.py file that places
ColoredCubes and SemanticCubes in their solved goal positions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

RESOLUTION_PRESETS = {
    "480p": (854, 480),
    "720p": (1280, 720),
    "1080p": (1920, 1080),
}


@dataclass
class RecordingConfig:
    """Per-recording configuration."""

    resolution: str = "720p"
    fps: int = 30
    duration: float = 5.0
    seed: int = 42

    @property
    def width(self) -> int:
        return RESOLUTION_PRESETS[self.resolution][0]

    @property
    def height(self) -> int:
        return RESOLUTION_PRESETS[self.resolution][1]


# ---------------------------------------------------------------------------
# Video type defaults — all use pan_flyby orbit camera
# ---------------------------------------------------------------------------

VIDEO_TYPE_CONFIGS: Dict[str, Dict[str, Any]] = {
    "hero": {
        "resolution": "1080p",
        "duration": 10.0,
        "fps": 30,
        "camera": "pan_flyby",
        "camera_kwargs": {
            "start_azimuth": 60.0,
            "end_azimuth": 420.0,
            "start_elevation": -10.0,
            "end_elevation": -30.0,
            "start_distance": 3.5,
            "end_distance": 2.2,
        },
    },
    "grid": {
        "resolution": "1080p",
        "duration": 4.0,
        "fps": 24,
        "camera": "pan_flyby",
        "camera_kwargs": {
            "start_azimuth": 100.0,
            "end_azimuth": 260.0,
            "start_elevation": -15.0,
            "end_elevation": -30.0,
            "start_distance": 2.8,
            "end_distance": 2.0,
        },
    },
    "variations": {
        "resolution": "1080p",
        "duration": 4.0,
        "fps": 24,
        "camera": "pan_flyby",
        "camera_kwargs": {
            "start_azimuth": 120.0,
            "end_azimuth": 300.0,
            "start_elevation": -12.0,
            "end_elevation": -35.0,
            "start_distance": 3.0,
            "end_distance": 2.0,
        },
    },
    "gallery": {
        "resolution": "1080p",
        "duration": 8.0,
        "fps": 30,
        "camera": "pan_flyby",
        "camera_kwargs": {
            "start_azimuth": 45.0,
            "end_azimuth": 405.0,
            "start_elevation": -10.0,
            "end_elevation": -30.0,
            "start_distance": 3.2,
            "end_distance": 2.0,
        },
    },
    "eval": {
        "resolution": "1080p",
        "duration": 7.0,
        "fps": 24,
        "camera": "pan_flyby",
        "camera_kwargs": {
            "start_azimuth": 80.0,
            "end_azimuth": 280.0,
            "start_elevation": -15.0,
            "end_elevation": -35.0,
            "start_distance": 3.0,
            "end_distance": 2.2,
        },
    },
    "validation": {
        "resolution": "1080p",
        "duration": 7.0,
        "fps": 24,
        "camera": "pan_flyby",
        "camera_kwargs": {
            "start_azimuth": 90.0,
            "end_azimuth": 270.0,
            "start_elevation": -15.0,
            "end_elevation": -35.0,
            "start_distance": 3.0,
            "end_distance": 2.0,
        },
    },
    # --- v5.0 curriculum video types -------------------------------------------
    "curriculum_orbit": {
        "resolution": "1080p",
        "duration": 8.0,
        "fps": 30,
        "camera": "orbit_360",
        "camera_kwargs": {
            "elevation": -25.0,
            "distance": 2.5,
            "start_azimuth": 0.0,
        },
    },
    "curriculum_pan": {
        "resolution": "1080p",
        "duration": 6.0,
        "fps": 30,
        "camera": "slow_zoom",
        "camera_kwargs": {
            "azimuth": 53.2,
            "elevation": -17.7,
            "start_distance": 1.1,
            "end_distance": 0.3,
        },
        "lookat": (0.318, -0.194, 1.191),
    },
}

# ---------------------------------------------------------------------------
# Slot assignments — 24 block-domain goal states from SimGen results
# ---------------------------------------------------------------------------
# Each slot references a SimGen-generated task by class_name.
# The CLI resolves class_name -> goal_state_code.py path via result_loader.
#
# Storyboard design rationale:
#
# HERO (1):   Most visually striking — smiley face made of colored cubes
# GRID (8):   Rapid-fire diversity — one from each task category
# VARIATIONS (4): Same "spelling" task, different words — shows combinatorics
# GALLERY (5): Complex structures that reward a slow orbit
# EVAL (5):   Goal-directed tasks with targets and constraints
# VALIDATION (1): Pipeline correctness — sequential block-to-target

SLOT_ASSIGNMENTS: Dict[str, Dict[str, str]] = {
    # --- HERO (1) — the flagship shot -----------------------------------------
    # 10-block pyramid: the most visually impressive 3D structure.
    # 4-3-2-1 layers of colored blocks — communicates "AI builds complex structures."
    "hero_01": {
        "class_name": "BlockPyramidBuildingTask",
        "type": "hero",
    },

    # --- GRID (8) — rapid diversity showcase ----------------------------------
    # Each clip shows a fundamentally different structure/goal.
    #
    # 3D structures (the most eye-catching)
    "grid_01": {
        "class_name": "ColoredBlockTowerStacking",  # 5-block tall tower
        "type": "grid",
    },
    "grid_02": {
        "class_name": "BridgeBuildingTask",  # bridge: 2 columns + span
        "type": "grid",
    },
    "grid_03": {
        "class_name": "ColoredBlockStaircaseBuild",  # staircase 1-2-3
        "type": "grid",
    },
    "grid_04": {
        "class_name": "ColoredBlockWallBuilding",  # 3×2 wall
        "type": "grid",
    },
    # 2D patterns
    "grid_05": {
        "class_name": "SmileyFaceCubeArrangement",  # smiley face
        "type": "grid",
    },
    "grid_06": {
        "class_name": "RightArrowBlockArrangement",  # arrow shape
        "type": "grid",
    },
    # Semantic cubes
    "grid_07": {
        "class_name": "RobotWordSpellingTask",  # spell "ROBOT"
        "type": "grid",
    },
    # Goal-directed
    "grid_08": {
        "class_name": "ColorBlockLineMatching",  # blocks on color patches
        "type": "grid",
    },

    # --- VARIATIONS (4) — same category, different structures -----------------
    # All are 3D stacking tasks, but with different configurations.
    # Shows how SimGen generates combinatorial variety from the same building blocks.
    "variations_01": {
        "class_name": "ColoredBlockPyramidStacking",  # pyramid 3-2-1
        "type": "variations",
    },
    "variations_02": {
        "class_name": "AlternatingColorBlockStacking",  # red/blue alternating tower
        "type": "variations",
    },
    "variations_03": {
        "class_name": "DualTowerStackingTask",  # two 3-block towers
        "type": "variations",
    },
    "variations_04": {
        "class_name": "BlueOnRedStackingTask",  # simple 2-block stack
        "type": "variations",
    },

    # --- GALLERY (5) — detailed orbits around complex scenes ------------------
    "gallery_01": {
        "class_name": "BlockPyramidBuildingTask",  # 10-block pyramid
        "type": "gallery",
    },
    "gallery_02": {
        "class_name": "BridgeBuildingTask",  # bridge structure
        "type": "gallery",
    },
    "gallery_03": {
        "class_name": "ColoredBlockWallBuilding",  # 3×2 wall
        "type": "gallery",
    },
    "gallery_04": {
        "class_name": "SmileyFaceBlockArrangement",  # smiley face
        "type": "gallery",
    },
    "gallery_05": {
        "class_name": "ColoredCubeCircleArrangementTask",  # 8-cube circle
        "type": "gallery",
    },

    # --- EVAL (5) — evaluation-style tasks ------------------------------------
    "eval_01": {
        "class_name": "RedBlockPushingTask",  # push to target patch
        "type": "eval",
    },
    "eval_02": {
        "class_name": "CubeHandOff",  # gripper handoff
        "type": "eval",
    },
    "eval_03": {
        "class_name": "AlphabetBlockLineArrangement",  # A-B-C-D-E
        "type": "eval",
    },
    "eval_04": {
        "class_name": "NumberBlockOrdering",  # 1-2-3-4-5
        "type": "eval",
    },
    "eval_05": {
        "class_name": "ColorGradientBlockAlignment",  # color gradient line
        "type": "eval",
    },

    # --- VALIDATION (1) — pipeline correctness proof --------------------------
    "validation_01": {
        "class_name": "TShapeBlockArrangement",  # T-shape
        "type": "validation",
    },
}

# ---------------------------------------------------------------------------
# v5.0 Curriculum slots — 62 task prompts mapped to camera types
# ---------------------------------------------------------------------------
# Generated programmatically from the curriculum data file.
# Each entry maps task_id -> {task_id, prompt, type}.

from tools.recording.curriculum import CURRICULUM  # noqa: E402

CURRICULUM_SLOTS: Dict[str, Dict[str, str]] = {}
for _task_id, _task in CURRICULUM.items():
    _video_type = "curriculum_orbit" if _task.camera == "orbit_360" else "curriculum_pan"
    CURRICULUM_SLOTS[_task_id] = {
        "task_id": _task_id,
        "prompt": _task.prompt,
        "type": _video_type,
    }
