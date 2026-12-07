"""62-task video curriculum for v5.0 milestone.

Single source of truth for task prompts, IDs, categories, camera assignments,
block counts, and phase mappings. All downstream phases (33-37, reordered: curriculum 33-36, gallery 37) and the batch
script import from here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class CurriculumTask:
    """One curriculum task entry."""

    id: str
    prompt: str
    category: str
    camera: str
    block_count: int
    phase: int


CURRICULUM: Dict[str, CurriculumTask] = {
    # -----------------------------------------------------------------------
    # Gallery (9 tasks, phase 37, orbit_360)
    # -----------------------------------------------------------------------
    "GAL-01": CurriculumTask(
        id="GAL-01",
        prompt="Build a 6-block tower with blocks colored red, orange, yellow, green, blue, purple from bottom to top",
        category="gallery",
        camera="orbit_360",
        block_count=6,
        phase=37,
    ),
    "GAL-02": CurriculumTask(
        id="GAL-02",
        prompt="Build a pyramid with 3 blocks on the bottom row, 2 in the middle, 1 on top, alternating warm colors (red, yellow, orange) and cool colors (blue, green, purple)",
        category="gallery",
        camera="orbit_360",
        block_count=6,
        phase=37,
    ),
    "GAL-03": CurriculumTask(
        id="GAL-03",
        prompt="Spell the word ROBOT using 5 semantic letter cubes arranged in a line left to right on the table",
        category="gallery",
        camera="orbit_360",
        block_count=5,
        phase=37,
    ),
    "GAL-04": CurriculumTask(
        id="GAL-04",
        prompt="Arrange 8 colored cubes in a circle on the table with 1 differently colored cube in the center",
        category="gallery",
        camera="orbit_360",
        block_count=9,
        phase=37,
    ),
    "GAL-05": CurriculumTask(
        id="GAL-05",
        prompt="Build a wall of 6 semantic letter cubes labeled A through F, arranged as 2 rows of 3 cubes stacked",
        category="gallery",
        camera="orbit_360",
        block_count=6,
        phase=37,
    ),
    "GAL-06": CurriculumTask(
        id="GAL-06",
        prompt="Build a 5-step ascending staircase where step 1 is 1 block tall, step 2 is 2 blocks tall, up to step 5 at 5 blocks tall, using colored blocks",
        category="gallery",
        camera="orbit_360",
        block_count=15,
        phase=37,
    ),
    "GAL-07": CurriculumTask(
        id="GAL-07",
        prompt="Sort 9 colored blocks into 3 separated piles on the table: 3 red blocks in one pile, 3 blue blocks in another, 3 green blocks in the third",
        category="gallery",
        camera="orbit_360",
        block_count=9,
        phase=37,
    ),
    "GAL-08": CurriculumTask(
        id="GAL-08",
        prompt="Build a 2x2x2 cube structure using 8 colored blocks: 4 blocks in a square base and 4 blocks stacked directly on top",
        category="gallery",
        camera="orbit_360",
        block_count=8,
        phase=37,
    ),
    "GAL-09": CurriculumTask(
        id="GAL-09",
        prompt="Build a bridge with 2 columns of 2 stacked blocks each, spaced apart, with 1 block spanning across the top",
        category="gallery",
        camera="orbit_360",
        block_count=5,
        phase=37,
    ),

    # -----------------------------------------------------------------------
    # Tower (7 tasks, phase 33, pan_flyby)
    # -----------------------------------------------------------------------
    "TWR-01": CurriculumTask(
        id="TWR-01",
        prompt="Stack 3 blocks into a tower: red on bottom, green in middle, blue on top",
        category="tower",
        camera="pan_flyby",
        block_count=3,
        phase=33,
    ),
    "TWR-02": CurriculumTask(
        id="TWR-02",
        prompt="Stack 4 blocks into a tower with a warm color gradient: red on bottom, then orange, then yellow, then light yellow on top",
        category="tower",
        camera="pan_flyby",
        block_count=4,
        phase=33,
    ),
    "TWR-03": CurriculumTask(
        id="TWR-03",
        prompt="Stack 5 blocks into a tower with a cool color gradient: dark blue on bottom, then blue, then cyan, then light green, then green on top",
        category="tower",
        camera="pan_flyby",
        block_count=5,
        phase=33,
    ),
    "TWR-04": CurriculumTask(
        id="TWR-04",
        prompt="Build 2 towers side by side on the table, each 3 blocks tall, one with red blocks and one with blue blocks",
        category="tower",
        camera="pan_flyby",
        block_count=6,
        phase=33,
    ),
    "TWR-05": CurriculumTask(
        id="TWR-05",
        prompt="Stack 4 blocks into a tower alternating red and blue: red, blue, red, blue from bottom to top",
        category="tower",
        camera="pan_flyby",
        block_count=4,
        phase=33,
    ),
    "TWR-06": CurriculumTask(
        id="TWR-06",
        prompt="Stack 5 blocks into a tower with descending brightness: white on bottom, then light gray, gray, dark gray, black on top",
        category="tower",
        camera="pan_flyby",
        block_count=5,
        phase=33,
    ),
    "TWR-07": CurriculumTask(
        id="TWR-07",
        prompt="Build 4 mini towers of 2 blocks each, one in each corner area of the table",
        category="tower",
        camera="pan_flyby",
        block_count=8,
        phase=33,
    ),

    # -----------------------------------------------------------------------
    # Pyramid (6 tasks, phase 33, pan_flyby)
    # -----------------------------------------------------------------------
    "PYR-01": CurriculumTask(
        id="PYR-01",
        prompt="Build a pyramid of all red blocks: 3 on the bottom row, 2 in the middle, 1 on top",
        category="pyramid",
        camera="pan_flyby",
        block_count=6,
        phase=33,
    ),
    "PYR-02": CurriculumTask(
        id="PYR-02",
        prompt="Build a large pyramid with 4 blocks on the bottom, 3 next, 2 next, 1 on top, using rainbow-colored blocks",
        category="pyramid",
        camera="pan_flyby",
        block_count=10,
        phase=33,
    ),
    "PYR-03": CurriculumTask(
        id="PYR-03",
        prompt="Build a pyramid using semantic letter cubes A through F: 3 cubes on bottom (A, B, C), 2 in middle (D, E), 1 on top (F)",
        category="pyramid",
        camera="pan_flyby",
        block_count=6,
        phase=33,
    ),
    "PYR-04": CurriculumTask(
        id="PYR-04",
        prompt="Build a small pyramid with 2 blocks on the bottom and 1 block centered on top",
        category="pyramid",
        camera="pan_flyby",
        block_count=3,
        phase=33,
    ),
    "PYR-05": CurriculumTask(
        id="PYR-05",
        prompt="Build a pyramid with 3 cool-colored blocks on the bottom (blue, cyan, green), 2 warm blocks in middle (orange, yellow), 1 red block on top",
        category="pyramid",
        camera="pan_flyby",
        block_count=6,
        phase=33,
    ),
    "PYR-06": CurriculumTask(
        id="PYR-06",
        prompt="Build 2 small pyramids side by side, each with 2 blocks on bottom and 1 on top",
        category="pyramid",
        camera="pan_flyby",
        block_count=6,
        phase=33,
    ),

    # -----------------------------------------------------------------------
    # Line (6 tasks, phase 34, pan_flyby)
    # -----------------------------------------------------------------------
    "LIN-01": CurriculumTask(
        id="LIN-01",
        prompt="Arrange 5 blocks in a straight line from left to right in rainbow order: red, orange, yellow, green, blue",
        category="line",
        camera="pan_flyby",
        block_count=5,
        phase=34,
    ),
    "LIN-02": CurriculumTask(
        id="LIN-02",
        prompt="Arrange 3 semantic letter cubes A, B, C in a straight line from left to right on the table",
        category="line",
        camera="pan_flyby",
        block_count=3,
        phase=34,
    ),
    "LIN-03": CurriculumTask(
        id="LIN-03",
        prompt="Arrange 6 blocks in a straight line alternating red and blue: red, blue, red, blue, red, blue",
        category="line",
        camera="pan_flyby",
        block_count=6,
        phase=34,
    ),
    "LIN-04": CurriculumTask(
        id="LIN-04",
        prompt="Arrange 5 colored blocks in a diagonal line across the table from the front-left to the back-right",
        category="line",
        camera="pan_flyby",
        block_count=5,
        phase=34,
    ),
    "LIN-05": CurriculumTask(
        id="LIN-05",
        prompt="Arrange 7 blocks in a line sorted by color hue: red, orange, yellow, green, cyan, blue, purple",
        category="line",
        camera="pan_flyby",
        block_count=7,
        phase=34,
    ),
    "LIN-06": CurriculumTask(
        id="LIN-06",
        prompt="Arrange 3 colored blocks in a line going from front to back (depth direction) on the table",
        category="line",
        camera="pan_flyby",
        block_count=3,
        phase=34,
    ),

    # -----------------------------------------------------------------------
    # Spelling (6 tasks, phase 34, pan_flyby)
    # -----------------------------------------------------------------------
    "SPL-01": CurriculumTask(
        id="SPL-01",
        prompt="Spell HI using 2 semantic letter cubes arranged in a line on the table",
        category="spelling",
        camera="pan_flyby",
        block_count=2,
        phase=34,
    ),
    "SPL-02": CurriculumTask(
        id="SPL-02",
        prompt="Spell CUBE using 4 semantic letter cubes arranged in a line on the table",
        category="spelling",
        camera="pan_flyby",
        block_count=4,
        phase=34,
    ),
    "SPL-03": CurriculumTask(
        id="SPL-03",
        prompt="Arrange 3 semantic number cubes labeled 1, 2, 3 in order from left to right on the table",
        category="spelling",
        camera="pan_flyby",
        block_count=3,
        phase=34,
    ),
    "SPL-04": CurriculumTask(
        id="SPL-04",
        prompt="Arrange semantic letter cubes A and I in a line to spell AI on the table",
        category="spelling",
        camera="pan_flyby",
        block_count=2,
        phase=34,
    ),
    "SPL-05": CurriculumTask(
        id="SPL-05",
        prompt="Arrange semantic letter cubes C, A, B in reverse alphabetical order in a line on the table",
        category="spelling",
        camera="pan_flyby",
        block_count=3,
        phase=34,
    ),
    "SPL-06": CurriculumTask(
        id="SPL-06",
        prompt="Spell ROBO using 4 semantic letter cubes arranged in a curved arc on the table",
        category="spelling",
        camera="pan_flyby",
        block_count=4,
        phase=34,
    ),

    # -----------------------------------------------------------------------
    # Shape (5 tasks, phase 36, pan_flyby)
    # -----------------------------------------------------------------------
    "SHP-01": CurriculumTask(
        id="SHP-01",
        prompt="Arrange 6 blocks of the same color in a circle shape on the table",
        category="shape",
        camera="pan_flyby",
        block_count=6,
        phase=35,
    ),
    "SHP-02": CurriculumTask(
        id="SHP-02",
        prompt="Arrange 8 blocks in a circle on the table, alternating between red and blue blocks",
        category="shape",
        camera="pan_flyby",
        block_count=8,
        phase=35,
    ),
    "SHP-03": CurriculumTask(
        id="SHP-03",
        prompt="Arrange 4 colored blocks in a square shape on the table, one block at each corner",
        category="shape",
        camera="pan_flyby",
        block_count=4,
        phase=35,
    ),
    "SHP-04": CurriculumTask(
        id="SHP-04",
        prompt="Arrange 6 blocks in a circle on the table with 1 differently colored block in the center",
        category="shape",
        camera="pan_flyby",
        block_count=7,
        phase=35,
    ),
    "SHP-05": CurriculumTask(
        id="SHP-05",
        prompt="Arrange 5 colored blocks in a regular pentagon shape on the table",
        category="shape",
        camera="pan_flyby",
        block_count=5,
        phase=35,
    ),

    # -----------------------------------------------------------------------
    # Wall/Grid (6 tasks, phase 36, pan_flyby)
    # -----------------------------------------------------------------------
    "WGR-01": CurriculumTask(
        id="WGR-01",
        prompt="Build a wall 3 blocks wide and 2 blocks tall using colored blocks",
        category="wall_grid",
        camera="pan_flyby",
        block_count=6,
        phase=35,
    ),
    "WGR-02": CurriculumTask(
        id="WGR-02",
        prompt="Build a wall 2 blocks wide and 3 blocks tall using colored blocks",
        category="wall_grid",
        camera="pan_flyby",
        block_count=6,
        phase=35,
    ),
    "WGR-03": CurriculumTask(
        id="WGR-03",
        prompt="Build a wall 4 blocks wide and 2 blocks tall using semantic letter cubes",
        category="wall_grid",
        camera="pan_flyby",
        block_count=8,
        phase=35,
    ),
    "WGR-04": CurriculumTask(
        id="WGR-04",
        prompt="Arrange 4 colored blocks in a 2x2 grid flat on the table surface",
        category="wall_grid",
        camera="pan_flyby",
        block_count=4,
        phase=35,
    ),
    "WGR-05": CurriculumTask(
        id="WGR-05",
        prompt="Arrange 9 blocks in a 3x3 checkerboard pattern flat on the table, alternating red and blue",
        category="wall_grid",
        camera="pan_flyby",
        block_count=9,
        phase=35,
    ),
    "WGR-06": CurriculumTask(
        id="WGR-06",
        prompt="Build an L-shaped wall with 4 blocks in a vertical column and 2 blocks extending horizontally from the bottom",
        category="wall_grid",
        camera="pan_flyby",
        block_count=6,
        phase=35,
    ),

    # -----------------------------------------------------------------------
    # Staircase (5 tasks, phase 36, pan_flyby)
    # -----------------------------------------------------------------------
    "STR-01": CurriculumTask(
        id="STR-01",
        prompt="Build a 3-step ascending staircase: 1 block on the left, 2 stacked in middle, 3 stacked on the right",
        category="staircase",
        camera="pan_flyby",
        block_count=6,
        phase=36,
    ),
    "STR-02": CurriculumTask(
        id="STR-02",
        prompt="Build a 4-step descending staircase: 4 blocks tall on the left, then 3, then 2, then 1 on the right",
        category="staircase",
        camera="pan_flyby",
        block_count=10,
        phase=36,
    ),
    "STR-03": CurriculumTask(
        id="STR-03",
        prompt="Build a 3-step staircase with a color gradient: red step on left, yellow step in middle, green step on right, each step one block taller",
        category="staircase",
        camera="pan_flyby",
        block_count=6,
        phase=36,
    ),
    "STR-04": CurriculumTask(
        id="STR-04",
        prompt="Build a mountain peak shape: 1 block, then 2, then 3, then 2, then 1 block tall, arranged left to right",
        category="staircase",
        camera="pan_flyby",
        block_count=9,
        phase=36,
    ),
    "STR-05": CurriculumTask(
        id="STR-05",
        prompt="Build a 5-step staircase with alternating red and blue steps, each step one block taller than the previous",
        category="staircase",
        camera="pan_flyby",
        block_count=15,
        phase=36,
    ),

    # -----------------------------------------------------------------------
    # 3D Structure (7 tasks, phase 36, pan_flyby)
    # -----------------------------------------------------------------------
    "D3D-01": CurriculumTask(
        id="D3D-01",
        prompt="Build a 2x2x2 cube structure using 8 colored blocks",
        category="3d_structure",
        camera="pan_flyby",
        block_count=8,
        phase=36,
    ),
    "D3D-02": CurriculumTask(
        id="D3D-02",
        prompt="Build a structure with 4 blocks in a 2x2 square base and 1 block centered on top",
        category="3d_structure",
        camera="pan_flyby",
        block_count=5,
        phase=36,
    ),
    "D3D-03": CurriculumTask(
        id="D3D-03",
        prompt="Build a T-shape: 3 blocks in a horizontal row as the base, then stack 2 more blocks vertically on the center block",
        category="3d_structure",
        camera="pan_flyby",
        block_count=5,
        phase=36,
    ),
    "D3D-04": CurriculumTask(
        id="D3D-04",
        prompt="Build a 2-layer brick pattern: 6 blocks in a 2x3 base, then 2 blocks offset on top",
        category="3d_structure",
        camera="pan_flyby",
        block_count=8,
        phase=36,
    ),
    "D3D-05": CurriculumTask(
        id="D3D-05",
        prompt="Build a hollow square frame of 4 blocks on the table, then stack 1 block on each corner making 4 pillars",
        category="3d_structure",
        camera="pan_flyby",
        block_count=8,
        phase=36,
    ),
    "D3D-06": CurriculumTask(
        id="D3D-06",
        prompt="Build a tetrahedron-like shape: 3 blocks in a triangle base with 1 block on top",
        category="3d_structure",
        camera="pan_flyby",
        block_count=4,
        phase=36,
    ),
    "D3D-07": CurriculumTask(
        id="D3D-07",
        prompt="Arrange 5 blocks in a cross shape flat on the table, then place 1 block on top of the center block",
        category="3d_structure",
        camera="pan_flyby",
        block_count=6,
        phase=36,
    ),

    # -----------------------------------------------------------------------
    # Sorting (5 tasks, phase 36, pan_flyby)
    # -----------------------------------------------------------------------
    "SRT-01": CurriculumTask(
        id="SRT-01",
        prompt="Sort 6 blocks into 2 piles: 3 red blocks in one pile and 3 blue blocks in another pile on the table",
        category="sorting",
        camera="pan_flyby",
        block_count=6,
        phase=36,
    ),
    "SRT-02": CurriculumTask(
        id="SRT-02",
        prompt="Sort 6 blocks into 3 piles of 2 blocks each, grouped by color: 2 red, 2 blue, 2 green",
        category="sorting",
        camera="pan_flyby",
        block_count=6,
        phase=36,
    ),
    "SRT-03": CurriculumTask(
        id="SRT-03",
        prompt="Build 2 towers sorted by color temperature: one tower of 3 warm-colored blocks (red, orange, yellow) and one tower of 3 cool-colored blocks (blue, green, purple)",
        category="sorting",
        camera="pan_flyby",
        block_count=6,
        phase=36,
    ),
    "SRT-04": CurriculumTask(
        id="SRT-04",
        prompt="Arrange 5 blocks in a line from darkest to lightest: black, dark gray, gray, light gray, white",
        category="sorting",
        camera="pan_flyby",
        block_count=5,
        phase=36,
    ),
    "SRT-05": CurriculumTask(
        id="SRT-05",
        prompt="Place 4 colored blocks in the 4 corners of the table: red front-left, blue front-right, green back-left, yellow back-right",
        category="sorting",
        camera="pan_flyby",
        block_count=4,
        phase=36,
    ),

    # -----------------------------------------------------------------------
    # Geometric Showcase (5 tasks, phase 34, orbit_360 for 3D structures)
    # -----------------------------------------------------------------------
    "GEO-01": CurriculumTask(
        id="GEO-01",
        prompt="Build a 3x3x3 three-dimensional checkerboard using 27 cubes alternating red and white",
        category="geometric",
        camera="orbit_360",
        block_count=27,
        phase=34,
    ),
    "GEO-03": CurriculumTask(
        id="GEO-03",
        prompt="Build a castle fortress with four 4-cube corner towers connected by 2-high walls",
        category="geometric",
        camera="orbit_360",
        block_count=40,
        phase=34,
    ),
    "GEO-04": CurriculumTask(
        id="GEO-04",
        prompt="Arrange colored cubes on the table to form a pixel-art dog silhouette with body, head, tail, and legs",
        category="geometric",
        camera="pan_flyby",
        block_count=24,
        phase=34,
    ),
    "GEO-05": CurriculumTask(
        id="GEO-05",
        prompt="Build a 4-layer spiral ziggurat pyramid where each layer is rotated 15 degrees, rainbow gradient from base to peak",
        category="geometric",
        camera="orbit_360",
        block_count=30,
        phase=34,
    ),
}

# ---------------------------------------------------------------------------
# Module-level validation
# ---------------------------------------------------------------------------
assert len(CURRICULUM) == 66, f"Expected 66 tasks, got {len(CURRICULUM)}"
assert len(set(CURRICULUM.keys())) == 66, "Duplicate task IDs detected"


def get_tasks_by_phase(phase: int) -> List[CurriculumTask]:
    """Return all curriculum tasks assigned to the given phase."""
    return [t for t in CURRICULUM.values() if t.phase == phase]


def get_tasks_by_category(category: str) -> List[CurriculumTask]:
    """Return all curriculum tasks in the given category."""
    return [t for t in CURRICULUM.values() if t.category == category]
