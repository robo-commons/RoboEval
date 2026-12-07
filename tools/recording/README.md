# Recording & Content Production

How to produce visual content (videos, snapshots) from RoboEval task scenes.

## Visual Configuration

All scenes share the same base visual setup defined in XML config files:

| Setting | File | What it does |
|---------|------|-------------|
| Black background | `roboeval/envs/xmls/world.xml` | Skybox `rgb1/rgb2="0 0 0"`, haze `rgba="0 0 0 1"` |
| Hidden floor | `roboeval/envs/xmls/world.xml` | Floor geom `group="3"` (collision-only, not rendered) |
| Wood table texture | `roboeval/envs/xmls/props/table/assets/table.png` | `LightWoodCounters.png` light wood grain |
| Untinted material | `roboeval/envs/xmls/props/table/table.xml` | Material `rgba="1 1 1 1"` (no darkening tint) |

The recording pipeline (`scene_renderer.py`) applies additional programmatic overrides on top of the XML defaults:
- Disables MuJoCo fog (`mjRND_FOG = 0`)
- Enables shadows (`mjRND_SHADOW = 1`)
- Sets 4x multisampling
- Sets far clip plane to 50.0

These overrides are applied at render-time in Python, not stored in XML.

### Texture Files

Located in `roboeval/envs/xmls/props/table/assets/`:

| File | Description |
|------|-------------|
| `table.png` | **Active texture** — currently `LightWoodCounters.png` (light wood grain, 1756x1756) |
| `table_original.png` | Original grey/white UV texture (1024x1024) — kept as backup |
| `LightWoodCounters.png` | Source light wood grain texture |
| `wood_texture.png` | Alternative dark brown wood (512x512, unused) |

To change the table texture, replace `table.png` with the desired texture file. The XML always references `file="table.png"`.

## Recording Pipeline

**Entry point:** `tools/recording/cli.py`

```bash
# Record a single storyboard slot
python -m tools.recording.cli record --slot hero_01 --output output/videos/

# Batch render all storyboard slots
python -m tools.recording.cli batch --output output/videos/

# Batch render from results directory (discovers tasks automatically)
python -m tools.recording.cli batch-from-results --results-dir results --output output/videos/
```

### How it works

1. `cli.py` resolves slot assignments from `config.py` (maps slot IDs to task class names and video types)
2. `result_loader.py` discovers generated task code in `results/` directory
3. `scene_renderer.py` instantiates the task environment, applies visual overrides, and renders frames along a camera path
4. Frames are assembled into MP4 via ffmpeg

### Camera paths (`camera_paths.py`)

| Path | Description |
|------|-------------|
| `orbit_360` | Full 360-degree orbit around scene |
| `arc_sweep` | Partial arc sweep |
| `pan_flyby` | Pan with zoom (used by most storyboard types) |
| `fixed_view` | Static camera angle |

### Video types (`config.py`)

| Type | Resolution | Duration | FPS |
|------|-----------|----------|-----|
| `hero` | 1080p | 10s | 30 |
| `grid` | 1080p | 4s | 24 |

## Task Generation Snapshots

Task generation lives in [RoboCommons](https://github.com/robo-commons/robocommons). It renders snapshots with the environment's default renderer, which reads the base XML configuration directly, and saves them to `results/sessions/<session_id>/<TaskName>/snapshots/`.

## Verifying Visuals

To verify both pipelines produce correct visuals, load an existing task and render:

```python
from tools.recording.result_loader import load_task_class_from_file
from roboeval.action_modes import JointPositionActionMode
from roboeval.robots.configs.panda import SinglePanda
from pathlib import Path
import numpy as np
from PIL import Image

code = Path("results/<session>/<task>/code.py")
TaskClass = load_task_class_from_file(code)
env = TaskClass(
    action_mode=JointPositionActionMode(
        floating_base=True, absolute=True,
        block_until_reached=True, floating_dofs=[],
    ),
    render_mode="rgb_array", control_frequency=50,
    robot_cls=SinglePanda,
)
env.reset(seed=42)
for _ in range(5):
    env.render()  # warmup
frame = np.asarray(env.render())
Image.fromarray(frame).save("test_snapshot.png")
env.close()
```

Expected result: black background, light wood table, no checkerboard floor, 1200x1200 resolution.
