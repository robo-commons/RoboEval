"""Blender Python script for USD import and Cycles rendering.

Invoked via: blender --background --python blender_render.py -- [args]

Imports per-frame USD files produced by usd_exporter.py and renders them
with professional 3-point lighting, camera orbit, and ground plane using
Blender Cycles.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import bpy
from mathutils import Vector

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RESOLUTION_MAP = {
    "480p": (854, 480),
    "720p": (1280, 720),
    "1080p": (1920, 1080),
}

SCENE_CENTER = Vector((0.0, 0.0, 1.0))  # Typical MuJoCo table height

COLLECTION_NAMES = {
    "robot": "Robot",
    "props": "Props",
    "environment": "Environment",
    "lights_camera": "Lights_Camera",
    "other": "Other",
}

# Regex patterns for collection classification
PATTERN_ROBOT = re.compile(
    r"(panda|arm|hand|finger|link|joint)", re.IGNORECASE
)
PATTERN_PROPS = re.compile(
    r"(cube|plate|mug|tray|apple|pan|pot|fork|knife|spoon|cereal|book|block)",
    re.IGNORECASE,
)
PATTERN_ENV = re.compile(
    r"(floor|table|cabinet|ground)", re.IGNORECASE
)

# ---------------------------------------------------------------------------
# Renderer setup
# ---------------------------------------------------------------------------


def setup_renderer(resolution: str = "720p", samples: int = 64) -> None:
    """Configure Blender Cycles renderer with resolution and sample count."""
    scene = bpy.context.scene

    # Engine
    scene.render.engine = "CYCLES"

    # Try GPU, fall back to CPU
    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs is not None:
        cprefs = prefs.preferences
        # Attempt to activate GPU devices
        try:
            cprefs.get_devices()
            for device_type in ("OPTIX", "CUDA", "METAL", "HIP", "ONEAPI"):
                try:
                    cprefs.compute_device_type = device_type
                    cprefs.get_devices()
                    has_gpu = any(
                        d.use for d in cprefs.devices if d.type != "CPU"
                    )
                    if has_gpu:
                        scene.cycles.device = "GPU"
                        break
                except Exception:
                    continue
            else:
                scene.cycles.device = "CPU"
        except Exception:
            scene.cycles.device = "CPU"
    else:
        scene.cycles.device = "CPU"

    # Samples
    scene.cycles.samples = samples

    # Resolution
    width, height = RESOLUTION_MAP.get(resolution, RESOLUTION_MAP["720p"])
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100

    # Film -- opaque (we add our own ground plane)
    scene.render.film_transparent = False

    # Output format
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.color_mode = "RGBA"


# ---------------------------------------------------------------------------
# 3-Point Lighting
# ---------------------------------------------------------------------------


def _add_area_light(
    name: str,
    energy: float,
    location: tuple[float, float, float],
    color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    size: float = 2.0,
) -> bpy.types.Object:
    """Create an area light aimed at SCENE_CENTER."""
    bpy.ops.object.light_add(type="AREA", location=location)
    light_obj = bpy.context.active_object
    light_obj.name = name
    light_obj.data.name = name
    light_obj.data.energy = energy
    light_obj.data.size = size
    light_obj.data.color = color

    # Point light at scene center via track-to constraint
    constraint = light_obj.constraints.new(type="TRACK_TO")
    # Create an empty at scene center for tracking
    target = _get_or_create_scene_center_empty()
    constraint.target = target
    constraint.track_axis = "TRACK_NEGATIVE_Z"
    constraint.up_axis = "UP_Y"

    return light_obj


def _get_or_create_scene_center_empty() -> bpy.types.Object:
    """Get or create an empty object at SCENE_CENTER for tracking targets."""
    name = "_SceneCenter"
    existing = bpy.data.objects.get(name)
    if existing is not None:
        return existing
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=SCENE_CENTER)
    empty = bpy.context.active_object
    empty.name = name
    return empty


def setup_lighting() -> list[bpy.types.Object]:
    """Create professional 3-point lighting around the scene center.

    Returns list of created light objects.
    """
    lights = []

    # Key light: front-right, warm, 500W
    lights.append(
        _add_area_light(
            name="Key_Light",
            energy=500.0,
            location=(2.0, -2.0, 3.0),
            color=(1.0, 0.95, 0.9),  # Warm yellowish
            size=2.0,
        )
    )

    # Fill light: front-left, cool, 200W
    lights.append(
        _add_area_light(
            name="Fill_Light",
            energy=200.0,
            location=(-2.0, -1.5, 2.5),
            color=(0.9, 0.95, 1.0),  # Cool bluish
            size=2.0,
        )
    )

    # Rim/back light: behind and above, neutral white, 300W
    lights.append(
        _add_area_light(
            name="Rim_Light",
            energy=300.0,
            location=(0.0, 2.0, 3.5),
            color=(1.0, 1.0, 1.0),
            size=1.5,
        )
    )

    return lights


# ---------------------------------------------------------------------------
# Ground Plane
# ---------------------------------------------------------------------------


def setup_ground_plane() -> bpy.types.Object:
    """Add a large matte gray ground plane at Z=0 (MuJoCo floor level)."""
    bpy.ops.mesh.primitive_plane_add(size=20.0, location=(0, 0, 0))
    plane = bpy.context.active_object
    plane.name = "GroundPlane"

    # Create matte gray material
    mat = bpy.data.materials.new(name="GroundMaterial")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.3, 0.3, 0.3, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.8
        # Metallic = 0 for matte
        bsdf.inputs["Metallic"].default_value = 0.0

    # Assign material
    if plane.data.materials:
        plane.data.materials[0] = mat
    else:
        plane.data.materials.append(mat)

    return plane


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------


def setup_camera(
    frame_idx: int,
    total_frames: int,
    distance: float = 3.0,
    elevation_deg: float = -25.0,
) -> bpy.types.Object:
    """Position camera on orbit around SCENE_CENTER.

    Camera azimuth rotates 360 degrees over the full frame sequence for a
    smooth orbit effect matching the render_video.py pattern.
    """
    # Find or create camera
    cam_obj = bpy.data.objects.get("RenderCamera")
    if cam_obj is None:
        bpy.ops.object.camera_add()
        cam_obj = bpy.context.active_object
        cam_obj.name = "RenderCamera"
        cam_obj.data.name = "RenderCamera"
        cam_obj.data.lens = 50  # 50mm focal length
        bpy.context.scene.camera = cam_obj

    # Compute orbit position
    total = max(total_frames, 1)
    azimuth = (frame_idx / total) * 2.0 * math.pi
    elevation = math.radians(elevation_deg)

    cx, cy, cz = SCENE_CENTER
    x = cx + distance * math.cos(elevation) * math.cos(azimuth)
    y = cy + distance * math.cos(elevation) * math.sin(azimuth)
    z = cz + distance * math.sin(-elevation)  # Negative because looking down

    cam_obj.location = (x, y, z)

    # Point camera at scene center via track-to constraint
    existing_constraints = [
        c for c in cam_obj.constraints if c.type == "TRACK_TO"
    ]
    if not existing_constraints:
        constraint = cam_obj.constraints.new(type="TRACK_TO")
        target = _get_or_create_scene_center_empty()
        constraint.target = target
        constraint.track_axis = "TRACK_NEGATIVE_Z"
        constraint.up_axis = "UP_Y"

    return cam_obj


# ---------------------------------------------------------------------------
# Collection organization
# ---------------------------------------------------------------------------


def _get_or_create_collection(name: str) -> bpy.types.Collection:
    """Get an existing collection or create a new one linked to the scene."""
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(coll)
    return coll


def organize_collections() -> None:
    """Organize scene objects into labeled Blender collections.

    Robot, Props, Environment, Lights_Camera, and Other collections are
    created. Objects are classified by name pattern matching.
    """
    robot_coll = _get_or_create_collection(COLLECTION_NAMES["robot"])
    props_coll = _get_or_create_collection(COLLECTION_NAMES["props"])
    env_coll = _get_or_create_collection(COLLECTION_NAMES["environment"])
    lc_coll = _get_or_create_collection(COLLECTION_NAMES["lights_camera"])
    other_coll = _get_or_create_collection(COLLECTION_NAMES["other"])

    # Known persistent objects
    persistent_names = {"GroundPlane", "RenderCamera", "_SceneCenter"}

    for obj in list(bpy.data.objects):
        name = obj.name

        # Skip objects already in a named collection (not scene root only)
        obj_collections = [c.name for c in obj.users_collection]
        if any(
            c in COLLECTION_NAMES.values() for c in obj_collections
        ):
            continue

        # Classify
        if obj.type in ("LIGHT",):
            target_coll = lc_coll
        elif obj.type == "CAMERA" or name in persistent_names:
            target_coll = lc_coll
        elif name == "_SceneCenter":
            target_coll = lc_coll
        elif PATTERN_ROBOT.search(name):
            target_coll = robot_coll
        elif PATTERN_PROPS.search(name):
            target_coll = props_coll
        elif PATTERN_ENV.search(name):
            target_coll = env_coll
        else:
            target_coll = other_coll

        # Link to target collection and unlink from scene root
        if target_coll.name not in obj_collections:
            target_coll.objects.link(obj)
        for coll in obj.users_collection:
            if coll.name not in COLLECTION_NAMES.values():
                coll.objects.unlink(obj)


# ---------------------------------------------------------------------------
# Material enhancement
# ---------------------------------------------------------------------------


def enhance_materials() -> None:
    """Convert USD displayColor vertex colors to proper Principled BSDF materials.

    After USD import, geometry may only have displayColor attributes.
    This creates proper Cycles-compatible materials from those colors.
    """
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue

        # Skip objects that already have materials with nodes
        if obj.data.materials and any(
            m is not None and m.use_nodes for m in obj.data.materials
        ):
            continue

        # Try to extract displayColor from vertex colors / color attributes
        color = _extract_display_color(obj)
        if color is None:
            continue

        # Create Principled BSDF material
        mat_name = f"Mat_{obj.name}"
        mat = bpy.data.materials.new(name=mat_name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (
                color[0],
                color[1],
                color[2],
                1.0,
            )
            bsdf.inputs["Roughness"].default_value = 0.5

        if obj.data.materials:
            obj.data.materials[0] = mat
        else:
            obj.data.materials.append(mat)


def _extract_display_color(
    obj: bpy.types.Object,
) -> tuple[float, float, float] | None:
    """Extract average display color from mesh color attributes."""
    mesh = obj.data
    if not hasattr(mesh, "color_attributes") or not mesh.color_attributes:
        return None

    color_attr = mesh.color_attributes[0]
    if not color_attr.data:
        return None

    # Average all vertex/corner colors
    r_sum, g_sum, b_sum = 0.0, 0.0, 0.0
    count = len(color_attr.data)
    if count == 0:
        return None

    for item in color_attr.data:
        r_sum += item.color[0]
        g_sum += item.color[1]
        b_sum += item.color[2]

    return (r_sum / count, g_sum / count, b_sum / count)


# ---------------------------------------------------------------------------
# Frame import and rendering
# ---------------------------------------------------------------------------


def import_and_render_frame(
    usd_path: Path,
    output_path: Path,
    frame_idx: int,
    total_frames: int,
) -> None:
    """Import a single USD frame, set up scene, and render.

    Uses a fresh scene approach per frame to avoid accumulation bugs:
    clear everything, import USD, add persistent elements, render.
    """
    # Clear scene completely
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # Import USD file — Blender 4.x uses bpy.ops.wm.usd_import
    try:
        if hasattr(bpy.ops.wm, "usd_import"):
            bpy.ops.wm.usd_import(filepath=str(usd_path))
        elif hasattr(bpy.ops.import_scene, "usd"):
            bpy.ops.import_scene.usd(filepath=str(usd_path))
        else:
            bpy.ops.wm.usd_open(filepath=str(usd_path))
    except Exception as exc:
        print(f"ERROR: USD import failed for {usd_path}: {exc}")
        return

    # Set up persistent scene elements
    setup_renderer(
        resolution=_current_resolution, samples=_current_samples
    )
    setup_lighting()
    setup_ground_plane()
    setup_camera(frame_idx, total_frames)

    # Enhance materials from displayColor
    enhance_materials()

    # Organize into collections
    organize_collections()

    # Set output path and render
    bpy.context.scene.render.filepath = str(output_path)
    bpy.ops.render.render(write_still=True)

    print(f"  Rendered frame {frame_idx}: {output_path}")


# ---------------------------------------------------------------------------
# Module-level state (set by main, read by import_and_render_frame)
# ---------------------------------------------------------------------------

_current_resolution: str = "720p"
_current_samples: int = 64


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments after Blender's '--' separator."""
    # Find args after "--"
    try:
        separator_idx = sys.argv.index("--")
        script_args = sys.argv[separator_idx + 1 :]
    except ValueError:
        script_args = []

    parser = argparse.ArgumentParser(
        description="Blender Cycles renderer for USD frame sequences"
    )
    parser.add_argument(
        "--usd-dir",
        type=str,
        required=True,
        help="Directory containing frame_NNNN.usd files",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory for rendered PNG frames",
    )
    parser.add_argument(
        "--resolution",
        type=str,
        default="720p",
        choices=list(RESOLUTION_MAP.keys()),
        help="Render resolution (default: 720p)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=64,
        help="Cycles render samples (default: 64)",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="First frame index to render (default: 0)",
    )
    parser.add_argument(
        "--end-frame",
        type=int,
        default=-1,
        help="Last frame index to render (default: -1 for all)",
    )

    return parser.parse_args(script_args)


def main() -> None:
    """Main entry point: discover USD frames, render each with Cycles."""
    global _current_resolution, _current_samples

    args = parse_args()

    usd_dir = Path(args.usd_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _current_resolution = args.resolution
    _current_samples = args.samples

    # Discover USD frames sorted by frame number
    usd_files = sorted(usd_dir.glob("frame_*.usd"))
    if not usd_files:
        print(f"ERROR: No frame_*.usd files found in {usd_dir}")
        sys.exit(1)

    print(f"Found {len(usd_files)} USD frames in {usd_dir}")

    # Apply frame range slicing
    if args.start_frame > 0:
        usd_files = [
            f
            for f in usd_files
            if _frame_number(f) >= args.start_frame
        ]
    if args.end_frame >= 0:
        usd_files = [
            f
            for f in usd_files
            if _frame_number(f) <= args.end_frame
        ]

    total_frames = len(usd_files)
    print(
        f"Rendering {total_frames} frames at {args.resolution}, "
        f"{args.samples} samples"
    )

    for idx, usd_file in enumerate(usd_files):
        frame_num = _frame_number(usd_file)
        output_path = output_dir / f"render_{frame_num:04d}.png"
        print(f"[{idx + 1}/{total_frames}] {usd_file.name} -> {output_path.name}")
        import_and_render_frame(usd_file, output_path, idx, total_frames)

    print(f"Done. {total_frames} frames rendered to {output_dir}")


def _frame_number(usd_path: Path) -> int:
    """Extract frame number from filename like frame_0042.usd."""
    match = re.search(r"frame_(\d+)", usd_path.stem)
    return int(match.group(1)) if match else 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
