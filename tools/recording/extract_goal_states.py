#!/usr/bin/env python3
"""Extract goal state poses from SimGen-generated tasks and compute optimal camera params.

For each task in results/:
1. Loads goal_state_code.py
2. Instantiates the env, calls reset() (goal state places objects in solved positions)
3. Walks the MuJoCo body tree to find all cube/patch objects
4. Extracts position + quaternion for each object
5. Computes optimal camera orbit parameters (lookat, distance, elevation) from
   the object bounding box — following the approach from find_camera.py
6. Saves everything to output/goal_states/{ClassName}.json

Usage:
    python -m tools.recording.extract_goal_states
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

from tools.recording.result_loader import discover_block_tasks, load_task_class_from_file


def _extract_object_poses(env) -> List[Dict]:
    """Walk the MuJoCo body tree and extract poses of all non-world, non-robot bodies.

    Returns list of dicts with: name, position [x,y,z], quaternion [w,x,y,z],
    and body_id.
    """
    model = env._mojo.model
    data = env._mojo.data
    objects = []

    # Only keep cube and goal_patch bodies (the actual task objects)
    include_patterns = re.compile(r"cube|goal_?patch|target|block", re.IGNORECASE)
    # Skip sub-bodies (e.g. "cube/cube" geom bodies) — keep only top-level
    skip_suffixes = re.compile(r"/cube$|/geom$|/visual$", re.IGNORECASE)

    seen_positions = set()

    for body_id in range(model.nbody):
        name = model.body(body_id).name
        if not include_patterns.search(name):
            continue
        if skip_suffixes.search(name):
            continue

        pos = data.xpos[body_id].copy()
        # Deduplicate by position (parent and child body at same location)
        pos_key = (round(pos[0], 4), round(pos[1], 4), round(pos[2], 4))
        if pos_key in seen_positions:
            continue
        seen_positions.add(pos_key)

        quat = data.xquat[body_id].copy()  # [w, x, y, z]
        objects.append({
            "name": name,
            "body_id": int(body_id),
            "position": [float(pos[0]), float(pos[1]), float(pos[2])],
            "quaternion": [float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])],
        })

    return objects


def compute_optimal_camera(
    objects: List[Dict],
    margin_factor: float = 1.8,
    min_distance: float = 1.5,
    max_distance: float = 4.0,
) -> Dict:
    """Compute optimal camera orbit parameters from object positions.

    Following find_camera.py's approach: uses object bounding box to derive
    lookat (centroid), distance (from bounding sphere), and elevation
    (steeper for flat scenes, shallower for tall ones).

    Returns dict with: lookat [x,y,z], distance, elevation, azimuth_start.
    """
    if not objects:
        return {
            "lookat": [0.55, 0.0, 1.0],
            "distance": 2.5,
            "elevation": -25.0,
            "azimuth_start": 90.0,
        }

    positions = np.array([o["position"] for o in objects])

    # Bounding box
    bbox_min = positions.min(axis=0)
    bbox_max = positions.max(axis=0)
    centroid = (bbox_min + bbox_max) / 2.0

    # Bounding sphere radius
    radii = np.linalg.norm(positions - centroid, axis=1)
    bounding_radius = float(radii.max()) if len(radii) > 0 else 0.1

    # Distance: ensure all objects fit in frame with margin
    distance = max(min_distance, bounding_radius * margin_factor + 0.5)
    distance = min(distance, max_distance)

    # Elevation: steeper for flat 2D arrangements, shallower for tall 3D structures
    height_span = float(bbox_max[2] - bbox_min[2])
    xy_span = float(max(bbox_max[0] - bbox_min[0], bbox_max[1] - bbox_min[1]))

    if height_span > 0.10:
        # 3D structure — shallower elevation to see vertical extent
        # More height → less steep (closer to horizon)
        aspect = height_span / max(xy_span, 0.01)
        elevation = -15.0 - max(0, (1.0 - aspect) * 15.0)
    else:
        # Flat 2D arrangement — steeper top-down to see spatial pattern
        elevation = -35.0

    elevation = max(-45.0, min(-10.0, elevation))

    # Azimuth start: slightly off-axis for more interesting framing
    # For wider scenes, start from the side; for deeper scenes, start from front
    x_span = float(bbox_max[0] - bbox_min[0])
    y_span = float(bbox_max[1] - bbox_min[1])
    if y_span > x_span * 1.3:
        azimuth_start = 45.0  # Start from front-quarter for wide scenes
    else:
        azimuth_start = 90.0  # Start from side for deep scenes

    return {
        "lookat": [float(centroid[0]), float(centroid[1]), float(centroid[2])],
        "distance": round(distance, 2),
        "elevation": round(elevation, 1),
        "azimuth_start": round(azimuth_start, 1),
        "bounding_radius": round(bounding_radius, 3),
        "height_span": round(height_span, 3),
        "xy_span": round(xy_span, 3),
    }


def extract_goal_state(code_path: Path, seed: int = 42) -> Optional[Dict]:
    """Load a task, reset to goal state, extract poses and camera params."""
    from roboeval.action_modes import JointPositionActionMode
    from roboeval.robots.configs.panda import SinglePanda

    env_cls = load_task_class_from_file(code_path)
    if env_cls is None:
        return None

    try:
        env = env_cls(
            action_mode=JointPositionActionMode(
                floating_base=True,
                absolute=True,
                block_until_reached=True,
                floating_dofs=[],
            ),
            render_mode="rgb_array",
            control_frequency=50,
            robot_cls=SinglePanda,
        )
        env.reset(seed=seed)

        objects = _extract_object_poses(env)
        camera = compute_optimal_camera(objects)

        env.close()

        return {
            "class_name": env_cls.__name__,
            "code_path": str(code_path),
            "seed": seed,
            "objects": objects,
            "camera": camera,
        }

    except Exception as exc:
        print(f"  FAILED: {exc}")
        return None


def main():
    results_dir = Path("results")
    output_dir = Path("output/goal_states")
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = discover_block_tasks(results_dir, prefer_goal_state=True)
    print(f"Found {len(tasks)} block tasks in results/")
    print()

    all_states = {}

    for i, task in enumerate(tasks, 1):
        class_name = task["class_name"]
        print(f"[{i}/{len(tasks)}] {class_name}")

        state = extract_goal_state(task["code_path"])
        if state is None:
            print(f"  SKIPPED (load failed)")
            continue

        n_obj = len(state["objects"])
        cam = state["camera"]
        print(f"  Objects: {n_obj} | "
              f"Lookat: [{cam['lookat'][0]:.2f}, {cam['lookat'][1]:.2f}, {cam['lookat'][2]:.2f}] | "
              f"Dist: {cam['distance']} | Elev: {cam['elevation']}°")

        # Save individual file
        out_path = output_dir / f"{class_name}.json"
        with open(out_path, "w") as f:
            json.dump(state, f, indent=2)

        all_states[class_name] = state

    # Save combined index
    index_path = output_dir / "index.json"
    # Slim index: just camera params and object count per task
    index = {}
    for name, state in all_states.items():
        index[name] = {
            "camera": state["camera"],
            "object_count": len(state["objects"]),
            "object_names": [o["name"] for o in state["objects"]],
        }

    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)

    print(f"\nDone. {len(all_states)} goal states saved to {output_dir}/")
    print(f"Index: {index_path}")


if __name__ == "__main__":
    main()
