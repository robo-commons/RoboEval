"""Load SimGen-generated task classes from results/ directory.

Scans the results/ folder for block-domain tasks with validated code,
dynamically imports the task class, and returns it ready for rendering.
"""

from __future__ import annotations

import importlib
import json
import re
import sys
import types
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Type


def _inject_imports(module: types.ModuleType) -> None:
    """Inject standard imports into a dynamically created module."""
    import numpy as np
    module.__dict__["np"] = np
    module.__dict__["__builtins__"] = __builtins__

    try:
        import string
        module.__dict__["string"] = string
    except ImportError:
        pass

    try:
        from pyquaternion import Quaternion
        module.__dict__["Quaternion"] = Quaternion
    except ImportError:
        pass

    try:
        from mojo.elements import Body, Geom
        from mojo.elements.consts import GeomType
        module.__dict__["Body"] = Body
        module.__dict__["Geom"] = Geom
        module.__dict__["GeomType"] = GeomType
    except ImportError:
        pass

    try:
        from roboeval.roboeval_env import RoboEvalEnv
        module.__dict__["RoboEvalEnv"] = RoboEvalEnv
    except ImportError:
        pass

    try:
        from roboeval.const import PRESETS_PATH, HandSide
        module.__dict__["PRESETS_PATH"] = PRESETS_PATH
        module.__dict__["HandSide"] = HandSide
    except ImportError:
        pass

    try:
        from roboeval.utils.metric_rollout import MetricRolloutEval
        module.__dict__["MetricRolloutEval"] = MetricRolloutEval
    except ImportError:
        pass

    try:
        from roboeval.envs.props.items import (
            GoalPatch, ColoredCube, Cube, SmallCube, LargeCube,
        )
        module.__dict__["GoalPatch"] = GoalPatch
        module.__dict__["ColoredCube"] = ColoredCube
        module.__dict__["Cube"] = Cube
        module.__dict__["SmallCube"] = SmallCube
        module.__dict__["LargeCube"] = LargeCube
    except ImportError:
        pass

    try:
        from roboeval.envs.props.tables import Table
        module.__dict__["Table"] = Table
    except ImportError:
        pass

    try:
        from roboeval.envs.props.semantic_cube import SemanticCube
        module.__dict__["SemanticCube"] = SemanticCube
    except ImportError:
        pass

    try:
        from roboeval.utils.env_utils import get_random_points_on_plane
        module.__dict__["get_random_points_on_plane"] = get_random_points_on_plane
    except ImportError:
        pass

    try:
        from roboeval.utils.physics_utils import distance
        module.__dict__["distance"] = distance
    except ImportError:
        pass

    try:
        from roboeval.utils.cube_factory import ensure_cubes
        module.__dict__["ensure_cubes"] = ensure_cubes
    except ImportError:
        pass


def load_task_class_from_file(code_path: Path) -> Optional[Type]:
    """Load a RoboEvalEnv subclass from a generated .py file.

    Returns the task class, or None if loading fails.
    """
    from roboeval.roboeval_env import RoboEvalEnv
    import inspect

    code = code_path.read_text()
    module_name = f"gen_task_{uuid.uuid4().hex}"
    module = types.ModuleType(module_name)
    sys.modules[module_name] = module

    _inject_imports(module)

    try:
        exec(code, module.__dict__)
    except Exception as exc:
        print(f"  Failed to exec {code_path.name}: {exc}")
        return None

    # Find the task class
    candidates = []
    for name, obj in module.__dict__.items():
        if (inspect.isclass(obj)
                and issubclass(obj, RoboEvalEnv)
                and name != "RoboEvalEnv"
                and hasattr(obj, "_success")):
            candidates.append(obj)

    if not candidates:
        return None

    # Prefer the longest-named class (most specific)
    return max(candidates, key=lambda c: len(c.__name__))


def discover_block_tasks(
    results_dir: Path,
    prefer_goal_state: bool = True,
) -> List[Dict]:
    """Scan results/ for block-domain tasks with validated code.

    Returns a list of dicts with keys:
        - name: human-readable task name
        - class_name: Python class name
        - code_path: Path to .py file (goal_state_code.py preferred)
        - assets: list of asset types
        - description: task description
        - result_dir: path to the task result directory
    """
    block_assets = {"ColoredCube", "SemanticCube", "GoalPatch", "SmallCube", "Cube"}
    tasks = []

    for schema_path in sorted(results_dir.rglob("task_schema.json")):
        task_dir = schema_path.parent

        try:
            schema = json.loads(schema_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue

        assets = set(schema.get("assets-used", []))
        # Filter: only block-domain (assets must be subset of block_assets + Table)
        allowed = block_assets | {"Table"}
        if not assets or not assets.issubset(allowed):
            continue

        # Find code file
        goal_state = task_dir / "goal_state_code.py"
        code = task_dir / "code.py"
        code_unvalidated = task_dir / "code_unvalidated.py"
        goal_unvalidated = task_dir / "goal_state_code_unvalidated.py"

        if prefer_goal_state:
            code_path = (
                goal_state if goal_state.exists()
                else goal_unvalidated if goal_unvalidated.exists()
                else code if code.exists()
                else code_unvalidated if code_unvalidated.exists()
                else None
            )
        else:
            code_path = (
                code if code.exists()
                else code_unvalidated if code_unvalidated.exists()
                else goal_state if goal_state.exists()
                else None
            )

        if code_path is None:
            continue

        # Extract class name from code
        code_text = code_path.read_text()
        class_match = re.search(r"class\s+(\w+)\s*\(", code_text)
        class_name = class_match.group(1) if class_match else schema.get("task-name", "Unknown")

        tasks.append({
            "name": schema.get("task-name", class_name),
            "class_name": class_name,
            "code_path": code_path,
            "assets": list(assets),
            "description": schema.get("task-description", ""),
            "result_dir": task_dir,
        })

    # Deduplicate by class_name (keep latest by path sort)
    seen = {}
    for t in tasks:
        seen[t["class_name"]] = t
    return list(seen.values())
