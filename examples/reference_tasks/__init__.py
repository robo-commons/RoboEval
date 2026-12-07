"""
Human Reference Tasks Registry.

Provides HUMAN_REFERENCE_TASKS: a dict mapping task name to metadata
including class_name, docstring, and file_path. Uses AST parsing to
avoid importing roboeval dependencies.
"""

import ast
import pathlib

_TASK_DIR = pathlib.Path(__file__).parent
_TASK_FILES = sorted(f for f in _TASK_DIR.glob("*.py") if f.name != "__init__.py")

HUMAN_REFERENCE_TASKS = {}

for _f in _TASK_FILES:
    _tree = ast.parse(_f.read_text())
    for _node in ast.walk(_tree):
        if isinstance(_node, ast.ClassDef):
            _docstring = ast.get_docstring(_node)
            if _docstring:
                _task_name = _f.stem  # e.g. "ABCDEFWallBuildingTask"
                HUMAN_REFERENCE_TASKS[_task_name] = {
                    "file_path": str(_f.relative_to(_TASK_DIR.parent.parent)),
                    "class_name": _node.name,
                    "docstring": _docstring,
                }
                break  # Only take the first class with a docstring per file
