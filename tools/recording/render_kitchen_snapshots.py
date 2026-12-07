"""High-quality before/after snapshots of kitchen-domain task_library entries.

Each kitchen task's `_on_reset()` places assets at the exemplar goal-state
configuration. An `--mode initial` pass swaps that for a per-task scattered
/ unsolved layout (`KITCHEN_INITIAL_STATES`) so the same camera renders a
presentation-ready before/after pair.

Uses the fixed `external` camera from world.xml (matches the original task
rendering pose). The current world.xml has a black skybox and puts the
floor in group=3, which the default MjvOption.geomgroup=[1,1,1,0,0,0]
skips — so the background is pure black with no horizon line.

Usage:
    python tools/recording/render_kitchen_snapshots.py                   # all 4, both modes
    python tools/recording/render_kitchen_snapshots.py --mode goal
    python tools/recording/render_kitchen_snapshots.py --mode initial
    python tools/recording/render_kitchen_snapshots.py --resolution 2400
    python tools/recording/render_kitchen_snapshots.py --out output/snaps
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import inspect
import re
import sys
import traceback
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Type

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KITCHEN_DIR = ROOT / "roboeval/envs/task_library/kitchen"
DEFAULT_OUTPUT_DIR = ROOT / "output/kitchen_snapshots"
WORLD_XML = ROOT / "roboeval/envs/xmls/world.xml"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SIMGEN_ROOT = ROOT / "thirdparty" / "SimGen"
_GENSIM_ROOT = _SIMGEN_ROOT / "gensim"
for _p in (_SIMGEN_ROOT, _GENSIM_ROOT):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


# ---------------------------------------------------------------------------
# Per-task initial-state overrides. Each function takes an env that has
# already gone through reset() (so all props exist and the goal-state pose
# has been applied), then SCATTERS the props into an unsolved configuration
# on the appropriate counter(s). The renderer does mj_forward only (no
# dynamic stepping) so kinematic placements are visible at their exact set
# poses without contact-penetration launching them.
#
# Z values come from gensim/domains/kitchen/data/calibrated_rest_points.json
# (run on 2026-03-26 with table_surface_z=0.95, 800 settle steps). Off-axis
# rest_z by even 5mm punches the plate's multi-collider sub-meshes through
# the counter and triggers qacc > 100k on the first step.
# ---------------------------------------------------------------------------
_REST_Z = {
    "Plate": 0.95,
    "Mug": 0.9501,
    "Apple": 1.0032,        # apple resting directly on counter
    "Fork": 0.9502,
    "Knife": 0.9551,
    "Spoon": 0.9499,
    "BreakfastTray": 0.953,
}

# Per-prop stable orientation from the same calibration JSON. These are the
# quats the props naturally settle to under physics — using them instead of
# identity ensures the body Z (rest_z) matches the visible bottom of the
# mesh. Identity quat puts e.g. the apple body 1.5–2cm higher than its
# settled mesh-bottom (because the apple's natural rest is tipped onto its
# side, not stem-up). For utensil meshes (fork/knife/spoon) the baked
# euler="1.5708 0 0" already flips local +z sideways, so their stable
# quat is near-identity in the body frame — using it is still safe.
_STABLE_QUAT = {
    "Plate":          (0.999439, -2e-06, -2e-06, -0.033488),
    "Mug":            (0.900992, -0.00027, 0.00036, 0.433836),
    "Apple":          (0.898836, -0.075086, 0.405977, -0.147099),
    "Fork":           (0.999896, 0.001353, 0.000268, -0.014351),
    "Knife":          (0.999984, -1.6e-05, -7e-06, -0.005569),
    "Spoon":          (0.999068, 0.043155, -0.000164, 2e-06),
    "BreakfastTray":  (-0.439089, -0.125076, 0.879632, -0.133432),
}


def _identity_q():
    import numpy as np
    return np.array([1.0, 0.0, 0.0, 0.0])


def _stable_q(prop_name: str):
    import numpy as np
    return np.array(_STABLE_QUAT[prop_name])


def _initial_plate_stacking(env) -> None:
    """3 plates spread out across the counter in a triangle layout.

    Linear x-spread doesn't work: counter is 0.58m wide in X but plate
    diameter is 0.30m, so 3 non-overlapping plates need 0.90m linearly.
    Counter IS wide in Y (1.2m), so we use a triangle that uses both axes
    — two plates forward, one back — with pairwise centre distance > 0.30m
    (one plate diameter) to guarantee no collider overlap.
    """
    import numpy as np
    cx = float(env.counter.body.get_position()[0])
    cy = float(env.counter.body.get_position()[1])
    z = _REST_Z["Plate"]
    # Triangle vertices: front-left, front-right, back-centre.
    # Pairwise distances: front-left↔front-right = 0.36, others = 0.376.
    offsets = [(-0.15, -0.18), (-0.15, +0.18), (+0.18, 0.0)]
    for plate, (dx, dy) in zip(env.plates, offsets):
        plate.body.set_position(np.array([cx + dx, cy + dy, z]), True)
        plate.body.set_quaternion(_stable_q("Plate"), True)


def _initial_grocery_to_plate(env) -> None:
    """Plate on one side of counter, apple on the other side (separated)."""
    import numpy as np
    cx = float(env.counter.body.get_position()[0])
    cy = float(env.counter.body.get_position()[1])
    env.plates[0].body.set_position(
        np.array([cx - 0.18, cy, _REST_Z["Plate"]]), True
    )
    env.plates[0].body.set_quaternion(_stable_q("Plate"), True)
    env.apples[0].body.set_position(
        np.array([cx + 0.18, cy + 0.05, _REST_Z["Apple"]]), True
    )
    # Apple uses its calibrated stable orientation (tipped slightly onto its
    # side) — at identity quat the body sits ~18mm above the mesh-bottom and
    # the apple visibly floats above its shadow.
    env.apples[0].body.set_quaternion(_stable_q("Apple"), True)


def _initial_prepare_breakfast_tray(env) -> None:
    """Empty tray on target counter; plate, mug, apple loose on main counter."""
    import numpy as np
    main_xy = np.asarray(env.main_counter.body.get_position())[:2]

    env.plates[0].body.set_position(
        np.array([float(main_xy[0]) - 0.10, float(main_xy[1]), _REST_Z["Plate"]]), True
    )
    env.plates[0].body.set_quaternion(_stable_q("Plate"), True)

    env.mugs[0].body.set_position(
        np.array([float(main_xy[0]) + 0.10, float(main_xy[1]) + 0.05, _REST_Z["Mug"]]), True
    )
    # Identity quat keeps the mug upright (mug's stable_orientation is a
    # pure-yaw 51° rotation around Z — visually still upright but the handle
    # points in a different direction; identity is the cleaner presentation
    # pose and matches the SetTable initial-state mug.
    env.mugs[0].body.set_quaternion(_identity_q(), True)

    env.apples[0].body.set_position(
        np.array([float(main_xy[0]), float(main_xy[1]) - 0.10, _REST_Z["Apple"]]), True
    )
    env.apples[0].body.set_quaternion(_stable_q("Apple"), True)


def _initial_set_table(env) -> None:
    """Plate left, utensils spread along the right side, mug back-right.

    Items are visibly separated (not piled) so the viewer can see each one
    in the before/after comparison. Utensils keep their post-load stable
    quaternion — forcing identity would tip them onto an edge because the
    asset meshes bake a 90° euler that flips local +z sideways.
    """
    import numpy as np
    cx = float(env.counter.body.get_position()[0])
    cy = float(env.counter.body.get_position()[1])

    # Plate parked LEFT of center, well away from utensils.
    env.plates[0].body.set_position(
        np.array([cx - 0.22, cy + 0.10, _REST_Z["Plate"]]), True
    )
    env.plates[0].body.set_quaternion(_stable_q("Plate"), True)

    # Spread utensils along Y across the right half of the counter so each
    # is visible from the external camera. X spacing also varies slightly so
    # the long axes don't overlap visually.
    layouts = (
        (env.forks,  "Fork",  cx + 0.05, cy - 0.18),
        (env.spoons, "Spoon", cx + 0.18, cy - 0.05),
        (env.knives, "Knife", cx + 0.05, cy + 0.18),
    )
    for prop_list, prop_name, x, y in layouts:
        for prop in prop_list:
            prop.body.set_position(np.array([x, y, _REST_Z[prop_name]]), True)

    # Mug parked back-right corner.
    env.mugs[0].body.set_position(
        np.array([cx + 0.22, cy + 0.18, _REST_Z["Mug"]]), True
    )
    env.mugs[0].body.set_quaternion(_identity_q(), True)


KITCHEN_INITIAL_STATES: Dict[str, Callable] = {
    "PlateStackingEnv": _initial_plate_stacking,
    "GroceryToPlateEnv": _initial_grocery_to_plate,
    "PrepareBreakfastTrayEnv": _initial_prepare_breakfast_tray,
    "SetTableEnv": _initial_set_table,
}


# ---------------------------------------------------------------------------
# Post-settle goal-state tweaks — applied AFTER env.reset() + dynamic settle.
# Used to clean up cosmetic instabilities (e.g. mug rest-tipped at 39° onto
# the breakfast plate or 23° toward the spoon) WITHOUT modifying the task
# file's _on_reset. The kinematic damping (10e6 from prop.py:177) holds the
# overridden pose against subsequent micro-contact forces.
# ---------------------------------------------------------------------------
def _stabilize_mug_breakfast_tray(env) -> None:
    """Force the loaded mug upright on the tray; preserve XY from settle."""
    import numpy as np
    pos = env.mugs[0].body.get_position()
    # Re-snap quat to upright (identity). Keep X/Y from the settled position;
    # raise Z slightly so the new upright mug doesn't intersect the tray
    # interior (tray surface ~0.953, mug body half ≈ 0.05 → z=1.0 keeps the
    # mug base just above the tray).
    env.mugs[0].body.set_position(
        np.array([float(pos[0]), float(pos[1]), 1.00]), True
    )
    env.mugs[0].body.set_quaternion(_identity_q(), True)


def _stabilize_mug_set_table(env) -> None:
    """Force the place-setting mug upright; preserve XY from settle."""
    import numpy as np
    pos = env.mugs[0].body.get_position()
    env.mugs[0].body.set_position(
        np.array([float(pos[0]), float(pos[1]), _REST_Z["Mug"]]), True
    )
    env.mugs[0].body.set_quaternion(_identity_q(), True)


KITCHEN_GOAL_TWEAKS: Dict[str, Callable] = {
    "PrepareBreakfastTrayEnv": _stabilize_mug_breakfast_tray,
    "SetTableEnv": _stabilize_mug_set_table,
}


# ---------------------------------------------------------------------------
# Module + class loading
# ---------------------------------------------------------------------------
def _load_module(path: Path):
    name = "_kitchen_snap_" + path.stem
    if name in sys.modules:
        del sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _find_task_classes(module) -> List[Type]:
    from roboeval.roboeval_env import RoboEvalEnv
    out: List[Type] = []
    for _, obj in inspect.getmembers(module, inspect.isclass):
        if obj is RoboEvalEnv:
            continue
        if not issubclass(obj, RoboEvalEnv):
            continue
        if obj.__module__ != module.__name__:
            continue
        out.append(obj)
    return out


# ---------------------------------------------------------------------------
# Env instantiation — fixed `external` camera at the resolution requested.
# ---------------------------------------------------------------------------
def _instantiate(cls, resolution: int):
    from roboeval.action_modes import JointPositionActionMode
    from roboeval.robots.configs.panda import SinglePanda
    from roboeval.utils.observation_config import ObservationConfig, CameraConfig

    obs_config = ObservationConfig(
        cameras=[CameraConfig(
            name="external", rgb=True, depth=False,
            resolution=(resolution, resolution),
        )],
        proprioception=False,
        privileged_information=False,
    )
    return cls(
        action_mode=JointPositionActionMode(
            floating_base=False, absolute=True, block_until_reached=False
        ),
        observation_config=obs_config,
        render_mode="rgb_array",
        start_seed=0,
        robot_cls=SinglePanda,
    )


# ---------------------------------------------------------------------------
# world.xml offwidth/offheight — mujoco's offscreen framebuffer is sized at
# MJCF parse time, so post-construction patches don't enlarge the actual GL
# buffer. We temporarily rewrite the XML for the duration of the render and
# restore on exit.
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def _patched_world_offsize(width: int, height: int) -> Iterator[None]:
    original = WORLD_XML.read_text()
    patched = re.sub(
        r'offwidth="\d+"\s+offheight="\d+"',
        f'offwidth="{width}" offheight="{height}"',
        original,
    )
    if patched == original:
        yield
        return
    WORLD_XML.write_text(patched)
    try:
        yield
    finally:
        WORLD_XML.write_text(original)


# ---------------------------------------------------------------------------
# Capture — external-camera render via the standard observation pipeline.
# ---------------------------------------------------------------------------
def _capture(env, out_path: Path) -> None:
    import numpy as np
    from PIL import Image
    obs = env.get_observation()
    rgb = obs.get("rgb_external")
    if rgb is None:
        raise RuntimeError("obs['rgb_external'] missing")
    if rgb.ndim == 3 and rgb.shape[0] == 3:
        rgb = np.moveaxis(rgb, 0, -1)
    Image.fromarray(rgb).save(out_path)


# ---------------------------------------------------------------------------
# Per-task render workflow
# ---------------------------------------------------------------------------
def render_task(code_path: Path, out_dir: Path, resolution: int,
                mode: str, settle_extra_steps: int = 200) -> List[Path]:
    module = _load_module(code_path)
    classes = _find_task_classes(module)
    written: List[Path] = []
    for cls in classes:
        env = _instantiate(cls, resolution)
        try:
            env.reset()

            if mode == "initial":
                override = KITCHEN_INITIAL_STATES.get(cls.__name__)
                if override is None:
                    print(f"  [skip {cls.__name__}] no initial-state override defined")
                    continue
                override(env)
                # mj_forward propagates kinematics only — no dynamic
                # integration. Bodies stay exactly where we put them. A
                # physics.step() would launch the plates' multi-collider
                # sub-meshes off the counter with qacc > 100k due to micro-
                # penetration sensitivity.
                import mujoco
                env._mojo.physics.data.qvel[:] = 0
                mujoco.mj_forward(
                    env._mojo.physics.model.ptr, env._mojo.physics.data.ptr
                )
            else:  # 'goal'
                # _on_reset already placed at goal; let physics settle.
                for _ in range(settle_extra_steps):
                    try: env._mojo.physics.step()
                    except Exception: break
                # Apply cosmetic post-settle tweaks (e.g. force tipped mugs
                # upright) without modifying the task file. mj_forward
                # propagates the kinematic write so the render reflects it
                # without re-introducing penetration forces.
                tweak = KITCHEN_GOAL_TWEAKS.get(cls.__name__)
                if tweak is not None:
                    import mujoco
                    tweak(env)
                    env._mojo.physics.data.qvel[:] = 0
                    mujoco.mj_forward(
                        env._mojo.physics.model.ptr, env._mojo.physics.data.ptr
                    )

            out_path = out_dir / f"{cls.__name__}_{mode}.png"
            _capture(env, out_path)
            written.append(out_path)
            print(f"  -> {out_path.relative_to(ROOT)}")
        finally:
            try:
                env.close()
            except Exception:
                pass
    return written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kitchen-dir", default=str(DEFAULT_KITCHEN_DIR))
    p.add_argument("--out", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--resolution", type=int, default=2000)
    p.add_argument("--settle", type=int, default=200)
    p.add_argument("--mode", choices=("goal", "initial", "both"), default="both",
                   help="Render goal state, initial state, or both per task")
    p.add_argument("file", nargs="*",
                   help="Specific kitchen .py files (default: all)")
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.file:
        files = [Path(f).resolve() for f in args.file]
    else:
        files = sorted(Path(args.kitchen_dir).glob("*.py"))
        files = [f for f in files if f.name != "__init__.py"]

    modes = ("initial", "goal") if args.mode == "both" else (args.mode,)
    print(f"[kitchen-snap] rendering {len(files)} file(s) x {len(modes)} mode(s) "
          f"at {args.resolution}x{args.resolution} -> {out_dir}")
    n_ok = 0
    n_total = 0
    with _patched_world_offsize(args.resolution, args.resolution):
        for f in files:
            for mode in modes:
                n_total += 1
                print(f"[kitchen-snap] {f.name} [{mode}]")
                try:
                    render_task(f, out_dir, args.resolution, mode, args.settle)
                    n_ok += 1
                except Exception as e:
                    print(f"  FAILED: {type(e).__name__}: {e}")
                    for line in traceback.format_exc().splitlines()[-6:]:
                        print(f"    | {line}")
    print(f"[kitchen-snap] done: {n_ok}/{n_total} ok")
    return 0 if n_ok == n_total else 1


if __name__ == "__main__":
    sys.exit(main())
