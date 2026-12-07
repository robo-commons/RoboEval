"""Articulated-appliance fixture-stability contract (#374, 2026-06-18).

#374 gave ModularArticulateObject a root freejoint so place_on can reposition
it (world-z 0 -> table top). But a freejoint base is DYNAMIC, so the tall
PartNet Microwave mesh (~0.62 m, high COM) TIPPED OVER during
settle_until_static. A tipped microwave cannot host an apple -> not a
verifiable task. A real microwave is a FIXTURE: positioned, then held upright.

The fix KEEPS the freejoint (placement still works) but PINS the base
freejoint qpos/qvel to its placed pose on every physics step, making the base
gravity-immune and topple-proof, while the door hinge / tray slides (child
articulation joints, separate qpos slots) STILL actuate via set_state.

Requires a live MuJoCo build:
    ROBOEVAL_REPO_ROOT=/path/to/RoboEval python -m pytest \
    roboeval/tests/test_articulate_fixture_stability.py -q
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gensim")
pytest.importorskip("mujoco")


def _probe_microwave():
    from gensim.idioms.probe_runner import _build_scratch_env
    from roboeval.envs.props.kitchen_items import Microwave

    env = _build_scratch_env(Microwave)
    return env, env.probe_asset


def _z_axis_world(m) -> np.ndarray:
    """World-frame direction of the body's local +Z axis (upright => ~[0,0,1])."""
    quat = np.asarray(m.body.get_quaternion())  # wxyz
    w, x, y, z = quat
    # 3rd column of the rotation matrix from a wxyz quaternion.
    return np.array(
        [
            2 * (x * z + w * y),
            2 * (y * z - w * x),
            1 - 2 * (x * x + y * y),
        ]
    )


def _place_and_settle(env, m):
    table_xy = np.asarray(env.table.body.get_position())[:2]
    surface_top_z = float(env.table.surface_z)
    target_z = surface_top_z + m.footprint_radius_z
    m.set_pose(position=np.array([table_xy[0], table_xy[1], target_z]))
    m.settle_until_static()
    return target_z


def test_fixture_stays_upright_after_settle():
    """The base must NOT collapse to the floor and must NOT tip over."""
    env, m = _probe_microwave()
    target_z = _place_and_settle(env, m)

    world_z = float(m.body.get_position()[2])
    # (1a) Not collapsed to the floor, and held near the placed height.
    assert world_z > 0.5, f"microwave world-z {world_z:.4f} ~ floor — base fell"
    assert world_z == pytest.approx(target_z, abs=1e-2), (
        f"microwave world-z {world_z:.4f} drifted from placed {target_z:.4f}"
    )

    # (1b) Not tipped: local +Z still points up (z-component of world z-axis ~1).
    z_axis = _z_axis_world(m)
    assert z_axis[2] > 0.97, (
        f"microwave tipped over — body z-axis {z_axis} no longer vertical "
        f"(z-component {z_axis[2]:.4f} should be ~1.0)"
    )


def test_door_still_actuates_after_pinning():
    """Pinning the base must NOT lock the child articulation joints."""
    env, m = _probe_microwave()
    _place_and_settle(env, m)

    s0 = m.get_state()
    assert s0.size > 0, "microwave reported no articulation joints"

    m.set_state(1.0)
    env._mojo.physics.forward()
    s1 = m.get_state()

    assert not np.allclose(s0, s1), (
        "set_state(1.0) did not change joint state — fixture pinning froze the "
        "door hinge / tray slides"
    )


def test_base_does_not_drift_across_extra_steps():
    """The held pose must be stable: stepping further must not move the base."""
    env, m = _probe_microwave()
    _place_and_settle(env, m)

    pos0 = np.asarray(m.body.get_position()).copy()
    for _ in range(60):
        env._mojo.physics.step()
        m._pin_base()
    pos1 = np.asarray(m.body.get_position())

    assert np.allclose(pos0, pos1, atol=1e-3), (
        f"base drifted from {pos0} to {pos1} after extra settle steps"
    )
