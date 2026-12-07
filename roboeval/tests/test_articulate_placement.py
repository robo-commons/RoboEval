"""Articulated-asset placement contract (#373, 2026-06-18).

Regression guard for the confirmed diagnosis: a ``ModularArticulateObject``
(PartNet ``Microwave``) attaches to worldbody WELDED — its root body carries
no freejoint, only child articulation joints. Without a root freejoint,
mojo's ``set_position`` cannot relocate the welded attachment frame, so
``place_on(table)`` silently left the microwave at world-z ~0.0 (floor)
instead of the table top (~0.945). ``articulate.ModularArticulateObject._post_init``
now adds a root freejoint (the KinematicProp mechanism) so placement works,
WITHOUT disturbing the door-hinge / tray-slide articulation joints.

Requires a live MuJoCo build:
    ROBOEVAL_REPO_ROOT=/path/to/RoboEval \
    PYTHONPATH=thirdparty/SimGen python -m pytest \
    roboeval/tests/test_articulate_placement.py -q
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


def test_articulated_root_gets_freejoint():
    """The placement fix: the root body must carry a freejoint so set_pose
    writes a world-frame qpos (the mechanism that was missing)."""
    _env, m = _probe_microwave()
    assert m.body.is_kinematic(), (
        "articulated root body has no freejoint — set_pose cannot reposition it"
    )


def test_place_on_lifts_microwave_to_table_top():
    """After placement the microwave body sits at the table-top height, NOT
    on the floor (~0.0). We assert against the deterministic set_pose target
    (settle physics of a tall articulated mesh is a separate content concern;
    the placement *mechanism* is what this regression guards)."""
    env, m = _probe_microwave()

    table_xy = np.asarray(env.table.body.get_position())[:2]
    surface_top_z = float(env.table.surface_z)
    target_z = surface_top_z + m.footprint_radius_z

    m.set_pose(position=np.array([table_xy[0], table_xy[1], target_z]))
    world_z = float(m.body.get_position()[2])

    # Must be near the table top, decisively above the floor.
    assert world_z > surface_top_z, (
        f"microwave world-z {world_z:.4f} is below table top {surface_top_z:.4f} "
        "— placement did not move it onto the surface"
    )
    assert world_z == pytest.approx(target_z, abs=1e-2), (
        f"microwave world-z {world_z:.4f} != placement target {target_z:.4f}"
    )
    assert world_z > 0.5, (
        f"microwave world-z {world_z:.4f} ~ floor — freejoint placement regressed"
    )


def test_articulation_still_actuates_after_freejoint_add():
    """Adding the root freejoint must NOT break the child articulation joints:
    set_state(1.0) must still move the door hinge / slides (get_state changes)."""
    env, m = _probe_microwave()

    s0 = m.get_state()
    assert s0.size > 0, "microwave reported no articulation joints"

    m.set_state(1.0)
    env._mojo.physics.forward()
    s1 = m.get_state()

    assert not np.allclose(s0, s1), (
        "set_state(1.0) did not change joint state — articulation broken by the "
        "freejoint addition"
    )


def test_articulated_inherits_placement_primitives():
    """#379: ModularArticulateObject must inherit the relational placement
    primitives (place_on / place_beside / stack_on / _resolve_gap) so pipeline-
    authored code calling ``microwave.place_on(table)`` works — they live on the
    shared PlacementMixin, not only on KinematicProp."""
    from roboeval.envs.props.prop import PlacementMixin

    _env, m = _probe_microwave()
    for name in ("place_on", "place_beside", "stack_on", "_resolve_gap", "drop_from"):
        assert hasattr(m, name), f"articulated asset missing inherited {name!r}"
    assert isinstance(m, PlacementMixin), "ModularArticulateObject must mix in PlacementMixin"


def test_place_on_seats_articulated_on_table_top():
    """#379 end-to-end: the INHERITED place_on seats the microwave at
    table_top + footprint_radius_z (the same call authored tasks make), upright
    and decisively above the floor — no manual set_pose workaround."""
    env, m = _probe_microwave()
    surface_top_z = float(env.table.surface_z)

    m.place_on(env.table, settle=True)
    world = np.asarray(m.body.get_position())

    assert world[2] > surface_top_z, (
        f"microwave world-z {world[2]:.4f} below table top {surface_top_z:.4f}"
    )
    assert world[2] == pytest.approx(surface_top_z + m.footprint_radius_z, abs=2e-2), (
        "place_on did not seat the articulated asset at table_top + footprint_radius_z"
    )


def _build_lamp_cube_env():
    """Minimal env: table + a tall articulated DeskLamp + one ColoredCube — the
    study_desk 'block beside the lamp' pattern (H1b)."""
    from roboeval.action_modes import JointPositionActionMode
    from roboeval.const import PRESETS_PATH
    from roboeval.envs.props.tables import Table
    from roboeval.envs.props._generated.desk_lamp import DeskLamp
    from roboeval.envs.props.items import ColoredCube
    from roboeval.robots.configs.panda import SinglePanda
    from roboeval.roboeval_env import RoboEvalEnv
    from roboeval.utils.observation_config import CameraConfig, ObservationConfig

    class _LampCubeTask(RoboEvalEnv):
        _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
        USE_TEMPORAL_SUCCESS = False

        def _initialize_env(self):
            self.table = self._preset.get_props(Table)[0]
            self.lamp = DeskLamp(self._mojo, env=self)
            self.cube = ColoredCube(self._mojo, env=self, color="red")

        def _on_reset(self):
            self.lamp.place_on(self.table, settle=True)
            self.cube.place_beside(self.lamp, "forward", gap="one_footprint", settle=True)
            self.settle_environment()

        def _success(self):
            return False

    obs = ObservationConfig(
        cameras=[CameraConfig(name="external", rgb=True, depth=False, resolution=(64, 64))],
        proprioception=False, privileged_information=False,
    )
    env = _LampCubeTask(
        action_mode=JointPositionActionMode(floating_base=False, absolute=True, block_until_reached=False),
        observation_config=obs, start_seed=0, robot_cls=SinglePanda,
    )
    env.reset()
    return env


def test_band_footprint_smaller_than_armspan_for_tall_articulated():
    """H1b: the lamp's footprint AT TABLE LEVEL (its base) is far smaller than its
    global footprint_radius (the arm span high up). The band measurement is what
    makes 'beside' placement clear the base, not the arm."""
    from roboeval.utils.support import measure_footprint_radius_in_band
    env = _build_lamp_cube_env()
    lamp = env.lamp
    surf = float(env.table.surface_z)
    base_band = measure_footprint_radius_in_band(lamp, surf - 1e-3, surf + 0.05)
    assert base_band is not None
    # base footprint must be strictly (and meaningfully) smaller than arm span
    assert base_band < float(lamp.footprint_radius) - 0.02, (
        f"band base footprint {base_band:.3f} not smaller than arm-span "
        f"footprint_radius {float(lamp.footprint_radius):.3f}"
    )


def test_place_beside_tall_lamp_seats_cube_on_table_not_floor():
    """H1b end-to-end: a cube placed beside the tall articulated lamp must rest ON
    the table (not ejected to the floor) and must not launch the lamp. Pre-fix:
    cube ended at z≈0.04 (floor) and the lamp shot to z≈2.65."""
    env = _build_lamp_cube_env()
    surf = float(env.table.surface_z)
    cube_z = float(env.cube.body.get_position()[2])
    lamp_z = float(env.lamp.body.get_position()[2])
    # cube seated on the table (within a cube-height of the surface), not floor
    assert cube_z == pytest.approx(surf + env.cube._seat_offset_z(), abs=3e-2), (
        f"cube z={cube_z:.4f} not seated on table surface {surf:.4f} (floor=eject)"
    )
    # the tall freejoint lamp stayed put (fixture-pin), did not launch
    assert lamp_z < surf + 1.0, f"lamp launched to z={lamp_z:.4f} during the cube's settle"


def test_footprint_height_stable_across_pose_changes():
    """#378 regression: ``footprint_radius_z`` is an INTRINSIC placement
    dimension and must NOT drift when the asset is later re-measured in a
    transient pose (door open, post-settle).

    The pre-#378 bug: ``_measured_extents`` read ``self.bbox`` from a stale /
    door-open kinematics tree, yielding a ~1.87 m phantom height (dz/2 ≈ 0.9)
    on the SECOND measurement vs the true ~0.62 m (dz/2 ≈ 0.31) on the first.
    Re-placement during a goal reset then floated the microwave at z≈1.85 and
    the live cavity (relative to that wrong pose) put a placed item inside the
    mesh → contact explosion (empty goal render). Caching the canonical
    closed-pose extent + forcing ``forward()`` makes the footprint stable."""
    env, m = _probe_microwave()

    fpr_z_closed = m.footprint_radius_z
    fpr_xy_closed = m.footprint_radius
    assert 0.05 < fpr_z_closed < 0.6, (
        f"footprint_radius_z {fpr_z_closed:.3f} outside a sane appliance "
        "half-height — bbox read a phantom (stale-kinematics) extent"
    )

    # Open the door and settle into a different pose, then re-measure.
    m.set_state(1.0)
    env._mojo.physics.forward()
    fpr_z_open = m.footprint_radius_z
    fpr_xy_open = m.footprint_radius

    assert fpr_z_open == pytest.approx(fpr_z_closed, abs=1e-6), (
        f"footprint_radius_z drifted {fpr_z_closed:.3f} -> {fpr_z_open:.3f} "
        "after a pose change — placement height is no longer deterministic"
    )
    assert fpr_xy_open == pytest.approx(fpr_xy_closed, abs=1e-6), (
        "footprint_radius (XY) drifted after a pose change"
    )
