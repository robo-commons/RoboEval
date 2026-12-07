"""settle_environment repairs a physics blow-up instead of hard-failing
(#418 — SAGE repair-on-instability). MuJoCo-backed.

A NaN/Inf in the MuJoCo solver makes dm_control's check_invalid_state RAISE
inside physics.step() (mjWARN_BADQVEL/BADQACC), which used to propagate out of
settle_environment and hard-fail the validation phase (the live breakfast_nook
`physics_instability` mode). settle_environment must instead catch it, detect the
numerically-unstable prop (which _has_fallen alone cannot, since abs(NaN-z)>tol
is False), re-place it toward its recorded support centre, zero velocity, and
re-settle to a finite resting pose.
"""
from __future__ import annotations

import numpy as np
import pytest

from roboeval.action_modes import JointPositionActionMode
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.tables import Table
from roboeval.envs.props.items import ColoredCube
from roboeval.robots.configs.panda import SinglePanda
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.utils.observation_config import CameraConfig, ObservationConfig


class _InjectNaNTask(RoboEvalEnv):
    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False

    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]
        self.cube = ColoredCube(self._mojo, env=self, color="red")

    def _on_reset(self):
        cx, cy = np.asarray(self.table.get_position())[:2]
        self.cube.place_on(self.table, position=[cx, cy], settle=False)
        # Inject a solver blow-up (the divergence we must recover from).
        self._mojo.physics.bind(self.cube.body.mjcf.freejoint).qvel[:] = np.inf
        self.settle_environment(max_steps=200)

    def _success(self):
        return False


@pytest.fixture(scope="module")
def _env():
    obs = ObservationConfig(
        cameras=[CameraConfig(name="external", rgb=True, depth=False, resolution=(64, 64))],
        proprioception=False, privileged_information=False,
    )
    env = _InjectNaNTask(
        action_mode=JointPositionActionMode(
            floating_base=False, absolute=True, block_until_reached=False),
        observation_config=obs, start_seed=0, robot_cls=SinglePanda,
    )
    env.reset()
    return env


def test_injected_divergence_is_recovered_to_finite_on_table(_env):
    surf = float(_env.table.surface_z)
    p = np.asarray(_env.cube.body.get_position(), dtype=float)
    assert np.all(np.isfinite(p)), f"pose still non-finite after recovery: {p}"
    expected_z = surf + float(_env.cube._seat_offset_z())
    assert abs(p[2] - expected_z) <= 0.05, (
        f"cube not resting on table: z={p[2]:.3f} expected~{expected_z:.3f}")


def test_recovery_is_deterministic():
    # Same injection → identical recovered pose (reproducibility; no RNG path).
    obs = ObservationConfig(
        cameras=[CameraConfig(name="external", rgb=True, depth=False, resolution=(64, 64))],
        proprioception=False, privileged_information=False,
    )
    poses = []
    for _ in range(2):
        env = _InjectNaNTask(
            action_mode=JointPositionActionMode(
                floating_base=False, absolute=True, block_until_reached=False),
            observation_config=obs, start_seed=0, robot_cls=SinglePanda,
        )
        env.reset()
        poses.append(np.round(np.asarray(env.cube.body.get_position(), dtype=float), 4))
    assert np.array_equal(poses[0], poses[1]), f"non-deterministic recovery: {poses}"


class _OverlapTask(RoboEvalEnv):
    """Two cubes placed at the SAME XY (deep overlap, the csp_collision-that-settles
    case) — the settle-recovery must DE-OVERLAP them on the surface (#418 GAP-4)."""
    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False

    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]
        self.a = ColoredCube(self._mojo, env=self, color="red")
        self.b = ColoredCube(self._mojo, env=self, color="green")

    def _on_reset(self):
        cx, cy = np.asarray(self.table.get_position())[:2]
        # Both at the identical spot → footprints fully overlap.
        self.a.place_on(self.table, position=[cx, cy], settle=False)
        self.b.place_on(self.table, position=[cx, cy], settle=False)
        self.settle_environment(max_steps=200)

    def _success(self):
        return False


def test_settled_overlap_is_de_overlapped():
    obs = ObservationConfig(
        cameras=[CameraConfig(name="external", rgb=True, depth=False, resolution=(64, 64))],
        proprioception=False, privileged_information=False,
    )
    env = _OverlapTask(
        action_mode=JointPositionActionMode(
            floating_base=False, absolute=True, block_until_reached=False),
        observation_config=obs, start_seed=0, robot_cls=SinglePanda,
    )
    env.reset()
    pa = np.asarray(env.a.body.get_position())
    pb = np.asarray(env.b.body.get_position())
    d = float(np.hypot(pa[0] - pb[0], pa[1] - pb[1]))
    rsum = float(env.a.footprint_radius) + float(env.b.footprint_radius)
    assert d >= rsum - 5e-3, f"recovery did not de-overlap: d={d:.3f} < rsum={rsum:.3f}"
    surf = float(env.table.surface_z)
    for o in (env.a, env.b):
        z = float(o.body.get_position()[2])
        assert abs(z - (surf + float(o._seat_offset_z()))) <= 0.05, f"off-table z={z}"
