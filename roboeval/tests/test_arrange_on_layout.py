"""arrange_on — intent-preserving, collision-free goal-layout solver (#418/#358,
GAP-4). MuJoCo-backed. Mirrors the breakfast dense-goal failure: objects authored
with overlapping/edge anchors must settle collision-free + on-table while keeping
the authored relational intent, deterministically.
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


class _ArrangeTask(RoboEvalEnv):
    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False

    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]
        self.plate = ColoredCube(self._mojo, env=self, color="red")
        self.mug = ColoredCube(self._mojo, env=self, color="green")
        self.apple = ColoredCube(self._mojo, env=self, color="blue")
        self.bin = ColoredCube(self._mojo, env=self, color="yellow")

    def _on_reset(self):
        cx, cy = np.asarray(self.table.get_position())[:2]
        self.arrange_on(self.table, [
            {"prop": self.plate, "anchor": (cx, cy)},
            {"prop": self.mug, "reference": self.plate, "direction": "+y", "gap": "safe"},
            {"prop": self.apple, "reference": self.plate, "direction": "-y", "gap": "safe"},
            {"prop": self.bin, "anchor": (cx - 0.40, cy + 0.40)},
        ])

    def _success(self):
        return False


def _build():
    obs = ObservationConfig(
        cameras=[CameraConfig(name="external", rgb=True, depth=False, resolution=(64, 64))],
        proprioception=False, privileged_information=False,
    )
    env = _ArrangeTask(
        action_mode=JointPositionActionMode(
            floating_base=False, absolute=True, block_until_reached=False),
        observation_config=obs, start_seed=0, robot_cls=SinglePanda,
    )
    env.reset()
    return env


@pytest.fixture(scope="module")
def _env():
    return _build()


def _objs(env):
    return [env.plate, env.mug, env.apple, env.bin]


def test_arrange_on_table(_env):
    surf = float(_env.table.surface_z)
    for o in _objs(_env):
        z = float(o.body.get_position()[2])
        assert abs(z - (surf + float(o._seat_offset_z()))) <= 0.05, f"{o} off-table z={z}"


def test_arrange_collision_free(_env):
    objs = _objs(_env)
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            pa = np.asarray(objs[i].body.get_position())
            pb = np.asarray(objs[j].body.get_position())
            d = float(np.hypot(pa[0] - pb[0], pa[1] - pb[1]))
            rsum = float(objs[i].footprint_radius) + float(objs[j].footprint_radius)
            assert d >= rsum - 1e-3, f"overlap {i},{j}: d={d:.3f} < rsum={rsum:.3f}"


def test_arrange_preserves_relational_intent(_env):
    py = float(_env.plate.body.get_position()[1])
    assert float(_env.mug.body.get_position()[1]) > py    # mug on +y side
    assert float(_env.apple.body.get_position()[1]) < py  # apple on -y side


def test_arrange_is_deterministic():
    a = [np.round(np.asarray(o.body.get_position()), 4) for o in _objs(_build())]
    b = [np.round(np.asarray(o.body.get_position()), 4) for o in _objs(_build())]
    assert all(np.array_equal(x, y) for x, y in zip(a, b)), "non-deterministic arrange_on"
