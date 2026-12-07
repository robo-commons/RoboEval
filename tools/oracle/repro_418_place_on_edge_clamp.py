"""#418 repro (2026-06-23) — deterministic, no-LLM probe of whether place_on
keeps an explicitly-requested OFF-EDGE XY on the support surface so the object
actually settles (instead of hanging off the edge and being ejected by the
whole-scene settle — the breakfast_nook plate/mug/apple failure: V2_0 4/6).

Places three cubes at XY positions deliberately beyond the table footprint
(the natural "plate center / mug right / apple left" overshoot), settles the
whole env, and reports each cube's resting Z. PASS = every cube stays on the
table (does not drop to the floor).
"""
import numpy as np
from roboeval.action_modes import JointPositionActionMode
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.tables import Table
from roboeval.envs.props.items import ColoredCube
from roboeval.robots.configs.panda import SinglePanda
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.utils.observation_config import CameraConfig, ObservationConfig


class _EdgeTask(RoboEvalEnv):
    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False

    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]
        self.c_center = ColoredCube(self._mojo, env=self, color="red")
        self.c_right = ColoredCube(self._mojo, env=self, color="green")
        self.c_left = ColoredCube(self._mojo, env=self, color="blue")

    def _on_reset(self):
        (x_min, x_max), (y_min, y_max) = self._resolve_surface_region(self.table)
        cx = 0.5 * (x_min + x_max)
        cy = 0.5 * (y_min + y_max)
        # Deliberately overshoot the measured edges by 0.15 m (mimics an LLM
        # asking for "mug to the right / apple to the left" with too-large offsets).
        self.c_center.place_on(self.table, position=[cx, cy], settle=True)
        self.c_right.place_on(self.table, position=[cx, y_max + 0.15], settle=True)
        self.c_left.place_on(self.table, position=[x_min - 0.15, cy], settle=True)
        self.settle_environment()

    def _success(self):
        return False


def main():
    obs = ObservationConfig(
        cameras=[CameraConfig(name="external", rgb=True, depth=False, resolution=(64, 64))],
        proprioception=False, privileged_information=False,
    )
    env = _EdgeTask(
        action_mode=JointPositionActionMode(floating_base=False, absolute=True, block_until_reached=False),
        observation_config=obs, start_seed=0, robot_cls=SinglePanda,
    )
    env.reset()
    surf = float(env.table.surface_z)
    ok = True
    for name, cube in (("center", env.c_center), ("right", env.c_right), ("left", env.c_left)):
        z = float(cube.body.get_position()[2])
        on_table = abs(z - (surf + float(cube._seat_offset_z()))) <= 0.05
        ok = ok and on_table
        xy = cube.body.get_position()[:2]
        print(f"{name:6s}: xy=[{xy[0]:+.3f},{xy[1]:+.3f}] z={z:.4f} "
              f"surf={surf:.4f} -> {'ON-TABLE' if on_table else 'FELL/EJECTED'}")
    print("VERDICT:", "ALL SEATED OK (#418 clamp works)" if ok else "FAIL — object off-surface")


if __name__ == "__main__":
    main()
