"""GAP-4 repro (2026-06-23) — arrange_on intent-preserving collision-free layout.

Mimics the breakfast_nook dense goal: plate at centre, mug to its RIGHT, an
apple LEFT, a bin behind — authored with deliberately-overlapping/edge anchors
(the failure that trips csp_collision). arrange_on must produce a settled layout
that is (a) collision-free, (b) on-table, (c) intent-preserving (mug stays on the
+y side of the plate, apple on the -y side), and (d) deterministic across runs.
"""
import numpy as np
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
        # Deliberately near-overlapping + edge anchors (the failure pattern).
        self.arrange_on(self.table, [
            {"prop": self.plate, "anchor": (cx, cy)},
            {"prop": self.mug,   "reference": self.plate, "direction": "+y", "gap": "safe"},
            {"prop": self.apple, "reference": self.plate, "direction": "-y", "gap": "safe"},
            {"prop": self.bin,   "anchor": (cx - 0.40, cy + 0.40)},  # near corner/edge
        ])

    def _success(self):
        return False


def _footprint_overlap(a, b, env):
    pa = np.asarray(a.body.get_position()); pb = np.asarray(b.body.get_position())
    ra = float(a.footprint_radius); rb = float(b.footprint_radius)
    return float(np.hypot(pa[0]-pb[0], pa[1]-pb[1])) < (ra + rb - 1e-3)


def main():
    obs = ObservationConfig(
        cameras=[CameraConfig(name="external", rgb=True, depth=False, resolution=(64, 64))],
        proprioception=False, privileged_information=False,
    )
    env = _ArrangeTask(
        action_mode=JointPositionActionMode(floating_base=False, absolute=True, block_until_reached=False),
        observation_config=obs, start_seed=0, robot_cls=SinglePanda,
    )
    env.reset()
    surf = float(env.table.surface_z)
    objs = {"plate": env.plate, "mug": env.mug, "apple": env.apple, "bin": env.bin}
    on_table = all(
        abs(float(o.body.get_position()[2]) - (surf + float(o._seat_offset_z()))) <= 0.05
        for o in objs.values()
    )
    pairs = list(objs.values())
    overlap = any(_footprint_overlap(pairs[i], pairs[j], env)
                  for i in range(len(pairs)) for j in range(i + 1, len(pairs)))
    plate_y = float(env.plate.body.get_position()[1])
    mug_y = float(env.mug.body.get_position()[1])
    apple_y = float(env.apple.body.get_position()[1])
    intent_ok = (mug_y > plate_y) and (apple_y < plate_y)  # mug +y, apple -y
    for n, o in objs.items():
        p = o.body.get_position()
        print(f"{n:6s}: [{p[0]:+.3f},{p[1]:+.3f},{p[2]:.3f}]")
    print(f"on_table={on_table} collision_free={not overlap} intent(mug>plate>apple in y)={intent_ok}")
    print("VERDICT:", "OK" if (on_table and not overlap and intent_ok) else "FAIL")


if __name__ == "__main__":
    main()
