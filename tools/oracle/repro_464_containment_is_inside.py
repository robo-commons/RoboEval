"""#464 repro (2026-06-27) — deterministic, no-LLM probe that measured
containment works end-to-end: apple.place_inside(bin) seats the apple in the
bin's AUTO-DISCOVERED interior cavity, and the measured predicate
apple.is_inside(bin) returns True — the same predicate the canonical
``_check_inside`` template emits (constraint_templates.py:212). Containment
success must read this measured affordance, never hand-rolled footprint/z bands.

Run: python tools/oracle/repro_464_containment_is_inside.py
"""
import numpy as np
from roboeval.action_modes import JointPositionActionMode
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.tables import Table
from roboeval.envs.props.kitchen_items import Bin, Apple
from roboeval.robots.configs.panda import SinglePanda
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.utils.observation_config import CameraConfig, ObservationConfig


class _ContainTask(RoboEvalEnv):
    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False

    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]
        self.bin = Bin(self._mojo)
        self.apple = Apple(self._mojo)

    def _on_reset(self):
        self.bin.place_on(self.table, settle=True)
        self.apple.place_inside(self.bin, settle=True)
        self.settle_environment()

    def _success(self):
        return False


def main():
    obs = ObservationConfig(
        cameras=[CameraConfig(name="external", rgb=True, depth=False, resolution=(64, 64))],
        proprioception=False, privileged_information=False,
    )
    env = _ContainTask(
        action_mode=JointPositionActionMode(floating_base=False, absolute=True, block_until_reached=False),
        observation_config=obs, start_seed=0, robot_cls=SinglePanda,
    )
    env.reset()

    inside = bool(env.apple.is_inside(env.bin))
    apple_xy = np.asarray(env.apple.body.get_position())[:2]
    bin_xy = np.asarray(env.bin.body.get_position())[:2]
    planar = float(np.hypot(*(apple_xy - bin_xy)))
    print(f"apple pos    = {np.asarray(env.apple.body.get_position()).round(4).tolist()}")
    print(f"bin pos      = {np.asarray(env.bin.body.get_position()).round(4).tolist()}")
    print(f"planar dist  = {planar:.4f}")
    print(f"is_inside    = {inside}  (measured affordance, not a footprint band)")
    print("VERDICT:", "CONTAINED OK" if inside else "NOT CONTAINED (#464 regression)")
    assert inside, "#464: apple.place_inside(bin) did not yield is_inside(bin)==True"
    print("OK: #464 measured containment is_inside holds end-to-end")


if __name__ == "__main__":
    main()
