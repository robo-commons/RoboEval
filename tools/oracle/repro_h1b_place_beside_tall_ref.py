"""H1b repro (2026-06-22) — deterministic, no-LLM probe of whether place_beside
seats a small prop ON the support surface when the REFERENCE is a tall
articulated asset (DeskLamp). Prints the measured seated Z vs the expected
resting Z so the place_beside tall-ref fix can be verified before/after.
"""
import numpy as np
from roboeval.action_modes import JointPositionActionMode
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.tables import Table
from roboeval.envs.props._generated.desk_lamp import DeskLamp
from roboeval.envs.props.items import ColoredCube
from roboeval.robots.configs.panda import SinglePanda
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.utils.observation_config import CameraConfig, ObservationConfig


class _H1bTask(RoboEvalEnv):
    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False

    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]
        self.lamp = DeskLamp(self._mojo, env=self)
        self.cube = ColoredCube(self._mojo, env=self, color="red")

    def _on_reset(self):
        # Seat the tall articulated lamp on the table, then place the cube
        # BESIDE it (the failing study_desk steer pattern).
        self.lamp.place_on(self.table, settle=True)
        self.cube.place_beside(self.lamp, "forward", gap="one_footprint", settle=True)
        self.settle_environment()

    def _success(self):
        return False


def main():
    obs = ObservationConfig(
        cameras=[CameraConfig(name="external", rgb=True, depth=False, resolution=(64, 64))],
        proprioception=False, privileged_information=False,
    )
    env = _H1bTask(
        action_mode=JointPositionActionMode(floating_base=False, absolute=True, block_until_reached=False),
        observation_config=obs, start_seed=0, robot_cls=SinglePanda,
    )
    env.reset()
    surf = float(env.table.surface_z)
    lamp_z = float(env.lamp.body.get_position()[2])
    cube_z = float(env.cube.body.get_position()[2])
    cube_seat = float(env.cube._seat_offset_z())
    expected = surf + cube_seat
    print(f"table.surface_z      = {surf:.4f}")
    print(f"lamp origin z        = {lamp_z:.4f}")
    print(f"cube seated z        = {cube_z:.4f}")
    print(f"cube _seat_offset_z  = {cube_seat:.4f}")
    print(f"expected resting z   = {expected:.4f}  (surface_z + cube seat)")
    err = abs(cube_z - expected)
    print(f"|cube_z - expected|  = {err:.4f}")
    print("VERDICT:", "FLOAT/SINK (H1b bug)" if err > 0.03 else "SEATED OK")


if __name__ == "__main__":
    main()
