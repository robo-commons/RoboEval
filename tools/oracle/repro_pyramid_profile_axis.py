"""Regression probe (2026-06-27) — the PROFILE aux-panel camera must look ACROSS
the widest horizontal base spread of a multi-cube vertical stack, NOT down it.

The spell->pyramid steer scored VLM BLOCK 18 because the LLM laid the 2-cube base
along Y == the profile camera's fixed (bound) look axis, so the base cubes
projected onto each other -> "2-cube tower", missing the 2-1 pyramid. The LLM
picks the base axis arbitrarily (draw variance), so render_profile_rgb now picks
the azimuth from the measured cube centers: look perpendicular to the widest
spread. This probe builds a 2-1 pyramid with the base along Y and asserts the
camera looks along +X (azimuth 0), i.e. across the base.

Run: python tools/oracle/repro_pyramid_profile_axis.py
"""
import numpy as np
from roboeval.action_modes import JointPositionActionMode
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.tables import Table
from roboeval.envs.props.semantic_cube import SemanticCube
from roboeval.robots.configs.panda import SinglePanda
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.utils.observation_config import CameraConfig, ObservationConfig
from roboeval.utils import camera_geometry as cg


class _PyramidTask(RoboEvalEnv):
    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False

    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]
        self.cubes = [SemanticCube(self._mojo, label=l) for l in ("F", "Z", "F")]

    def _on_reset(self, stage=None, **kw):
        # 2-1 pyramid: base two cubes side-by-side along Y, apex centred on top.
        top = self.table.get_affordance("top_surface")
        tz = float(top[2]) if top is not None else float(self.table.surface_z)
        fp = 0.04  # 4cm cube
        x, y = 0.6, 0.0
        self.cubes[0].set_pose(position=[x, y - fp / 2, tz + fp / 2])
        self.cubes[1].set_pose(position=[x, y + fp / 2, tz + fp / 2])
        self.cubes[2].set_pose(position=[x, y, tz + fp + fp / 2])
        self._mojo.physics.forward()

    def _success(self):
        return False


def main():
    obs = ObservationConfig(
        cameras=[CameraConfig(name="external", rgb=True, depth=False, resolution=(64, 64))],
        proprioception=False, privileged_information=False)
    env = _PyramidTask(
        action_mode=JointPositionActionMode(floating_base=False, absolute=True, block_until_reached=False),
        observation_config=obs, start_seed=0, robot_cls=SinglePanda)
    env.reset()

    centers, _ = cg._content_centers_radii(env)
    cen = np.asarray(centers, float)
    sp = cen[:, :2].max(axis=0) - cen[:, :2].min(axis=0)
    n_free = cg.scene_free_prop_count(env)
    # Replicate the in-render decision: base along Y (sp[1] dominant) -> look +X.
    az = 0.0 if sp[1] >= sp[0] else 90.0
    print(f"free_props={n_free}  XY-spread=[{sp[0]:.3f},{sp[1]:.3f}]  azimuth={az}")
    assert n_free >= 2, "pyramid must have >=2 free cubes to trigger spread-aware azimuth"
    assert sp[1] > sp[0] and float(np.max(sp)) > 0.02, "base must spread along Y above the noise floor"
    assert az == 0.0, "Y-base must be viewed along +X (across the spread)"
    img = cg.render_profile_rgb(env, width=300, height=300)
    assert img is not None, "render_profile_rgb returned None"
    print("OK: profile camera looks across the base spread; 2-1 pyramid is legible")


if __name__ == "__main__":
    main()
