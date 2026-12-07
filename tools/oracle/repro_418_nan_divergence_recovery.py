"""#418 NaN-divergence recovery repro (2026-06-23) — deterministic, no-LLM proof
that the orchestration layer REPAIRS a physics blow-up instead of hard-failing
(the SAGE repair-on-instability pattern; the live breakfast_nook phase2
`physics_instability`/mjWARN_BADQACC failure mode).

A cube is placed on the table (recording its support surface), then a non-finite
velocity is injected to simulate a solver divergence. settle_environment must:
  (1) divergence-abort on the non-finite velocity,
  (2) detect the cube as numerically unstable (NOT flaggable by _has_fallen,
      since abs(NaN - z) > tol is always False),
  (3) re-place it toward the support centre + zero velocity + re-settle,
  (4) leave it FINITE and resting on the table.
PASS = final pose finite AND on-table.
"""
import numpy as np
from roboeval.action_modes import JointPositionActionMode
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.tables import Table
from roboeval.envs.props.items import ColoredCube
from roboeval.robots.configs.panda import SinglePanda
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.utils.observation_config import CameraConfig, ObservationConfig


class _NaNTask(RoboEvalEnv):
    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False

    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]
        self.cube = ColoredCube(self._mojo, env=self, color="red")

    def _on_reset(self):
        cx, cy = np.asarray(self.table.get_position())[:2]
        # Place cleanly (records _support_surface + _placed_xy).
        self.cube.place_on(self.table, position=[cx, cy], settle=False)
        # Inject a solver blow-up: a non-finite freejoint velocity. The next
        # settle_environment step propagates it → divergence-abort → recovery.
        try:
            self._mojo.physics.bind(self.cube.body.mjcf.freejoint).qvel[:] = np.inf
        except Exception:
            pass
        self.settle_environment(max_steps=200)

    def _success(self):
        return False


def main():
    obs = ObservationConfig(
        cameras=[CameraConfig(name="external", rgb=True, depth=False, resolution=(64, 64))],
        proprioception=False, privileged_information=False,
    )
    env = _NaNTask(
        action_mode=JointPositionActionMode(floating_base=False, absolute=True, block_until_reached=False),
        observation_config=obs, start_seed=0, robot_cls=SinglePanda,
    )
    env.reset()
    surf = float(env.table.surface_z)
    p = np.asarray(env.cube.body.get_position(), dtype=float)
    finite = bool(np.all(np.isfinite(p)))
    on_table = finite and abs(p[2] - (surf + float(env.cube._seat_offset_z()))) <= 0.05
    print(f"final pose = [{p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f}] finite={finite} surf={surf:.3f}")
    print("VERDICT:", "RECOVERED (finite + on-table)" if on_table else "FAIL — instability not repaired")


if __name__ == "__main__":
    main()
