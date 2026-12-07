"""#472 repro (2026-06-27) — deterministic, no-LLM probe that the articulated
Toaster (a fixed-base/pinned CollidableProp) is GROUNDED to the table top, not
left floating, after place_on + settle.

The user's mental model: Collidable Props "float vs Kinematic Props that drop
with gravity ... ground them to the table better with your geom link
relationships when you crawl kinematic trees". This probe measures the gap
between the Toaster's LOWEST collision geom (crawled via _world_aabb over the
whole body subtree) and the table top. A pinned asset cannot be grounded by
settle (it never drops), so it must be seated precisely at place_on via the
measured origin->lowest-geom offset (_seat_offset_z). The probe also confirms
the role is discovered behaviourally (drop-test), not from the class name.

Run: python tools/oracle/repro_472_toaster_grounding.py
"""
import numpy as np
from roboeval.action_modes import JointPositionActionMode
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.tables import Table
# The PIPELINE resolves manifest `class: Toaster` through the asset registry to
# roboeval.envs.props.kitchen_items.Toaster (a ModularArticulateObject — the
# #409 per-step re-clamped, pinned articulated wrapper), NOT the same-named
# partnet.Toaster (a freejoint KinematicProp that topples). Test what ships.
from roboeval.envs.props.kitchen_items import Toaster
from roboeval.robots.configs.panda import SinglePanda
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.utils.observation_config import CameraConfig, ObservationConfig
from roboeval.utils.physics_role import classify_physics_role, COLLIDABLE_PINNED
from roboeval.utils.support import _world_aabb


class _ToasterGroundTask(RoboEvalEnv):
    _PRESET_PATH = PRESETS_PATH / "bimanual_setup.yaml"
    USE_TEMPORAL_SUCCESS = False

    def _initialize_env(self):
        self.table = self._preset.get_props(Table)[0]
        self.toaster = Toaster(self._mojo)

    def _on_reset(self):
        self.toaster.place_on(self.table, settle=True)
        self.settle_environment()

    def _success(self):
        return False


def _table_top_z(env) -> float:
    site = env.table.get_affordance("top_surface") if hasattr(env.table, "get_affordance") else None
    return float(site[2]) if site is not None else float(env.table.surface_z)


def main():
    obs = ObservationConfig(
        cameras=[CameraConfig(name="external", rgb=True, depth=False, resolution=(64, 64))],
        proprioception=False, privileged_information=False,
    )
    env = _ToasterGroundTask(
        action_mode=JointPositionActionMode(floating_base=False, absolute=True, block_until_reached=False),
        observation_config=obs, start_seed=0, robot_cls=SinglePanda,
    )
    env.reset()

    top = _table_top_z(env)
    ab = _world_aabb(env.toaster)
    assert ab is not None, "could not measure Toaster world AABB"
    lowest_geom_z = float(ab[0][2])
    gap = lowest_geom_z - top  # >0 floats, <0 penetrates, ~0 grounded

    role, drop = classify_physics_role(env.toaster, env)

    print(f"table top z         = {top:.4f}")
    print(f"toaster lowest geom = {lowest_geom_z:.4f}")
    print(f"ground gap          = {gap:+.4f}  (>0 float, <0 sink, ~0 seated)")
    print(f"seat_offset_z       = {env.toaster._seat_offset_z():.4f}")
    print(f"physics role        = {role} (drop={drop:.3f} m, measured by drop-test)")

    # "No-float reproducibility standard": the lowest geom must rest within one
    # cube-height (~0.04 m) of the table top, in BOTH directions.
    seated_ok = abs(gap) <= 0.04
    role_ok = role == COLLIDABLE_PINNED  # the Toaster base is pinned (#409 re-clamp)
    print("VERDICT:",
          "SEATED OK" if seated_ok else f"FLOAT/SINK ({gap:+.3f} m, #472 REGRESSION)",
          "| role", "OK" if role_ok else f"UNEXPECTED ({role})")
    assert seated_ok, f"#472 toaster float: ground gap {gap:+.4f} m exceeds 0.04 m"
    assert role_ok, f"expected collidable_pinned, drop-test gave {role}"
    print("OK: #472 toaster grounded + role discovered behaviourally")


if __name__ == "__main__":
    main()
