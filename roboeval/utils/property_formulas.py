"""Pure-function library for deriving physical properties from asset geometry.

Phase 31.5 D4: Each function computes a property from half_extents / full_size
tuples. No environment, no MuJoCo, no external dependencies -- stdlib only.

These values populate asset_dimensions in domain configs and are consumed by
KinematicProp primitives (Plan 31.5-05) at code-generation time.

Formulas match RESEARCH.md Section "Property Formulas" exactly.
"""

from typing import Tuple, List
import math


def derive_footprint_radius(half_extents: Tuple[float, float, float]) -> float:
    """Circumscribed-circle radius on the XY footprint. Safe for anisotropic props."""
    return max(half_extents[0], half_extents[1])


def derive_footprint_radius_z(half_extents: Tuple[float, float, float]) -> float:
    """Vertical half-height for stacking arithmetic."""
    return half_extents[2]


def derive_drop_height_safe(full_size: Tuple[float, float, float]) -> float:
    """One-cube-height buffer. Elastic restitution e<=0.5 -> max bounce <= 0.25*h, stays below contact-solver ceiling."""
    return full_size[2]


def derive_settle_steps_estimate(full_size: Tuple[float, float, float], timestep: float = 0.01) -> int:
    """Free-fall time = sqrt(2h/g) + 20-step conservative buffer, floored at 50 for typical 4cm cubes."""
    h = full_size[2]
    fall_time = math.sqrt(2.0 * h / 9.81)
    fall_steps = math.ceil(fall_time / timestep)
    return max(50, fall_steps + 20)


def derive_grasp_width(full_size: Tuple[float, float, float]) -> float:
    """Minimum jaw opening = smaller of the two XY extents."""
    return min(full_size[0], full_size[1])


def derive_stack_base_area(full_size: Tuple[float, float, float]) -> float:
    """XY face area = x_extent * y_extent."""
    return full_size[0] * full_size[1]


def derive_stable_orientations(is_symmetric: bool = True) -> List[Tuple[float, float, float, float]]:
    """Symmetric cubes collapse to identity; asymmetric props need trimesh stable_poses."""
    return [(1.0, 0.0, 0.0, 0.0)] if is_symmetric else []


def derive_mass_kg_default(full_size: Tuple[float, float, float], density_kg_m3: float = 1000.0) -> float:
    """Volume * density fallback when XML <inertial mass=...> unavailable. 1000 kg/m^3 = water (conservative for blocks)."""
    return full_size[0] * full_size[1] * full_size[2] * density_kg_m3
