"""Native bbox measurements and physical rest-height probes."""

import numpy as np
from typing import Tuple


def compute_min_spacing_from_bbox(prop_a, prop_b, margin: float = 0.04) -> float:
    """Compute minimum center-to-center XY distance using runtime bbox.

    This works for ANY prop in ANY domain — reads the AABB after physics init.
    The bbox must reflect the settled pose for accurate results.
    """
    prop_a.bbox.update()
    prop_b.bbox.update()

    a_min, a_max = np.array(prop_a.bbox.min).flatten(), np.array(prop_a.bbox.max).flatten()
    b_min, b_max = np.array(prop_b.bbox.min).flatten(), np.array(prop_b.bbox.max).flatten()

    # Max XY half-extent for each
    ra = float(np.max(a_max[:2] - a_min[:2])) / 2.0
    rb = float(np.max(b_max[:2] - b_min[:2])) / 2.0
    return ra + rb + margin


def compute_footprint_xy(prop) -> Tuple[float, float]:
    """Get the XY footprint of a prop from its bbox (must be at rest pose)."""
    prop.bbox.update()
    bb_min = np.array(prop.bbox.min).flatten()
    bb_max = np.array(prop.bbox.max).flatten()
    return float(bb_max[0] - bb_min[0]), float(bb_max[1] - bb_min[1])


def probe_rest_z(prop, mojo, surface_z: float = 0.95, settle_steps: int = 200) -> float:
    """Runtime probe: drop a prop onto a surface and measure where it settles.

    This is the SCALABLE fallback for props not in the calibration file.
    Temporarily places the prop high, settles physics, and reads back the Z.

    WARNING: This modifies the prop's position. Save/restore if needed.
    """
    from pyquaternion import Quaternion

    # Save original pose
    orig_pos = prop.body.get_position().copy()
    orig_quat = prop.body.get_quaternion().copy()

    # Place above surface
    prop.body.set_position(np.array([0.55, 0.0, surface_z + 0.3]))
    prop.body.set_quaternion(Quaternion().elements)

    # Settle
    for _ in range(settle_steps):
        mojo.physics.step()

    rest_z = float(prop.body.get_position()[2])

    # Restore original pose
    prop.body.set_position(orig_pos)
    prop.body.set_quaternion(orig_quat)

    return rest_z
