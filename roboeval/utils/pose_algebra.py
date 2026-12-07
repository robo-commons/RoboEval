"""Phase 31.5 pose algebra: immutable PoseRef with fluent transformation API."""
from __future__ import annotations
from dataclasses import dataclass, replace
from typing import Union
import numpy as np
from pyquaternion import Quaternion


@dataclass(frozen=True)
class PoseRef:
    """Immutable 6-DoF pose (position + quaternion) with fluent transformation API.

    PoseRef instances are immutable; each .translate() / .rotate() call returns a new
    PoseRef. Enables chained expressions:

        from_pose(cube_a).translate('+x', 'one_footprint', env=self, prop=cube_b, other_prop=cube_a)
    """
    position: np.ndarray  # shape (3,)
    quaternion: Quaternion  # w,x,y,z

    def translate(self, axis: Union[str, np.ndarray], distance: Union[str, float],
                  *, env=None, prop=None, other_prop=None) -> "PoseRef":
        """Translate along a direction token (or raw vector) by a distance token (or float)."""
        if isinstance(axis, str):
            if env is None:
                from .errors import PrimitiveResolutionError
                raise PrimitiveResolutionError(
                    f"PoseRef.translate direction token '{axis}' requires env kwarg; "
                    "pass env=<your RoboEvalEnv> to resolve robot-frame directions."
                )
            axis_vec = np.asarray(env._resolve_direction(axis), dtype=float)
        else:
            axis_vec = np.asarray(axis, dtype=float)

        if isinstance(distance, str):
            if prop is None:
                raise ValueError(
                    f"PoseRef.translate distance token '{distance}' requires prop kwarg "
                    "(the prop being placed) to resolve gap token via footprint_radius."
                )
            distance_m = prop._resolve_gap(distance, other_prop)
        else:
            distance_m = float(distance)

        return replace(self, position=self.position + axis_vec * distance_m)

    def rotate(self, axis: Union[str, np.ndarray], angle_rad: float,
               *, env=None) -> "PoseRef":
        """Rotate around an axis (world-frame token or raw vector) by angle in radians."""
        if isinstance(axis, str):
            if env is None:
                from .errors import PrimitiveResolutionError
                raise PrimitiveResolutionError(
                    f"PoseRef.rotate axis token '{axis}' requires env kwarg."
                )
            axis_vec = np.asarray(env._resolve_direction(axis), dtype=float)
        else:
            axis_vec = np.asarray(axis, dtype=float)
        delta = Quaternion(axis=axis_vec, angle=angle_rad)
        return replace(self, quaternion=(delta * self.quaternion))

    def translate_polar(self, *, angle_rad: float, radius: Union[str, float],
                        plane: str = 'xy', env=None, prop=None, other_prop=None) -> "PoseRef":
        """Translate by polar coordinates in a plane. angle_rad from +x axis in plane."""
        if isinstance(radius, str):
            if prop is None:
                raise ValueError(f"polar radius token '{radius}' requires prop kwarg")
            radius_m = prop._resolve_gap(radius, other_prop)
        else:
            radius_m = float(radius)

        dx, dy = np.cos(angle_rad) * radius_m, np.sin(angle_rad) * radius_m
        if plane == 'xy':
            delta = np.array([dx, dy, 0.0])
        elif plane == 'xz':
            delta = np.array([dx, 0.0, dy])
        elif plane == 'yz':
            delta = np.array([0.0, dx, dy])
        else:
            raise ValueError(f"unknown plane {plane}; expected 'xy'|'xz'|'yz'")

        return replace(self, position=self.position + delta)


def from_pose(ref) -> PoseRef:
    """Construct a PoseRef from a Prop or a raw (pos, quat) pair."""
    if hasattr(ref, "body"):  # Prop
        pos = np.asarray(ref.body.get_position(), dtype=float).copy()
        quat_array = ref.body.get_quaternion()
        return PoseRef(position=pos, quaternion=Quaternion(quat_array))
    else:
        pos, quat = ref
        return PoseRef(
            position=np.asarray(pos, dtype=float),
            quaternion=Quaternion(quat) if not isinstance(quat, Quaternion) else quat,
        )
