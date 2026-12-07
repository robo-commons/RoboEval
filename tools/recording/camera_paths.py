"""Camera path generators for simulation recording.

Each function returns a list of dicts with keys: azimuth, elevation, distance.
One dict per frame.
"""

from __future__ import annotations

from typing import List, Dict


def orbit_360(
    num_frames: int,
    elevation: float = -25.0,
    distance: float = 2.5,
    start_azimuth: float = 0.0,
) -> List[Dict[str, float]]:
    """Full 360-degree orbit, seamless loop (frame 0 position ~= frame N position).

    Used for hero teaser and gallery spotlights.
    """
    if num_frames <= 0:
        return []
    path = []
    for i in range(num_frames):
        # Spread 360 degrees across num_frames so that frame 0 and the
        # hypothetical frame N would coincide (seamless loop).
        azimuth = start_azimuth + (360.0 * i / num_frames)
        path.append({
            "azimuth": azimuth % 360.0,
            "elevation": elevation,
            "distance": distance,
        })
    return path


def arc_sweep(
    num_frames: int,
    sweep_degrees: float = 45.0,
    elevation: float = -25.0,
    distance: float = 2.0,
    start_azimuth: float = 135.0,
) -> List[Dict[str, float]]:
    """Partial arc sweep over *sweep_degrees*.

    Used for grid clips.
    """
    if num_frames <= 0:
        return []
    if num_frames == 1:
        return [{"azimuth": start_azimuth, "elevation": elevation, "distance": distance}]
    path = []
    for i in range(num_frames):
        azimuth = start_azimuth + (sweep_degrees * i / (num_frames - 1))
        path.append({
            "azimuth": azimuth % 360.0,
            "elevation": elevation,
            "distance": distance,
        })
    return path


def pan_flyby(
    num_frames: int,
    start_azimuth: float = 90.0,
    end_azimuth: float = 270.0,
    start_elevation: float = -15.0,
    end_elevation: float = -35.0,
    start_distance: float = 3.0,
    end_distance: float = 2.0,
) -> List[Dict[str, float]]:
    """Cinematic pan and fly-by: orbits while descending and pulling in.

    Combines azimuth sweep with smooth elevation and distance transitions
    for a dramatic reveal effect.  Used as the default for all video types.
    """
    if num_frames <= 0:
        return []
    if num_frames == 1:
        return [{"azimuth": start_azimuth, "elevation": start_elevation, "distance": start_distance}]
    path = []
    for i in range(num_frames):
        t = i / (num_frames - 1)
        # Smooth ease-in-out via cosine interpolation
        s = 0.5 * (1.0 - __import__("math").cos(t * __import__("math").pi))
        azimuth = start_azimuth + (end_azimuth - start_azimuth) * t
        elevation = start_elevation + (end_elevation - start_elevation) * s
        distance = start_distance + (end_distance - start_distance) * s
        path.append({
            "azimuth": azimuth % 360.0,
            "elevation": elevation,
            "distance": distance,
        })
    return path


def slow_zoom(
    num_frames: int,
    azimuth: float = 135.0,
    elevation: float = -25.0,
    start_distance: float = 3.0,
    end_distance: float = 2.0,
) -> List[Dict[str, float]]:
    """Fixed viewpoint with slow dolly zoom-in. Azimuth and elevation stay constant.

    Used for curriculum task videos — clean, stable presentation.
    """
    if num_frames <= 0:
        return []
    if num_frames == 1:
        return [{"azimuth": azimuth, "elevation": elevation, "distance": start_distance}]
    path = []
    for i in range(num_frames):
        t = i / (num_frames - 1)
        # Fast-start ease-out: most zoom happens in first half
        s = 1.0 - (1.0 - t) ** 2.5
        distance = start_distance + (end_distance - start_distance) * s
        path.append({
            "azimuth": azimuth,
            "elevation": elevation,
            "distance": distance,
        })
    return path


def fixed_view(
    num_frames: int,
    azimuth: float = 135.0,
    elevation: float = -25.0,
    distance: float = 2.5,
) -> List[Dict[str, float]]:
    """Static camera, same parameters for every frame.

    Used for eval/validation videos.
    """
    frame = {"azimuth": azimuth, "elevation": elevation, "distance": distance}
    return [dict(frame) for _ in range(num_frames)]
