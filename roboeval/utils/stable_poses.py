"""Native mesh resting-pose proposals; verify them through physical settling.

Restored from RoboEval f1dd4abc (original implementation 3b687646), with
compiled body-frame geometry and content-aware caching. No generator runtime
is required. Trimesh provides quasi-static poses, not a dynamic guarantee.
"""
from __future__ import annotations

import copy
import hashlib
import signal
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

IDENTITY_ORIENTATION = {
    "quat": (1.0, 0.0, 0.0, 0.0),
    "probability": 1.0,
}

_CACHE: Dict[tuple, List[dict]] = {}


def _source_digest(source):
    """Unknown/missing sources are never memoized as successful identities."""
    try:
        if isinstance(source, (str, Path)):
            return hashlib.sha256(Path(source).read_bytes()).digest()
        import numpy as np
        vertices = np.ascontiguousarray(source.vertices, dtype=np.float64)
        faces = np.ascontiguousarray(source.faces, dtype=np.int64)
        key = hashlib.sha256(repr((vertices.shape, faces.shape)).encode())
        key.update(vertices.tobytes())
        key.update(faces.tobytes())
        return key.digest()
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def _compute_poses(mesh):
    """Bound optional analytical proposals without replacing a caller's timer."""
    if (threading.current_thread() is not threading.main_thread()
            or signal.getitimer(signal.ITIMER_REAL)[0]):
        raise TimeoutError("stable-pose analysis requires a free main-thread timer")
    def expired(signum, frame):
        raise TimeoutError("stable-pose analysis exceeded five seconds")
    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, 5.0)
        return mesh.convex_hull.compute_stable_poses()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def compute_body_stable_orientations(physics, body) -> List[dict]:
    """Read a Mojo body subtree in its root frame using compiled MuJoCo data.

    Native compilation has already resolved asset paths, mesh scale, defaults
    and local rotations. Kinematics on a private data copy leaves the running
    episode untouched. Canonical spawn remains the first proposal.
    """
    import mujoco
    import numpy as np
    model = physics.model.ptr
    data = copy.copy(physics.data.ptr)
    root_id = int(physics.bind(body.mjcf).element_id)
    mujoco.mj_kinematics(model, data)
    root_rotation = data.xmat[root_id].reshape(3, 3)
    root_position = data.xpos[root_id]
    vertices, faces, offset = [], [], 0
    for geom in body.geoms:
        geom_id = int(physics.bind(geom.mjcf).element_id)
        if model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh_id = int(model.geom_dataid[geom_id])
        v0, nv = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
        f0, nf = int(model.mesh_faceadr[mesh_id]), int(model.mesh_facenum[mesh_id])
        world = (model.mesh_vert[v0:v0 + nv] @ data.geom_xmat[geom_id].reshape(3, 3).T
                 + data.geom_xpos[geom_id])
        vertices.append((world - root_position) @ root_rotation)
        faces.append(model.mesh_face[f0:f0 + nf] + offset)
        offset += nv
    spawn = dict(IDENTITY_ORIENTATION)
    first_joint = int(model.body_jntadr[root_id])
    if first_joint >= 0 and model.jnt_type[first_joint] == mujoco.mjtJoint.mjJNT_FREE:
        address = int(model.jnt_qposadr[first_joint])
        quat = np.asarray(model.qpos0[address + 3:address + 7], dtype=float)
        spawn["quat"] = tuple(quat / np.linalg.norm(quat))
    if not vertices:
        return [spawn]
    try:
        import trimesh
    except ImportError:
        return [spawn]
    mesh = trimesh.Trimesh(vertices=np.concatenate(vertices), faces=np.concatenate(faces), process=False)
    measured = compute_stable_orientations(mesh)
    return [spawn, *(pose for pose in measured if tuple(pose["quat"]) != spawn["quat"])]


def compute_stable_orientations(
    mesh_source: Union[str, Path, Any],
    *,
    max_poses: int = 4,
    min_probability: float = 0.05,
) -> List[dict]:
    """Resting orientations of a mesh on a horizontal plane.

    Args:
        mesh_source: path to .obj/.stl, or a loaded ``trimesh.Trimesh``.
        max_poses: keep at most this many poses (most probable first).
        min_probability: drop poses rarer than this (noise floor).

    Returns:
        ``[{"quat": (w, x, y, z), "probability": p}, ...]`` sorted by
        probability descending. Falls back to ``[IDENTITY_ORIENTATION]``
        when trimesh is unavailable, the mesh fails to load, or no pose
        clears the floor — placement always has a usable orientation.
    """
    digest = _source_digest(mesh_source)
    cache_key = (digest, int(max_poses), float(min_probability)) if digest is not None else None
    if cache_key is not None and cache_key in _CACHE:
        return _CACHE[cache_key]

    try:
        import trimesh
        from trimesh import transformations as tf

        if isinstance(mesh_source, (str, Path)):
            mesh = trimesh.load(str(mesh_source), force="mesh")
        else:
            mesh = mesh_source
        transforms, probs = _compute_poses(mesh)
        poses: List[dict] = []
        for T, p in zip(transforms, probs):
            if p < min_probability:
                continue
            quat = tf.quaternion_from_matrix(T)  # (w, x, y, z)
            poses.append({
                "quat": tuple(float(v) for v in quat),
                "probability": float(p),
            })
        poses.sort(key=lambda d: -d["probability"])
        poses = poses[:max_poses]
        if not poses:
            poses = [dict(IDENTITY_ORIENTATION)]
    except Exception:
        return [dict(IDENTITY_ORIENTATION)]

    if cache_key is not None:
        _CACHE[cache_key] = poses
    return poses


def sample_stable_orientation(
    poses: List[dict],
    *,
    rng=None,
    deliberate: bool = False,
) -> tuple:
    """Pick an orientation quat from a stable-pose set.

    ``deliberate=True`` → the most probable pose (canonical placement).
    Otherwise → probability-weighted sample (randomized placement that
    is still require physical verification).
    """
    import numpy as np

    if not poses:
        return IDENTITY_ORIENTATION["quat"]
    if deliberate or len(poses) == 1:
        return tuple(poses[0]["quat"])
    weights = np.array([p["probability"] for p in poses], dtype=float)
    weights = weights / weights.sum()
    if rng is not None:
        idx = int(rng.choice(len(poses), p=weights))
    else:
        idx = int(np.random.choice(len(poses), p=weights))
    return tuple(poses[idx]["quat"])


def clear_cache() -> None:
    """Test helper."""
    _CACHE.clear()


__all__ = [
    "IDENTITY_ORIENTATION",
    "compute_stable_orientations",
    "compute_body_stable_orientations",
    "sample_stable_orientation",
    "clear_cache",
]
