"""Shared arm-linked camera rig — the DROID / allenai molmoact2 sim_eval pattern:
mount a camera on a real robot LINK and aim it with look_at(eye → target) so the
workspace is GUARANTEED centred, instead of a hand-tuned quaternion that silently
drifts "off".

Extracted from ``configs/panda.py`` (2026-07-27) so EVERY robot builds its
external/observation camera the same way — each passing its OWN measured link
geometry, with no per-robot copy of the quaternion math and no panda constant
leaking into the shared mechanism. MuJoCo camera convention: it looks down its
own -Z axis with +Y up.
"""
from __future__ import annotations

import numpy as np


def _look_at_quat(eye, target, up=(0.0, 0.0, 1.0)):
    """Return (w,x,y,z) orienting a MuJoCo camera at ``eye`` to look at ``target``."""
    eye = np.asarray(eye, float); target = np.asarray(target, float); up = np.asarray(up, float)
    fwd = target - eye
    n = np.linalg.norm(fwd)
    if n < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    fwd /= n
    z = -fwd                                   # camera +Z points back along the view
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:               # view ~parallel to up → pick a fallback
        x = np.cross(np.array([0.0, 1.0, 0.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.column_stack((x, y, z))             # world ← camera
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2.0
        w = 0.25 * s; xq = (R[2, 1] - R[1, 2]) / s
        yq = (R[0, 2] - R[2, 0]) / s; zq = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s; xq = 0.25 * s
        yq = (R[0, 1] + R[1, 0]) / s; zq = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s; xq = (R[0, 1] + R[1, 0]) / s
        yq = 0.25 * s; zq = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s; xq = (R[0, 2] + R[2, 0]) / s
        yq = (R[1, 2] + R[2, 1]) / s; zq = 0.25 * s
    q = np.array([w, xq, yq, zq]); q /= np.linalg.norm(q)
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _mat_to_quat(R):
    """3x3 rotation matrix → (w,x,y,z) quaternion (same convention as _look_at_quat)."""
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2.0
        w = 0.25 * s; xq = (R[2, 1] - R[1, 2]) / s
        yq = (R[0, 2] - R[2, 0]) / s; zq = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s; xq = 0.25 * s
        yq = (R[0, 1] + R[1, 0]) / s; zq = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s; xq = (R[0, 1] + R[1, 0]) / s
        yq = 0.25 * s; zq = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s; xq = (R[0, 2] + R[2, 0]) / s
        yq = (R[1, 2] + R[2, 1]) / s; zq = 0.25 * s
    q = np.array([w, xq, yq, zq]); q /= np.linalg.norm(q)
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _quat_to_mat(q):
    """(w,x,y,z) quaternion → 3x3 rotation matrix (world ← camera)."""
    w, x, y, z = (float(v) for v in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], float)


def arm_linked_camera(eye_world, target_world, *, up=(0.0, 0.0, 1.0), fovy=58,
                      parent, link_pos, link_mat):
    """Mount a camera on a real robot-arm LINK, aimed via look_at(eye → target)
    with WORLD up (level horizon). eye/target are WORLD coords; they are
    transformed into the parent link's LOCAL frame (``link_pos``/``link_mat`` =
    that link's measured world pose) so MuJoCo mounts the camera ON that link:
        p_local = link_mat^T @ (eye_world - link_pos)
        R_local = link_mat^T @ R_lookat_world
    ``parent``/``link_pos``/``link_mat`` are per-robot MEASURED inputs (no
    default — the shared rig carries no robot-specific geometry)."""
    eye_w = np.asarray(eye_world, float); tgt_w = np.asarray(target_world, float)
    R0 = np.asarray(link_mat, float); p0 = np.asarray(link_pos, float)
    # world look_at orientation (world ← camera)
    q_world = _look_at_quat(eye_w, tgt_w, up=up)
    R_world = _quat_to_mat(q_world)
    # express in the parent link's local frame
    R_local = R0.T @ R_world
    p_local = R0.T @ (eye_w - p0)
    return {
        "manual": True,
        "parent": parent,
        "position": tuple(float(v) for v in p_local),
        "quaternion": _mat_to_quat(R_local),
        "fovy": fovy,
    }


# Robot facing frame (the arm reaches +X): RIGHT = −Y, LEFT = +Y, UP = +Z, BACK = −X.
_UP = np.array([0.0, 0.0, 1.0])
_BACK = np.array([-1.0, 0.0, 0.0])
_LEFT = np.array([0.0, 1.0, 0.0])


def shoulder_external_camera(*, shoulder_pos, base_link_pos, base_link_mat,
                             base_parent, ws_target, side=1.0,
                             up=0.82, back=0.55, out=0.95, fovy=58):
    """A DROID-style external camera framed RELATIVE TO THE ARM'S SHOULDER,
    mounted on the (stable) base link and aimed at the workspace centre —
    anchored to the kinematic chain, not pinned to world coordinates. The eye is
    the measured shoulder pivot stepped UP + BACK + to one SIDE:
    ``side``=+1 → LEFT shoulder (+Y, matches molmoact2 franka_droid external_cam),
    ``side``=−1 → RIGHT. ``up``/``back``/``out`` are the shoulder→eye offsets
    (metres) in the robot facing frame (arm reaches +X).

    EVERY input is per-robot MEASURED geometry — no panda constant lives here.
    For a robot whose arm does not face +X (e.g. a mobile base), pass a
    ``ws_target`` expressed in its own frame; the offsets stay shoulder-relative.
    """
    eye = (np.asarray(shoulder_pos, float)
           + up * _UP + back * _BACK + out * float(side) * _LEFT)
    return arm_linked_camera(eye, ws_target, fovy=fovy, parent=base_parent,
                             link_pos=base_link_pos, link_mat=base_link_mat)
