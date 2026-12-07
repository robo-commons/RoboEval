"""Dynamic camera-view derivation (2026-06-12).

Before this module the pipeline's view knowledge was a STATIC manifest
constant (``view.primary_face_dir``) — if a preset's camera moved, the
constant silently lied, and "readable from the camera" placement was
calibrated against faith, not the loaded model.

This derives the actual view geometry from the live MuJoCo model:

    view = derive_camera_view(env, camera_name="external")
    view["face_dir"]   # unit vector an object FACE should point along
                       # to face the camera (world frame)
    view["forward"]    # camera optical axis (into the scene)
    view["cam_pos"], view["fovy_deg"], view["camera"]

Convention: a MuJoCo camera looks along the NEGATIVE Z axis of its own
frame; ``cam_xmat`` columns are the camera frame axes in world coords.
So forward = -R[:,2] and the face-toward-camera direction is +R[:,2].

RoboEval-side module: gensim MAY import this (one-way invariant
D-21A-1 — roboeval never imports gensim).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


def derive_camera_view(
    env: Any, camera_name: str = "external",
) -> Optional[Dict[str, Any]]:
    """Read the named camera's live world pose from the loaded model.

    Returns None (never raises) when the camera or physics handles are
    unavailable — callers fall back to the manifest constant.
    """
    try:
        physics = env._mojo.physics
        model = physics.model
        data = physics.data
        cam_id = None
        for i in range(int(model.ncam)):
            try:
                name = model.id2name(i, "camera")
            except Exception:
                name = getattr(model, "camera", lambda j: None)(i)
                name = getattr(name, "name", None)
            # Match the bare name OR a ROBOT-LINK-MOUNTED variant: the exocentric
            # obs camera is now welded to a robot link (DROID/molmoact2 pattern),
            # so its mjcf name carries the body prefix ("panda nohand_left/external")
            # instead of the scene-level bare "external". Without the suffix match
            # the crawl silently found nothing and fell back to the manifest
            # constant — masked until now only by a stale scene-level probe cache.
            if name == camera_name or (name or "").rsplit("/", 1)[-1] == camera_name:
                cam_id = i
                break
        if cam_id is None:
            return None
        xmat = np.asarray(data.cam_xmat[cam_id], dtype=float).reshape(3, 3)
        cam_pos = np.asarray(data.cam_xpos[cam_id], dtype=float).copy()
        forward = -xmat[:, 2]
        face_dir = xmat[:, 2].copy()
        fovy = float(np.asarray(model.cam_fovy)[cam_id])
        norm = float(np.linalg.norm(face_dir)) or 1.0
        face_unit = face_dir / norm
        # Camera elevation: pitch below horizontal of the optical axis.
        # forward[2] < 0 ⇒ looking down; -forward[2] = sin(depression).
        depression_deg = float(
            np.degrees(np.arcsin(np.clip(-forward[2] / norm, -1.0, 1.0)))
        )
        # Thrust K (2026-08-12): viewer-LEFT in world coords, projected to the
        # XY plane (relational placement math is planar — same treatment as
        # readable_dir_from_view). MuJoCo cam frame: x=right, y=up, z=back —
        # so viewer-left = -xmat[:,0]. Grounds "left of the banana" the way
        # the human watching the observation camera means it; the robot-frame
        # "left" token (geometry_mixin) is the BASE frame, not the camera's.
        view_left = -xmat[:, 0].copy()
        view_left[2] = 0.0
        _ln = float(np.linalg.norm(view_left)) or 1.0
        return {
            "camera": camera_name,
            "cam_pos": [round(float(v), 4) for v in cam_pos],
            "forward": [round(float(v), 4) for v in (forward / norm)],
            "face_dir": [round(float(v), 4) for v in face_unit],
            "depression_deg": round(depression_deg, 1),
            "above_height": round(float(cam_pos[2]), 4),
            "fovy_deg": round(fovy, 2),
            "view_left_dir": [round(float(v), 4) for v in (view_left / _ln)],
        }
    except Exception:
        return None


# For an ISOLATED object the most-readable face is a pure visibility
# trade-off: a vertical side face presents at cos(depression) of full
# area, the top at sin(depression); they cross at 45°. Below 45° the
# side reads better, above it the top does. EMPIRICALLY confirmed
# (2026-06-15): an isolated SemanticCube at 21° depression renders its
# glyph crisply on the camera-facing SIDE but foreshortened on top.
#
# OCCLUSION flips this when neighbours exist: in a pile/row/group the
# side faces are blocked by adjacent objects, so the TOP (+Z) — never
# neighbour-occluded — is the reliably-visible face at ANY depression
# the camera is above the surface. The earlier "grounded ⇒ +Z always"
# rule was wrong: it ignored isolation. Adjacency is the missing input,
# and it comes from the TASK PLAN (compact/group/pile/stack intents
# pack objects adjacently), never from the isolated probe.
_TOP_VS_SIDE_CROSSOVER_DEG = 45.0
_MIN_DEPRESSION_FOR_TOP_DEG = 5.0


def readable_face_dir(
    env: Any,
    camera_name: str = "external",
    *,
    grounded: bool = True,
    adjacent: bool = False,
    surface_z: Optional[float] = None,
    fallback: Any = None,
) -> Dict[str, Any]:
    """Viewpoint- and occlusion-aware readable-face direction.

    Returns ``{"dir": [x,y,z], "rationale": str, ...}`` — the world
    direction an object's identity feature should point so it is
    reliably VISIBLE from ``camera_name``, derived from the live camera
    elevation + the object's resting constraint + whether it has
    adjacent neighbours. No per-domain or per-asset constant.

    Inputs:
      grounded  object rests on a surface (can only show a face up or a
                side out — cannot tilt a face up-and-back at the camera).
      adjacent  object is placed touching/among same-level neighbours
                (pile/row/group) → side faces are neighbour-occluded.
                Comes from the task plan's arrangement intent.

    Rule:
      - free (not grounded): orient straight at the camera.
      - grounded + adjacent + camera above: +Z (sides occluded; top is
        the only reliably-visible face).
      - grounded + isolated: pick by depression — side-toward-camera
        below the 45° crossover (side reads larger), +Z above it.
      - near-horizontal camera (≤5°): top is edge-on → side-toward-camera.
    """
    view = derive_camera_view(env, camera_name)
    return readable_dir_from_view(
        view, grounded=grounded, adjacent=adjacent,
        surface_z=surface_z, fallback=fallback,
    )


def readable_dir_from_view(
    view: Optional[Dict[str, Any]],
    *,
    grounded: bool = True,
    adjacent: bool = False,
    surface_z: Optional[float] = None,
    fallback: Any = None,
) -> Dict[str, Any]:
    """Core of :func:`readable_face_dir` operating on a precomputed
    ``derive_camera_view`` dict — so callers that already hold the view
    (e.g. the observability contract, which has the probe's camera_view
    but no live env) reuse the SAME geometry. Single source of truth."""
    if view is None:
        d = (list(fallback) if fallback is not None else [0.0, 0.0, 1.0])
        return {"dir": [round(float(v), 4) for v in d],
                "rationale": "camera unresolved — fallback", "derived": False}

    face = np.asarray(view["face_dir"], dtype=float)
    depression = float(view.get("depression_deg", 90.0))
    cam_above = surface_z is None or view["above_height"] > float(surface_z)

    def _toward_camera_level():
        level = np.array([face[0], face[1], 0.0])
        n = float(np.linalg.norm(level)) or 1.0
        return [round(float(v), 4) for v in (level / n)]

    if not grounded:
        return {"dir": [round(float(v), 4) for v in face],
                "rationale": "free object — orient straight at camera",
                "depression_deg": depression, "adjacent": adjacent,
                "derived": True}

    if adjacent and cam_above and depression > _MIN_DEPRESSION_FOR_TOP_DEG:
        return {"dir": [0.0, 0.0, 1.0],
                "rationale": (
                    f"grounded + adjacent (pile/group), camera "
                    f"{depression:.0f}° above: side faces are occluded by "
                    f"neighbours → top (+Z) is the reliably-visible face"),
                "depression_deg": depression, "adjacent": True,
                "derived": True}

    if cam_above and depression >= _TOP_VS_SIDE_CROSSOVER_DEG:
        return {"dir": [0.0, 0.0, 1.0],
                "rationale": (
                    f"grounded + isolated, steep camera "
                    f"{depression:.0f}° (≥45°): top reads larger than a "
                    f"foreshortened side"),
                "depression_deg": depression, "adjacent": False,
                "derived": True}

    return {"dir": _toward_camera_level(),
            "rationale": (
                f"grounded + isolated, camera {depression:.0f}° (<45°): "
                f"camera-facing SIDE reads larger than the foreshortened "
                f"top"),
            "depression_deg": depression, "adjacent": adjacent,
            "derived": True}


# Below this depression the 1/sin(θ) foreshortening term would blow up; floor
# it so a near-horizontal camera asks for a large-but-finite spread.
_MIN_DEPRESSION_FLOOR_DEG = 15.0


def min_visible_separation(
    view: Dict[str, Any],
    footprint_radius: float,
    *,
    perceptual_margin: float = 1.2,
) -> float:
    """Camera-derived minimum XY centre-to-centre separation so two
    same-footprint objects read as DISTINCT (not merged/occluded) from the
    viewpoint — for laying a multi-member group out as a visibly-countable
    heap instead of a stack (which occludes its own members from above).

    Pillar A: derived from ``footprint_radius`` + the live camera depression
    only — NO hardcoded metres, no per-domain constant.

    Geometry: two footprints (radius r) need centres ≥ 2r apart to not
    overlap on the ground. A camera at depression θ foreshortens ground
    separation along its view azimuth by ~sin(θ); to keep ≥2r of APPARENT
    separation even in the worst (depth) direction we scale by 1/sin(θ)
    (θ floored at 15°). ``perceptual_margin`` (>1) adds clear-gap headroom.
    Steep/overhead camera → ~2.4r (just-distinct); shallow camera → wider
    (it occludes more), which is exactly the correction the stacked-pile
    failure needed.
    """
    import math
    r = max(float(footprint_radius), 1e-4)
    dep = float(view.get("depression_deg", 90.0) if view else 90.0)
    theta = math.radians(max(dep, _MIN_DEPRESSION_FLOOR_DEG))
    sep = perceptual_margin * (2.0 * r) / max(math.sin(theta), 1e-3)
    return round(sep, 4)


def _content_centers_radii(env, *, max_footprint: float = 0.4):
    """Measured (center, radius) of the TASK PROPS in the live scene.

    Returns ``(centers Nx3, radii N)`` for bodies that expose a placeable
    ``footprint_radius`` below ``max_footprint`` — i.e. the small/medium objects
    a task arranges, NOT the table/large fixtures/robot (which would dominate the
    AABB and zoom the camera out past the content). Pillar A: measured from live
    world positions, no asset names. Empty when no such props exist (caller
    falls back to the bound camera)."""
    centers, radii = [], []
    seen: set = set()

    def _consider(obj):
        body = getattr(obj, "body", None)
        if body is None or not hasattr(body, "get_position") or id(obj) in seen:
            return
        fr = getattr(obj, "footprint_radius", None)
        try:
            fr = float(fr) if fr is not None else None
        except (TypeError, ValueError):
            fr = None
        if fr is None or fr <= 0.0 or fr >= max_footprint:
            return  # skip the surface / oversized fixtures
        try:
            pos = np.asarray(body.get_position(), dtype=float)
        except Exception:
            return
        seen.add(id(obj))
        centers.append(pos)
        radii.append(fr)

    # Descend ONE container level — tasks commonly store props in lists
    # (self.cubes, self.lamps) or dicts, not just direct attributes. Mirrors
    # GeometryMixin._get_articulated_fixtures' discipline.
    for attr in dir(env):
        if attr.startswith("_"):
            continue
        try:
            val = getattr(env, attr)
        except Exception:
            continue
        _consider(val)
        if isinstance(val, (list, tuple)):
            for item in val:
                _consider(item)
        elif isinstance(val, dict):
            for item in val.values():
                _consider(item)
    if not centers:
        return None, None
    return np.asarray(centers, dtype=float), np.asarray(radii, dtype=float)


def fit_camera_to_content(centers, radii, *, fovy_deg: float,
                          forward=None, margin: float = 1.6,
                          min_radius: float = 0.18) -> Dict[str, Any]:
    """Free-camera (lookat, distance, azimuth_deg, elevation_deg) that FRAMES the
    content AABB. The viewing DIRECTION is taken from ``forward`` (the bound
    camera's optical axis) so the familiar angle is preserved — only the lookat
    and distance are re-derived so the placed objects are always in-frame.

    Measured + framework-agnostic: depends only on object world positions +
    footprints + the camera fovy. Distance fits the content radius to the
    vertical FOV: d = r / tan(fovy/2) * margin.
    """
    centers = np.asarray(centers, dtype=float).reshape(-1, 3)
    radii = np.asarray(radii, dtype=float).reshape(-1)
    bb_min = (centers - radii[:, None]).min(axis=0)
    bb_max = (centers + radii[:, None]).max(axis=0)
    center = (bb_min + bb_max) / 2.0
    extent = bb_max - bb_min
    content_radius = max(
        float(np.linalg.norm(extent[:2])) / 2.0,
        float(extent[2]) / 2.0,
        min_radius,
    )
    fovy = np.radians(max(float(fovy_deg), 1.0))
    distance = content_radius / max(float(np.tan(fovy / 2.0)), 1e-3) * margin
    if forward is not None:
        f = np.asarray(forward, dtype=float)
        nrm = float(np.linalg.norm(f)) or 1.0
        azimuth = float(np.degrees(np.arctan2(f[1], f[0])))
        elevation = float(np.degrees(np.arcsin(np.clip(f[2] / nrm, -1.0, 1.0))))
    else:
        azimuth, elevation = 90.0, -45.0
    return {
        "lookat": [float(c) for c in center],
        "distance": float(distance),
        "azimuth": azimuth,
        "elevation": elevation,
    }


def render_content_framed_rgb(env, *, width: int, height: int,
                              camera_name: str = "external") -> Optional[np.ndarray]:
    """Render an RGB (H,W,3) frame from a free camera FIT to the task-prop
    content, so the snapshot can never come up empty when the bound camera's
    fixed frustum misses a wide/edge layout. Keeps the bound camera's viewing
    angle (via derive_camera_view). Returns None (never raises) when the content
    or render handles are unavailable — caller falls back to the bound camera.
    """
    try:
        import mujoco
        centers, radii = _content_centers_radii(env)
        if centers is None:
            return None
        view = derive_camera_view(env, camera_name) or {}
        fovy_deg = float(view.get("fovy_deg") or 58.0)
        forward = view.get("forward")
        fit = fit_camera_to_content(centers, radii, fovy_deg=fovy_deg, forward=forward)
        physics = env._mojo.physics
        model = physics.model.ptr if hasattr(physics.model, "ptr") else physics.model
        data = physics.data.ptr if hasattr(physics.data, "ptr") else physics.data
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = fit["lookat"]
        cam.distance = fit["distance"]
        cam.azimuth = fit["azimuth"]
        cam.elevation = fit["elevation"]
        renderer = mujoco.Renderer(model, height=height, width=width)
        try:
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
        finally:
            renderer.close()
        return np.asarray(rgb)
    except Exception:
        return None


def _robot_body_points(env):
    """World positions of the robot's links (base + arm + gripper) so the framed
    camera can include the ROBOT in the AABB, not just the task props. Measured live
    from the model — no asset names, no hardcoded coordinates. Returns Nx3 or None."""
    try:
        physics = env._mojo.physics
        model = physics.model
        data = physics.data
        pts = []
        for i in range(int(model.nbody)):
            try:
                name = model.id2name(i, "body")
            except Exception:
                name = None
            if not name:
                continue
            # Robot bodies: the invisible base + every namespaced panda/gripper link.
            low = name.lower()
            if "invisible_base" in low or "panda" in low or "wrist" in low \
               or "finger" in low or "hand" in low or "link" in low:
                pts.append(np.asarray(data.xpos[i], dtype=float).copy())
        if not pts:
            return None
        return np.asarray(pts, dtype=float)
    except Exception:
        return None


def fit_camera_to_points(points, *, fovy_deg: float, forward, up=(0.0, 0.0, 1.0),
                         margin: float = 1.25, min_radius: float = 0.25) -> Dict[str, Any]:
    """Free-camera (lookat, distance, azimuth, elevation) framing an arbitrary set of
    world points. The viewing DIRECTION is taken from ``forward`` (the live bound
    camera's optical axis, now correct because the base is pinned) so the familiar
    over-the-shoulder angle is preserved; lookat + distance are derived to fit the
    point cloud's bounding sphere to the vertical FOV. Pillar A: purely measured."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    bb_min = pts.min(axis=0)
    bb_max = pts.max(axis=0)
    center = (bb_min + bb_max) / 2.0
    radius = max(float(np.linalg.norm(bb_max - bb_min)) / 2.0, min_radius)
    fovy = np.radians(max(float(fovy_deg), 1.0))
    distance = radius / max(float(np.tan(fovy / 2.0)), 1e-3) * margin
    f = np.asarray(forward, dtype=float)
    nrm = float(np.linalg.norm(f)) or 1.0
    f = f / nrm
    azimuth = float(np.degrees(np.arctan2(f[1], f[0])))
    elevation = float(np.degrees(np.arcsin(np.clip(f[2], -1.0, 1.0))))
    return {
        "lookat": [float(c) for c in center],
        "distance": float(distance),
        "azimuth": azimuth,
        "elevation": elevation,
    }


def render_robot_and_content_framed_rgb(
    env, *, width: int, height: int, camera_name: str = "external",
) -> Optional[np.ndarray]:
    """Render an RGB (H,W,3) frame from a free camera fit to the UNION of the robot
    bodies AND the task-prop content — so the snapshot always shows the ROBOT and the
    task content together (molmoact2 external-cam intent / task #442), framed and
    centred regardless of per-task layout. Reuses the live bound ``external`` camera's
    optical axis for the viewing angle (now reliable because the fixed-base robot is
    pinned — see robot.py). Returns None (never raises) on missing handles; caller
    falls back to the bound camera.
    """
    try:
        import mujoco
        view = derive_camera_view(env, camera_name) or {}
        forward = view.get("forward")
        if forward is None:
            return None
        fovy_deg = float(view.get("fovy_deg") or 58.0)
        pieces = []
        robot_pts = _robot_body_points(env)
        if robot_pts is not None:
            pieces.append(robot_pts)
        centers, radii = _content_centers_radii(env)
        if centers is not None:
            c = np.asarray(centers, dtype=float).reshape(-1, 3)
            r = np.asarray(radii, dtype=float).reshape(-1)
            # expand each content centre into its bbox corners so small props still
            # contribute their footprint to the framed AABB
            pieces.append(c + r[:, None])
            pieces.append(c - r[:, None])
        if not pieces:
            return None
        points = np.vstack(pieces)
        fit = fit_camera_to_points(points, fovy_deg=fovy_deg, forward=forward)
        physics = env._mojo.physics
        model = physics.model.ptr if hasattr(physics.model, "ptr") else physics.model
        data = physics.data.ptr if hasattr(physics.data, "ptr") else physics.data
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = fit["lookat"]
        cam.distance = fit["distance"]
        cam.azimuth = fit["azimuth"]
        cam.elevation = fit["elevation"]
        renderer = mujoco.Renderer(model, height=height, width=width)
        try:
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
        finally:
            renderer.close()
        return np.asarray(rgb)
    except Exception:
        return None


def scene_has_actuated_joint(env) -> bool:
    """True when the scene contains a non-robot HINGE/SLIDE joint — i.e. an
    articulated ASSET whose open/closed state the snapshot must make visible.
    Robot joints (namespaced panda/finger/hand/wrist/gripper) are excluded.
    Measured from the live model — no asset names (Pillar A). Fail-closed
    (returns False) on any error so callers degrade to the single oblique panel.
    """
    try:
        physics = env._mojo.physics
        model = physics.model
        # mjJNT: FREE=0, BALL=1, SLIDE=2, HINGE=3 — articulation is hinge/slide.
        for j in range(int(model.njnt)):
            if int(model.jnt_type[j]) not in (2, 3):
                continue
            try:
                name = (model.id2name(j, "joint") or "").lower()
            except Exception:
                name = ""
            if any(k in name for k in
                   ("panda", "finger", "hand", "wrist", "gripper")):
                continue
            return True
        return False
    except Exception:
        return False


def _actuated_content(env):
    """(centers, radii) for the ARTICULATED asset under test — every geom in the
    subtree rooted at the first non-robot HINGE/SLIDE joint's body (a toaster +
    its lever, a trashcan + its lid). Framing the profile panel on THIS instead of
    all task props tightens the shot so the support slab drops out of the near
    foreground (the #4 table-occlusion defect: a wide-content near-horizontal fit
    put the eye in the table plane). Measured, no asset names (Pillar A). Returns
    (None, None) when the scene has no articulated asset (caller keeps the
    all-content near-horizontal profile — the vertical-stack silhouette case)."""
    try:
        physics = env._mojo.physics
        model = physics.model
        data = physics.data
        b = None
        for j in range(int(model.njnt)):
            if int(model.jnt_type[j]) not in (2, 3):  # SLIDE/HINGE
                continue
            try:
                nm = (model.id2name(j, "joint") or "").lower()
            except Exception:
                nm = ""
            if any(k in nm for k in
                   ("panda", "finger", "hand", "wrist", "gripper")):
                continue
            b = int(model.jnt_bodyid[j])
            break
        if b is None:
            return None, None
        root = int(model.body_rootid[b])
        centers, radii = [], []
        for g in range(int(model.ngeom)):
            if int(model.body_rootid[int(model.geom_bodyid[g])]) != root:
                continue
            centers.append(np.asarray(data.geom_xpos[g], dtype=float).copy())
            radii.append(float(model.geom_rbound[g]))
        if not centers:
            return None, None
        return np.asarray(centers, dtype=float), np.asarray(radii, dtype=float)
    except Exception:
        return None, None


def render_profile_rgb(env, *, width: int, height: int,
                       camera_name: str = "external") -> Optional[np.ndarray]:
    """Render a near-HORIZONTAL side/PROFILE view framed to the task content, so
    VERTICAL articulation (a lid swinging up, a door opening, a lever) is visible
    in profile — the oblique bound camera flattens those deltas against the asset
    body, which makes a valid 'opened' goal state un-verifiable (tasks #467-470:
    Toaster/TrashCan validator-PASS but visual-FLAG on single oblique panel).

    Keeps the bound camera's AZIMUTH (familiar viewing side) but forces a
    near-horizontal ELEVATION (~-12°) so the joint swing reads as a silhouette.
    Pillar A: purely measured (content AABB + live camera axis). Returns None
    (never raises) on missing handles — caller keeps the single panel.
    """
    try:
        import mujoco
        centers, radii = _content_centers_radii(env)
        if centers is None:
            return None
        # #4 fix (R8 2026-07-12): when the scene has an articulated asset, frame
        # TIGHT on it (its subtree) and look down at a table-CLEARING oblique so
        # the near table edge stops occluding the joint. Without one (a vertical
        # stack), keep the wide-content near-horizontal profile below.
        act_centers, act_radii = _actuated_content(env)
        articulated = act_centers is not None
        if articulated:
            centers, radii = act_centers, act_radii
        view = derive_camera_view(env, camera_name) or {}
        fovy_deg = float(view.get("fovy_deg") or 58.0)
        fwd = view.get("forward")
        if fwd is not None:
            f = np.asarray(fwd, dtype=float)
            azimuth = float(np.degrees(np.arctan2(f[1], f[0])))
        else:
            azimuth = 90.0
        # MULTI-PROP vertical stack (pyramid / tower): the bound azimuth can look
        # straight DOWN the base-spread axis, so the base props project ONTO each
        # other and a 2-1 pyramid collapses to a 2-cube tower in profile (spell→
        # pyramid: validation PASS, VLM BLOCK 18 — "only 2 cubes visible in the
        # side view"). The LLM picks the base axis arbitrarily (draw variance), so
        # a fixed azimuth is non-reproducible. Look ACROSS the widest horizontal
        # spread instead — measured from the live content centers (Pillar A), so
        # the panel adapts to whichever axis the base was laid on. Guarded by
        # free-prop count >= 2 so single-asset ARTICULATION keeps the familiar
        # bound side (its joint swing reads there); engages only on a real
        # horizontal base extent (> one cube), so towers stay byte-stable.
        try:
            cen = np.asarray(centers, dtype=float)
            if (not articulated and scene_free_prop_count(env) >= 2
                    and cen.ndim == 2 and len(cen) >= 2):
                sp = cen[:, :2].max(axis=0) - cen[:, :2].min(axis=0)
                # > 0.02 (half a 4cm cube): a touching 2-cube base spreads its
                # centres by exactly 2*half = 0.04, so a >0.04 guard MISSES the
                # common touching pyramid; settle noise on a true vertical tower
                # is < 0.01, so 0.02 cleanly separates "real side-by-side base"
                # from "aligned tower" (tower keeps the bound azimuth — same from
                # any side, no harm).
                if float(np.max(sp)) > 0.02:
                    # spread along Y (sp[1]>=sp[0]) -> look along +X (az 0) so the
                    # Y extent is across the image; spread along X -> look along +Y.
                    azimuth = 0.0 if sp[1] >= sp[0] else 90.0
        except Exception:
            pass
        # Articulated target → look DOWN at a table-clearing oblique (-32°) so
        # the near table edge no longer occludes the joint; the tight actuated-
        # body frame keeps the lever/lid large enough that its swing still reads.
        # No articulated target (vertical stack) → keep the near-horizontal -12°
        # profile so a pyramid/tower silhouette stays legible.
        # ponytail: fixed clearance oblique; derive it from the support-edge
        # distance only if a low-lipped surface still occludes.
        el = np.radians(-32.0 if articulated else -12.0)
        azr = np.radians(azimuth)
        forward = [float(np.cos(el) * np.cos(azr)),
                   float(np.cos(el) * np.sin(azr)),
                   float(np.sin(el))]
        fit = fit_camera_to_content(centers, radii, fovy_deg=fovy_deg,
                                    forward=forward)
        physics = env._mojo.physics
        model = physics.model.ptr if hasattr(physics.model, "ptr") else physics.model
        data = physics.data.ptr if hasattr(physics.data, "ptr") else physics.data
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = fit["lookat"]
        cam.distance = fit["distance"]
        cam.azimuth = fit["azimuth"]
        cam.elevation = fit["elevation"]
        renderer = mujoco.Renderer(model, height=height, width=width)
        try:
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
        finally:
            renderer.close()
        return np.asarray(rgb)
    except Exception:
        return None


def scene_free_prop_count(env) -> int:
    """Count free-moving props (bodies with a FREE joint, robot excluded). Used to
    decide whether to add the straight-down OVERHEAD counting panel: a scene with
    MANY same-footprint props clustered into piles/groups merges into one blob from
    the oblique camera, so per-group counts are un-verifiable (pile_sorting base
    FLAGs on exactly this). Measured from the live model — no asset names. 0 on error.
    """
    try:
        physics = env._mojo.physics
        model = physics.model
        n = 0
        for j in range(int(model.njnt)):
            if int(model.jnt_type[j]) != 0:  # mjJNT_FREE = 0
                continue
            try:
                name = (model.id2name(j, "joint") or "").lower()
            except Exception:
                name = ""
            if any(k in name for k in
                   ("panda", "finger", "hand", "wrist", "gripper")):
                continue
            n += 1
        return n
    except Exception:
        return 0


def scene_has_vertical_stack(env) -> bool:
    """True when free props occupy MULTIPLE vertical levels (stack / pyramid /
    tower). The oblique bound camera flattens vertical structure against the
    table, so the VLM cannot read a stacked goal (spell→pyramid steer: built
    correctly, validation PASS, but VLM BLOCK every candidate). Add the side
    PROFILE panel for these the same way articulation gets one (#470).

    Measured from the live model — free-prop body Z spread vs the median prop
    bounding radius; >~1 prop-radius of spread => props at >=2 levels. No asset
    names (Pillar A). Fail-closed (False) => single oblique panel, no regression
    on flat scenes (Z spread there is ~settle-noise, well under the scale).
    """
    try:
        physics = env._mojo.physics
        model = physics.model
        data = physics.data
        zs: list = []
        free_bodies: set = set()
        for j in range(int(model.njnt)):
            if int(model.jnt_type[j]) != 0:  # mjJNT_FREE
                continue
            try:
                name = (model.id2name(j, "joint") or "").lower()
            except Exception:
                name = ""
            if any(k in name for k in
                   ("panda", "finger", "hand", "wrist", "gripper")):
                continue
            b = int(model.jnt_bodyid[j])
            free_bodies.add(b)
            zs.append(float(data.xpos[b][2]))
        if len(zs) < 2:
            return False
        # Characteristic prop size = median bounding radius of every geom whose
        # body's parent-chain reaches a free-prop body. Walking the SUBTREE (not
        # the freejoint body's own geoms) is required: a wrapped prop carries its
        # geoms on a CHILD body, so body_geomnum on the freejoint body is 0.
        radii: list = []
        for g in range(int(model.ngeom)):
            cur = int(model.geom_bodyid[g])
            steps = 0
            while cur > 0 and steps < 64:
                if cur in free_bodies:
                    radii.append(float(model.geom_rbound[g]))
                    break
                cur = int(model.body_parentid[cur])
                steps += 1
        if not radii:
            return False
        scale = float(np.median(radii))  # measured prop bounding radius
        return (max(zs) - min(zs)) > scale  # >~1 prop above the base level
    except Exception:
        return False


def render_overhead_rgb(env, *, width: int, height: int,
                        camera_name: str = "external") -> Optional[np.ndarray]:
    """Straight-down OVERHEAD view framed to the task content (#466 counting panel),
    so many small same-type props that merge into one connected blob from the
    oblique camera separate into distinct, countable objects from above. elevation
    ~-89°. Pillar A: measured (content AABB). Returns None (never raises) on missing
    handles — caller keeps the single oblique panel.
    """
    try:
        import mujoco
        centers, radii = _content_centers_radii(env)
        if centers is None:
            return None
        view = derive_camera_view(env, camera_name) or {}
        fovy_deg = float(view.get("fovy_deg") or 58.0)
        fit = fit_camera_to_content(centers, radii, fovy_deg=fovy_deg,
                                    forward=[0.0, 0.0, -1.0])
        physics = env._mojo.physics
        model = physics.model.ptr if hasattr(physics.model, "ptr") else physics.model
        data = physics.data.ptr if hasattr(physics.data, "ptr") else physics.data
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = fit["lookat"]
        cam.distance = fit["distance"]
        cam.azimuth = 90.0
        cam.elevation = -89.0  # straight down (exactly -90 degenerates the up-axis)
        renderer = mujoco.Renderer(model, height=height, width=width)
        try:
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
        finally:
            renderer.close()
        return np.asarray(rgb)
    except Exception:
        return None


def capture_actuated_joint_state(env) -> Dict[int, float]:
    """Snapshot the qpos of every non-robot HINGE/SLIDE joint — the articulated
    asset's COMMANDED state right after the goal hook set it. Returned
    {qpos_adr: value} is re-asserted after settle by restore_actuated_joint_state
    so a SPRING-LOADED joint (e.g. a self-closing trash-can lid, stiffness>0)
    renders in the commanded 'open' state the goal hook set + the success check
    validated — NOT the spring-relaxed state a cold re-settle drifts to (the
    sandboxed snapshot flow is cold-render, no keyframe). Robot joints excluded.
    Empty dict on any error (caller renders the re-settled state, as before).
    """
    out: Dict[int, float] = {}
    try:
        physics = env._mojo.physics
        model = physics.model
        data = physics.data
        for j in range(int(model.njnt)):
            if int(model.jnt_type[j]) not in (2, 3):  # SLIDE=2, HINGE=3
                continue
            try:
                name = (model.id2name(j, "joint") or "").lower()
            except Exception:
                name = ""
            if any(k in name for k in
                   ("panda", "finger", "hand", "wrist", "gripper")):
                continue
            adr = int(model.jnt_qposadr[j])
            out[adr] = float(data.qpos[adr])
    except Exception:
        return {}
    return out


def restore_actuated_joint_state(env, captured: Dict[int, float]) -> None:
    """Re-assert captured articulated-joint qpos (see capture_actuated_joint_state),
    then mj_forward so the rendered frame reflects the COMMANDED articulation
    rather than a spring-relaxed re-settle. No-op on empty input or any error."""
    if not captured:
        return
    try:
        import mujoco
        physics = env._mojo.physics
        model = physics.model.ptr if hasattr(physics.model, "ptr") else physics.model
        data = physics.data.ptr if hasattr(physics.data, "ptr") else physics.data
        for adr, val in captured.items():
            data.qpos[int(adr)] = float(val)
        mujoco.mj_forward(model, data)
    except Exception:
        pass


__all__ = [
    "derive_camera_view", "readable_face_dir", "readable_dir_from_view",
    "min_visible_separation",
    "fit_camera_to_content", "render_content_framed_rgb",
    "fit_camera_to_points", "render_robot_and_content_framed_rgb",
    "scene_has_actuated_joint", "render_profile_rgb",
    "capture_actuated_joint_state", "restore_actuated_joint_state",
    "scene_free_prop_count", "render_overhead_rgb",
]
