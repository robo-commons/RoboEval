"""derive_camera_view must find the exocentric obs camera whether it is a
scene-level "external" or, as now, WELDED to a robot link so its mjcf name
carries the body prefix ("panda nohand_left/external") — DROID/molmoact2
pattern. Before the suffix match the crawl silently returned None on the
robot-mounted rig and fell back to the manifest constant (masked only by a
stale scene-level probe cache). Pure mock — no MuJoCo boot."""
from types import SimpleNamespace

import numpy as np

from roboeval.utils.camera_geometry import derive_camera_view


def _env(cam_name):
    model = SimpleNamespace(
        ncam=1, cam_fovy=np.array([58.0]),
        id2name=lambda i, kind: cam_name,
    )
    data = SimpleNamespace(
        cam_xmat=np.eye(3).reshape(1, 9),
        cam_xpos=np.array([[-0.55, 0.95, 1.753]]),
    )
    return SimpleNamespace(
        _mojo=SimpleNamespace(physics=SimpleNamespace(model=model, data=data))
    )


def test_matches_robot_link_prefixed_name():
    cv = derive_camera_view(_env("panda nohand_left/external"), "external")
    assert cv is not None and cv["camera"] == "external"
    assert cv["cam_pos"] == [-0.55, 0.95, 1.753]


def test_bare_scene_level_name_still_matches():
    assert derive_camera_view(_env("external"), "external") is not None


def test_unrelated_camera_is_none():
    assert derive_camera_view(_env("panda nohand_left/wrist"), "external") is None


def test_view_left_dir_is_horizontal_unit_viewer_left():
    # Thrust K pin: viewer-left = -cam_x, projected to XY, unit norm. With the
    # identity cam_xmat, cam x-axis is world +x, so viewer-left is -x exactly.
    cv = derive_camera_view(_env("external"), "external")
    v = np.asarray(cv["view_left_dir"], dtype=float)
    assert v[2] == 0.0
    assert abs(np.linalg.norm(v) - 1.0) < 1e-3
    assert np.allclose(v, [-1.0, 0.0, 0.0])
