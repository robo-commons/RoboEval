"""Guard for the shared arm-linked camera rig (Part C): the DROID/molmoact2
look_at math was extracted from configs/panda.py into roboeval.robots.camera_rig
so every robot builds its external cam the same way. These pin (a) the extraction
is faithful and (b) panda's wired external cam is byte-identical to pre-refactor.
Pure numpy — no MuJoCo boot.
"""
from __future__ import annotations

import numpy as np


def test_shoulder_builder_matches_manual_eye_path():
    """shoulder_external_camera(side=+1, panda offsets) reproduces the old
    explicit-eye arm_linked_camera call exactly — the extraction is lossless."""
    from roboeval.robots.camera_rig import arm_linked_camera, shoulder_external_camera

    shoulder = np.array([0.0, 0.0, 0.933]); base = np.array([0.0, 0.0, 0.6])
    tgt = np.array([0.55, 0.0, 0.92]); mat = np.eye(3)
    eye = (shoulder + 0.82 * np.array([0.0, 0.0, 1.0])
           + 0.55 * np.array([-1.0, 0.0, 0.0]) + 0.95 * np.array([0.0, 1.0, 0.0]))
    manual = arm_linked_camera(eye, tgt, fovy=58, parent="p/link0",
                               link_pos=base, link_mat=mat)
    built = shoulder_external_camera(
        shoulder_pos=shoulder, base_link_pos=base, base_link_mat=mat,
        base_parent="p/link0", ws_target=tgt, side=+1,
        up=0.82, back=0.55, out=0.95, fovy=58)
    assert built == manual, "shoulder builder must equal the manual eye path"


def test_side_flip_mirrors_the_eye_in_y():
    """side=-1 (right shoulder) mirrors the local camera position in Y vs side=+1."""
    from roboeval.robots.camera_rig import shoulder_external_camera

    kw = dict(shoulder_pos=np.array([0.0, 0.0, 0.933]),
              base_link_pos=np.array([0.0, 0.0, 0.6]), base_link_mat=np.eye(3),
              base_parent="p/link0", ws_target=np.array([0.55, 0.0, 0.92]))
    left = shoulder_external_camera(side=+1, **kw)
    right = shoulder_external_camera(side=-1, **kw)
    assert abs(left["position"][1] + right["position"][1]) < 1e-9   # +Y ↔ -Y
    assert abs(left["position"][0] - right["position"][0]) < 1e-9   # x unchanged


def test_panda_external_camera_matches_yam_branch_zed_calibration():
    from roboeval.robots.configs.panda import (
        CAMERA_CONFIG_SINGLE, CAMERA_CONFIG_DROID_SINGLE, EXTERNAL_CAMERA_RESOLUTION,
    )

    ext = CAMERA_CONFIG_SINGLE["external"]
    assert ext["manual"] is True
    assert ext["parent"] == "panda nohand_left/link0"
    assert ext["fovy"] == 59.96
    assert ext["position"] == (-0.073374083, -0.300129212, 0.527393618)
    assert ext["quaternion"] == (0.727585684, 0.404106172, -0.186481615, -0.522055439)
    assert CAMERA_CONFIG_DROID_SINGLE["external"] == ext
    assert EXTERNAL_CAMERA_RESOLUTION == (2208, 1242)


def test_single_panda_exposes_manual_external_on_valid_parent():
    """Every wired robot must expose a manual `external` cam whose parent body is
    in its own MJCF namespace (what derive_camera_view suffix-matches)."""
    from roboeval.robots.configs.panda import CAMERA_CONFIG_SINGLE

    ext = CAMERA_CONFIG_SINGLE["external"]
    assert ext.get("manual") is True
    assert ext.get("parent", "").startswith("panda nohand_left/")
