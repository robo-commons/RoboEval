"""Q7 (2026-06-10) — trimesh stable-pose precompute for irregular props."""
from __future__ import annotations

import numpy as np
import pytest

from roboeval.utils.stable_poses import (
    IDENTITY_ORIENTATION,
    clear_cache,
    compute_stable_orientations,
    sample_stable_orientation,
)


@pytest.fixture(autouse=True)
def _fresh_cache():
    clear_cache()
    yield
    clear_cache()


def _tall_box():
    import trimesh
    # 2x2x20 cm column — lying on a long face is overwhelmingly stable.
    return trimesh.creation.box(extents=[0.02, 0.02, 0.20])


class TestComputeStableOrientations:
    def test_tall_box_prefers_lying_down(self):
        poses = compute_stable_orientations(_tall_box())
        assert poses, "no poses returned"
        # Sorted descending by probability.
        probs = [p["probability"] for p in poses]
        assert probs == sorted(probs, reverse=True)
        # The most probable pose rotates the long axis off vertical:
        # rotate the unit z-axis by the quat and expect it mostly
        # horizontal (|z| small) for a lying pose.
        import trimesh.transformations as tf
        w, x, y, z = poses[0]["quat"]
        R = tf.quaternion_matrix([w, x, y, z])[:3, :3]
        long_axis_world = R @ np.array([0.0, 0.0, 1.0])
        assert abs(long_axis_world[2]) < 0.5, (
            f"dominant pose keeps column upright: {long_axis_world}"
        )

    def test_quats_normalized_and_capped(self):
        poses = compute_stable_orientations(_tall_box(), max_poses=2)
        assert len(poses) <= 2
        for p in poses:
            assert np.isclose(np.linalg.norm(p["quat"]), 1.0, atol=1e-6)
            assert 0.0 < p["probability"] <= 1.0

    def test_unloadable_mesh_degrades_to_identity(self):
        poses = compute_stable_orientations("/nonexistent/mesh.obj")
        assert poses == [IDENTITY_ORIENTATION]

    def test_cache_hits_per_source(self, tmp_path):
        mesh = tmp_path / "column.obj"
        _tall_box().export(mesh)
        a = compute_stable_orientations(mesh)
        b = compute_stable_orientations(mesh)
        assert a is b  # same identified source, same cached list object


class TestSampleStableOrientation:
    def test_deliberate_picks_most_probable(self):
        poses = [
            {"quat": (0.0, 1.0, 0.0, 0.0), "probability": 0.7},
            {"quat": (1.0, 0.0, 0.0, 0.0), "probability": 0.3},
        ]
        assert sample_stable_orientation(poses, deliberate=True) == (
            0.0, 1.0, 0.0, 0.0,
        )

    def test_weighted_sampling_respects_probabilities(self):
        poses = [
            {"quat": (0.0, 1.0, 0.0, 0.0), "probability": 0.9},
            {"quat": (1.0, 0.0, 0.0, 0.0), "probability": 0.1},
        ]
        rng = np.random.default_rng(0)
        picks = [
            sample_stable_orientation(poses, rng=rng) for _ in range(200)
        ]
        dominant = sum(1 for q in picks if q == (0.0, 1.0, 0.0, 0.0))
        assert dominant > 140  # ~180 expected at p=0.9

    def test_empty_poses_returns_identity(self):
        assert sample_stable_orientation([]) == IDENTITY_ORIENTATION["quat"]


class TestPropProperty:
    def test_explicit_registration_wins(self):
        from roboeval.envs.props.prop import KinematicProp

        class _P:
            _ASSET_DIMENSIONS = {
                "stable_orientations": [
                    {"quat": (0.5, 0.5, 0.5, 0.5), "probability": 1.0},
                ],
            }
            stable_orientations = KinematicProp.stable_orientations

        poses = _P().stable_orientations
        assert poses[0]["quat"] == (0.5, 0.5, 0.5, 0.5)

    def test_box_prop_defaults_to_identity(self):
        from roboeval.envs.props.prop import KinematicProp

        class _Cube:
            _ASSET_DIMENSIONS = {"half_extents": [0.02, 0.02, 0.02]}
            stable_orientations = KinematicProp.stable_orientations

        assert _Cube().stable_orientations == [IDENTITY_ORIENTATION]




def test_cache_distinguishes_equal_topology_and_policy():
    import trimesh
    vertical = trimesh.creation.box(extents=[.02, .02, .2])
    horizontal = trimesh.creation.box(extents=[.2, .02, .02])
    assert str(vertical) == str(horizontal)  # The historical cache collision.
    a = compute_stable_orientations(vertical, max_poses=1)
    b = compute_stable_orientations(horizontal, max_poses=1)
    assert a is not b
    matrix_a = trimesh.transformations.quaternion_matrix(a[0]["quat"])
    matrix_b = trimesh.transformations.quaternion_matrix(b[0]["quat"])
    assert abs(matrix_a[2, 2]) < .1  # Long Z dimension lies horizontally.
    assert abs(matrix_b[2, 0]) < .1  # Long X dimension lies horizontally.
    many = compute_stable_orientations(vertical, max_poses=4)
    assert len(many) > len(a)
    assert compute_stable_orientations(vertical, max_poses=4) is many


def test_cache_tracks_file_content_and_missing_file_appearance(tmp_path):
    import trimesh
    path = tmp_path / "mesh.obj"
    missing = compute_stable_orientations(path)
    assert compute_stable_orientations(path) is not missing
    _tall_box().export(path)
    first = compute_stable_orientations(path)
    assert first != missing
    trimesh.creation.box(extents=[.2, .02, .02]).export(path)
    second = compute_stable_orientations(path)
    assert second is not first
    assert second != first


def _native_body(xml, body_name):
    from types import SimpleNamespace
    from dm_control import mjcf
    model = mjcf.from_path(str(xml)) if hasattr(xml, 'is_file') else mjcf.from_xml_string(xml)
    physics = mjcf.Physics.from_mjcf_model(model)
    element = model.find('body', body_name)
    body = SimpleNamespace(mjcf=element, geoms=[SimpleNamespace(mjcf=g) for g in element.find_all('geom')])
    return physics, body


def test_compiled_native_plate_poses_use_body_frame():
    from types import SimpleNamespace
    from roboeval.envs.props.kitchen_items import Plate
    import trimesh
    xml = Plate._model_path.fget(None)
    raw = compute_stable_orientations(xml.parent / 'assets/plate_01.obj')
    assert all(abs(trimesh.transformations.quaternion_matrix(p['quat'])[2, 2]) < .1 for p in raw)
    physics, body = _native_body(xml, 'plate')
    prop = SimpleNamespace(_mojo=SimpleNamespace(physics=physics), body=body,
                           _ASSET_DIMENSIONS={'mesh_path': '/unframed-mesh-must-not-win.obj'})
    poses = Plate.stable_orientations.fget(prop)
    assert poses[0]['quat'] == (1., 0., 0., 0.)
    assert len(poses) > 1
    assert any(trimesh.transformations.quaternion_matrix(p['quat'])[2, 2] > .999999
               for p in poses[1:])  # The mesh itself proves the frame, without spawn.


def test_compiled_body_analysis_preserves_native_integration_and_transforms():
    import itertools
    import mujoco
    from roboeval.utils.stable_poses import compute_body_stable_orientations
    vertices = ' '.join(str(x) for v in itertools.product((-.1, .1), (-.2, .2), (-.01, .01)) for x in v)
    physics, body = _native_body(f"""<mujoco><compiler angle="degree"/>
      <asset><mesh name="shape" vertex="{vertices}" scale="1 2 3"/></asset>
      <default><default class="rotated"><geom euler="90 0 0"/></default></default>
      <worldbody><body name="root" pos="1 2 3" euler="20 30 40"><freejoint/>
        <body pos=".05 .06 .07" euler="0 0 90">
          <geom type="mesh" mesh="shape" class="rotated" pos=".2 .3 .4"/>
        </body>
      </body></worldbody></mujoco>""", 'root')
    model, data = physics.model.ptr, physics.data.ptr
    data.qpos[0] += .3
    data.qacc_warmstart[:] = np.arange(model.nv) + .25
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    before = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, before, spec)
    xpos, geom_xpos = data.xpos.copy(), data.geom_xpos.copy()
    poses = compute_body_stable_orientations(physics, body)
    assert len(poses) > 1
    after = np.empty_like(before)
    mujoco.mj_getState(model, data, after, spec)
    np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(data.xpos, xpos)
    np.testing.assert_array_equal(data.geom_xpos, geom_xpos)


def test_explicit_body_frame_mesh_fallback_before_compilation(monkeypatch):
    from types import SimpleNamespace
    from roboeval.envs.props.prop import KinematicProp
    import roboeval.utils.stable_poses as stable
    poses = [{"quat": (0., 1., 0., 0.), "probability": 1.}]
    calls = []
    monkeypatch.setattr(stable, "compute_stable_orientations",
                        lambda path: calls.append(path) or poses)
    prop = SimpleNamespace(_ASSET_DIMENSIONS={"mesh_path": "body-frame.obj"})
    assert KinematicProp.stable_orientations.fget(prop) == poses
    assert calls == ["body-frame.obj"]
