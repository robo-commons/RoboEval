"""MuJoCo-to-USD frame exporter.

Converts MuJoCo simulation state into per-frame USD files for downstream
rendering in Blender or other DCC tools.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom


def _sanitize_name(name: str) -> str:
    """Sanitize a name for use as a USD prim path component.

    USD prim names must start with a letter or underscore and contain only
    alphanumeric characters and underscores.
    """
    if not name:
        return "_unnamed"
    # Replace non-alphanumeric chars with underscore
    sanitized = re.sub(r"[^a-zA-Z0-9_]", "_", name)
    # Ensure starts with letter or underscore
    if sanitized[0].isdigit():
        sanitized = "_" + sanitized
    return sanitized


def _mat3_to_quat(mat: np.ndarray) -> Gf.Quatd:
    """Convert a MuJoCo 3x3 rotation matrix (flattened to 9) to a USD quaternion.

    Uses the Shepperd method for robust conversion.

    Args:
        mat: Flattened 3x3 rotation matrix (9 elements) from data.geom_xmat.

    Returns:
        Gf.Quatd with (w, x, y, z) convention used by USD.
    """
    m = mat.reshape(3, 3)
    # Use MuJoCo's built-in conversion
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, mat.flatten())
    # MuJoCo quaternion is [w, x, y, z], same as Gf.Quatd(w, Gf.Vec3d(x, y, z))
    return Gf.Quatd(float(quat[0]), Gf.Vec3d(float(quat[1]), float(quat[2]), float(quat[3])))


def _extract_mesh(model: mujoco.MjModel, geom_id: int) -> tuple[list, list]:
    """Extract vertices and face indices from a MuJoCo mesh geom.

    Args:
        model: MuJoCo model.
        geom_id: Index of the geom (must be mesh type).

    Returns:
        Tuple of (points, face_vertex_counts, face_vertex_indices) where:
        - points: list of Gf.Vec3f vertex positions
        - face_vertex_counts: list of ints (3 for triangles)
        - face_vertex_indices: flat list of vertex indices
    """
    geom = model.geom(geom_id)
    mesh_id = int(geom.dataid[0])
    if mesh_id < 0:
        return [], [], []

    vert_start = int(model.mesh_vertadr[mesh_id])
    vert_count = int(model.mesh_vertnum[mesh_id])
    face_start = int(model.mesh_faceadr[mesh_id])
    face_count = int(model.mesh_facenum[mesh_id])

    points = []
    for v in range(vert_start, vert_start + vert_count):
        vx, vy, vz = model.mesh_vert[v]
        points.append(Gf.Vec3f(float(vx), float(vy), float(vz)))

    face_vertex_counts = []
    face_vertex_indices = []
    for f in range(face_start, face_start + face_count):
        i0, i1, i2 = model.mesh_face[f]
        face_vertex_counts.append(3)
        face_vertex_indices.extend([int(i0), int(i1), int(i2)])

    return points, face_vertex_counts, face_vertex_indices


def export_frame_to_usd(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    output_path: Path,
) -> Path:
    """Export a single MuJoCo simulation frame to a USD file.

    Creates a USD stage containing geometry for each visible geom in the
    MuJoCo scene, with correct transforms, colors, and primitive types.

    Args:
        model: MuJoCo model with geom definitions.
        data: MuJoCo data with current state (positions, orientations).
        output_path: Path to write the .usd file.

    Returns:
        The output_path for chaining.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stage = Usd.Stage.CreateNew(str(output_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    # Track used body paths to avoid duplicate xform definitions
    defined_bodies: set[str] = set()

    for i in range(model.ngeom):
        geom = model.geom(i)
        geom_type = int(geom.type[0])

        # Get names
        geom_name = geom.name if geom.name else f"geom_{i}"
        body_id = int(geom.bodyid[0])
        body = model.body(body_id)
        body_name = body.name if body.name else f"body_{body_id}"

        geom_name = _sanitize_name(geom_name)
        body_name = _sanitize_name(body_name)

        body_path = f"/World/{body_name}"
        geom_path = f"{body_path}/{geom_name}"

        # Get transform from simulation data
        pos = data.geom_xpos[i]
        xmat = data.geom_xmat[i]
        rgba = model.geom_rgba[i]

        # Create geom prim based on type
        if geom_type == int(mujoco.mjtGeom.mjGEOM_PLANE):
            # Map plane to a large quad mesh
            half_size = 10.0  # 20x20m quad
            mesh = UsdGeom.Mesh.Define(stage, geom_path)
            mesh.GetPointsAttr().Set([
                Gf.Vec3f(-half_size, -half_size, 0),
                Gf.Vec3f(half_size, -half_size, 0),
                Gf.Vec3f(half_size, half_size, 0),
                Gf.Vec3f(-half_size, half_size, 0),
            ])
            mesh.GetFaceVertexCountsAttr().Set([4])
            mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])
            prim = mesh

        elif geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
            cube = UsdGeom.Cube.Define(stage, geom_path)
            cube.GetSizeAttr().Set(2.0)  # Unit cube, scaled by xform
            # Apply scale for box half-extents
            xformable = UsdGeom.Xformable(cube.GetPrim())
            xformable.AddScaleOp().Set(
                Gf.Vec3f(float(geom.size[0]), float(geom.size[1]), float(geom.size[2]))
            )
            prim = cube

        elif geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            sphere = UsdGeom.Sphere.Define(stage, geom_path)
            sphere.GetRadiusAttr().Set(float(geom.size[0]))
            prim = sphere

        elif geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            cyl = UsdGeom.Cylinder.Define(stage, geom_path)
            cyl.GetRadiusAttr().Set(float(geom.size[0]))
            cyl.GetHeightAttr().Set(float(geom.size[1]) * 2.0)
            prim = cyl

        elif geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            cap = UsdGeom.Capsule.Define(stage, geom_path)
            cap.GetRadiusAttr().Set(float(geom.size[0]))
            cap.GetHeightAttr().Set(float(geom.size[1]) * 2.0)
            prim = cap

        elif geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
            points, fvc, fvi = _extract_mesh(model, i)
            if not points:
                continue
            mesh = UsdGeom.Mesh.Define(stage, geom_path)
            mesh.GetPointsAttr().Set(points)
            mesh.GetFaceVertexCountsAttr().Set(fvc)
            mesh.GetFaceVertexIndicesAttr().Set(fvi)
            prim = mesh

        else:
            # Unsupported geom type -- skip
            continue

        # Set transform on the geom prim itself
        xformable = UsdGeom.Xformable(prim.GetPrim())
        xformable.AddTranslateOp(opSuffix="pos").Set(
            Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2]))
        )
        quat = _mat3_to_quat(xmat)
        xformable.AddOrientOp(
            precision=UsdGeom.XformOp.PrecisionDouble, opSuffix="rot"
        ).Set(quat)

        # Set color
        gprim = UsdGeom.Gprim(prim.GetPrim())
        gprim.GetDisplayColorAttr().Set([Gf.Vec3f(float(rgba[0]), float(rgba[1]), float(rgba[2]))])
        if float(rgba[3]) < 1.0:
            gprim.GetDisplayOpacityAttr().Set([float(rgba[3])])

    stage.GetRootLayer().Save()
    return output_path


def export_trajectory_to_usd(
    demo_path: Path,
    output_dir: Path,
    frequency: int = 30,
) -> list[Path]:
    """Export an entire MuJoCo demo trajectory to sequentially numbered USD frames.

    Loads a demo from safetensors, replays it through the environment, and
    exports each simulation step as a separate USD file.

    Args:
        demo_path: Path to a .safetensors demo file.
        output_dir: Directory to write frame_NNNN.usd files.
        frequency: Control frequency for demo decimation.

    Returns:
        List of paths to the generated USD frame files.
    """
    demo_path = Path(demo_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    demo, env = _load_and_prepare_demo(demo_path, frequency)
    env.reset(seed=int(demo.seed))

    frame_paths: list[Path] = []
    for i, timestep in enumerate(demo.timesteps):
        env.step(timestep.executed_action)
        frame_path = output_dir / f"frame_{i:04d}.usd"
        export_frame_to_usd(env.mojo.model, env.mojo.data, frame_path)
        frame_paths.append(frame_path)

    env.close()
    return frame_paths


def _load_and_prepare_demo(demo_path: Path, frequency: int):
    """Load and decimate a demo. Separated for testability."""
    from roboeval.demonstrations.demo import Demo
    from roboeval.demonstrations.demo_converter import DemoConverter
    from roboeval.utils.observation_config import ObservationConfig

    demo = Demo.from_safetensors(demo_path)
    # Create env without cameras — we only need physics state for USD export
    meta = demo.metadata
    env = meta.env_cls(
        action_mode=meta.get_action_mode(),
        observation_config=ObservationConfig(cameras=[], proprioception=True),
        render_mode=None,
        control_frequency=frequency,
        robot_cls=meta.robot_cls,
    )
    demo = DemoConverter.decimate(demo, frequency, robot=env.robot)
    return demo, env


def main():
    """CLI entry point for USD trajectory export."""
    import click

    @click.command()
    @click.argument("demo_path", type=click.Path(exists=True))
    @click.option("--output-dir", "-o", type=click.Path(), default="./usd_frames",
                  help="Output directory for USD frame files.")
    @click.option("--frequency", "-f", type=int, default=30,
                  help="Control frequency for demo decimation.")
    def export_cli(demo_path: str, output_dir: str, frequency: int):
        """Export a MuJoCo demo trajectory to per-frame USD files."""
        paths = export_trajectory_to_usd(Path(demo_path), Path(output_dir), frequency)
        click.echo(f"Exported {len(paths)} frames to {output_dir}")

    export_cli()


if __name__ == "__main__":
    main()
