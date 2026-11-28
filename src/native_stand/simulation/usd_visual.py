"""Original USD rigid visual mesh extraction shared by live playback and recording."""

import numpy as np


def mesh_data(asset, body_names):
    try:
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    except ImportError as exc:
        raise ValueError("Install the video extra to read the original USD") from exc
    stage = Usd.Stage.Open(asset)
    if not stage or UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
        raise ValueError("Expected an original meter-scale USD")
    by_name = {name: i for i, name in enumerate(body_names)}
    cache = UsdGeom.XformCache()

    def color(prim, default):
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        if material:
            shader = UsdShade.Shader(material.GetPrim().GetChild("PreviewSurface"))
            if shader:
                value = shader.GetInput("diffuseColor").Get()
                if value is not None:
                    return np.asarray(value, dtype=float)
        return default

    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputePurpose() == UsdGeom.Tokens.guide or (
            imageable.ComputeVisibility() == UsdGeom.Tokens.invisible
        ):
            continue
        body = prim.GetParent()
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        if not body:
            continue
        name = body.GetName()
        if name not in by_name:
            raise ValueError("Missing recorded USD visual link: " + name)
        mesh = UsdGeom.Mesh(prim)
        if any(n != 3 for n in mesh.GetFaceVertexCountsAttr().Get()):
            raise ValueError("Recorded USD visuals must use triangulated rigid meshes")
        ids = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.intp)
        matrix = np.asarray(
            cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(body).GetInverse()
        )
        vertices = np.asarray(mesh.GetPointsAttr().Get())[ids] @ matrix[:3, :3] + matrix[3, :3]
        raw_normals = mesh.GetNormalsAttr().Get()
        if (
            mesh.GetNormalsInterpolation() == UsdGeom.Tokens.vertex
            and raw_normals is not None
            and len(raw_normals)
        ):
            normals = np.asarray(raw_normals)[ids] @ np.linalg.inv(matrix[:3, :3]).T
        else:
            face = vertices.reshape(-1, 3, 3)
            normals = np.repeat(
                np.cross(face[:, 1] - face[:, 0], face[:, 2] - face[:, 0]), 3, axis=0
            )
        default = np.array([0.16, 0.22, 0.29])
        fill = color(prim, default)
        colors = np.broadcast_to(fill, vertices.shape).copy().reshape(-1, 3, 3)
        for subset in UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets():
            colors[np.asarray(subset.GetIndicesAttr().Get(), dtype=np.intp)] = color(
                subset.GetPrim(), fill
            )
        yield by_name[name], vertices, normals, colors.reshape(-1, 3)
