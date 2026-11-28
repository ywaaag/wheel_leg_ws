"""Render-only original USD meshes; collision geometry and inertials stay authoritative."""

import xml.etree.ElementTree as ET

import numpy as np

from native_stand.artifacts.io import file_sha256

from .usd_visual import mesh_data


def author_visuals(xml, bodies, reference):
    if file_sha256(reference["path"]) != reference["sha256"]:
        raise ValueError("Robot visual USD SHA differs")
    asset = xml.find("asset")
    if asset is None:
        asset = ET.SubElement(xml, "asset")
    names = list(bodies)
    count = 0
    for index, (body, vertices, _normals, colors) in enumerate(mesh_data(reference["path"], names)):
        # Deduplicate without changing original triangles or rigid-body transforms.
        points, inverse = np.unique(np.asarray(vertices), axis=0, return_inverse=True)
        if len(points) < 4:
            continue
        name = f"robot_visual_{index}"
        ET.SubElement(
            asset,
            "mesh",
            name=name,
            vertex=" ".join(format(float(v), ".9g") for v in points.ravel()),
            face=" ".join(str(int(v)) for v in inverse),
        )
        rgba = [*np.asarray(colors).mean(axis=0).clip(0, 1), 1.0]
        ET.SubElement(
            bodies[names[body]],
            "geom",
            name=name,
            type="mesh",
            mesh=name,
            contype="0",
            conaffinity="0",
            group="2",
            density="0",
            rgba=" ".join(str(float(x)) for x in rgba),
        )
        count += 1
    if not count:
        raise ValueError("Bound USD has no visible rigid meshes")
    for geom in xml.findall(".//geom"):
        if (geom.get("name") or "").startswith("shape_"):
            geom.set("group", "3")
