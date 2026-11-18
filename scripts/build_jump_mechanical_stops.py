"""Author a derived Jump USD and matching geometry without editing source assets."""

import argparse
import copy
import math
from pathlib import Path

from native_stand.artifacts.io import file_sha256, read_json, write_json_new
from native_stand.simulation.jump_mechanical_stops import LEG_RESERVE_M, VERSION, derive_limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", required=True, type=Path)
    parser.add_argument("--description", required=True, type=Path)
    parser.add_argument("--springs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    from pxr import Usd, UsdGeom, UsdPhysics

    source = args.asset.resolve()
    description = read_json(args.description)
    original_sha = file_sha256(source)
    if description["asset"]["sha256"] != original_sha:
        raise ValueError("Geometry does not describe the input USD")
    stops, witness = derive_limits(description, read_json(args.springs))
    stage = Usd.Stage.Open(str(source))
    if not stage or UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
        raise ValueError("Expected authored USD in metres")
    by_name = {
        p.GetName(): UsdPhysics.RevoluteJoint(p)
        for p in stage.Traverse()
        if p.IsA(UsdPhysics.RevoluteJoint) and p.GetName() in stops
    }
    if set(by_name) != set(stops):
        raise ValueError("USD knee joint identity")
    # All opinions are written to the session layer and exported to a new USD.
    stage.SetEditTarget(stage.GetSessionLayer())
    for name, joint in by_name.items():
        attrs = joint.GetLowerLimitAttr(), joint.GetUpperLimitAttr()
        before = tuple(math.radians(a.Get()) for a in attrs)
        if any(
            abs(x - y) > 1e-6
            for x, y in zip(before, witness[name]["original_limits_rad"], strict=True)
        ):
            raise ValueError("Geometry and USD knee bounds differ: " + name)
        for attr, q in zip(attrs, stops[name], strict=True):
            if not attr.Set(math.degrees(q)):
                raise RuntimeError("Cannot author USD knee limit")
        stops[name] = [math.radians(a.Get()) for a in attrs]
    args.output.mkdir(parents=True, exist_ok=False)
    asset = args.output / "rmuc_jump_bilateral_knee_stops.usdc"
    if not stage.Export(str(asset)) or file_sha256(source) != original_sha:
        raise RuntimeError("USD export or read-only source validation failed")
    derived = copy.deepcopy(description)
    derived["asset"] = {
        **derived["asset"],
        "path": str(asset.resolve()),
        "sha256": file_sha256(asset),
    }
    for joint in derived["joints"]:
        if joint["name"] in stops:
            joint["limits_rad"] = stops[joint["name"]]
    geometry = args.output / "geometry_description.json"
    write_json_new(geometry, derived)
    write_json_new(
        args.output / "mechanical_stops.json",
        dict(
            version=VERSION,
            original_asset_sha256=original_sha,
            asset_sha256=derived["asset"]["sha256"],
            description_sha256=file_sha256(geometry),
            spring_geometry_sha256=file_sha256(args.springs),
            joint_limits_rad=stops,
            leg_reserve_m=LEG_RESERVE_M,
        ),
    )
    write_json_new(args.output / "geometry_witness.json", witness)


if __name__ == "__main__":
    main()
