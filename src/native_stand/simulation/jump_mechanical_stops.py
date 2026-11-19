"""Derive the two passive knee stops from the frozen Jump linkage."""

import math

import numpy as np
from scipy.optimize import brentq

from native_stand.artifacts.io import read_json
from native_stand.tasks.jump.geometry import SIDES, ClosedChain, points

VERSION = "jump_bilateral_knee_stops_v1"
# Small inboard reserve for discrete solver motion; the firmware guard stays fixed.
LEG_RANGE_M = (0.126, 0.373)
LEG_RESERVE_M = 0.002
KNEES = tuple(f"{side}_knee_pitch" for side in SIDES)


def contact_mask(measured):
    """Pack explicit contact/clear evidence into the ABI4 support_mask."""
    contact = measured["contact"]
    clear = ~contact & (measured["clearance"] > 0.002)
    c, a = contact.int(), clear.int()
    return 0x103 | (c[:, 0] << 2) | (c[:, 1] << 3) | (a[:, 0] << 4) | (a[:, 1] << 5)


def _harmonic(measure):
    zero, half, pi = [measure(q) ** 2 for q in (0, math.pi / 2, math.pi)]
    mean = (zero + pi) / 2
    cosine, sine = zero - mean, half - mean

    def curve(q):
        return mean + cosine * math.cos(q) + sine * math.sin(q)

    for q in (-0.5, 0.87, 1.85):
        if not math.isclose(curve(q), measure(q) ** 2, rel_tol=0, abs_tol=1e-13):
            raise ValueError("Jump length is not a one-hinge distance")
    return curve, math.atan2(sine, cosine)


def _interval(bounds, measures):
    """Select the connected safe interval containing the nominal knee zero."""
    lo, hi = bounds
    cuts = {lo, hi}
    for (curve, peak), (minimum, maximum) in measures:
        extrema = [peak + k * math.pi for k in range(-3, 4)]
        segments = [lo, *(x for x in extrema if lo < x < hi), hi]
        for target in (minimum**2, maximum**2):
            for a, b in zip(segments[:-1], segments[1:], strict=True):
                if (curve(a) - target) * (curve(b) - target) < 0:
                    cuts.add(brentq(lambda q, curve=curve, target=target: curve(q) - target, a, b))
    cuts = sorted(cuts)
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        if a < 0 < b and all(
            low**2 <= curve((a + b) / 2) <= high**2 for (curve, _), (low, high) in measures
        ):
            return a, b
    raise ValueError("No nominal Jump knee interval inside both hardware and firmware ranges")


def derive_limits(description, spring_geometry):
    springs = spring_geometry["springs"]
    hardware = spring_geometry["hardware"]
    stroke = hardware["compressed_center_distance_m"], hardware["extended_center_distance_m"]
    if stroke != (0.155, 0.215) or tuple(s["side"] for s in springs) != SIDES:
        raise ValueError("Expected measured bilateral gas spring geometry")
    chain = ClosedChain(description, springs)
    limits, witness = {}, {}
    leg_range = LEG_RANGE_M[0] + LEG_RESERVE_M, LEG_RANGE_M[1] - LEG_RESERVE_M
    for index, (side, knee, spring) in enumerate(zip(SIDES, KNEES, springs, strict=True)):
        hip, wheel = (chain.by_name[f"{side}_{suffix}"] for suffix in ("hip_pitch", "wheel_spin"))
        k = chain.by_name[knee]
        if (
            (hip["parent"], hip["child"], k["parent"], k["child"], wheel["parent"], wheel["child"])
            != (
                "robot",
                f"{side}_upper_leg",
                f"{side}_upper_leg",
                f"{side}_lower_leg",
                f"{side}_lower_leg",
                f"{side}_wheel",
            )
            or {a["body"].split("/")[-1] for a in spring["anchors"]} != {k["parent"], k["child"]}
            or any(j["axis"] != 0 for j in (hip, k, wheel))
            or not all(
                np.allclose(np.abs(np.asarray(j[name])[:3, 0]), [1, 0, 0], rtol=0, atol=1e-7)
                for j in (hip, k, wheel)
                for name in ("frame0", "inverse_frame1")
            )
            or not np.allclose(np.asarray(wheel["inverse_frame1"])[1:3, 3], 0, atol=1e-9)
        ):
            raise ValueError("Knee stops require the frozen planar hip–knee–wheel chain")

        def leg(q, knee=knee, index=index):
            return float(chain.leg_lengths({knee: q})[index])

        def anchor_distance(q, knee=knee, spring=spring):
            poses = chain.forward({knee: q})
            a, b = [
                points(poses[end["body"].split("/")[-1]], end["local_m"])
                for end in spring["anchors"]
            ]
            return float(np.linalg.norm(a - b))

        bounds = _interval(
            k["limits_rad"], ((_harmonic(leg), leg_range), (_harmonic(anchor_distance), stroke))
        )
        limits[knee] = list(bounds)
        witness[knee] = dict(
            original_limits_rad=k["limits_rad"],
            leg_length_at_limits_m=[leg(q) for q in bounds],
            spring_length_at_limits_m=[anchor_distance(q) for q in bounds],
        )
    return limits, witness


def stop_record(assets):
    record = assets.get("jump_mechanical_stops")
    if record is None:
        return None
    if record.get("version") != VERSION or set(record.get("joint_limits_rad", {})) != set(KNEES):
        raise ValueError("Explicit bilateral Jump knee stop contract required")
    for name, bounds in record["joint_limits_rad"].items():
        if len(bounds) != 2 or not -2.5 < bounds[0] < 0 < bounds[1] < 2.5:
            raise ValueError("Invalid knee solver bounds: " + name)
    if record.get("leg_reserve_m") != LEG_RESERVE_M:
        raise ValueError("Jump knee stop clearance reserve")
    for name in ("asset", "description", "spring_geometry"):
        if record.get(name + "_sha256") != assets["jump_bindings"][name]["sha256"]:
            raise ValueError("Jump knee stop asset binding differs: " + name)
    return record


def verify_geometry(assets):
    record = stop_record(assets)
    if record is None:
        return
    refs = assets["jump_bindings"]
    description = read_json(refs["description"]["path"])
    if description["asset"]["sha256"] != record["asset_sha256"]:
        raise ValueError("Derived Jump geometry does not identify the solver asset")
    derived, _ = derive_limits(description, read_json(refs["spring_geometry"]["path"]))
    for name, limits in derived.items():
        if not np.allclose(limits, record["joint_limits_rad"][name], rtol=0, atol=1e-6):
            raise ValueError("Authored knee limits leave the verified mechanical envelope")
