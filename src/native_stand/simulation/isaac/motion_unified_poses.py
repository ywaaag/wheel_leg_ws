"""Offline v3 reset solve against the exact V4 robot geometry."""

import numpy as np

from native_stand.tasks.motion import unified_level as u

from .motion_relay_poses import ACTIVE, SIDES, WHEELS, _wheel_residual

RECEIVE_BANK = "motion_closed_chain_receive_bank_v2"
DROP_BANK = "motion_closed_chain_drop_bank_v1"
SIGNS = ((-1, -1, -1), (-1, 1, 1), (1, -1, 1), (1, 1, -1))


def _pose_evidence(asset, names, joints, q, orient, world, height, angular, *, moving):
    error = np.linalg.norm(asset.residual(q).reshape(-1, 3), axis=-1).max()
    gaps = {}
    for shape in asset.support(q, world):
        name, value = shape["body"], height + shape["lowest_z_root"]
        gaps[name] = min(gaps.get(name, value), value)
    if (
        error > 1e-4
        or min(gaps.values()) < -1e-5
        or gaps["robot"] < 0.02
        or any(not joints[n]["limits"][0] <= q[n] <= joints[n]["limits"][1] for n in names)
    ):
        raise ValueError("V3 seed does not satisfy closure, ground/chassis gap and joint bounds")
    step = 1e-4
    change = np.array([0.28, 0.34, -0.28, 0.34]) * moving
    plus, _ = asset.solve({n: q[n] + step * d for n, d in zip(ACTIVE, change, strict=True)}, q)
    minus, _ = asset.solve({n: q[n] - step * d for n, d in zip(ACTIVE, change, strict=True)}, q)
    bodies = asset.forward(q)
    gains = []
    for name in WHEELS:
        j = joints[name]
        axle = (world @ bodies[j["a"]] @ j["ta"])[:3, j["axis"]]
        shape = next(s for s in asset.colliders if s["body"] == j["b"])
        per_radian = np.cross(axle, (0, 0, -float(shape["radius"])))[1]
        if abs(per_radian) < 0.8 * float(shape["radius"]):
            raise ValueError("V3 wheel axle is outside its release envelope")
        gains.append(-1 / per_radian)
    return dict(
        height_m=height,
        quaternion=orient.as_quat().tolist(),
        q=[q[n] for n in names],
        dq=[(plus[n] - minus[n]) / (2 * step) for n in names],
        wheel_gain=gains,
        angular_w=list(angular),
        wheel_gaps_m=[gaps[f"{side}_wheel"] for side in SIDES],
        min_gap_m=float(min(gaps.values())),
        chassis_gap_m=float(gaps["robot"]),
        closure_m=float(error),
    )


def _orientation(nominal, roll, pitch):
    from scipy.spatial.transform import Rotation

    rot = Rotation.from_euler("xy", [pitch, roll]) * nominal
    matrix = np.eye(4)
    matrix[:3, :3] = rot.as_matrix()
    return rot, matrix


def _receive(asset, names, joints, seeds, nominal, level, height, signs):
    from scipy.optimize import root

    roll, pitch, offset, omega, vz, *_ = level
    sr, sp, sx = signs

    # Highest legal amplitude is refined separately for each correlated pose.
    def fit(scale):
        rot, world = _orientation(nominal, sr * roll * scale, sp * pitch * scale)
        q = dict(seeds)
        forwards = []
        for i, side in enumerate(SIDES):
            hip, active = ACTIVE[2 * i : 2 * i + 2]
            body = f"{side}_wheel"
            shape = next(x for x in asset.colliders if x["body"] == body)
            # Offsets are signed; reversing the initial velocity never changes their sign convention.
            forward = sx * offset * (1 if i == 0 else 0.5) * scale
            bottom = -height + (0.0003 if sr == (1 - 2 * i) else 0.0018)
            solved = root(
                _wheel_residual,
                [q[hip] + (0.40 if i == 0 else -0.40), q[active] + 0.5],
                args=(asset, q, hip, active, body, shape, world, forward, bottom),
            )
            if max(abs(x) for x in solved.fun) > 5e-5:
                raise ValueError("No legal receive wheel projection at this tilt")
            q, _ = asset.solve({hip: solved.x[0], active: solved.x[1]}, q)
            forwards.append(forward)
        return {
            **_pose_evidence(
                asset,
                names,
                joints,
                q,
                rot,
                world,
                height + 0.001,
                (sp * omega * 0.8, -sr * omega * 0.6, 0.0),
                moving=sx,
            ),
            "nominal_height_m": height,
            "roll_rad": sr * roll * scale,
            "pitch_rad": sp * pitch * scale,
            "geometry_envelope_fraction": scale,
            "forward_offsets_m": forwards,
            "vertical_mps": sx * vz,
        }

    try:
        return fit(1.0)
    except ValueError:
        row = fit(0.0)
        low, high = 0.0, 1.0
        for _ in range(8):
            mid = (low + high) / 2
            try:
                row = fit(mid)
            except ValueError:
                high = mid
            else:
                low = mid
        return row


def _drop_neutral(asset, seeds, hip_points, length):
    """The release leg length is actual hip-anchor to wheel axle, not root height."""
    from scipy.optimize import root

    q = dict(seeds)
    for i, side in enumerate(SIDES):
        hip, active = ACTIVE[2 * i : 2 * i + 2]
        body = f"{side}_wheel"

        def residual(x, *, _hip=hip, _active=active, _q=q, _body=body, _i=i):
            solved, _ = asset.solve({_hip: x[0], _active: x[1]}, _q)
            center = asset.forward(solved)[_body][:3, 3]
            delta = center - hip_points[_i]
            return (center[2], np.linalg.norm(delta) - length)

        # Bind the per-leg closure and try one solution on the genuine knee branch.
        solution = root(residual, [q[hip] + (0.18 if i == 0 else -0.18), q[active] + 0.25])
        if max(abs(x) for x in solution.fun) > 1e-5:
            raise ValueError(f"Cannot solve the nominal drop leg length {length:g}")
        q, _ = asset.solve({hip: solution.x[0], active: solution.x[1]}, q)
    return q


def build_banks(asset_path, asset_sha, normal_pose, hip_points):
    from scipy.spatial.transform import Rotation

    from native_stand.recovery.asset_poses import AssetPoses

    asset = AssetPoses(asset_path)
    seeds = normal_pose["joint_pos"]
    names = tuple(seeds)
    joints = {j["name"]: j for j in asset.joints}
    if set(joints) != set(names):
        raise ValueError("V3 pose layout disagrees with the source USD")
    nominal = Rotation.from_quat(normal_pose["root_quaternion_xyzw"])
    hip_points = np.asarray(hip_points)
    if hip_points.shape != (2, 3):
        raise ValueError("The authored hip anchors must match Motion's physical length measurement")
    receive = [
        [
            _receive(asset, names, joints, seeds, nominal, level, h, signs)
            for h in u.RECEIVE_HEIGHTS
            for signs in SIGNS
        ]
        for level in u.RECEIVE_LEVELS
    ]
    neutral = {length: _drop_neutral(asset, seeds, hip_points, length) for length in u.DROP_LENGTHS}
    drops = []
    for _, _, roll, pitch, omega in u.DROP_LEVELS:
        group = []
        for length, q in neutral.items():
            bodies = asset.forward(q)
            actual_length = [
                float(np.linalg.norm(bodies[f"{side}_wheel"][:3, 3] - hip_points[i]))
                for i, side in enumerate(SIDES)
            ]
            if max(abs(v - length) for v in actual_length) > 1e-5:
                raise ValueError("Declared drop length is not the solved leg length")
            for sr, sp, _ in ((0, 0, 0), *SIGNS):
                rot, world = _orientation(nominal, sr * roll, sp * pitch)
                bottom = min(
                    r["lowest_z_root"]
                    for r in asset.support(q, world)
                    if r["body"] in ("left_wheel", "right_wheel")
                )
                row = _pose_evidence(
                    asset,
                    names,
                    joints,
                    q,
                    rot,
                    world,
                    -bottom,
                    (sp * 0.8 * omega, -sr * 0.6 * omega, 0.0),
                    moving=0,
                )
                group.append(
                    {
                        **row,
                        "roll_rad": sr * roll,
                        "pitch_rad": sp * pitch,
                        "hip_to_wheel_lengths_m": actual_length,
                        "nominal_leg_length_m": length,
                    }
                )
        drops.append(group)
    common = dict(asset_sha256=asset_sha, joint_names=list(names))
    return (
        dict(**common, version=RECEIVE_BANK, levels=receive),
        dict(**common, version=DROP_BANK, levels=drops),
    )


def build_m09_bank(asset_path, asset_sha, drop_bank):
    """Keep the closed linkage and recompute the actual main-wheel release plane for each tilt."""
    from scipy.spatial.transform import Rotation

    from native_stand.recovery.asset_poses import AssetPoses
    from native_stand.tasks.motion.drop_receive import ATTITUDES, POSE_VERSION

    if drop_bank["asset_sha256"] != asset_sha:
        raise ValueError("M09 seed bank USD identity differs")
    asset = AssetPoses(asset_path)
    names = drop_bank["joint_names"]
    joints = {j["name"]: j for j in asset.joints}
    seed = drop_bank["levels"][0][5]  # upright, 0.275 m solved hip-wheel length
    q = dict(zip(names, seed["q"], strict=True))
    nominal = Rotation.from_quat(seed["quaternion"])
    levels = []
    for pitch, roll in ATTITUDES:
        rot, world = _orientation(nominal, np.deg2rad(roll), np.deg2rad(pitch))
        bottom = min(
            row["lowest_z_root"]
            for row in asset.support(q, world)
            if row["body"] in ("left_wheel", "right_wheel")
        )
        levels.append(
            {
                **_pose_evidence(asset, names, joints, q, rot, world, -bottom, (0, 0, 0), moving=0),
                "pitch_roll_deg": [pitch, roll],
            }
        )
    return dict(version=POSE_VERSION, asset_sha256=asset_sha, joint_names=names, levels=[levels])
