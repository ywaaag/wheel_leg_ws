"""Encoder and IMU readback for the B2 receiving-pose terms in Isaac."""

import math

import torch

# B2 10931a07: RLMotion31MapPolicyTargets and application/balance/leg_const.hpp.
HIP_ZERO_RAD = math.radians(90.0 - 47.1033888)
ACTIVE_ZERO_RAD = math.radians(90.0 + 47.1080837)
HIP_M, SHANK_M = 0.21, 0.25
WHEEL_RADIUS_M, HALF_TRACK_M = 0.06, 0.2215


def imu_pitch_roll(orient_xyzw):
    """Same INS mounting and Euler readback as the V4 Stair firmware bridge."""
    x, y, z, w = orient_xyzw.unbind(-1)
    s = math.sqrt(0.5)
    i, j, k, w = (y - z) * s, (w - x) * s, (w + x) * s, -(y + z) * s
    pitch = torch.atan2(2 * (w * i + j * k), 2 * (w.square() + k.square()) - 1)
    roll = -torch.asin((2 * (w * j - i * k)).clamp(-1, 1))
    return pitch, roll


def encoder_pose(q, pitch, roll):
    """Five-link getPhi branch in geometric L/R order, from V4 model-order q."""
    # Feedback q selects channels [0, 1, 3, 4]. B2 maps rear/front signs
    # into hardware order for FK only. It never swaps the Actor channels.
    rh, ra, lh, la = q.unbind(-1)
    phi1 = torch.stack((la, ra), dim=-1) + ACTIVE_ZERO_RAD
    phi4 = torch.stack((lh, -rh), dim=-1) + HIP_ZERO_RAD
    bx, by = HIP_M * phi1.cos(), HIP_M * phi1.sin()
    dx, dy = HIP_M * phi4.cos(), HIP_M * phi4.sin()
    a, b = 2 * SHANK_M * (dx - bx), 2 * SHANK_M * (dy - by)
    # L5 is zero and both shanks have the same length in the pinned C build.
    c = (dx - bx).square() + (dy - by).square()
    phi2 = 2 * torch.atan2(b + (a.square() + b.square() - c.square()).clamp_min(0).sqrt(), a + c)
    cx, cy = bx + SHANK_M * phi2.cos(), by + SHANK_M * phi2.sin()
    swing = math.pi / 2 - torch.atan2(cy, cx) + pitch[..., None]
    roll_m = HALF_TRACK_M * roll.sin()
    height = (
        (cx.square() + cy.square()).sqrt() * swing.cos() * roll[..., None].cos()
        + torch.stack((-roll_m, roll_m), dim=-1)
        + WHEEL_RADIUS_M
    )
    return height, swing


def receive_pose(q, orient_xyzw):
    return encoder_pose(q, *imu_pitch_roll(orient_xyzw))
