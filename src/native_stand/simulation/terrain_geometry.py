"""Vertical primitive support points for terrain-clearance diagnostics.

The ground must be queried at the support point's XY, never at the body origin.
This is a vertical-clearance proxy, not a replacement for solver collision tests.
Quaternion operations come from the running SDK, so its convention is preserved.
"""

import torch


def primitive_bounds(helper, positions, quaternions, quat_inverse, quat_apply):
    """Exact world-axis projection bounds of the authored primitive colliders."""
    q = quaternions[:, helper.ids]
    axes = torch.eye(3, device=q.device, dtype=q.dtype)
    extents = []
    for axis in axes:
        local = quat_inverse(q, axis.expand(*q.shape[:-1], 3))
        normal = torch.einsum("nsi,sij->nsj", local, helper.rotation)
        axial = (
            normal.gather(-1, helper.axis[None, :, None].expand(len(q), -1, 1)).squeeze(-1).abs()
        )
        radial = normal.masked_fill(
            torch.nn.functional.one_hot(helper.axis, 3).bool()[None], 0
        ).norm(dim=-1)
        extents.append(
            torch.where(
                helper.kind == 0,
                normal.abs().sum(-1) * helper.size,
                torch.where(
                    helper.kind == 1,
                    normal.norm(dim=-1) * helper.radius,
                    axial * helper.height
                    + torch.where(helper.kind == 2, normal.norm(dim=-1), radial) * helper.radius,
                ),
            )
        )
    center = positions[:, helper.ids] + quat_apply(q, helper.translation.expand(len(q), -1, -1))
    extent = torch.stack(extents, -1)
    return center - extent, center + extent


def primitive_box_gaps(helper, positions, quaternions, lower, upper, quat_inverse, quat_apply):
    """Conservative separation, with a corner axis to avoid false wheel edge faults.

    Axis projections alone treat a tangent wheel at a step corner as penetrating
    its AABB. The center-to-nearest-box axis is exact for that circular section.
    Remaining conservative cases are identified as a proxy, never a collision certificate.
    """
    low, high = primitive_bounds(helper, positions, quaternions, quat_inverse, quat_apply)
    center = (low + high) / 2
    box_low, box_high = lower[:, None], upper[:, None]
    axes = torch.maximum(box_low - high, low - box_high).amax(-1)
    nearest = torch.maximum(box_low, torch.minimum(center, box_high))
    direction = center - nearest
    distance = direction.norm(dim=-1)
    normal = direction / distance.clamp_min(1e-12)[..., None]
    local = quat_inverse(quaternions[:, helper.ids], normal)
    normal = torch.einsum("nsi,sij->nsj", local, helper.rotation)
    axial = (
        normal.gather(-1, helper.axis[None, :, None].expand(len(center), -1, 1)).squeeze(-1).abs()
    )
    radial = normal.masked_fill(torch.nn.functional.one_hot(helper.axis, 3).bool()[None], 0).norm(
        dim=-1
    )
    extent = torch.where(
        helper.kind == 0,
        normal.abs().sum(-1) * helper.size,
        torch.where(
            helper.kind == 1,
            normal.norm(dim=-1) * helper.radius,
            axial * helper.height
            + torch.where(helper.kind == 2, normal.norm(dim=-1), radial) * helper.radius,
        ),
    )
    corner = distance - extent
    return torch.where(distance > 1e-8, torch.maximum(axes, corner), axes)


def vertical_support_points(helper, positions, quaternions, quat_inverse, quat_apply):
    q = quaternions[:, helper.ids]
    up = q.new_tensor([0.0, 0.0, 1.0]).expand(*q.shape[:-1], 3)
    body_up = quat_inverse(q, up)
    normal = torch.einsum("nsi,sij->nsj", body_up, helper.rotation)
    axis_mask = torch.nn.functional.one_hot(helper.axis, 3).bool()[None]
    unit = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    radial = normal.masked_fill(axis_mask, 0.0)
    radial = radial / radial.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    axial = -torch.sign(normal) * axis_mask * helper.height[None, :, None]
    cube = -torch.sign(normal) * helper.size[None, :, None]
    sphere = -unit * helper.radius[None, :, None]
    capsule = sphere + axial
    cylinder = -radial * helper.radius[None, :, None] + axial
    kind = helper.kind[None, :, None]
    local = torch.where(
        kind == 0, cube, torch.where(kind == 1, sphere, torch.where(kind == 2, capsule, cylinder))
    )
    body_point = helper.translation + torch.einsum("sij,nsj->nsi", helper.rotation, local)
    return positions[:, helper.ids] + quat_apply(q, body_point)
