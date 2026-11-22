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


def _projection_radius(helper, normal):
    axial = (
        normal.gather(-1, helper.axis[None, :, None].expand(len(normal), -1, 1)).squeeze(-1).abs()
    )
    radial = normal.masked_fill(torch.nn.functional.one_hot(helper.axis, 3).bool()[None], 0).norm(
        dim=-1
    )
    return torch.where(
        helper.kind == 0,
        normal.abs().sum(-1) * helper.size,
        torch.where(
            helper.kind == 1,
            normal.norm(dim=-1) * helper.radius,
            axial * helper.height
            + torch.where(helper.kind == 2, normal.norm(dim=-1), radial) * helper.radius,
        ),
    )


def _closest_segment_box_point(start, end, lower, upper):
    """Minimize squared segment/AABB distance on its at most seven quadratic pieces.

    Each coordinate changes its active face only at a box-plane crossing. Include
    both endpoints, then minimize on every interval. Fixed-shape tensor operations
    keep this on the caller's device; no iterative solver or host readback.
    """
    delta = end - start
    divisor = torch.where(delta != 0, delta, 1)
    crossings = torch.cat(((lower - start) / divisor, (upper - start) / divisor), -1)
    times = (
        torch.cat(
            (
                torch.zeros_like(crossings[..., :1]),
                crossings.clamp(0, 1),
                torch.ones_like(crossings[..., :1]),
            ),
            -1,
        )
        .sort(-1)
        .values
    )
    left, right = times[..., :-1], times[..., 1:]
    middle = start[..., None, :] + ((left + right) / 2)[..., None] * delta[..., None, :]
    nearest = torch.maximum(lower[..., None, :], torch.minimum(middle, upper[..., None, :]))
    active_delta = delta[..., None, :] * (
        (middle < lower[..., None, :]) | (middle > upper[..., None, :])
    )
    numerator = (active_delta * (nearest - start[..., None, :])).sum(-1)
    denominator = active_delta.square().sum(-1).clamp_min(torch.finfo(start.dtype).tiny)
    t = torch.maximum(left, torch.minimum(numerator / denominator, right))
    points = start[..., None, :] + t[..., None] * delta[..., None, :]
    distances = (
        (points - torch.maximum(lower[..., None, :], torch.minimum(points, upper[..., None, :])))
        .square()
        .sum(-1)
    )
    best = distances.argmin(-1, keepdim=True)
    return start + t.gather(-1, best) * delta


def _oriented_box_projections(edges, center, size, lower, upper):
    """Extra SAT axes for the transformed box against a world-axis box.

    ``edges`` are the authored unit-box edge vectors, with authored scale.
    Axes come from both face normals and the cross products of both sets of
    edges. The three world face normals are already covered by world bounds.
    """
    world = torch.eye(3, dtype=edges.dtype, device=edges.device)
    local_faces = torch.linalg.cross(edges.roll(1, -2), edges.roll(2, -2), dim=-1)
    edge_axes = torch.linalg.cross(edges[..., None, :], world.view(1, 1, 1, 3, 3), dim=-1).flatten(
        -3, -2
    )
    axes = torch.cat((local_faces, edge_axes), dim=-2)
    norms = axes.norm(dim=-1, keepdim=True)
    directions = axes / norms.clamp_min(1e-12)
    local_radius = torch.einsum("...ij,...kj->...ik", directions, edges).abs().sum(-1)
    local_radius = local_radius * size[:, None]
    box_center = (lower + upper) / 2
    box_radius = (directions.abs() * ((upper - lower) / 2)[..., None, :]).sum(-1)
    projected_offset = ((center - box_center)[..., None, :] * directions).sum(-1).abs()
    return (
        (projected_offset - local_radius - box_radius)
        .masked_fill(norms[..., 0] <= 1e-12, -torch.inf)
        .amax(-1)
    )


def _cylinder_edge_projections(transform, center, radius, half_length, axis, lower, upper):
    """Additional separating directions in the planes normal to the nearest box edges."""
    front, back = center - upper, lower - center
    sides = torch.where(front >= back, 1.0, -1.0)
    distance = torch.maximum(front, back)
    face = transform * sides[..., None]
    axial_mask = torch.nn.functional.one_hot(axis, 3).bool()[None, :, None, :]
    axial = (face * axial_mask).sum(-1)
    radial = face.masked_fill(axial_mask, 0)

    # Each axis uses two neighboring signed face normals: n(t)=(1-t)n0+t*n1.
    # The true support radius is h*abs(axial(t)) + r*norm(radial(t)). On each
    # side of the cap-sign change the unnormalized gap is linear minus a
    # square root of a quadratic. Test its stationary point and the cap kink.
    distance_delta = distance.roll(-1, -1) - distance
    axial_delta = axial.roll(-1, -1) - axial
    radial_next = radial.roll(-1, -2)
    radial_delta = radial_next - radial
    c = radial_delta.square().sum(-1)
    b = (radial * radial_delta).sum(-1)
    determinant = torch.linalg.cross(radial, radial_next).square().sum(-1)
    axial_height = axial_delta * half_length[:, None]
    base_slope = distance_delta / radius[:, None]
    cap_slope = axial_height / radius[:, None]

    def candidate(slope):
        offset = slope * (determinant / (c - slope.square()).clamp_min(1e-12)).sqrt()
        return (-b + offset) / c.clamp_min(1e-12)

    kink = -axial / torch.where(axial_delta.abs() > 1e-12, axial_delta, 1.0)

    def gap(t):
        t = t.clamp(0, 1)
        disk = (radial + t[..., None] * radial_delta).norm(dim=-1)
        caps = (axial + t * axial_delta).abs()
        support = disk * radius[:, None] + caps * half_length[:, None]
        return (distance + t * distance_delta - support) / ((1 - t).square() + t.square()).sqrt()

    regular = torch.maximum(
        gap(candidate(base_slope - cap_slope)), gap(candidate(base_slope + cap_slope))
    )
    return torch.maximum(gap(kink), regular).amax(-1)


def prepare_stair_shape_indices(helper):
    """Collider kinds are static; resolve their indices before CUDA compilation."""
    if not hasattr(helper, "stair_box_indices"):
        helper.stair_box_indices = (helper.kind == 0).nonzero(as_tuple=True)[0]
    if not hasattr(helper, "stair_cylinder_indices"):
        helper.stair_cylinder_indices = (helper.kind == 3).nonzero(as_tuple=True)[0]


def primitive_box_gaps(
    helper, positions, quaternions, lower, upper, quat_inverse, quat_apply, *, bounds=None
):
    """Primitive separation including the finite cylinder's projected edge features.

    A Capsule's center-to-box axis can falsely overlap a step even while its
    entire segment is clear. Its closest segment/box pair supplies a separating
    axis as well. Positive gaps certify separation on the authored primitives;
    remaining negative proxies are not solver contact penetration measurements.
    """
    low, high = (
        primitive_bounds(helper, positions, quaternions, quat_inverse, quat_apply)
        if bounds is None
        else bounds
    )
    center = (low + high) / 2
    box_low, box_high = lower[:, None], upper[:, None]
    axes = torch.maximum(box_low - high, low - box_high).amax(-1)
    q = quaternions[:, helper.ids]

    def separation(point):
        nearest = torch.maximum(box_low, torch.minimum(point, box_high))
        direction = point - nearest
        distance = direction.norm(dim=-1)
        normal = direction / distance.clamp_min(1e-12)[..., None]
        local = torch.einsum("nsi,sij->nsj", quat_inverse(q, normal), helper.rotation)
        # Evaluate actual primitive and box supports, not just point distance.
        extent = _projection_radius(helper, local)
        box_support = torch.where(normal >= 0, box_high, box_low)
        gap = ((center - box_support) * normal).sum(-1) - extent
        return torch.where(distance > 1e-8, gap, axes)

    gap = torch.maximum(axes, separation(center))
    axis = helper.rotation.gather(2, helper.axis[:, None, None].expand(-1, 3, 1)).squeeze(-1)
    half_segment = quat_apply(q, (axis * helper.height[:, None]).expand(len(q), -1, -1))
    closest = _closest_segment_box_point(
        center - half_segment, center + half_segment, box_low, box_high
    )
    gap = torch.where(helper.kind == 2, torch.maximum(gap, separation(closest)), gap)
    prepare_stair_shape_indices(helper)
    cubes = helper.stair_box_indices
    if len(cubes) > 0:
        cube_q = q[:, cubes, None, :].expand(-1, -1, 3, -1)
        body_edges = helper.rotation[cubes].transpose(-1, -2).expand(len(q), -1, -1, -1)
        extra = _oriented_box_projections(
            quat_apply(cube_q, body_edges), center[:, cubes], helper.size[cubes], box_low, box_high
        )
        gap[:, cubes] = torch.maximum(gap[:, cubes], extra)
    cylinders = helper.stair_cylinder_indices
    if len(cylinders) > 0:
        cyl_q = q[:, cylinders, None, :].expand(-1, -1, 3, -1)
        local_columns = helper.rotation[cylinders].transpose(-1, -2).expand(len(q), -1, -1, -1)
        world_transform = quat_apply(cyl_q, local_columns).transpose(-1, -2)
        extra = _cylinder_edge_projections(
            world_transform,
            center[:, cylinders],
            helper.radius[cylinders],
            helper.height[cylinders],
            helper.axis[cylinders],
            box_low,
            box_high,
        )
        gap[:, cylinders] = torch.maximum(gap[:, cylinders], extra)
    return gap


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
