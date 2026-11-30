"""Conservative separation of the real main-wheel cylinders from matrix terrain."""

from __future__ import annotations

import torch

from native_stand.tasks.motion.complete_matrix import FAMILIES

from .motion_matrix_scene import curb_solid, grid


def wheel_cylinders(env):
    from native_stand.students.motion_runtime_reduction import GeometryGaps

    helper = getattr(env, "DR_geometry_support", None)
    if helper is None:
        helper = GeometryGaps(
            env.geometry, env.body_ids, env.device, env.robot.data.body_pos_w.torch.dtype
        )
        env.DR_geometry_support = helper
    wheel = torch.as_tensor(env.wheel_body_ids, device=env.device)
    cols = torch.isin(helper.ids, wheel).nonzero().flatten()
    if len(cols) != 2 or not bool((helper.kind[cols] == 3).all()):
        raise RuntimeError("Motion terrain clearance expects one Cylinder per main wheel")
    axis = (
        helper.rotation[cols].gather(2, helper.axis[cols, None, None].expand(-1, 3, 1)).squeeze(-1)
    )
    return (
        helper.ids[cols],
        axis,
        helper.translation[cols],
        helper.radius[cols],
        helper.height[cols],
    )


def single_side_top(grade):
    """The unsubdivided planes of the collision mesh; subdivision preserves them."""
    x, y, z = grid("single_side", grade, subdivide=False)
    faces = []
    for j in range(len(y) - 1):
        for i in range(len(x) - 1):
            a, b, c, d = (
                (x[ix], y[iy], z[iy][ix])
                for ix, iy in ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1))
            )
            faces.extend(((a, b, c), (b, d, c)))
    faces = torch.tensor(faces)
    normal = torch.linalg.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    normal = normal / normal.norm(dim=-1, keepdim=True)
    return (
        normal,
        (faces[:, 0] * normal).sum(-1),
        faces[..., :2].amin(1),
        faces[..., :2].amax(1),
    )


def clearance_bound(center, axis, radius, half, top, margin):
    """Lower bound on clearance; retain every face whose XY box can meet a wheel.

    An infinite supporting plane can understate separation from its finite
    triangle. Taking the minimum over the superset can only be conservative.
    If a wheel can reach a boundary wall, the top cannot certify it.
    """
    normal, height, lo, hi = top
    radial_xy = (1 - axis[..., :2].square()).clamp_min(0).sqrt()
    reach = axis[..., :2].abs() * half[:, None] + radial_xy * radius[:, None]
    xy = center[..., :2]
    lower, upper = xy - reach - margin, xy + reach + margin
    inside = ((lower >= lo.amin(1)[:, None]) & (upper <= hi.amax(1)[:, None])).all(dim=(1, 2))
    overlaps = ((lower[:, :, None] <= hi[:, None]) & (upper[:, :, None] >= lo[:, None])).all(-1)
    axial = torch.einsum("rwc,rfc->rwf", axis, normal)
    extent = (
        axial.abs() * half[:, None] + (1 - axial.square()).clamp_min(0).sqrt() * radius[:, None]
    )
    gap = torch.einsum("rwc,rfc->rwf", center, normal) - height[:, None] - extent
    worst = gap.masked_fill(~overlaps, torch.inf).amin(dim=(1, 2))
    valid = inside & overlaps.any(-1).all(-1) & torch.isfinite(worst)
    return torch.where(valid, worst, -torch.inf)


def classify_witness(native, before, after, *, continuous, limit, margin):
    adjacent = torch.minimum(before, after)
    verified = (
        torch.isfinite(native) & (native < -limit) & continuous & (adjacent >= -limit + margin)
    )
    # Native readings remain authoritative if the conservative check is inconclusive.
    return torch.where(verified, adjacent, native), verified


def curb_clearance_bound(center, axis, radius, half, lower, upper):
    """Lower bound for a slab and a finite raised solid, including its vertical faces.

    Each candidate is a normalized separating axis using exact cylinder and
    box supports. The extra axis toward the nearest box point resolves a
    round wheel over the edge when its world-axis bounding box still overlaps.
    The unraised slab is conservatively extended as a half-space at z <= 0.
    """
    world_extent = (
        axis.abs() * half[:, None] + (1 - axis.square()).clamp_min(0).sqrt() * radius[:, None]
    )
    from_box = torch.maximum(center - upper, lower - center)
    face_gap = (from_box - world_extent).amax(-1)
    offset = center - center.clamp(min=lower, max=upper)
    distance = offset.norm(dim=-1)
    normal = offset / distance.clamp_min(1e-12)[..., None]
    axial = (normal * axis).sum(-1)
    diagonal = distance - axial.abs() * half - (1 - axial.square()).clamp_min(0).sqrt() * radius
    solid = torch.maximum(face_gap, torch.where(distance > 1e-8, diagonal, -torch.inf))
    floor = center[..., 2] - world_extent[..., 2]
    bound = torch.minimum(floor, solid).amin(-1)
    return torch.where(torch.isfinite(bound), bound, -torch.inf)


class _AdjacentWheelWitness:
    def __init__(self, env, ids, mask, *, margin):
        self.local = mask.nonzero().flatten()
        self.ids = ids[self.local]
        self.margin = margin
        self.limit = env.recovery_config["initialization"]["severe_penetration_m"]
        self.corrections = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.previous = torch.full((len(self.ids),), -torch.inf, device=env.device)
        self.tick = -1
        if not len(self.ids):
            return
        self.links, self.axis, self.shift, self.radius, self.half = wheel_cylinders(env)
        self.origin = env.scene.env_origins[self.ids, None]

    def resolve(self, env, native, *, tick, fresh_tick):
        if not len(self.ids):
            return native
        from isaaclab.utils.math import quat_apply

        data = env.robot.data
        p = data.body_pos_w.torch[self.ids[:, None], self.links] - self.origin
        q = data.body_quat_w.torch[self.ids[:, None], self.links]
        center = p + quat_apply(q, self.shift.expand_as(p))
        axis = quat_apply(q, self.axis.expand_as(p))
        bound = self.bound(center, axis)
        value, checked = classify_witness(
            native[self.local],
            self.previous,
            bound,
            continuous=(tick == self.tick + 1) & (fresh_tick[self.ids] < self.tick),
            limit=self.limit,
            margin=self.margin,
        )
        self.previous = bound
        self.tick = tick
        self.corrections[self.ids] += checked.long()
        result = native.clone()
        result[self.local] = value
        return result


class SingleSideWitness(_AdjacentWheelWitness):
    def __init__(self, env, ids, *, margin):
        super().__init__(env, ids, env.motion_matrix_families[ids] == 2, margin=margin)
        if not len(self.ids):
            return
        grades = env.motion_matrix_grades[self.ids].tolist()
        stages = {g: single_side_top(g) for g in set(grades)}
        self.top = tuple(
            torch.stack([stages[g][i] for g in grades]).to(self.origin) for i in range(4)
        )

    def bound(self, center, axis):
        return clearance_bound(center, axis, self.radius, self.half, self.top, self.margin)


class CurbWitness(_AdjacentWheelWitness):
    def __init__(self, env, ids, *, margin):
        super().__init__(env, ids, env.motion_matrix_families[ids] >= 3, margin=margin)
        if not len(self.ids):
            return
        families = env.motion_matrix_families[self.ids].tolist()
        grades = (
            env.motion_matrix_grades[self.ids].tolist()
            if hasattr(env, "motion_matrix_grades")
            else [0] * len(families)
        )
        shapes = [
            curb_solid(FAMILIES[f - 1], rise=g / 1000.0 if g > 0 else 0.05)
            for f, g in zip(families, grades, strict=True)
        ]
        self.lower, self.upper = (
            self.origin.new_tensor(v)[:, None] for v in zip(*shapes, strict=True)
        )

    def bound(self, center, axis):
        return curb_clearance_bound(center, axis, self.radius, self.half, self.lower, self.upper)
