"""Actual Motion terrain contact, valid reset and P0 wrench observation."""

from __future__ import annotations

import math

import torch

from native_stand.tasks.motion import complete_matrix as m
from native_stand.tasks.motion import unified_level as u

from .motion_matrix_scene import collider
from .motion_matrix_witness import CurbWitness, SingleSideWitness, wheel_cylinders


def configure_grade_wheel_contact(env, settings):
    """Adjust pre-contact detection only; keep both wheel rest surfaces fixed."""
    from .contact_materials import native_arguments, physics_tensor

    ids = (env.motion_matrix_families == 1).nonzero().flatten().cpu().int()
    if not len(ids):
        return {"rows": 0}
    contact = env.identified_dr.contact
    if len(contact.wheels) != 2:
        raise RuntimeError("Motion grade contact requires two one-shape main-wheel views")
    rows = ids.long()
    before, after = [], []
    rest_offset = settings["rest_offset_m"]
    contact_offset = settings["main_wheel_contact_offset_m"]
    for view in contact.wheels:
        reference = view.get_contact_offsets()
        current = physics_tensor(reference).clone()
        rest = physics_tensor(view.get_rest_offsets()).clone()
        if (
            current.shape != (env.num_envs, 1)
            or rest.shape != current.shape
            or not bool((rest[rows] == rest_offset).all())
        ):
            raise RuntimeError("Motion grade contact expects the original zero wheel rest offsets")
        desired = current.clone()
        desired[rows] = contact_offset
        view.set_contact_offsets(*native_arguments(reference, desired, ids))
        actual = physics_tensor(view.get_contact_offsets())
        if not (
            torch.allclose(actual, desired, atol=1e-7, rtol=0)
            and torch.equal(physics_tensor(view.get_rest_offsets()), rest)
        ):
            raise RuntimeError("Motion grade wheel contact readback differs")
        before.append(float(current[rows[0], 0]))
        after.append(float(actual[rows[0], 0]))
    return dict(
        rows=len(rows),
        original_contact_offset_m=before,
        contact_offset_m=after,
        rest_offset_m=rest_offset,
        other_rows_unchanged=True,
    )


def cylinder_plane_gaps(positions, body_normals, origins, world_normals, axis, shift, radius, half):
    """Signed minimum distance from each authored cylinder to the actual top plane."""
    axial = (body_normals * axis).sum(-1)
    radial = (body_normals.square().sum(-1) - axial.square()).clamp_min(0).sqrt()
    center = ((positions - origins) * world_normals).sum(-1) + (body_normals * shift).sum(-1)
    return center - axial.abs() * half - radial * radius


class GradeClearance:
    """Coplanar interior: cross-check seam witnesses using exact cylinder support."""

    def __init__(self, env, ids):
        self.local = (env.motion_matrix_families[ids] == 1).nonzero().flatten()
        self.ids = ids[self.local]
        if not len(self.ids):
            return
        self.links, self.axis, self.shift, self.radius, self.half = wheel_cylinders(env)
        self.origins = env.scene.env_origins[self.ids, None]
        theta = torch.deg2rad(env.motion_matrix_grades[self.ids].to(self.origins))
        self.normal = torch.stack((theta * 0, -theta.sin(), theta.cos()), -1)[:, None, :]
        # Only the planar interior is exact. Leave boundary/side-wall contacts
        # under the original native gap gate. The bound contains the full wheel.
        self.interior = m.ROAD_HALF - (self.radius + self.half + self.shift.norm(dim=-1))

    def resolve(self, env, native):
        if not len(self.ids):
            return native
        from isaaclab.utils.math import quat_apply_inverse

        data = env.robot.data
        positions = data.body_pos_w.torch[self.ids[:, None], self.links]
        quaternions = data.body_quat_w.torch[self.ids[:, None], self.links]
        normals = quat_apply_inverse(quaternions, self.normal.expand_as(positions))
        distance = cylinder_plane_gaps(
            positions,
            normals,
            self.origins,
            self.normal,
            self.axis,
            self.shift,
            self.radius,
            self.half,
        )
        inside = ((positions[..., :2] - self.origins[..., :2]).abs().amax(-1) <= self.interior).all(
            -1
        ) & torch.isfinite(distance).all(-1)
        checked = native.clone()
        checked[self.local] = torch.where(inside, distance.amin(-1), native[self.local])
        return checked


class Runtime:
    def __init__(self, unified):
        self.parent, self.env = unified, unified.env
        e = self.env
        self.ids = (e.motion_matrix_families > 0).nonzero().flatten()
        self.curb = e.motion_matrix_families >= 3
        self.contact = None
        self.wheels = unified.weight.new_tensor(e.wheel_body_ids, dtype=torch.long)
        self.fresh_tick = torch.zeros(e.num_envs, device=e.device, dtype=torch.long)
        self.native_hit = self.fresh_tick.bool()
        self.road_contact = None
        self.road_body_hit = self.road_contact_invalid = None
        if e.stage_spec.get("outcome_scoring_version") in u.AUDITED_OUTCOME_VERSIONS:
            self.road_body_hit = self.native_hit.clone()
            self.road_contact_invalid = self.native_hit.clone()
            rough = (unified.axis == u.ROUGH).nonzero().flatten().tolist()
            if set(rough) - getattr(e, "motion_road_contact_filters", {}).keys():
                raise RuntimeError("Audited H1 rows are missing their owning collision lane")
        self.invalid = self.native_hit.clone()
        self.penetration = unified.weight.new_zeros(e.num_envs)
        self.load = unified.weight.new_zeros(e.num_envs, 2)
        self.curb_dwell = self.fresh_tick.clone()
        self.curb_pass = self.native_hit.clone()
        self.curb_max_progress = unified.weight.new_full((e.num_envs,), m.CURB_ENTRY)
        self.push_time = self.fresh_tick.clone().fill_(-1)
        self.push_dwell = self.fresh_tick.clone()
        slots = self.fresh_tick.new_tensor(e.stage_spec["sampling_slots"])
        self.push_ids = (
            torch.as_tensor(
                [m.is_push_purpose(p) for p in e.stage_spec["cohort_purposes"]],
                device=e.device,
            )[slots]
            .nonzero()
            .flatten()
        )
        self.push_start = m.MANEUVER_PUSH_STEP if unified.maneuver else 300
        self.push_end = self.push_start + 10
        self.push_mask = torch.zeros_like(self.native_hit)
        self.push_mask[self.push_ids] = True
        self.wrench = unified.weight.new_zeros(len(self.push_ids), 1, 3)
        self.push_direction = self.wrench.clone()
        contact_settings = getattr(e, "motion_matrix_grade_contact", None)
        self.grade_clearance = None
        self.single_side_witness = None
        self.curb_witness = None
        self.native_penetration = self.penetration
        if contact_settings is not None:
            e.motion_matrix_readback["grade_wheel_contact"] = configure_grade_wheel_contact(
                e, contact_settings
            )
            e.motion_matrix_readback["grade_penetration_geometry"] = contact_settings[
                "penetration_geometry"
            ]
            self.grade_clearance = GradeClearance(e, self.ids)
            self.native_penetration = self.penetration.clone()
        witness = getattr(e, "motion_matrix_single_side_witness", None)
        if witness is not None:
            self.single_side_witness = SingleSideWitness(
                e, self.ids, margin=witness["projection_margin_m"]
            )
            e.motion_matrix_readback["single_side_witness"] = {
                **witness,
                "rows": len(self.single_side_witness.ids),
            }
        witness = getattr(e, "motion_matrix_curb_witness", None)
        if witness is not None:
            self.curb_witness = CurbWitness(e, self.ids, margin=witness["projection_margin_m"])
            self.curb_fault_sample = unified.weight.new_zeros(e.num_envs, 4)
            e.motion_matrix_readback["curb_witness"] = {
                **witness,
                "rows": len(self.curb_witness.ids),
                "bound_includes_vertical_faces": True,
            }

    def open(self):
        if self.contact is None and len(self.ids):
            from .motion_downhill_contacts import ContactPairs

            paths = getattr(self.env, "motion_matrix_contact_paths", None)
            self.contact = ContactPairs(
                self.env, self.ids, custom_collider=collider if paths is None else paths.__getitem__
            )
        return self.contact

    def open_road_contacts(self):
        if self.road_contact is None and getattr(self.env, "motion_road_contact_filters", None):
            from .terrain_scene import RoadBodyContacts

            self.road_contact = RoadBodyContacts(self.env, self.parent.nonwheels)
            self.env.motion_matrix_readback["H1_body_contacts"] = dict(
                rows=len(self.road_contact.ids),
                filters_per_body=self.road_contact.view.filter_count,
                tick_s=self.road_contact.dt,
                own_collision_lane_only=True,
                exclusions=["main_wheels", "guide_wheels", "self_contact"],
            )
        return self.road_contact

    def close(self):
        if self.contact is not None:
            self.contact.close()
            self.contact = None
        self.road_contact = None

    def seed(self, ids, draw):
        e = self.env
        self.fresh_tick[ids] = e.motion_timing.tick
        for t in (
            self.native_hit,
            self.invalid,
            self.penetration,
            self.native_penetration,
            self.load,
            self.curb_dwell,
            self.curb_pass,
            self.push_dwell,
        ):
            t[ids] = 0
        if self.road_body_hit is not None:
            self.road_body_hit[ids] = False
            self.road_contact_invalid[ids] = False
        self.push_time[ids] = -1
        self.curb_max_progress[ids] = m.CURB_ENTRY
        if self.curb_witness is not None:
            self.curb_fault_sample[ids] = 0
        s = e.motion_matrix_families[ids]
        mask = s > 0
        rows = ids[mask]
        draw, s = draw[mask], s[mask]
        if len(rows):
            curb = s >= 3
            grade = s == 1
            target = e.target_xy[rows, 0]
            zero = target * 0
            heading = torch.where(grade, draw[:, 9] * math.pi, zero)
            heading = torch.where(curb & (target < 0), math.pi, heading)
            tilt = torch.where(grade, torch.deg2rad(e.motion_matrix_grades[rows].to(target)), 0.0)
            offset = torch.where(
                curb,
                m.CURB_ENTRY + 0.20 * draw[:, 8],
                torch.where(s == 2, -m.SINGLE_ENTRY * target.sign(), zero),
            )
            bank = self.parent.banks[1]
            level = torch.zeros_like(rows)
            neutral = level + 5
            lift = bank["height_m"][level, neutral] * (1 / tilt.cos() - 1)
            self.parent._seed(
                rows,
                bank,
                level,
                neutral,
                forward=zero,
                lateral=zero,
                vertical=zero,
                extra_height=lift,
                yaw=zero,
                slip=zero,
                forward_offset=offset,
                heading=heading,
                plant_slope=tilt,
            )
        return rows

    def reset_wrench(self, ids):
        e = self.env
        if not len(self.push_ids):
            return
        # The dedicated P0 cohort uses a real external wrench instead of
        # the older instantaneous root-velocity injection, never both.
        e.identified_dr.recovery_mask[self.push_ids] = False
        phase = self.push_ids * 0.59 + e.identified_dr.episodes[self.push_ids] * 2.39996
        self.push_direction[:, 0, 0] = phase.cos()
        self.push_direction[:, 0, 1] = phase.sin()
        reset = torch.isin(self.push_ids, ids)
        self.wrench[reset] = 0
        self._write_wrench()

    def _write_wrench(self):
        # V4 writes this world-force buffer with its NET torques every 1 ms.
        self.env.motion_timing.forces[self.push_ids, 0] = self.wrench[:, 0]

    def before_policy(self):
        ids = self.push_ids
        if not len(ids):
            return
        e = self.env
        t = e.rise_hold.episode.steps[ids]
        self.wrench.copy_(
            self.push_direction
            * (self.parent.weight[ids] * 0.35 / (0.10 * 9.81))[:, None, None]
            * ((t >= self.push_start) & (t < self.push_end))[:, None, None]
        )
        self._write_wrench()

    def sample(self, tick):
        if not tick:
            return
        if (road := self.open_road_contacts()) is not None:
            load, invalid = road.read()
            rows = road.ids
            fresh = tick > self.fresh_tick[rows]
            self.road_body_hit[rows] |= fresh & ~invalid & (load > u.ROUGH_BODY_CONTACT_N)
            self.road_contact_invalid[rows] |= fresh & invalid
        if not len(self.ids):
            return
        pairs = self.open()
        _, body, _, invalid = pairs.read()
        ids = self.ids
        fresh = tick > self.fresh_tick[ids]
        self.native_hit[ids] |= fresh & (body > 2.0)
        self.invalid[ids] |= fresh & invalid
        gap = pairs.min_gap
        if self.grade_clearance is not None:
            self.native_penetration[ids] = torch.where(
                fresh, torch.minimum(self.native_penetration[ids], gap), 0.0
            )
            gap = self.grade_clearance.resolve(self.env, gap)
        if self.single_side_witness is not None:
            gap = self.single_side_witness.resolve(
                self.env, gap, tick=tick, fresh_tick=self.fresh_tick
            )
        curb = self.curb_witness
        if curb is not None:
            previous = curb.previous
            gap = curb.resolve(self.env, gap, tick=tick, fresh_tick=self.fresh_tick)
            if getattr(self.env, "student_fault_diagnostics_enabled", False):
                stored = self.curb_fault_sample[curb.ids]
                checked = gap[curb.local]
                take = fresh[curb.local] & (checked < -curb.limit) & (checked < stored[:, 0])
                sample = torch.stack(
                    (checked, previous, curb.previous, torch.full_like(checked, tick)), dim=-1
                )
                self.curb_fault_sample[curb.ids] = torch.where(take[:, None], sample, stored)
        self.penetration[ids] = torch.where(fresh, torch.minimum(self.penetration[ids], gap), 0.0)
        self.load[ids] = torch.where((fresh & ~invalid)[:, None], pairs.main_raw, 0.0)

    def observe(self, valid, terminated):
        e = self.env
        ids = self.ids
        s, p = e.recovery_snapshot, e.standing_snapshot
        if len(ids):
            roots = e.robot.data.root_pos_w.torch[ids, 1]
            wheels = e.robot.data.body_pos_w.torch[ids[:, None], self.wheels, 1].amin(-1)
            edge = e.scene.env_origins[ids, 1] + m.CURB_RUNOUT_Y
            loads = self.load[ids]
            ok = (
                self.curb[ids]
                & valid[ids]
                & ~terminated[ids]
                & ~self.native_hit[ids]
                & (roots >= edge)
                & (wheels >= edge)
                & (loads >= 2).all(-1)
                & (loads.sum(-1) >= 0.60 * self.parent.weight[ids])
                & (p[ids, :2].abs() <= u.ANGLE_PEAK).all(-1)
                & (p[ids, 9] < 0.55)
                & ((s[ids, 6] - 0.34).abs() <= 0.02)
                & (
                    (s[ids, 7] - e.target_xy[ids, 0]).abs()
                    <= e.target_xy[ids, 0].abs().mul(0.15).clamp_min(0.20)
                )
            )
            self.curb_dwell[ids] = torch.where(ok, self.curb_dwell[ids] + 1, 0)
            self.curb_pass[ids] |= self.curb_dwell[ids] >= 25
        ids = self.push_ids
        step = e.rise_hold.episode.steps[ids] - self.push_end
        loads = s[ids, 10:12]
        goal = e.maneuver_goal_height[ids] if self.parent.maneuver else 0.34
        stable = (
            valid[ids]
            & ~terminated[ids]
            & (step > 0)
            & (step <= 500)
            & (loads >= 2).all(-1)
            & (loads.sum(-1) >= 0.60 * self.parent.weight[ids])
            & (s[ids, 7:9].norm(dim=-1) <= 0.08)
            & (p[ids, :2].abs() <= u.ANGLE_PEAK).all(-1)
            & (p[ids, 4:6].abs() <= u.MIRROR_RMS).all(-1)
            & (p[ids, 9] < 0.35)
            & ((s[ids, 6] - goal).abs() <= 0.02)
        )
        self.push_dwell[ids] = torch.where(stable, self.push_dwell[ids] + 1, 0)
        self.push_time[ids] = torch.where(
            (self.push_time[ids] < 0) & (self.push_dwell[ids] >= 25), step, self.push_time[ids]
        )

    def curb_shaping(self, axis, valid):
        """Forward progress shaping and anti-turtle-crawl penalty for curb cohorts."""
        e = self.env
        is_curb = (axis == u.CURB) & valid & ~self.native_hit
        progress_y = e.robot.data.root_pos_w.torch[:, 1] - e.scene.env_origins[:, 1]
        delta = (progress_y - self.curb_max_progress).clamp(0.0, 0.20)
        self.curb_max_progress.copy_(
            torch.where(
                is_curb, torch.maximum(self.curb_max_progress, progress_y), self.curb_max_progress
            )
        )
        span = m.CURB_RUNOUT_Y - m.CURB_ENTRY
        progress_reward = torch.where(is_curb, 1.8 * (delta / span) * 10.0, 0.0)
        before_runout = is_curb & (progress_y < m.CURB_RUNOUT_Y)
        target_speed = e.target_xy[:, 0].abs().clamp_min(0.1)
        forward_speed = e.robot.data.root_lin_vel_w.torch[:, 1]
        speed_ratio = (forward_speed / target_speed).clamp_min(0.0)
        crawling = before_runout & (speed_ratio < 0.45)
        crawl_penalty = torch.where(crawling, -0.8 * (0.45 - speed_ratio) / 0.45, 0.0)
        return progress_reward, crawl_penalty, crawling
