"""Actual Motion terrain contact, valid reset and P0 wrench observation."""

from __future__ import annotations

import math

import torch

from native_stand.tasks.motion import complete_matrix as m
from native_stand.tasks.motion import unified_level as u

from .motion_matrix_scene import collider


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
        self.invalid = self.native_hit.clone()
        self.penetration = unified.weight.new_zeros(e.num_envs)
        self.load = unified.weight.new_zeros(e.num_envs, 2)
        self.curb_dwell = self.fresh_tick.clone()
        self.curb_pass = self.native_hit.clone()
        self.push_time = self.fresh_tick.clone().fill_(-1)
        self.push_dwell = self.fresh_tick.clone()
        slots = self.fresh_tick.new_tensor(e.stage_spec["sampling_slots"])
        self.push_ids = (
            torch.as_tensor(
                [p == "recovery_initial_push" for p in e.stage_spec["cohort_purposes"]],
                device=e.device,
            )[slots]
            .nonzero()
            .flatten()
        )
        self.wrench = unified.weight.new_zeros(len(self.push_ids), 1, 3)
        self.push_direction = self.wrench.clone()

    def open(self):
        if self.contact is None and len(self.ids):
            from .motion_downhill_contacts import ContactPairs

            self.contact = ContactPairs(self.env, self.ids, custom_collider=collider)
        return self.contact

    def close(self):
        if self.contact is not None:
            self.contact.close()
            self.contact = None

    def seed(self, ids, draw):
        e = self.env
        self.fresh_tick[ids] = e.motion_timing.tick
        for t in (
            self.native_hit,
            self.invalid,
            self.penetration,
            self.load,
            self.curb_dwell,
            self.curb_pass,
            self.push_dwell,
        ):
            t[ids] = 0
        self.push_time[ids] = -1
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
            * ((t >= 300) & (t < 310))[:, None, None]
        )
        self._write_wrench()

    def sample(self, tick):
        if not len(self.ids) or not tick:
            return
        pairs = self.open()
        _, body, _, invalid = pairs.read()
        ids = self.ids
        fresh = tick > self.fresh_tick[ids]
        self.native_hit[ids] |= fresh & (body > 2.0)
        self.invalid[ids] |= fresh & invalid
        self.penetration[ids] = torch.where(
            fresh, torch.minimum(self.penetration[ids], pairs.min_gap), 0.0
        )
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
        step = e.rise_hold.episode.steps[ids] - 310
        loads = s[ids, 10:12]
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
            & ((s[ids, 6] - 0.34).abs() <= 0.02)
        )
        self.push_dwell[ids] = torch.where(stable, self.push_dwell[ids] + 1, 0)
        self.push_time[ids] = torch.where(
            (self.push_time[ids] < 0) & (self.push_dwell[ids] >= 25), step, self.push_time[ids]
        )
