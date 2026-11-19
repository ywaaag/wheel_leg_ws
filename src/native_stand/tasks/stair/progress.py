"""Compute contact-gated Stair reward and finite end conditions on the physics clock."""

import math

import torch

from .course import FIELDS, LEVELS
from .spec import (
    APPROACH_SECONDS,
    CONTACT_MIN_N,
    PHYSICS_DT,
    STAIR_SECONDS,
    STAND_HEIGHT,
    STAND_TICKS,
    WEIGHTS,
)


def wide_narrow(error, wide, narrow):
    return 0.75 / (1 + (error / wide).square()) + 0.25 * torch.exp(-(error / narrow).square())


def gain_response(gain, goal, wide, narrow):
    # Zero at entry, smooth progress from the first positive physical movement.
    baseline = 0.75 / (1 + (goal / wide) ** 2) + 0.25 * math.exp(-((goal / narrow) ** 2))
    response = wide_narrow((goal - gain).clamp_min(0), wide, narrow)
    return ((response - baseline) / (1 - baseline)).clamp(0, 1)


class Progress:
    def __init__(self, n, device):
        f = torch.zeros(n, device=device)
        self.approach_ticks = torch.zeros_like(f, dtype=torch.long)
        self.stair_ticks = self.approach_ticks.clone()
        self.hold = self.approach_ticks.clone()
        self.course_level = self.approach_ticks.clone()
        self.impact = torch.zeros_like(f, dtype=torch.bool)
        self.tuck_lift = torch.zeros(n, 2, device=device, dtype=torch.bool)
        self.crossed = self.impact.clone()
        self.contact_fault = self.impact.clone()
        self.hold_angles2 = f.new_zeros(n, 2)
        self.impact_speed = f.clone()
        self.last_speed = f.clone()
        self.anchor_length = f.new_zeros(n, 2)
        self.anchor_rear = f.new_zeros(n, 2)
        self.anchor_bottom = f.new_zeros(n, 2)
        self.anchor_load = f.new_zeros(n, 2)
        self.best = f.new_zeros(n, 6, 2)
        self.reward = f.clone()
        self.ended = torch.zeros(len(LEVELS), len(FIELDS), dtype=torch.float64, device=device)
        self.weights = f.new_tensor(WEIGHTS[:6])

    def reset(self, ids, level):
        for value in (
            self.approach_ticks,
            self.stair_ticks,
            self.hold,
            self.impact,
            self.tuck_lift,
            self.crossed,
            self.contact_fault,
            self.hold_angles2,
            self.impact_speed,
            self.last_speed,
            self.anchor_length,
            self.anchor_rear,
            self.anchor_bottom,
            self.anchor_load,
            self.best,
            self.reward,
        ):
            value[ids] = 0
        self.course_level[ids] = level

    def begin_policy_step(self):
        self.reward.zero_()

    def observe(self, sample, *, approach, stair):
        # This is the only entry trigger in Isaac. The lower approach slab is
        # outside the filtered contact pair, and a top/guide hit is not a wheel riser hit.
        # The reset boundary can invalidate a stale pair, but cannot make an impact.
        self.contact_fault |= sample["invalid_pairs"] & (approach | stair)
        touch = (
            approach
            & ~self.impact
            & ~self.contact_fault
            & (sample["wheel_riser_N"] >= CONTACT_MIN_N).any(-1)
        )
        self.impact |= touch
        self.impact_speed.copy_(torch.where(touch, self.last_speed, self.impact_speed))
        self.last_speed.copy_(sample["speed_forward_mps"])
        for anchor, name in (
            (self.anchor_length, "leg_length_m"),
            (self.anchor_rear, "leg_rear_m"),
            (self.anchor_bottom, "wheel_bottom_rel_tread_m"),
            (self.anchor_load, "wheel_up_N"),
        ):
            anchor.copy_(torch.where(touch[:, None], sample[name], anchor))
        self.approach_ticks.add_(approach)
        self.stair_ticks.add_(stair)
        valid = stair & self.impact & ~self.contact_fault

        shorten = self.anchor_length - sample["leg_length_m"]
        rear = sample["leg_rear_m"] - self.anchor_rear
        bottom = sample["wheel_bottom_rel_tread_m"]
        trailing = sample["wheel_rear_rel_edge_m"]
        lifted = bottom - self.anchor_bottom
        # The face gap penalizes lifting away from the obstacle without requiring
        # traction against the riser. Tread contact/load remain separate.
        gap = torch.maximum(-sample["wheel_front_rel_edge_m"], trailing).clamp_min(0)
        near = wide_narrow(gap, 0.16, 0.045)
        unload = ((self.anchor_load - sample["wheel_up_N"]) / self.anchor_load.clamp_min(5)).clamp(
            0, 1
        )
        fold = gain_response(shorten, 0.075, 0.060, 0.020)
        swing = gain_response(rear, 0.075, 0.065, 0.020)
        lift = gain_response(lifted, 0.15, 0.10, 0.035) * near * (0.35 + 0.65 * fold)
        pass_edge = ((trailing + 0.10) / 0.15).clamp(0, 1) * ((bottom + 0.08) / 0.08).clamp(0, 1)
        upper = (sample["wheel_top_N"] / 10.0).clamp(0, 1)
        loaded = (sample["wheel_top_N"] >= 2.0) & (trailing >= -0.005)
        pitched, rolled = sample["angles_rad"].abs().unbind(-1)
        safe_pose = (pitched < 0.85) & (rolled < 0.55)
        proof = torch.stack(
            (unload * fold * near, fold, fold * swing, lift, pass_edge, upper * pass_edge),
            dim=1,
        )
        new_best = torch.maximum(
            self.best, torch.where((valid & safe_pose)[:, None, None], proof, 0)
        )
        self.reward.add_(((new_best - self.best) * self.weights[None, :, None]).mean(-1).sum(-1))
        self.best.copy_(new_best)

        self.tuck_lift |= (
            (shorten >= 0.025) & (rear >= 0.015) & (lifted >= 0.050) & (gap <= 0.12)
        ) & (valid & safe_pose)[:, None]
        self.crossed |= (trailing >= -0.005).all(-1) & (bottom >= -0.010).all(-1) & valid
        on_tread = loaded.all(-1) & (sample["whole_rear_rel_edge_m"] >= 0)
        h = sample["body_height_rel_tread_m"] - STAND_HEIGHT
        speed = sample["planar_speed_mps"]
        omega = sample["angular_speed_rad_s"]
        standing = (
            on_tread
            & (h.abs() <= 0.035)
            & (speed <= 0.25)
            & (omega <= 0.35)
            & (pitched <= math.radians(5))
            & (rolled <= math.radians(5))
            & valid
        )
        self.hold.copy_(torch.where(standing, self.hold + 1, 0))
        self.hold_angles2.copy_(
            torch.where(standing[:, None], self.hold_angles2 + sample["angles_rad"].square(), 0)
        )
        stand_score = (
            wide_narrow(h, 0.11, 0.035)
            * wide_narrow(speed, 0.45, 0.15)
            * wide_narrow(omega, 0.8, 0.25)
            * wide_narrow(pitched, 0.28, 0.075)
            * wide_narrow(rolled, 0.23, 0.075)
        )
        posture_cost = (pitched / 0.65).square() + (rolled / 0.38).square()
        wheel_wall_cost = torch.where(
            sample["wheel_riser_N"] >= CONTACT_MIN_N, sample["wheel_motor_fraction"].square(), 0
        ).mean(-1)
        self.reward.add_(
            torch.where(
                valid,
                PHYSICS_DT
                * (
                    WEIGHTS[6] * posture_cost
                    + WEIGHTS[7] * wheel_wall_cost
                    + WEIGHTS[8] * on_tread * stand_score
                ),
                0,
            )
        )

    def finish(self, safety_end, *, controlled):
        rms_ok = (self.hold_angles2 <= self.hold[:, None] * math.radians(3) ** 2).all(-1)
        stood = controlled & (self.hold >= STAND_TICKS) & rms_ok & self.crossed & ~safety_end
        timed = torch.where(
            self.impact,
            self.stair_ticks >= round(STAIR_SECONDS / PHYSICS_DT),
            self.approach_ticks >= round(APPROACH_SECONDS / PHYSICS_DT),
        )
        done = safety_end | timed | stood
        self.reward.add_(torch.where(stood, WEIGHTS[9], 0))
        self.reward.add_(torch.where(controlled & done & ~stood, WEIGHTS[10], 0))
        self.ended.index_add_(
            0,
            self.course_level,
            torch.stack(
                (
                    done,
                    done & self.impact,
                    done & self.tuck_lift.all(-1),
                    done & self.crossed,
                    stood,
                    torch.where(done & self.impact, self.impact_speed, 0),
                ),
                -1,
            ).to(self.ended),
        )
        return done, stood

    def drain_counts(self):
        rows = self.ended.cpu().tolist()
        self.ended.zero_()
        return rows
