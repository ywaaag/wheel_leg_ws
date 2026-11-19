"""Compute contact-gated Stair reward and finite end conditions on the physics clock."""

import math

import torch

from .course import COURSES
from .spec import (
    APPROACH_SECONDS,
    CONTACT_MIN_N,
    PHYSICS_DT,
    REWARD,
    REWARD_CONTRACTS,
    STAIR_SECONDS,
    STAND_HEIGHT,
    STAND_TICKS,
    TREAD_REWARD,
    TREAD_TICKS,
)


def wide_narrow(error, wide, narrow):
    return 0.75 / (1 + (error / wide).square()) + 0.25 * torch.exp(-(error / narrow).square())


def gain_response(gain, goal, wide, narrow):
    # Zero at entry, smooth progress from the first positive physical movement.
    baseline = 0.75 / (1 + (goal / wide) ** 2) + 0.25 * math.exp(-((goal / narrow) ** 2))
    response = wide_narrow((goal - gain).clamp_min(0), wide, narrow)
    return ((response - baseline) / (1 - baseline)).clamp(0, 1)


class TreadTransfer:
    """Track the actual dual-wheel load, independently of how the robot lifts."""

    def __init__(self, age, bilateral):
        self.entry_up = torch.zeros_like(bilateral)
        self.dwell = torch.zeros_like(age)
        self.peak = self.dwell.clone()
        self.held = torch.zeros_like(age, dtype=torch.bool)
        self.hints = torch.zeros(len(age), 3, 2, device=age.device, dtype=torch.bool)
        self.best = bilateral.new_zeros(len(age), 6, 2)

    def reset(self, ids):
        for x in (self.entry_up, self.dwell, self.peak, self.held, self.hints, self.best):
            x[ids] = 0

    def observe(
        self, sample, *, touch, valid, safe, across, shorten, rear, lifted, gap, near, unload
    ):
        # +Y is up in the native robot frame; body pitch alone cannot move
        # a wheel upwards relative to its own hip anchor.
        up = sample["leg_up_m"]
        self.entry_up.copy_(torch.where(touch[:, None], up, self.entry_up))
        uplift = up - self.entry_up
        fold = gain_response(shorten, 0.065, 0.060, 0.020)
        swing = gain_response(rear, 0.065, 0.065, 0.020)
        scoop_up = gain_response(uplift, 0.075, 0.070, 0.025)
        active = valid & safe
        below = ~across & ~self.held[:, None]
        fold_guide = fold * below * near
        back_guide = fold_guide * swing
        lift_guide = fold * near * scoop_up * (0.50 + 0.50 * swing) * ~self.held[:, None]
        lift_guide *= gain_response(lifted, 0.15, 0.10, 0.035)
        geometry_hint = (
            ((sample["wheel_rear_rel_edge_m"] + 0.10) / 0.15).clamp(0, 1)
            * ((sample["wheel_bottom_rel_tread_m"] + 0.08) / 0.08).clamp(0, 1)
            * fold
            * scoop_up
        )
        # A real upward contact pair is mandatory for each wheel; geometry
        # alone, leaning on the chassis or alternating wheel taps cannot pass.
        loaded = across & (sample["wheel_top_N"] >= 2.0)
        bilateral_now = active & loaded.all(-1)
        self.dwell.copy_(torch.where(bilateral_now, self.dwell + 1, 0))
        self.peak.copy_(torch.maximum(self.peak, self.dwell))
        transfer = bilateral_now & (self.dwell >= TREAD_TICKS)
        first = transfer & ~self.held
        self.held |= transfer
        load_guide = (self.dwell / TREAD_TICKS).clamp_max(1.0)[:, None].expand_as(fold)
        self.hints |= torch.stack(
            ((shorten >= 0.025), (rear >= 0.015), (lifted >= 0.050) & (uplift > 0.005)), 1
        ) & (active[:, None, None] & (gap <= 0.12)[:, None, :] & below[:, None, :])
        scores = torch.stack(
            (unload * fold_guide, fold_guide, back_guide, lift_guide, geometry_hint, load_guide),
            dim=1,
        )
        return scores, first

    def ended_values(self, done):
        hints = self.hints.all(-1)
        return (
            done & (self.peak > 0),
            done & self.held,
            torch.where(done, self.peak * PHYSICS_DT, 0),
            *(done & hint for hint in hints.unbind(-1)),
        )


class Progress:
    def __init__(self, n, device, *, reward_version=REWARD):
        self.course_version, self.reward_weights = REWARD_CONTRACTS[reward_version]
        levels, self.fields = COURSES[self.course_version]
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
        self.ended = torch.zeros(len(levels), len(self.fields), dtype=torch.float64, device=device)
        self.weights = f.new_tensor(self.reward_weights[:6])
        self.tread = (
            TreadTransfer(self.stair_ticks, self.anchor_length)
            if reward_version == TREAD_REWARD
            else None
        )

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
        if self.tread is not None:
            self.tread.reset(ids)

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
        pitched, rolled = sample["angles_rad"].abs().unbind(-1)
        safe_pose = (pitched < 0.85) & (rolled < 0.55)
        across = (trailing >= -0.005) & (bottom >= -0.010)
        fold = gain_response(shorten, 0.075, 0.060, 0.020)
        swing = gain_response(rear, 0.075, 0.065, 0.020)
        lift = gain_response(lifted, 0.15, 0.10, 0.035) * near * (0.35 + 0.65 * fold)
        pass_edge = ((trailing + 0.10) / 0.15).clamp(0, 1) * ((bottom + 0.08) / 0.08).clamp(0, 1)
        upper = (sample["wheel_top_N"] / 10.0).clamp(0, 1)
        proof = torch.stack(
            (unload * fold * near, fold, fold * swing, lift, pass_edge, upper * pass_edge),
            dim=1,
        )
        active = (valid & safe_pose)[:, None, None]
        # Keep the v1 feature meaning for the continued Critic.
        new_best = torch.maximum(self.best, torch.where(active, proof, 0))
        if self.tread is None:
            gains = new_best - self.best
        else:
            scores, first = self.tread.observe(
                sample,
                touch=touch,
                valid=valid,
                safe=safe_pose,
                across=across,
                shorten=shorten,
                rear=rear,
                lifted=lifted,
                near=near,
                gap=gap,
                unload=unload,
            )
            self.reward.add_(first * self.reward_weights[11])
            next_best = torch.maximum(self.tread.best, torch.where(active, scores, 0))
            gains = next_best - self.tread.best
            self.tread.best.copy_(next_best)
        self.reward.add_((gains * self.weights[None, :, None]).mean(-1).sum(-1))
        self.best.copy_(new_best)

        self.tuck_lift |= (
            (shorten >= 0.025) & (rear >= 0.015) & (lifted >= 0.050) & (gap <= 0.12)
        ) & (valid & safe_pose)[:, None]
        self.crossed |= across.all(-1) & valid
        bilateral = ((sample["wheel_top_N"] >= 2.0) & (trailing >= -0.005)).all(-1)
        on_tread = bilateral & (sample["whole_rear_rel_edge_m"] >= 0)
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
        wall_load = sample["wheel_riser_N"]
        wall_weight = (
            wall_load >= CONTACT_MIN_N if self.tread is None else ((wall_load - 2) / 30).clamp(0, 1)
        )
        wheel_wall_cost = (wall_weight * sample["wheel_motor_fraction"].square()).mean(-1)
        self.reward.add_(
            torch.where(
                valid,
                PHYSICS_DT
                * (
                    self.reward_weights[6] * posture_cost
                    + self.reward_weights[7] * wheel_wall_cost
                    + self.reward_weights[8] * on_tread * stand_score
                ),
                0,
            )
        )

    def finish(self, safety_end, *, controlled):
        rms_ok = (self.hold_angles2 <= self.hold[:, None] * math.radians(3) ** 2).all(-1)
        stood = controlled & (self.hold >= STAND_TICKS) & rms_ok & self.crossed & ~safety_end
        if self.tread is not None:
            stood &= self.tread.held
        timed = torch.where(
            self.impact,
            self.stair_ticks >= round(STAIR_SECONDS / PHYSICS_DT),
            self.approach_ticks >= round(APPROACH_SECONDS / PHYSICS_DT),
        )
        done = safety_end | timed | stood
        self.reward.add_(torch.where(stood, self.reward_weights[9], 0))
        self.reward.add_(torch.where(controlled & done & ~stood, self.reward_weights[10], 0))
        values = (
            done,
            done & self.impact,
            done & self.tuck_lift.all(-1),
            done & self.crossed,
            stood,
            torch.where(done & self.impact, self.impact_speed, 0),
        )
        if self.tread is not None:
            values += self.tread.ended_values(done)
        self.ended.index_add_(0, self.course_level, torch.stack(values, -1).to(self.ended))
        return done, stood

    def drain_counts(self):
        rows = self.ended.cpu().tolist()
        self.ended.zero_()
        return rows
