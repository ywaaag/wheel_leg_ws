"""Compute contact-gated Stair reward and finite end conditions on the physics clock."""

import math

import torch

from .continuous_support import ContinuousSupport
from .course import COURSES
from .spec import (
    APPROACH_SECONDS,
    ATOMIC_REWARDS,
    ATOMIC_STAND_HEIGHT,
    ATOMIC_STAND_TOLERANCE_M,
    ATOMIC_TIMED_REWARDS,
    CONTACT_MIN_N,
    CONTINUOUS_REWARDS,
    DELAYED_HANDOFF_REWARDS,
    EDGE_CATCH_REWARDS,
    MOTION_RECEIVE_EARLY_REWARDS,
    MOTION_RECEIVE_HOLD_REWARD,
    MOTION_RECEIVE_PURE_SUPPORT_REWARDS,
    MOTION_RECEIVE_QUICK_TUCK_REWARDS,
    MOTION_RECEIVE_REWARDS,
    MOTION_RECEIVE_SYMMETRIC_REWARDS,
    MOTION_RECEIVE_TRAINING_REWARDS,
    NEW_STAIR_SECONDS,
    PHYSICS_DT,
    POST_CLEAR_REWARD,
    RECENTER_REWARD,
    REWARD,
    REWARD_CONTRACTS,
    ROLLING_FORWARD_BOUNDS_MPS,
    ROLLING_LATERAL_MAX_MPS,
    ROLLING_REWARDS,
    SHORT_TREAD_STOP_REWARD,
    STAIR_SECONDS,
    STAND_HEIGHT,
    STAND_TICKS,
    STOP_FORWARD_BOUNDS_MPS,
    STOP_LATERAL_MAX_MPS,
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

    def __init__(self, age, bilateral, *, quick_tuck=False):
        self.quick_tuck = quick_tuck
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
        if self.quick_tuck:
            back_guide = fold * scoop_up * below * near
            lift_guide = fold * near * scoop_up * ~self.held[:, None]
        else:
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


class RecenterManeuver:
    """Shape a quick release from the riser, then real support beneath the body."""

    def __init__(self, age, signal):
        self.since_impact = torch.zeros_like(age)
        self.underbody_ticks = torch.zeros_like(age)
        self.underbody_held = torch.zeros_like(age, dtype=torch.bool)
        self.recovery = self.underbody_held.clone()
        self.saw_200ms = self.underbody_held.clone()
        self.speed_200ms = signal.clone()
        self.first_cross_time = signal.clone()
        self.wall_impulse = signal.clone()
        self.peak_stand_ticks = torch.zeros_like(age)
        self.pose_best = signal.new_zeros(len(age), 5)
        self.pose_weights = signal.new_tensor([1.55, 1.30, 1.45, 0.50, 1.00])

    def reset(self, ids):
        for name, value in vars(self).items():
            if name != "pose_weights":
                value[ids] = 0

    def observe(self, p, sample, *, touch, valid, across, gap, shorten, rear, on_tread):
        self.since_impact.add_(p.impact & ~touch)
        vx = sample["speed_forward_mps"]
        at_200ms = valid & (self.since_impact == 200)
        self.saw_200ms |= at_200ms
        self.speed_200ms.copy_(torch.where(at_200ms, vx, self.speed_200ms))
        first_cross = valid & across.all(-1) & (self.first_cross_time == 0)
        self.first_cross_time.copy_(
            torch.where(first_cross, self.since_impact * PHYSICS_DT, self.first_cross_time)
        )
        force = sample["wheel_riser_N"].sum(-1)
        before = valid & ~p.crossed & ~across.all(-1)
        self.wall_impulse.add_(torch.where(touch | before, force * PHYSICS_DT, 0))

        # A late strong wall collision and waiting with the legs extended are
        # both costly. Credit forward velocity only along with real leg motion.
        fold = gain_response(shorten, 0.055, 0.055, 0.020)
        swing = gain_response(rear, 0.055, 0.065, 0.022)
        up = gain_response(sample["leg_up_m"] - p.tread.entry_up, 0.070, 0.070, 0.025)
        near = wide_narrow(gap, 0.14, 0.055)
        maneuver = (fold * (0.35 + 0.65 * swing * up) * near).mean(-1)
        start_recovery = valid & on_tread & p.tread.held & ~self.recovery
        self.recovery |= start_recovery
        early = before & (self.since_impact > 20) & ~self.recovery
        retention = (vx / p.impact_speed.clamp_min(0.5)).clamp(0, 1)
        early_cost = -0.85 * (1 - maneuver) - 1.8 * (force / 250).clamp(0, 1)
        reward = PHYSICS_DT * torch.where(early, early_cost, 0)
        speed_score = (at_200ms & early) | (first_cross & (self.since_impact <= 200))
        reward += torch.where(speed_score, 1.10 * retention * maneuver, 0)

        # Each term supplies feedback on its own, including at the low prone
        # state where the old product of standing scores was nearly flat.
        fore = sample["wheel_fore_offset_m"].abs().amax(-1)
        wheel_load = sample["wheel_top_N"].sum(-1)
        main_share = wheel_load / (wheel_load + sample["other_up_N"]).clamp_min(1.0)
        height = sample["body_height_rel_tread_m"]
        pitch, roll = sample["angles_rad"].abs().unbind(-1)
        qualities = torch.stack(
            (
                wide_narrow(fore, 0.20, 0.055),
                wide_narrow(height - STAND_HEIGHT, 0.13, 0.04),
                wide_narrow(pitch, 0.45, 0.11),
                wide_narrow(roll, 0.25, 0.09),
                main_share,
            ),
            -1,
        ) * (0.45 + 0.55 * on_tread[:, None])
        # Baseline at real transfer. A prone policy cannot farm a static
        # posture, and losing support briefly to reposition is still possible.
        base = torch.where(start_recovery[:, None], qualities, self.pose_best)
        best = torch.where((valid & self.recovery)[:, None], torch.maximum(base, qualities), base)
        reward += ((best - base) * self.pose_weights).sum(-1)
        self.pose_best.copy_(best)
        under = self.recovery & on_tread & (fore <= 0.08) & (main_share >= 0.65) & valid
        good = (
            under
            & (height >= 0.28)
            & (height <= 0.39)
            & (pitch <= math.radians(12))
            & (roll <= math.radians(8))
            & (sample["planar_speed_mps"] <= 0.45)
        )
        self.underbody_ticks.copy_(torch.where(good, self.underbody_ticks + 1, 0))
        reached = self.underbody_ticks >= 100
        reward += 3.0 * (reached & ~self.underbody_held)
        self.underbody_held |= reached
        return reward, good

    def ended_values(self, done, impact_speed):
        measured = done & self.saw_200ms
        return (
            done & self.underbody_held,
            measured,
            torch.where(measured, impact_speed, 0),
            torch.where(measured, self.speed_200ms, 0),
            torch.where(done, self.first_cross_time, 0),
            torch.where(done, self.wall_impulse, 0),
            torch.where(done, self.peak_stand_ticks * PHYSICS_DT, 0),
        )


class Progress:
    def __init__(self, n, device, *, reward_version=REWARD):
        self.atomic = reward_version in ATOMIC_REWARDS
        self.rolling = reward_version in ROLLING_REWARDS
        self.edge_catch = reward_version in EDGE_CATCH_REWARDS
        self.short_tread_stop = reward_version == SHORT_TREAD_STOP_REWARD
        self.motion_receive = reward_version in MOTION_RECEIVE_REWARDS
        self.receive_dense = reward_version in MOTION_RECEIVE_TRAINING_REWARDS
        self.receive_symmetric = reward_version in MOTION_RECEIVE_SYMMETRIC_REWARDS
        self.receive_early = reward_version in MOTION_RECEIVE_EARLY_REWARDS
        self.receive_quick_tuck = reward_version in MOTION_RECEIVE_QUICK_TUCK_REWARDS
        self.receive_settle = reward_version in MOTION_RECEIVE_PURE_SUPPORT_REWARDS
        self.receive_hold = reward_version == MOTION_RECEIVE_HOLD_REWARD
        self.delayed_handoff = reward_version in DELAYED_HANDOFF_REWARDS
        self.stand_height = ATOMIC_STAND_HEIGHT if self.atomic else STAND_HEIGHT
        self.course_version, self.reward_weights = REWARD_CONTRACTS[reward_version]
        levels, self.fields = COURSES[self.course_version]
        f = torch.zeros(n, device=device)
        self.approach_ticks = torch.zeros_like(f, dtype=torch.long)
        self.stair_ticks = self.approach_ticks.clone()
        self.handoff_delay_ticks = self.approach_ticks.clone()
        if self.motion_receive:
            self.first_adoption_ms = torch.full_like(self.stair_ticks, -1)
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
            TreadTransfer(self.stair_ticks, self.anchor_length, quick_tuck=self.receive_quick_tuck)
            if reward_version in (TREAD_REWARD, RECENTER_REWARD, *CONTINUOUS_REWARDS)
            else None
        )
        self.recenter = (
            RecenterManeuver(self.stair_ticks, f) if reward_version == RECENTER_REWARD else None
        )
        self.continuous = (
            ContinuousSupport(
                self.stair_ticks,
                atomic=self.atomic,
                impact_timing=reward_version in ATOMIC_TIMED_REWARDS,
                rolling_finish=self.rolling,
                post_clear_timing=reward_version == POST_CLEAR_REWARD,
                edge_catch=self.edge_catch,
                short_tread_stop=self.short_tread_stop,
                receive_levels=len(levels) if self.motion_receive else 0,
                receive_dense=self.receive_dense,
                receive_symmetric=self.receive_symmetric,
                receive_early=self.receive_early,
                receive_quick_tuck=self.receive_quick_tuck,
                receive_settle=self.receive_settle,
                receive_hold=self.receive_hold,
            )
            if reward_version in CONTINUOUS_REWARDS
            else None
        )

    @property
    def stair_ready(self):
        if self.delayed_handoff:
            return self.impact & (self.continuous.impact_ticks >= self.handoff_delay_ticks)
        return self.impact

    def reset(self, ids, level):
        for value in (
            self.approach_ticks,
            self.stair_ticks,
            self.handoff_delay_ticks,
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
        if self.motion_receive:
            self.first_adoption_ms[ids] = -1
        if self.tread is not None:
            self.tread.reset(ids)
        if self.recenter is not None:
            self.recenter.reset(ids)
        if self.continuous is not None:
            self.continuous.reset(ids)

    def begin_policy_step(self):
        self.reward.zero_()

    def observe(self, sample, *, approach, stair):
        # This is the only entry trigger in Isaac. The lower approach slab is
        # outside the filtered contact pair, and a top/guide hit is not a wheel riser hit.
        # The reset boundary can invalidate a stale pair, but cannot make an impact.
        observed = approach | stair
        if self.edge_catch:
            observed |= self.impact  # Measure auxiliary load even before transport hands over.
        self.contact_fault |= sample["invalid_pairs"] & observed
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
        if self.motion_receive:
            valid &= self.first_adoption_ms >= 0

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
            if not self.atomic:
                self.reward.add_(first * self.reward_weights[11])
            next_best = torch.maximum(self.tread.best, torch.where(active, scores, 0))
            gains = next_best - self.tread.best
            self.tread.best.copy_(next_best)
        self.reward.add_((gains * self.weights[None, :, None]).mean(-1).sum(-1))
        self.best.copy_(new_best)

        self.tuck_lift |= (
            (shorten >= 0.025) & (rear >= 0.015) & (lifted >= 0.050) & (gap <= 0.12)
        ) & (valid & safe_pose)[:, None]
        bilateral = ((sample["wheel_top_N"] >= 2.0) & (trailing >= -0.005)).all(-1)
        on_tread = bilateral & (sample["whole_rear_rel_edge_m"] >= 0)
        h = sample["body_height_rel_tread_m"] - self.stand_height
        speed = sample["planar_speed_mps"]
        omega = sample["angular_speed_rad_s"]
        speed_ok = speed <= 0.25
        if self.motion_receive:
            speed_score = 0.0  # v7 computes low-speed shaping with actual wheel support.
        elif self.rolling:
            forward = sample["speed_forward_mps"]
            lateral = (speed.square() - forward.square()).clamp_min(0).sqrt()
            low, high = ROLLING_FORWARD_BOUNDS_MPS
            overshoot = torch.maximum(low - forward, forward - high).clamp_min(0)
            speed_ok = (forward >= low) & (forward <= high) & (lateral <= ROLLING_LATERAL_MAX_MPS)
            speed_score = wide_narrow(overshoot, 0.80, 0.25) * wide_narrow(lateral, 0.35, 0.12)
        elif self.short_tread_stop:
            forward = sample["speed_forward_mps"]
            lateral = (speed.square() - forward.square()).clamp_min(0).sqrt()
            low, high = STOP_FORWARD_BOUNDS_MPS
            speed_ok = (forward >= low) & (forward <= high) & (lateral <= STOP_LATERAL_MAX_MPS)
            speed_score = wide_narrow(forward.abs(), 0.55, 0.15) * wide_narrow(lateral, 0.30, 0.10)
        else:
            speed_score = wide_narrow(speed, 0.45, 0.15)
        standing = (
            on_tread
            & (h.abs() <= (ATOMIC_STAND_TOLERANCE_M if self.atomic else 0.035))
            & speed_ok
            & (omega <= 0.35)
            & (pitched <= math.radians(5))
            & (rolled <= math.radians(5))
            & valid
        )
        if self.atomic:
            standing &= across.all(-1) & (sample["wheel_fore_offset_m"].abs().amax(-1) <= 0.10)
        if self.recenter is not None:
            extra, under = self.recenter.observe(
                self,
                sample,
                touch=touch,
                valid=valid,
                across=across,
                gap=gap,
                shorten=shorten,
                rear=rear,
                on_tread=on_tread & across.all(-1),
            )
            self.reward.add_(extra)
            standing &= under
        if self.continuous is not None:
            self.reward.add_(
                self.continuous.observe(
                    self,
                    sample,
                    valid=valid,
                    wheel_over=across.all(-1),
                    standing=standing,
                    touch=touch,
                )
            )
        if self.motion_receive:
            standing = self.continuous.motion_receive.present
        self.crossed |= across.all(-1) & valid
        self.hold.copy_(torch.where(standing, self.hold + 1, 0))
        self.hold_angles2.copy_(
            torch.where(standing[:, None], self.hold_angles2 + sample["angles_rad"].square(), 0)
        )
        if self.recenter is not None:
            self.recenter.peak_stand_ticks.copy_(
                torch.maximum(self.recenter.peak_stand_ticks, self.hold)
            )
        stand_score = (
            wide_narrow(h, 0.11, 0.035)
            * speed_score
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
                    + (0 if self.motion_receive else self.reward_weights[8])
                    * on_tread
                    * stand_score
                ),
                0,
            )
        )

    def terminal_decision(self, safety_end, *, controlled):
        if self.motion_receive:
            receive = self.continuous.motion_receive
            safety_end = safety_end | receive.any_guard()
            eligible = (
                receive.landing.eligible if self.receive_settle else self.hold >= receive.dwell_ms
            )
            if self.receive_hold:
                eligible = eligible & receive.handoff_hold.end_eligible
            stood = controlled & eligible & self.crossed & ~safety_end
        else:
            rms_ok = (self.hold_angles2 <= self.hold[:, None] * math.radians(3) ** 2).all(-1)
            stood = controlled & (self.hold >= STAND_TICKS) & rms_ok & self.crossed & ~safety_end
            if self.tread is not None:
                stood &= self.tread.held
            if self.atomic:
                stood &= self.continuous.stood_with_body_load(self.hold)
        timed = torch.where(
            self.impact,
            self.stair_ticks
            >= round(
                (STAIR_SECONDS if self.continuous is None else NEW_STAIR_SECONDS) / PHYSICS_DT
            ),
            self.approach_ticks >= round(APPROACH_SECONDS / PHYSICS_DT),
        )
        done = safety_end | timed | stood
        if self.receive_hold:
            # A failed deadline does not get to wait for another good sample.
            stood &= ~timed
            done |= controlled & receive.handoff_hold.expired
        elif self.receive_dense:
            done |= controlled & self.continuous.motion_receive.training_accepted
        return done, stood

    def finish(self, safety_end, *, controlled, decision=None):
        if self.motion_receive:
            safety_end = safety_end | self.continuous.motion_receive.any_guard()
        done, stood = (
            self.terminal_decision(safety_end, controlled=controlled)
            if decision is None
            else decision
        )
        trained = (
            done
            & controlled
            & ~safety_end
            & (self.continuous.motion_receive.training_accepted | stood)
            if self.receive_dense and not self.receive_hold
            else stood
        )
        self.reward.add_(torch.where(stood, self.reward_weights[9], 0))
        self.reward.add_(torch.where(controlled & done & ~trained, self.reward_weights[10], 0))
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
        if self.recenter is not None:
            values += self.recenter.ended_values(done, self.impact_speed)
        if self.continuous is not None:
            reward, extra = self.continuous.terminal(
                self,
                done=done,
                stood=stood,
                trained=trained,
                safety_end=safety_end,
                controlled=controlled,
            )
            self.reward.add_(reward)
            values += extra
        self.ended.index_add_(0, self.course_level, torch.stack(values, -1).to(self.ended))
        return done, stood

    def drain_counts(self):
        rows = self.ended.cpu().tolist()
        self.ended.zero_()
        return rows
