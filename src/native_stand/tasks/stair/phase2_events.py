"""1 ms Stair 2A scoring and terminal state, independent of the simulator."""

from dataclasses import dataclass

import torch

from . import phase2 as p
from .phase2_lift import (
    SUPPORT_FORWARD_COST_FRACTION,
    UNCLEARED_MISS_MULTIPLIER,
    executed_extension_cost,
    forward_cost_fraction,
    forward_placement,
    nonmain_load_cost,
    productive_lift,
    support_credit,
    support_milestone_timing,
)


@dataclass(frozen=True)
class Sample:
    geometry_valid: torch.Tensor
    wheel_bottom: torch.Tensor
    wheel_rear: torch.Tensor
    wheel_center: torch.Tensor
    wheel_load: torch.Tensor
    weight: torch.Tensor
    up_total: torch.Tensor
    chassis_up: torch.Tensor
    front: torch.Tensor
    wheel_fore: torch.Tensor
    swing: torch.Tensor
    target_length: torch.Tensor
    extension_power: torch.Tensor
    length: torch.Tensor
    root_height: torch.Tensor
    com_height: torch.Tensor
    com_vz: torch.Tensor
    pitch: torch.Tensor
    roll: torch.Tensor
    pitch_rate: torch.Tensor  # Negative is front-down in the existing Stair frame.
    omega: torch.Tensor
    heading: torch.Tensor
    vx: torch.Tensor
    vy: torch.Tensor
    net_gap: torch.Tensor


@dataclass(frozen=True)
class Outcome:
    ended: torch.Tensor
    success: torch.Tensor
    guard: torch.Tensor


def q(error, scale):
    return (1 + (error / scale).square()).reciprocal()


def excess(value, limit, scale):
    return ((value - limit).clamp_min(0) / scale).square()


def wrap(angle):
    return torch.atan2(angle.sin(), angle.cos())


class Phase2Progress:
    """Shared StairSkill routing inputs, with new reward and settle state only."""

    atomic = edge_catch = delayed_handoff = motion_receive = True
    short_tread_stop = receive_settle = receive_hold = False
    continuous = recenter = None
    course_version = p.COURSE

    def __init__(self, n, device, fields, *, reward_version=p.REWARD):
        f = torch.zeros(n, device=device)
        self.reward = f.clone()
        self.zero = f.clone()
        self.anchor_load = f.new_zeros(n, 2)  # Shape for the shared contact buffers.
        self.support_priority = reward_version == p.SUPPORT_REWARD
        self.productive_placement = reward_version in (p.PLACEMENT_REWARD, p.SUPPORT_REWARD)
        self.term_names = tuple(p.reward_fields(reward_version)["term_names"])
        self.components = f.new_zeros(n, len(self.term_names))
        self.weights = f.new_tensor(p.reward_weights(reward_version))
        self.ended = torch.zeros(len(p.LEVELS), len(fields), device=device, dtype=torch.float64)
        self.fields = fields
        self.components_ended = self.ended.new_zeros(len(self.term_names))
        self.tick = 0
        self._unset = {
            key: torch.full_like(f, -1, dtype=torch.long)
            for key in (
                "hit_tick",
                "clear_tick",
                "load_tick",
                "load50_tick",
                "hold_tick",
                "first_adoption_ms",
            )
        }
        self._zero = {
            key: torch.zeros_like(f, dtype=torch.long)
            for key in (
                "approach_ticks",
                "stair_ticks",
                "handoff_delay_ticks",
                "course_level",
                "dwell",
                "load_peak",
                "held_load_ticks",
                "rear_lost",
            )
        }
        self._zero.update(
            {
                key: f.clone()
                for key in (
                    "impact_speed",
                    "last_speed",
                    "heading_hit",
                    "lift_peak",
                    "cross_peak",
                    "front_at_clear",
                    "front_peak",
                    "rear_peak",
                    "tip_peak",
                    "com_ref",
                    "com_low",
                    "com_drop",
                    "com_rise",
                    "postload_height",
                    "air_peak",
                    "last_forward",
                    "episode_return",
                )
            }
        )
        self._zero.update(
            {
                key: torch.zeros_like(f, dtype=torch.bool)
                for key in (
                    "impact",
                    "crossed",
                    "contact_fault",
                    "guard",
                    "dead",
                    "stood",
                    "extension",
                    "was_air",
                    "tucked",
                    "joint_pass",
                    "height_at_load50",
                    "finalized",
                )
            }
        )
        self._zero.update(
            hit_bottom=f.new_zeros(n, 2),
            hit_length=f.new_zeros(n, 2),
            target_min=f.new_zeros(n, 2),
            measured_min=f.new_zeros(n, 2),
            first_by_wheel=torch.zeros(n, 2, dtype=torch.long, device=device),
            com_history=f.new_zeros(30, n),
            recent_pose=torch.zeros(100, n, dtype=torch.bool, device=device),
            recent_quality=f.new_zeros(100, n),
            extension_ticks=torch.zeros(n, 2, dtype=torch.long, device=device),
            load_height=f.clone(),
        )
        self.__dict__.update(self._unset, **self._zero)
        self.first_by_wheel.fill_(-1)
        self.duration = self.dwell.new_full((n,), p.HOLD_MS[1])

    @property
    def stair_ready(self):
        return self.impact & (self.tick - self.hit_tick >= self.handoff_delay_ticks)

    def reset(self, ids, level):
        for key, tensor in self._zero.items():
            if key not in ("recent_pose", "recent_quality", "com_history", "first_by_wheel"):
                tensor[ids] = 0
        for tensor in self._unset.values():
            tensor[ids] = -1
        self.first_by_wheel[ids] = -1
        self.com_history[:, ids] = 0
        self.recent_pose[:, ids] = False
        self.recent_quality[:, ids] = 0
        self.components[ids] = 0
        self.course_level[ids] = level
        self.duration[ids] = p.HOLD_MS[1]

    def select_duration(self, ids, draw):
        options = self.duration.new_tensor(p.HOLD_MS)
        self.duration[ids] = options[(draw * len(p.HOLD_MS)).long().clamp(0, len(p.HOLD_MS) - 1)]

    def begin_policy_step(self):
        self.reward.zero_()

    def observe_contact(self, tick, wheel_wall, speed, *, approach, invalid):
        """Latch from the first solved wheel/riser sample, independent of geometry lookup."""
        self.tick = tick
        self.contact_fault |= invalid & (approach | self.impact)
        sensed = (wheel_wall >= 5.0) & ~invalid[:, None]
        touch = approach & ~self.impact & ~self.contact_fault & sensed.any(-1)
        self.hit_tick.masked_fill_(touch, tick)
        self.impact |= touch
        self.first_by_wheel.masked_fill_(
            (self.first_by_wheel < 0) & sensed & self.impact[:, None], tick
        )
        self.impact_speed.copy_(torch.where(touch, self.last_speed, self.impact_speed))
        self.last_speed.copy_(speed)
        self.approach_ticks.add_(approach)
        return touch

    def observe(self, s, *, touch, stair):
        tick = self.tick
        self.stair_ticks.add_(stair)
        self.com_ref.copy_(torch.where(touch, self.com_history.median(0).values, self.com_ref))
        self.com_history[tick % 30].copy_(s.com_height)
        # The plant starts on the lower plane well before the 30 ms window.
        self.com_ref.copy_(
            torch.where(touch & (self.approach_ticks <= 30), s.com_height, self.com_ref)
        )
        self.heading_hit.copy_(torch.where(touch, s.heading, self.heading_hit))
        for stored, value in ((self.hit_bottom, s.wheel_bottom), (self.hit_length, s.length)):
            stored.copy_(torch.where(touch[:, None], value, stored))

        active = (
            stair & self.impact & ~self.contact_fault & ~self.dead & (self.first_adoption_ms >= 0)
        )
        live = active & s.geometry_valid
        elapsed = tick - self.hit_tick
        before = live & ~self.crossed
        preclear = self.impact & s.geometry_valid & ~self.crossed & ~self.dead
        rear = s.wheel_rear.amin(-1)
        over = (rear >= -0.005) & (s.wheel_bottom.amin(-1) >= -0.010)
        clear = before & over
        self.clear_tick.masked_fill_(clear, tick)
        self.crossed |= clear
        after = live & self.crossed & ~clear
        self.front_at_clear.copy_(torch.where(clear, s.front, self.front_at_clear))
        self.last_forward.copy_(torch.where(clear, s.vx, self.last_forward))

        load_sum = s.wheel_load.sum(-1)
        min_load = s.wheel_load.amin(-1)
        share = load_sum / s.up_total.clamp_min(1e-6)
        supported = live & over & (min_load >= 2) & (load_sum >= 0.60 * s.weight) & (share >= 0.70)
        new_load = supported & (self.load_tick < 0)
        self.load_tick.masked_fill_(new_load, tick)
        self.dwell.copy_(torch.where(supported, self.dwell + 1, 0))
        old_peak = self.load_peak.clone()
        torch.maximum(self.load_peak, self.dwell, out=self.load_peak)
        new_hold = live & (self.hold_tick < 0) & (self.dwell >= 50) & (rear >= p.REAR_MARGIN)
        holding = live & (self.hold_tick >= 0)
        self.hold_tick.masked_fill_(new_hold, tick)
        self.held_load_ticks.add_(holding & supported)
        hold_age = tick - self.hold_tick

        yaw = wrap(s.heading - self.heading_hit)
        fore_offset = s.wheel_fore.abs().amax(-1)
        settled_height = (s.root_height >= p.HOLD_HEIGHT[0]) & (s.root_height <= p.HOLD_HEIGHT[1])
        receive = (
            settled_height
            & (fore_offset <= 0.10)
            & (s.swing.abs().amax(-1) <= p.MAX_SWING)
            & (s.pitch.abs() <= 0.174533)
            & (s.roll.abs() <= 0.174533)
            & (yaw.abs() <= 0.174533)
            & (s.omega <= 1.2)
            & (s.vx.abs() <= 0.45)
            & (s.vy.abs() <= 0.20)
        )
        self.recent_pose[tick % 100].copy_(holding & receive & supported & (rear >= p.REAR_MARGIN))
        load50 = supported & (old_peak < 50) & (self.dwell >= 50)
        self.load50_tick.masked_fill_(load50, tick)
        self.height_at_load50 |= load50 & settled_height
        since50 = tick - self.load50_tick
        height_followup = live & (self.load50_tick >= 0) & (since50 > 0) & (since50 <= 100)
        self.load_height.add_(height_followup & settled_height)
        loss = (self.load_tick >= 0) & ~supported
        net_air = s.net_gap.amin(-1)
        true_air = loss & (s.wheel_load.amax(-1) <= 0.5) & (net_air > 0.0005)
        torch.maximum(self.air_peak, torch.where(after & true_air, net_air, 0.0), out=self.air_peak)
        during_load_peak = live & (self.load_tick >= 0) & (tick - self.load_tick <= 250)
        torch.maximum(
            self.postload_height,
            torch.where(during_load_peak, s.root_height, 0.0),
            out=self.postload_height,
        )

        # The same executed geometry supplies both progress and anti-cheat costs.
        tip = (-s.pitch_rate).clamp_min(0)
        rise = (s.wheel_bottom - self.hit_bottom) / (-self.hit_bottom).clamp_min(0.05)
        near_face = ((s.wheel_center >= -0.20) & (s.wheel_center <= 0.08)).all(-1)
        if self.productive_placement:
            lift_score = productive_lift(rise, self.hit_length, s.length, s.pitch, tip)
            cross_score = forward_placement(rear, s.wheel_bottom)
            cross = torch.where(before, cross_score, self.cross_peak)
        else:
            lift_score = rise.amin(-1).clamp(0, 1)
            elevated = s.wheel_bottom.amin(-1) >= -0.018
            cross = torch.where(
                before & elevated, ((rear + 0.08) / 0.075).clamp(0, 1), self.cross_peak
            )
        lift = torch.where(before & near_face, lift_score, self.lift_peak)
        lift_gain = (lift - self.lift_peak).clamp_min(0)
        torch.maximum(self.lift_peak, lift, out=self.lift_peak)
        cross_gain = (cross - self.cross_peak).clamp_min(0)
        torch.maximum(self.cross_peak, cross, out=self.cross_peak)

        sweep = (-s.wheel_fore).amax(-1).clamp_min(0)
        self.rear_peak.copy_(torch.maximum(self.rear_peak, torch.where(preclear, sweep, 0.0)))
        self.tip_peak.copy_(torch.maximum(self.tip_peak, torch.where(preclear, tip, 0.0)))
        # A negative initial minimum is not a valid target. Reinitialize it on
        # the first physical adopted step; the previous Motion target isn't taught.
        initial_target = (self.target_min == 0).all(-1)
        prior_min = torch.where(initial_target[:, None], s.target_length, self.target_min)
        torch.minimum(prior_min, s.target_length, out=prior_min)
        self.target_min.copy_(torch.where(before[:, None], prior_min, self.target_min))
        goal_extension = s.target_length - prior_min
        driven_extension = (s.extension_power > 0) & (s.target_length > s.length + 0.008)
        extends = (goal_extension > 0.005) | driven_extension
        self.extension_ticks.copy_(
            torch.where(before[:, None] & extends, self.extension_ticks + 1, 0)
        )
        self.extension |= (self.extension_ticks >= 20).any(-1)
        if self.productive_placement:
            measured = torch.where(initial_target[:, None], s.length, self.measured_min)
            measured = measured.minimum(s.length)
            self.measured_min.copy_(torch.where(before[:, None], measured, self.measured_min))
            extension_cost = executed_extension_cost(goal_extension, s.length - measured)
            forward_weight = (
                SUPPORT_FORWARD_COST_FRACTION
                if self.support_priority
                else forward_cost_fraction(self.load_peak)
            )
        else:
            extension_cost = excess(goal_extension, 0.005, 0.005) + driven_extension * excess(
                s.target_length - s.length, 0.008, 0.008
            )
            forward_weight = 1.0
        self.tucked |= before & ((self.hit_length - s.length).amin(-1) >= 0.025)

        com_delta = s.com_height - self.com_ref
        self.com_low.copy_(torch.minimum(self.com_low, torch.where(live, com_delta, 0.0)))
        torch.maximum(self.com_drop, torch.where(live, -com_delta, 0.0), out=self.com_drop)
        torch.maximum(self.com_rise, torch.where(live, com_delta, 0.0), out=self.com_rise)
        front = (s.front - self.front_at_clear).clamp_min(0)
        front_gain = (front - self.front_peak).clamp_min(0)
        self.front_peak.copy_(torch.maximum(self.front_peak, torch.where(after, front, 0.0)))
        forward = s.vx.clamp_min(0)
        accel = (forward - self.last_forward.clamp_min(0)).clamp_min(0)
        self.last_forward.copy_(torch.where(after, s.vx, self.last_forward))

        load = (
            0.55 * (min_load / (0.30 * s.weight)).clamp(0, 1)
            + 0.30 * (load_sum / (0.60 * s.weight)).clamp(0, 1)
            + 0.15 * (share / 0.70).clamp(0, 1)
        )
        under = q(fore_offset, 0.08)
        com = q(com_delta, 0.035)
        low_h = q(s.root_height - 0.215, 0.025)
        heading = q(yaw, 0.174533)
        velocity = q(s.vx, 0.20) * q(s.vy, 0.16)
        posture = q(s.pitch, 0.14) * q(s.roll, 0.14) * q(s.omega, 1.0)
        if self.support_priority:
            credit = support_credit(
                min_load, load_sum, share, s.weight, over=over, supported=supported
            )
            build_support = (
                0.001
                * after
                * ~holding
                * credit
                * (0.45 + 0.35 * under + 0.15 * com + 0.05 * low_h)
            )
            hold_load = credit * supported
        else:
            build_support = (
                0.001 * after * ~holding * load * (0.45 + 0.25 * under + 0.20 * com + 0.10 * low_h)
            )
            hold_load = load
        milestones = sum(
            fraction * (live & (old_peak < dwell) & (self.load_peak >= dwell))
            for dwell, fraction in zip(p.MILESTONES_MS, p.MILESTONE_FRACTIONS, strict=True)
        )
        if self.support_priority:
            milestones = milestones * support_milestone_timing(tick - self.clear_tick)
        else:
            milestones = (
                milestones
                * (-(self.clear_tick - self.hit_tick).clamp_min(0) / 550).exp()
                * (-(tick - self.clear_tick).clamp_min(0) / 300).exp()
            )
        hold_quality = hold_load * (
            0.35
            + 0.20 * under
            + 0.15 * (0.60 * com + 0.40 * low_h)
            + 0.12 * heading
            + 0.10 * velocity
            + 0.08 * posture
        )
        self.recent_quality[tick % 100].copy_(torch.where(holding, hold_quality, 0.0))
        hard_air = after & true_air & (net_air >= p.GAP_LIMIT)
        # Store the same raw last-100 ms scoring rule for timeout/finish.
        self._add_reward(
            lift_highwater=lift_gain,
            clear_highwater=cross_gain,
            rear_sweep=0.001 * before * excess(sweep, 0.20, 0.05),
            active_extension=0.001 * before * extension_cost.mean(-1),
            tip_rate=0.001
            * (before * (1 + 0.5 * (s.wheel_bottom.amin(-1) >= -0.030)) + 0.55 * after * ~supported)
            * excess(tip, 1.50, 1.50),
            pitch=0.001 * live * excess(s.pitch.abs(), 0.60, 0.15),
            roll=0.001 * live * excess(s.roll.abs(), 0.32, 0.15),
            asymmetry=0.001
            * before
            * q(s.wheel_fore[:, 0] - s.wheel_fore[:, 1], 0.08)
            * ((s.length[:, 0] - s.length[:, 1]) / 0.08).square(),
            time=0.001 * before,
            build_support=build_support,
            support_deficit=0.001 * after * ~supported if self.support_priority else self.zero,
            net_air=0.001 * after * true_air * (net_air / p.GAP_LIMIT).square(),
            net_air_event=hard_air & ~self.was_air,
            com_motion=0.001
            * after
            * (
                0.35 * excess(-com_delta, 0.035, 0.035)
                + 0.25 * excess(com_delta, 0.020, 0.020)
                + 0.25 * excess(com_delta - self.com_low, 0.045, 0.045)
                + 0.15 * excess(s.com_vz, 0.35, 0.35)
            ),
            nonmain_load=0.001
            * after
            * (
                nonmain_load_cost(s.up_total, load_sum, s.weight)
                if self.productive_placement
                else excess((s.up_total - load_sum) / s.weight, 0.15, 0.15)
            ),
            forward_speed=0.001 * after * forward_weight * (forward / 0.60).square(),
            forward_accel=after * forward_weight * accel / 0.20,
            front_peak=after * forward_weight * front_gain / 0.10,
            rear_reserve=0.001 * after * excess(-rear, -p.REAR_MARGIN, 0.05),
            rear_speed=0.001 * after * excess(-s.vx, 0.20, 0.20),
            front_excess=0.001 * after * excess(s.front, 0.50, 0.20),
            hold_quality=0.001 * holding * hold_quality,
            support_loss=0.001
            * holding
            * ~supported
            * ((s.net_gap.amax(-1) > 0.0005) | (s.wheel_load.amax(-1) > 0.5)),
            yaw_drift=0.001 * holding * (yaw / 0.174533).square(),
            lateral_speed=0.001 * holding * (s.vy / 0.20).square(),
            load_milestones=milestones,
        )
        self.was_air.copy_(hard_air)

        # Domain safety wins even on the nominally successful deadline tick.
        self.rear_lost.copy_(torch.where(after & (rear < 0), self.rear_lost + 1, 0))
        protected = active & (
            (s.pitch.abs() >= 0.85)
            | (s.roll.abs() >= 0.50)
            | (live & (s.chassis_up >= 0.30 * s.weight))
            | (live & self.crossed & ((s.root_height < 0.11) | (self.rear_lost >= 10)))
        )
        end_hold = holding & (hold_age >= self.duration)
        ratio = self.held_load_ticks / hold_age.clamp_min(1)
        successful = (
            end_hold
            & supported
            & receive
            & (rear >= p.REAR_MARGIN)
            & (self.recent_pose.sum(0) >= 90)
            & (ratio >= 0.90)
        )
        missed = (
            self.impact
            & ~self.dead
            & (
                (~self.crossed & (elapsed >= p.TIMEOUT_MS[0]))
                | ((self.hold_tick < 0) & (elapsed >= p.TIMEOUT_MS[1]))
            )
        )
        pending_end = protected | end_hold | missed
        keep_success = successful & ~protected & ~missed
        self.dead |= pending_end
        self.guard |= protected
        self.stood |= keep_success
        # Do not estimate an unobserved late height or exclude failed short windows.
        self.joint_pass |= (
            keep_success
            & (self.clear_tick - self.hit_tick < 350)
            & (self.rear_peak <= 0.25)
            & ~self.extension
            & (self.air_peak < p.GAP_LIMIT)
            & self.height_at_load50
            & (self.load_height >= 51)
        )

    def _add_reward(self, **terms):
        # Pass only named, dimensionless per-tick terms; unused terminal terms are zero.
        by_name = torch.stack(tuple(terms.get(name, self.zero) for name in self.term_names), dim=-1)
        scaled = by_name * self.weights
        self.components.add_(scaled)
        amount = scaled.sum(-1)
        self.reward.add_(amount)
        self.episode_return.add_(amount)

    def terminal_decision(self, safety_end, *, controlled):
        guard = self.guard | (safety_end & self.impact)
        no_hit = ~self.impact & (self.approach_ticks >= 6000)
        return Outcome(
            self.dead | safety_end | no_hit,
            self.stood & controlled & ~guard,
            guard,
        )

    def finish(self, safety_end, *, controlled, decision=None):
        d = (
            self.terminal_decision(safety_end, controlled=controlled)
            if decision is None
            else decision
        )
        ended = d.ended & ~self.finalized
        self.finalized |= ended
        d = Outcome(ended, d.success & ended, d.guard)
        missed = d.ended & self.impact & ~d.guard & ~d.success
        if self.support_priority:
            missed = missed * (1.0 + (UNCLEARED_MISS_MULTIPLIER - 1.0) * ~self.crossed)
        self._add_reward(
            terminal_success=d.ended
            * d.success
            * (
                1
                + 2
                * self.recent_quality.mean(0)
                * (self.held_load_ticks / (self.tick - self.hold_tick).clamp_min(1)).clamp(0, 1)
            ),
            terminal_guard=d.ended & d.guard,
            terminal_missed=missed,
        )
        self._count(d)
        return d.ended, d.success

    def _count(self, d):
        e, g, s = d.ended, d.guard, d.success
        core = (
            e,
            e & self.impact,
            e & self.tucked,
            e & self.crossed,
            s,
            torch.where(e & self.impact, self.impact_speed, 0.0),
        )
        pair_hit = (self.first_by_wheel >= 0).all(-1)
        times = self.first_by_wheel[:, 0] - self.first_by_wheel[:, 1]
        # Model right is geometric left.
        left = pair_hit & (times > 5)
        right = pair_hit & (times < -5)
        together = pair_hit & (times.abs() <= 5)
        counted = e & self.impact
        buckets = []
        for idx, (lo, hi) in enumerate(zip(p.SPEED_BOUNDS[:-1], p.SPEED_BOUNDS[1:], strict=True)):
            b = (
                counted
                & (self.impact_speed >= lo)
                & (self.impact_speed < hi if idx < 2 else self.impact_speed <= hi)
            )
            buckets.extend(
                b & bit
                for bit in (
                    self.impact,
                    self.crossed,
                    g,
                    s,
                    self.joint_pass & s,
                    left,
                    right,
                    together,
                    self.load_peak >= 10,
                    self.load_peak >= 25,
                    self.load_peak >= 50,
                )
            )
        groups = (
            counted & ~self.tucked & ~self.crossed & ~g,
            counted & self.tucked & ~self.crossed & ~g,
            counted & ~self.crossed & g,
            counted & self.crossed & ~s,
            s,
        )
        returns = [
            x for mask in groups for x in (mask, torch.where(mask, self.episode_return, 0.0))
        ]
        start = len(core) + len(buckets) + len(returns)
        self.ended[:, :start].index_add_(
            0, self.course_level, torch.stack((*core, *buckets, *returns), dim=-1).double()
        )
        self.components_ended.add_((self.components * e[:, None]).sum(0).double())
        observations = (
            (self.clear_tick - self.hit_tick, e & self.crossed),
            (self.rear_peak, counted),
            (self.tip_peak, counted),
            (self.load_tick - self.hit_tick, e & (self.load_tick >= 0)),
            (self.postload_height, e & (self.load_tick >= 0)),
            (self.com_drop, counted),
            (self.com_rise, counted),
            (self.air_peak, e & (self.load_tick >= 0)),
            (self.first_adoption_ms, e & (self.first_adoption_ms >= 0)),
        )
        for (resolution, bins), (value, mask) in zip(p.METRICS.values(), observations, strict=True):
            which = (value / resolution).long().clamp(0, bins - 1)
            self.ended.view(-1).index_add_(
                0, self.course_level * len(self.fields) + start + which, mask.double()
            )
            start += bins

    def drain_counts(self):
        values = self.ended.tolist()
        self.ended.zero_()
        return values

    def drain_components(self):
        values = dict(zip(self.term_names, self.components_ended.tolist(), strict=True))
        self.components_ended.zero_()
        return values
