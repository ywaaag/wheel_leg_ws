"""Jump v9: real support, inertial heading and touchdown quality; all privileged."""

import math

import numpy as np
import torch

from . import relay, relay_height

SPEEDS = (0.0, 0.5, 1.0, 1.5, 2.0)
SUPPORT_LIMIT_MS = (80, 50, 30)
WINDOW_MIN_BATCHES = 2
ANCHOR_MIN = 256
# Per speed anchor: count, caught, joint gate, physical fault, sufficient entry.
COURSE_FIELDS = ("attempted", "caught", "joint_quality", "plant_fault", "entry_ready")
AGE_MS = (0, 10, 20, 30)
(
    _,
    SHAPE,
    SUPPORT,
    RECONTACT,
    HEADING,
    SLOW,
    OVERLOAD,
    DOWN,
    BOUNCE,
    CAUGHT,
    FAILURE,
    RISE,
    CLEARANCE,
    EXTRA_RISE,
    EXTRA_CLEARANCE,
) = relay.ROBUST_WEIGHTS
PROCESS_DEBIT_LIMIT = 12.0
ANGLE_IN_DEG = 180 / math.pi
assert abs(SHAPE + SUPPORT + RECONTACT + HEADING + SLOW) <= PROCESS_DEBIT_LIMIT
assert FAILURE == relay.FAILURE
COMBOS = ((0.85, 1.10, 0.50), (1.15, 0.90, 0.80))
MIN_HIGH_SPEED_ENTRY = 1.8


def sample_cohort(rng, n, level, *, targeted=False):
    """Balance speed and age first; then draw a coherent whole-episode DR row."""
    groups = rng.permutation(np.arange(n) % len(SPEEDS))
    # Use the same equal-mass speed bins even for fractional commands, but
    # keep exact anchors for course gates.
    speed = np.empty(n)
    bounds = (0.0, 0.25, 0.75, 1.25, 1.75, 2.0)
    for i, v in enumerate(SPEEDS):
        rows = rng.permutation(np.flatnonzero(groups == i))
        count = round(0.60 * len(rows))
        speed[rows[:count]] = v
        speed[rows[count:]] = rng.uniform(bounds[i], bounds[i + 1], len(rows) - count)
    if targeted:
        if level != 2:
            raise ValueError("The targeted Jump continuation starts in C")
        return _targeted_cohort(rng, speed, groups)
    # Draw the categorical age quotas with at most one row of rounding, even
    # when the environment count does not divide by the number of ages.
    weights = ((0.05, 0.15, 0.75, 0.05), (0.15, 0.25, 0.40, 0.20), (0.25,) * 4)[level]
    cut = np.rint(n * np.cumsum(weights)).astype(int)
    ages = rng.permutation(np.repeat(AGE_MS, np.diff(np.r_[0, cut])))
    spring = rng.uniform(*((0.95, 1.05), (0.85, 1.15), (0.75, 1.25))[level], n)
    mass = rng.uniform(*((0.97, 1.03), (0.92, 1.08), (0.88, 1.12))[level], n)
    mu = rng.uniform(*((0.48, 0.65), (0.42, 0.90), (0.38, 1.05))[level], n)
    yaw = np.zeros(n)
    if level:
        chosen = rng.permutation(n)[: round(n * (0.10 if level == 1 else 0.15))]
        limit = 0.10 if level == 1 else 0.15
        yaw[chosen] = rng.uniform(-limit, limit, len(chosen))
    if level == 2:
        # Approximately 10% per cluster, drawn only from the 30 ms quota.
        # Do not replace speed/age labels or over-sample the lowest speeds.
        eligible = rng.permutation(np.flatnonzero(ages == 30))
        take = round(0.10 * n)
        candidates = np.concatenate((eligible[2 * take :], np.flatnonzero(ages != 30)))
        physical_anchors = rng.permutation(candidates)[:take]
        spring[physical_anchors], mass[physical_anchors], mu[physical_anchors] = (1.0, 1.0, 0.5)
        for rows, s, m, f in (
            (eligible[:take], 0.85, 1.10, 0.50),
            (eligible[take : 2 * take], 1.15, 0.90, 0.80),
        ):
            spring[rows] = rng.uniform(s - 0.025, s + 0.025, len(rows))
            mass[rows] = rng.uniform(max(m - 0.015, 0.88), min(m + 0.015, 1.12), len(rows))
            mu[rows] = rng.uniform(f - 0.025, f + 0.025, len(rows))
    return speed, groups, ages, spring, mass, mu, yaw


def _targeted_cohort(rng, speed, groups):
    n = len(speed)
    # Exact global age quotas and a balanced age rotation within each speed bin.
    ages = np.empty(n, dtype=np.int64)
    spring = rng.uniform(0.80, 1.20, n)
    mass = rng.uniform(0.90, 1.10, n)
    mu = rng.uniform(0.40, 1.00, n)
    yaw = np.zeros(n)
    age_offset = 0
    age_order = rng.permutation(AGE_MS)
    for speed_bin in range(len(SPEEDS)):
        ids = rng.permutation(np.flatnonzero(groups == speed_bin))
        ages[ids] = age_order[(np.arange(len(ids)) + age_offset) % len(AGE_MS)]
        age_offset += len(ids)
        oldest = ids[ages[ids] == 30]
        each = min(round(0.10 * len(ids)), len(oldest) // 2)
        for i, (s, m, f) in enumerate(COMBOS):
            selected = oldest[i * each : (i + 1) * each]
            spring[selected], mass[selected], mu[selected] = s, m, f
        other = rng.permutation(np.r_[ids[ages[ids] != 30], oldest[2 * each :]])
        neutral = round(0.10 * len(ids))
        anchors = other[:neutral]
        spring[anchors], mass[anchors], mu[anchors] = 1, 1, 0.5
        turning = other[neutral : neutral + round(0.15 * len(ids))]
        yaw[turning] = rng.uniform(-0.15, 0.15, len(turning))
    return speed, groups, ages, spring, mass, mu, yaw


def wrap(angle):
    return torch.atan2(angle.sin(), angle.cos())


def heading_form_errors(root, target, yaw_rate):
    """CAD forward is local -Z; conventional +z yaw increases to world -X."""
    x, y, z, w = root[:, 3:7].unbind(-1)
    fx, fy = -2 * (x * z + y * w), -2 * (y * z - x * w)
    fz = 2 * (x.square() + y.square()) - 1
    ox, oy, oz = root[:, -3:].unbind(-1)
    rate = oz - fz * (fx * ox + fy * oy) / (fx.square() + fy.square()).clamp_min(1e-4)
    yaw = torch.atan2(-fx, fy)
    return yaw, wrap(yaw - target), rate - yaw_rate


def project_velocity(velocity, target):
    s, c = target.sin(), target.cos()
    x, y = velocity[:, 0], velocity[:, 1]
    return -s * x + c * y, c * x + s * y


def failure_reward(discounted_prefix, discount):
    """Set the discounted return from the Jump trigger to exactly -20."""
    return (FAILURE - discounted_prefix) / discount


class RobustProgress(relay_height.WholeHeightProgress):
    """Independent support, heading, landing and settlement state on the device."""

    shape_budget = -SHAPE

    def __init__(self, ref, level, gamma):
        super().__init__(ref)
        self.limit = SUPPORT_LIMIT_MS[level]
        self.gamma = gamma
        for name in (
            "any_gap_streak",
            "any_gap_ms",
            "heading_error",
            "yaw_rate_error",
            "heading_peak",
            "end_heading_peak",
            "yaw_rate_peak",
            "yaw_streak",
            "yaw_streak_peak",
            "landing_heading",
            "landing_down",
            "landing_drop",
            "last_vz",
            "last_z",
            "apex",
            "bounce",
            "heading_cost",
            "support_cost",
            "recontact_cost",
            "slow_cost",
            "discounted_prefix",
        ):
            setattr(self, name, torch.zeros_like(ref))
        self.discount = torch.ones_like(ref)
        self.entry_yaw = torch.zeros_like(ref)
        self.desired_rate = torch.zeros_like(ref)
        self.total_mass = torch.ones_like(ref)
        for name in (
            "drop_streak",
            "drop_ms",
            "prev_clear",
            "prev2_clear",
            "recontact_speed",
            "recontact_bw",
            "recontact_until",
        ):
            setattr(self, name, ref.new_zeros((len(ref), 2)))

    def start(self, sample, command_yaw, mass):
        self.entry_yaw.copy_(heading_form_errors(sample["root"], 0, 0)[0])
        self.desired_rate.copy_(command_yaw)
        self.total_mass.copy_(mass)
        self.prev_clear.copy_(sample["clearance"])
        self.prev2_clear.copy_(self.prev_clear)
        self.last_z.copy_(sample["COM"][:, 2])
        self.apex.copy_(self.last_z)
        self.last_vz.copy_(sample["COMv"][:, 2])

    def target_heading(self, elapsed):
        return self.entry_yaw + self.desired_rate * (0.001 * elapsed)

    def _heading(self, sample, ms, valid, *, touchdown=False):
        _, err, rate = heading_form_errors(
            sample["root"], self.target_heading(ms), self.desired_rate
        )
        self.heading_error.copy_(err)
        self.yaw_rate_error.copy_(rate)
        abs_err, abs_rate = err.abs(), rate.abs()
        torch.maximum(self.heading_peak, torch.where(valid, abs_err, 0.0), out=self.heading_peak)
        torch.maximum(self.yaw_rate_peak, torch.where(valid, abs_rate, 0.0), out=self.yaw_rate_peak)
        self.yaw_streak.copy_(torch.where(valid & (abs_rate > 0.8), self.yaw_streak + 1, 0.0))
        torch.maximum(self.yaw_streak_peak, self.yaw_streak, out=self.yaw_streak_peak)
        if ms >= 751 or touchdown:
            late = valid if ms >= 751 else valid & self.landed & (self.first_land_ms == ms)
            torch.maximum(
                self.end_heading_peak, torch.where(late, abs_err, 0), out=self.end_heading_peak
            )
        self.landing_heading.copy_(
            torch.where(
                valid & self.landed & (self.first_land_ms == ms), abs_err, self.landing_heading
            )
        )
        # A bounded rate cost, paid once per actual Jump frame.
        cost = 0.5 * ((abs_err - math.radians(4)) / math.radians(8)).clamp(0, 1) + 0.5 * (
            (abs_rate - 0.45) / 0.65
        ).clamp(0, 1)
        return torch.where(valid, cost * (-HEADING / 850.0), 0)

    def _charge(self, sample, ms, valid):
        loaded = sample["normal"] > 2.0
        charge = valid & ~self.taken & (self.streak == 0)
        descending = sample["COMv"][:, 2] < -0.06
        gap = charge[:, None] & descending[:, None] & ~loaded
        # A real 3 ms loss stays pending until force returns, even if the
        # chassis stopped descending in between. A negative deadline is
        # pending; a positive deadline bounds a 10 ms post-contact window.
        reunion = charge[:, None] & loaded & (self.recontact_until == -1)
        speed = (500 * (self.prev2_clear - sample["clearance"])).clamp_min(0)
        torch.maximum(
            self.recontact_speed, torch.where(reunion, speed, 0), out=self.recontact_speed
        )
        self.recontact_until.copy_(torch.where(reunion, ms + 9, self.recontact_until))
        bw = sample["normal"] / (9.81 * self.total_mass[:, None])
        seen = charge[:, None] & (self.recontact_until >= ms)
        torch.maximum(self.recontact_bw, torch.where(seen, bw, 0), out=self.recontact_bw)
        self.drop_streak.copy_(torch.where(gap, self.drop_streak + 1, 0))
        streak = self.drop_streak
        self.recontact_until.masked_fill_(streak >= 3, -1)
        self.drop_ms.add_(torch.where(streak == 3, 3.0, (streak > 3).to(streak.dtype)))
        self.any_gap_streak.copy_(torch.where(gap.any(-1), self.any_gap_streak + 1, 0))
        k = self.any_gap_streak
        self.any_gap_ms.add_(torch.where(k == 3, 3.0, (k > 3).to(k.dtype)))
        self.prev2_clear.copy_(self.prev_clear)
        self.prev_clear.copy_(sample["clearance"])
        cost = -SUPPORT * (self.drop_ms / 180).clamp_max(1).mean(-1)
        recontact = (-0.5 * RECONTACT) * (
            ((self.recontact_speed - 0.55) / 1.0).clamp(0, 1)
            + ((self.recontact_bw - 8) / 16).clamp(0, 1)
        ).mean(-1)
        previous = self.support_cost + self.recontact_cost
        self.support_cost.copy_(cost)
        self.recontact_cost.copy_(recontact)
        return cost + recontact - previous

    def process_reward(self, *args, **kwargs):
        before = self.process_cost.clone()
        base = super().process_reward(*args, **kwargs)
        limited = torch.maximum(base, -(self.shape_budget - before).clamp_min(0))
        self.process_cost.copy_(before - limited)
        return limited

    def tick(self, sample, ms, jump_ms, valid, forward, command, *, leg_q, observed, launch):
        reward = super().tick(
            sample,
            ms,
            jump_ms,
            valid,
            forward,
            command,
            leg_q=leg_q,
            observed=observed,
            launch=launch,
        )
        debit = self._charge(sample, ms, valid)
        heading = self._heading(sample, ms, valid, touchdown=True)
        self.heading_cost.add_(heading)
        slow = torch.where(self.taken, ((self.takeoff_ms - 360) / 80).clamp(0, 1) * -SLOW, 0.0)
        charge = slow - self.slow_cost
        self.slow_cost.copy_(slow)
        return reward - debit - heading - charge

    def return_flight(self, sample, ms, valid, forward, leg_q):
        flying = self.pending_flight()
        super().return_flight(sample, ms, valid, forward, leg_q)
        self._heading(sample, ms, valid & flying, touchdown=True)

    def track_landing(self, sample, elapsed_ms, valid):
        already_landed = self.landed.clone()
        super().track_landing(sample, elapsed_ms, valid)
        first = ~already_landed & self.landed
        vz = sample["COMv"][:, 2]
        # Full COM position is available throughout Jump and pending first flight.
        # The compact post-impact catch path needs only COM velocity/contact.
        if "COM" in sample:
            z = sample["COM"][:, 2]
            in_first_flight = valid & self.pending_flight()
            self.apex.masked_fill_(self.streak == 1, -torch.inf)
            torch.maximum(self.apex, torch.where(in_first_flight, z, self.apex), out=self.apex)
            self.landing_drop.copy_(
                torch.where(first, (self.apex - self.last_z).clamp_min(0), self.landing_drop)
            )
            self.last_z.copy_(z)
        self.landing_down.copy_(torch.where(first, (-self.last_vz).clamp_min(0), self.landing_down))
        self.last_vz.copy_(vz)
        age = elapsed_ms - self.first_land_ms
        use = valid & self.landed & (age >= 25) & (age <= 150)
        torch.maximum(self.bounce, torch.where(use, vz.clamp_min(0), 0), out=self.bounce)

    def quality_parts(self):
        head = torch.maximum(
            self.heading_peak / math.radians(8), self.end_heading_peak / math.radians(6)
        )
        head = torch.maximum(head, self.yaw_streak_peak / 19)
        support = self.limit / self.any_gap_ms.clamp_min(1)
        return head, support

    def form_quality(self):
        sym, level, shape = super().form_quality()
        head, support = self.quality_parts()
        return sym, level & (head <= 1), shape / head.clamp_min(1) * support.clamp_max(1).square()

    def landing_overload(self):
        vref = (2 * 9.81 * self.landing_drop).sqrt().clamp(1.2, 2.4)
        return self.land_peak / (self.total_mass * (9.81 + vref / 0.025))

    def terminal_reward(self, success, mass, *, launch=None):
        speed_ref = (0.75 * (2 * 9.81 * self.landing_drop).sqrt() + 0.10).clamp_min(1.30)
        landing = (
            -OVERLOAD / 10 * (self.landing_overload() - 2.0).clamp(0, 10)
            - DOWN * ((self.landing_down - speed_ref) / 0.75).clamp(0, 1)
            - BOUNCE * ((self.bounce - 0.25) / 0.65).clamp(0, 1)
        )
        return torch.where(success, CAUGHT + self.height_credit() - landing, 0.0)

    def height_credit(self):
        h, c = self.rise, self.whole
        height = RISE * h + CLEARANCE * c + EXTRA_RISE * (h - 0.25).clamp_min(0)
        height += EXTRA_CLEARANCE * (c - 0.44).clamp_min(0)
        return self.form_quality()[2] * height

    def settle(self, rewards, active, failed):
        settled = torch.where(
            failed, failure_reward(self.discounted_prefix, self.discount), rewards
        )
        settled = torch.where(active, settled, 0.0)
        self.discounted_prefix.add_(settled * self.discount)
        self.discount.mul_(self.gamma)
        return settled

    def total_debit(self):
        return (
            self.process_cost
            + self.heading_cost
            + self.support_cost
            + self.recontact_cost
            + self.slow_cost
        )

    def robust_memory(self):
        # Declared width, causal through transition and full-catch settlement.
        return torch.cat(
            (
                torch.stack(
                    (
                        self.entry_yaw.sin(),
                        self.entry_yaw.cos(),
                        self.heading_error,
                        self.yaw_rate_error,
                        self.heading_peak,
                        self.end_heading_peak,
                        self.yaw_rate_peak,
                        self.yaw_streak / 20,
                        self.yaw_streak_peak / 20,
                        self.any_gap_streak / 80,
                        self.any_gap_ms / 180,
                        self.landing_heading,
                        self.landing_down,
                        self.landing_drop,
                        self.last_z,
                        self.last_vz,
                        self.apex,
                        self.bounce,
                        self.discounted_prefix / 20,
                        self.discount,
                        self.heading_cost,
                        self.slow_cost,
                    ),
                    -1,
                ),
                self.drop_streak / 80,
                self.drop_ms / 180,
                self.prev_clear,
                self.prev2_clear,
                self.recontact_speed,
                self.recontact_bw / 20,
                self.recontact_until / 850,
            ),
            -1,
        )


(
    TARGET_SHAPE,
    LATERAL,
    PRE_TOUCH_ROLL,
    TOUCH_ROLL,
    RETURN_LATERAL,
    RETURN_ROLL,
    IMPACT,
    TOUCH_DOWN,
    REBOUND,
    LATE_HEIGHT_FRACTION,
) = relay.HARDENING_WEIGHTS[len(relay.ROBUST_WEIGHTS) :]
assert TARGET_SHAPE + LATERAL + PRE_TOUCH_ROLL + TOUCH_ROLL == -SHAPE


class HardeningProgress(RobustProgress):
    """Target contact and return quality without changing the 730D layout."""

    shape_budget = TARGET_SHAPE

    def __init__(self, ref, level, gamma):
        super().__init__(ref, level, gamma)
        for name in (
            "side_debit",
            "roll_debit",
            "pre_touch_roll_debit",
            "lateral_peak",
            "late_roll_peak",
            "touch_lateral",
            "touch_roll",
            "return_lateral",
            "return_roll",
        ):
            setattr(self, name, torch.zeros_like(ref))

    def lateral(self, sample, ms):
        return project_velocity(sample["COMv"], self.target_heading(ms))[1].abs()

    def tick(
        self, sample, ms, jump_ms, valid, forward, command, *, leg_q, observed, launch, lateral=None
    ):
        in_flight = self.taken & ~self.landed
        reward = super().tick(
            sample,
            ms,
            jump_ms,
            valid,
            forward,
            command,
            leg_q=leg_q,
            observed=observed,
            launch=launch,
        )
        lateral = self.lateral(sample, ms) if lateral is None else lateral.abs()
        side = ((lateral - 0.08) / 0.27).clamp(0, 1)
        steer = valid & (ms > relay.BLEND_MS)
        side_cost = torch.where(steer, (LATERAL / jump_ms) * side, 0)
        # CAD "tilt" is (pitch X, roll Z). Approximate the last 100 ms
        # causally using descending speed and the actual lowest main wheel.
        roll = sample["tilt"][:, 1].abs()
        fall_speed = -sample["COMv"][:, 2]
        near = valid & in_flight & (fall_speed > 0.15)
        near &= sample["clearance"].amin(-1) <= 0.10 * fall_speed + 0.015
        touch = valid & in_flight & self.landed
        level = ((roll - math.radians(0.5)) / math.radians(3.0)).clamp(0, 1)
        pre = torch.minimum(
            (PRE_TOUCH_ROLL - self.pre_touch_roll_debit).clamp_min(0),
            (PRE_TOUCH_ROLL / 100) * torch.where(near, level, 0),
        )
        self.pre_touch_roll_debit.add_(pre)
        roll_cost = pre + TOUCH_ROLL * torch.where(touch, level, 0)
        self.side_debit.add_(side_cost)
        self.roll_debit.add_(roll_cost)
        self._touch_readback(touch, lateral, roll)
        torch.maximum(self.lateral_peak, torch.where(valid, lateral, 0), out=self.lateral_peak)
        torch.maximum(
            self.late_roll_peak, torch.where(near | touch, roll, 0), out=self.late_roll_peak
        )
        return reward - side_cost - roll_cost

    def _touch_readback(self, first, lateral, roll):
        self.touch_lateral.copy_(torch.where(first, lateral, self.touch_lateral))
        self.touch_roll.copy_(torch.where(first, roll, self.touch_roll))

    def return_flight(self, sample, ms, valid, forward, leg_q, *, lateral):
        landed = self.landed.clone()
        super().return_flight(sample, ms, valid, forward, leg_q)
        self._touch_readback(self.landed & ~landed, lateral.abs(), sample["tilt"][:, 1].abs())

    def terminal_reward(self, success, mass, *, launch=None, handoff, jump_ms):
        # The measurements below are either causal first-flight memory already
        # in the v9 Critic, or the actual 850 ms frame. Nothing reaches the Actor.
        self.return_lateral.copy_(self.lateral(handoff, jump_ms))
        self.return_roll.copy_(handoff["tilt"][:, 1].abs())
        base = super().terminal_reward(success, mass, launch=launch)
        late = ((self.first_land_ms - (jump_ms - 35)) / 50.0).clamp(0, 1)
        bw = self.land_peak / (9.81 * self.total_mass)
        drop_speed = (2 * 9.81 * self.landing_drop).sqrt().clamp(1.2, 2.4)
        cost = (
            RETURN_LATERAL * ((self.return_lateral - 0.15) / 0.30).clamp(0, 1)
            + RETURN_ROLL * ((self.return_roll - math.radians(1)) / math.radians(3)).clamp(0, 1)
            + IMPACT * ((bw - 40) / 25).clamp(0, 1)
            + TOUCH_DOWN * ((self.landing_down - (0.8 * drop_speed + 0.10)) / 0.80).clamp(0, 1)
            + REBOUND * ((self.bounce - 0.15) / 0.45).clamp(0, 1)
            + LATE_HEIGHT_FRACTION * late * self.height_credit()
        )
        return torch.where(success, base - cost, 0)

    def total_debit(self):
        return super().total_debit() + self.side_debit + self.roll_debit


def summarise(air, course, speed, age, entered, caught, form, failed, plant_fault, entry_speed):
    """Fixed-size on-device reductions, returned with exact-anchor curriculum rows."""
    landed = entered & air.landed
    heading, support = air.quality_parts()
    quality = form & (support >= 1) & (air.rise >= course.target_m)
    quality &= air.whole >= course.clearance_target_m
    attempted = torch.ones_like(entered)
    ready = entered & ((speed - entry_speed).abs() <= 0.30)
    ready &= (speed != 2) | (entry_speed >= MIN_HIGH_SPEED_ENTRY)
    events = torch.stack((attempted, caught, quality, plant_fault, ready))
    bands = (2 * speed + 0.5).long().clamp(0, len(SPEEDS) - 1)
    exact = 2 * speed == bands
    same_speed = bands[None, :] == speed.new_tensor(range(len(SPEEDS)))[:, None]
    anchor_counts = ((same_speed & exact).unsqueeze(1) & events).sum(-1)
    partitions = torch.cat(
        (attempted[None, :], same_speed, age[None, :] == age.new_tensor(AGE_MS)[:, None])
    )
    flags = torch.stack((attempted, entered, entered & air.taken, caught, quality, plant_fault))
    counts = (partitions.unsqueeze(1) & flags).sum(-1)
    impact = air.land_peak / (9.81 * air.total_mass)
    statistics = {
        "charge_missing_ms": (air.any_gap_ms, entered),
        "charge_loss_left_ms": (air.drop_ms[:, 0], entered),
        "charge_loss_right_ms": (air.drop_ms[:, 1], entered),
        "charge_recontact_speed_m_s": (air.recontact_speed.amax(-1), entered),
        "charge_recontact_peak_BW": (air.recontact_bw.amax(-1), entered),
        "heading_peak_deg": (air.heading_peak * ANGLE_IN_DEG, entered),
        "heading_at_landing_deg": (air.landing_heading * ANGLE_IN_DEG, landed),
        "heading_last_100ms_or_touchdown_deg": (air.end_heading_peak * ANGLE_IN_DEG, entered),
        "heading_rate_peak_rad_s": (air.yaw_rate_peak, entered),
        "landing_down_m_s": (air.landing_down, landed),
        "landing_impact_BW": (impact, landed),
        "landing_normalized_overload": (air.landing_overload(), landed),
        "landing_bounce_m_s": (air.bounce, landed),
        "height_quality": (air.form_quality()[2], caught),
        "process_debit": (air.total_debit(), entered),
        "failure_discounted_return": (air.discounted_prefix, failed),
        "caught_COM_rise_m": (air.rise, caught),
        "caught_whole_clearance_m": (air.whole, caught),
    }
    if isinstance(air, HardeningProgress):
        statistics.update(
            entry_speed_m_s=(entry_speed, entered),
            jump_side_speed_peak_m_s=(air.lateral_peak, entered),
            landing_side_speed_m_s=(air.touch_lateral, landed),
            landing_roll_deg=(air.touch_roll * ANGLE_IN_DEG, landed),
            final_approach_to_ground_roll_peak_deg=(air.late_roll_peak * ANGLE_IN_DEG, landed),
            handoff_side_speed_m_s=(air.return_lateral, entered),
            handoff_roll_deg=(air.return_roll * ANGLE_IN_DEG, entered),
            first_touch_ms=(air.first_land_ms.float(), landed),
        )
    values = torch.stack([v for v, _ in statistics.values()])
    masks = partitions.unsqueeze(1) & torch.stack([m for _, m in statistics.values()])
    samples = masks.sum(-1)
    means = torch.where(masks, values, 0).sum(-1) / samples.clamp_min(1)
    maxima = torch.where(masks, values, -torch.inf).amax(-1)
    impact_masks = partitions & landed
    impact_n = impact_masks.sum(-1)
    ordered = torch.where(impact_masks, impact, torch.inf).sort().values
    ranks = (impact_n[:, None].clamp_min(1) - 1) * impact.new_tensor([0.5, 0.9])
    quantiles = torch.lerp(
        ordered.gather(1, ranks.floor().long()),
        ordered.gather(1, ranks.ceil().long()),
        ranks.frac(),
    )
    other_counts = torch.stack(((entered & (support >= 1)).sum(), (entered & (heading <= 1)).sum()))
    # Ship one small packed tensor; no per-row or per-statistic synchronizations.
    packed = torch.cat(
        (
            anchor_counts.flatten(),
            other_counts,
            torch.cat((counts, samples, means, maxima, impact_n[:, None], quantiles), -1).flatten(),
        )
    ).cpu()
    cut = anchor_counts.numel()
    anchors = packed[:cut].long().reshape(anchor_counts.shape).tolist()
    support_count, heading_count = map(int, packed[cut : cut + 2].tolist())
    labels = ("attempted", "entered", "takeoff", "caught", "qualified", "plant_fault")
    m = len(statistics)
    rows = packed[cut + 2 :].view(len(partitions), -1).tolist()

    def record(row):
        metrics = dict(zip(labels, map(int, row[: len(labels)]), strict=True))
        n, mean, peak = (row[len(labels) + i * m : len(labels) + (i + 1) * m] for i in range(3))
        metrics.update(
            {
                key: {"samples": int(size), "mean": avg, "max": top} if size else None
                for key, size, avg, top in zip(statistics, n, mean, peak, strict=True)
            }
        )
        metrics.update(
            impact_peak_p50_BW=row[-2] if row[-3] else None,
            impact_peak_p90_BW=row[-1] if row[-3] else None,
        )
        return metrics

    return anchors, dict(
        support_limit_ms=air.limit,
        support_within_limit=support_count,
        heading_within_limit=heading_count,
        overall=record(rows[0]),
        by_speed=[
            dict(command_m_s=v, **record(row)) for v, row in zip(SPEEDS, rows[1:6], strict=True)
        ],
        by_age=[
            dict(actor_age_ms=v, **record(row)) for v, row in zip(AGE_MS, rows[6:], strict=True)
        ],
        anchor_counts=[
            dict(command_m_s=v, **dict(zip(COURSE_FIELDS, a, strict=True)))
            for v, a in zip(SPEEDS, anchors, strict=True)
        ],
    )


def targeted_entry_counts(speed, age, mass, mu, spring, entry, entered, caught, air):
    """Counts for exact 2 m/s within the replay cohort, with no per-row CPU copy."""
    exact = speed == 2
    ready = entered & (entry >= MIN_HIGH_SPEED_ENTRY) & ((2 - entry).abs() <= 0.30)
    groups = {
        "all": exact,
        **{f"age_{i}ms": exact & (age == i) for i in AGE_MS},
        "mass_gt_1p05": exact & (mass > 1.05),
        "friction_lt_0p50": exact & (mu < 0.50),
        "nominal_mechanics": exact & (mass == 1) & (mu == 0.5) & (spring == 1),
        "heavy_soft_30ms": exact & (age == 30) & (spring == 0.85) & (mass == 1.10) & (mu == 0.50),
        "light_hard_30ms": exact & (age == 30) & (spring == 1.15) & (mass == 0.90) & (mu == 0.80),
    }
    flags = torch.stack(
        (
            torch.ones_like(entered),
            entered,
            ready,
            caught,
            entered & (air.return_lateral <= 0.15),
            entered & air.landed & (air.first_land_ms > 850),
        )
    )
    counts = (torch.stack(tuple(groups.values()))[:, None] & flags).sum(-1).tolist()
    return {
        key: dict(
            zip(
                (
                    "attempted",
                    "entered",
                    "entry_ready",
                    "caught",
                    "return_lateral_le_0p15",
                    "touch_after_850ms",
                ),
                values,
                strict=True,
            )
        )
        for key, values in zip(groups, counts, strict=True)
    }


class RobustCourse:
    levels = ("light_support_heading", "medium_support_heading", "full_field_dr")
    height_targets = (0.25, 0.26, 0.26)
    clearance_targets = (0.44, 0.45, 0.45)
    force_full_catch = True  # never train on a 750 ms proxy
    approach_extra_ms = 0

    def __init__(self, *, targeted=False):
        self.version = relay.HARDENING_COURSE if targeted else relay.ROBUST_COURSE
        self.level = 2 if targeted else 0
        self.batches = self.consecutive = self.fresh_batches = 0
        self.counts = [[0] * len(COURSE_FIELDS) for _ in SPEEDS]
        self.last_window = None

    @property
    def target_m(self):
        return self.height_targets[self.level]

    @property
    def clearance_target_m(self):
        return self.clearance_targets[self.level]

    def record(self, rows, *, reused=False):
        if reused:
            return
        _validate_counts(rows)
        self.fresh_batches += 1
        self.batches += 1
        for a, b in zip(self.counts, rows, strict=True):
            for i, x in enumerate(b):
                a[i] += x
        if self.batches < WINDOW_MIN_BATCHES or any(row[0] < ANCHOR_MIN for row in self.counts):
            return
        caught_pct, quality_pct = ((80, 45), (85, 50), (85, 50))[self.level]
        passes = all(
            100 * caught >= caught_pct * n
            and 100 * quality >= quality_pct * n
            and 200 * faults <= n
            and (i != 4 or 5 * ready >= 4 * n)
            for i, (n, caught, quality, faults, ready) in enumerate(self.counts)
        )
        self.last_window = dict(
            level=self.level, qualified=passes, counts=self.counts, batches=self.batches
        )
        self.consecutive = self.consecutive + 1 if passes else 0
        if self.level < 2 and self.consecutive == 2:
            self.level += 1
            self.consecutive = 0
        self.counts = [[0] * len(COURSE_FIELDS) for _ in SPEEDS]
        self.batches = 0

    def state_dict(self):
        return dict(
            version=self.version,
            level=self.level,
            batches=self.batches,
            consecutive=self.consecutive,
            counts=[row.copy() for row in self.counts],
            fresh_batches=self.fresh_batches,
            last_window=self.last_window,
            fields=list(COURSE_FIELDS),
            speed_anchors=list(SPEEDS),
        )

    def restore(self, state):
        if (
            state["version"] != self.version
            or tuple(state["fields"]) != COURSE_FIELDS
            or tuple(state["speed_anchors"]) != SPEEDS
            or type(state["level"]) is not int
            or not 0 <= state["level"] <= 2
            or (self.version == relay.HARDENING_COURSE and state["level"] != 2)
            or any(
                type(state[k]) is not int or state[k] < 0
                for k in ("batches", "consecutive", "fresh_batches")
            )
            or (state["level"] < 2 and state["consecutive"] > 1)
            or state["fresh_batches"] < state["batches"]
        ):
            raise ValueError("Invalid v9 course continuation")
        _validate_counts(state["counts"])
        self.level, self.batches, self.consecutive, self.fresh_batches = (
            state[k] for k in ("level", "batches", "consecutive", "fresh_batches")
        )
        self.counts = [row.copy() for row in state["counts"]]
        self.last_window = state["last_window"]


def _validate_counts(rows):
    if len(rows) != len(SPEEDS) or any(
        len(r) != len(COURSE_FIELDS)
        or any(type(v) is not int or not 0 <= v <= r[0] for v in r)
        or r[2] > r[1]
        for r in rows
    ):
        raise ValueError("Expected five exact nonnegative completed Jump anchor counts")
