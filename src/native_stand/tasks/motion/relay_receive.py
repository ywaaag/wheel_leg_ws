"""Independent Motion's measured catch, rise and launch contract."""

import math

import torch

from .maneuver_program import RELAY_HEIGHT_RAMP_MS, relay_times
from .scale_corrections import replace_density

VERSION = "motion_flat_relay_receive_v2"
SPEEDS = (1.2, 1.5, 2.0)
DT = 0.01
SUPPORT_STEPS = 6
VELOCITY_STEPS = 5
HEIGHT_ERROR_M = 0.015
CATCH_DEADLINE_S = 0.45
RISE_DEADLINE_S = 0.75
LAUNCH_DEADLINE_S = 1.8
LOAD_FRACTION = 0.60
ATTITUDE_LIMIT = math.radians(5)
# Height bins in every level; amplitude increases independently of DR.
POSE_HEIGHTS = (0.20, 0.22, 0.24, 0.25, 0.26, 0.28)
LEVELS = (
    # roll, pitch, fore/aft hip offset, roll/pitch angular rate, vertical speed
    (0.025, 0.047, 0.025, 0.20, 0.055),
    (0.045, 0.070, 0.039, 0.36, 0.085),
    (0.061, 0.096, 0.055, 0.52, 0.120),
)


def quality(load, weight_n, posture, clearance, planar_velocity):
    """World-Z main wheel load; standing weight is read after reset DR."""
    load_fraction = load.sum(-1) / weight_n
    support = (load > 2.0).all(-1) & (load_fraction >= LOAD_FRACTION) & (clearance > 0)
    stable = (
        support
        & (posture[:, :2].abs().amax(-1) <= ATTITUDE_LIMIT)
        & (posture[:, 9] <= 0.8)
        & (planar_velocity[:, 1].abs() <= 0.20)
    )
    return stable, load_fraction


class Response:
    """GPU state for the command and normal completed-episode window."""

    def __init__(self, n, device):
        def missing(*shape):
            return torch.full((n, *shape), -1.0, device=device)

        self.height = torch.full((n,), 0.25, device=device)
        self.speed = torch.zeros_like(self.height)
        self.catch = missing()
        self.rise = missing()
        self.launch = missing()
        self.high = missing()
        self.start_x = missing()
        self.launch_x = missing()
        self.first_hit_s = missing(len(SPEEDS))
        self.first_hit_x = missing(len(SPEEDS))
        self.thresholds = self.height.new_tensor(SPEEDS)
        self.support_steps = torch.zeros(n, dtype=torch.long, device=device)
        self.high_steps = self.support_steps.clone()
        self.speed_steps = torch.zeros_like(self.first_hit_s, dtype=torch.long)
        self.distance = torch.zeros_like(self.height)
        self.last_position = torch.full_like(self.height, float("nan"))
        self.rise_initial_height = missing()
        self.launch_initial_speed = missing()

    def reset(self, ids):
        for field in (
            self.catch,
            self.rise,
            self.launch,
            self.high,
            self.start_x,
            self.launch_x,
            self.first_hit_s,
            self.first_hit_x,
            self.rise_initial_height,
            self.launch_initial_speed,
        ):
            field[ids] = -1
        for field in (self.support_steps, self.high_steps, self.speed_steps, self.distance):
            field[ids] = 0
        self.last_position[ids] = float("nan")

    def observe(
        self,
        age,
        cohort,
        *,
        alive,
        ended,
        state,
        healthy,
        planar_velocity,
        forward_position,
        command,
    ):
        # age is the post-physics Motion-owned clock. Synthetic return owns
        # its first action. Other cohorts keep the original command schedule.
        low = cohort == 4
        focus = (cohort > 0) & alive
        _, nominal_rise, _, nominal_launch = relay_times(cohort, age)
        rise_begin = torch.where(low, torch.zeros_like(age), nominal_rise)
        # Forward distance along the reset lane. Accumulate only positive
        # progress, so stopping by first backing up cannot erase the overrun.
        forward = planar_velocity[:, 0]
        forward_step = torch.where(
            torch.isfinite(self.last_position),
            (forward_position - self.last_position).clamp_min(0),
            0,
        )
        self.last_position.copy_(forward_position)
        self.distance.add_(torch.where(focus, forward_step, 0))
        start = focus & (self.start_x < 0) & (age + 1e-5 >= rise_begin)
        self.start_x.copy_(torch.where(start, self.distance - forward_step, self.start_x))
        height_at_start = torch.where(low, self.height, state[:, 6])
        self.rise_initial_height.copy_(
            torch.where(start, height_at_start, self.rise_initial_height)
        )
        eligible = focus & ~ended & (age - rise_begin <= 3.0)
        self.support_steps.copy_(torch.where(eligible & healthy, self.support_steps + 1, 0))
        caught = low & eligible & (self.catch < 0) & (self.support_steps >= SUPPORT_STEPS)
        self.catch.copy_(torch.where(caught, age, self.catch))
        self.rise.copy_(torch.where(caught, age, self.rise))
        high = (
            eligible
            & (self.start_x >= 0)
            & healthy
            & ((state[:, 6] - 0.40).abs() <= HEIGHT_ERROR_M)
        )
        self.high_steps.copy_(torch.where(high, self.high_steps + 1, 0))
        height_reached = (self.high < 0) & (self.high_steps >= SUPPORT_STEPS)
        self.high.copy_(torch.where(height_reached, age, self.high))
        # Early nominal command start remains visible for statistics even
        # if height failed; it cannot grant speed credit without measured support/height.
        normal_launch = ~low & (age + 1e-5 >= nominal_launch) & (self.high_steps >= SUPPORT_STEPS)
        low_launch = low & (self.rise >= 0) & (age - self.rise >= RELAY_HEIGHT_RAMP_MS / 1000)
        low_launch &= self.high_steps >= SUPPORT_STEPS
        launch = eligible & (self.launch < 0) & (low_launch | normal_launch)
        self.launch.copy_(torch.where(launch, age, self.launch))
        self.launch_x.copy_(torch.where(launch, self.distance, self.launch_x))
        self.launch_initial_speed.copy_(torch.where(launch, forward, self.launch_initial_speed))
        requested = command[:, None] + 1e-5 >= self.thresholds
        reached = (
            high[:, None]
            & (self.launch[:, None] >= 0)
            & (age[:, None] > self.launch[:, None] + 1e-5)
            & (self.launch_initial_speed[:, None] < self.thresholds)
            & requested
            & (forward[:, None] >= self.thresholds)
        )
        self.speed_steps.copy_(torch.where(reached, self.speed_steps + 1, 0))
        first = (self.first_hit_s < 0) & (self.speed_steps >= VELOCITY_STEPS)
        self.first_hit_s.copy_(torch.where(first, age[:, None], self.first_hit_s))
        self.first_hit_x.copy_(torch.where(first, self.distance[:, None], self.first_hit_x))

    def end(self, ids, cohort, endpoint):
        # Return the numerators plus denominators, not averages across averages.
        high, launch, catch = self.high[ids], self.launch[ids], self.catch[ids]
        _, rise, _, _ = relay_times(cohort, high)
        begin = torch.where(cohort == 4, 0.0, rise)
        valid_height = (high >= begin) & (cohort != 3)
        hit_time, hit_position = self.first_hit_s[ids], self.first_hit_x[ids]
        hit = hit_time >= 0
        offered = endpoint[:, None] >= self.thresholds
        catch_ok = (catch >= 0) & (catch <= CATCH_DEADLINE_S)
        start_height = self.rise_initial_height[ids]
        expected = torch.where(cohort == 1, 0.25, torch.where(cohort == 2, 0.34, self.height[ids]))
        valid_start = (start_height >= 0) & ((start_height - expected).abs() <= 0.02)
        valid_height &= valid_start
        rise_ok = valid_height & (high - begin <= RISE_DEADLINE_S)
        velocity = torch.where(endpoint >= 2.0, hit_time[:, 2], hit_time[:, 1])
        speed_ok = (velocity >= 0) & (velocity - launch <= LAUNCH_DEADLINE_S)
        pass_ = speed_ok & ((cohort == 3) | rise_ok) & ((cohort != 4) | catch_ok)
        return pass_, torch.cat(
            (
                torch.stack(
                    (
                        catch_ok.float(),
                        torch.where(catch_ok, catch, 0.0),
                        valid_height.float(),
                        torch.where(valid_height, high - begin, 0.0),
                        (launch >= 0).float(),
                        valid_start.float(),
                        torch.where(valid_start, start_height, 0.0),
                    ),
                    -1,
                ),
                offered.float(),
                hit.float(),
                torch.where(hit, hit_time - launch[:, None], 0.0),
                torch.where(hit, hit_position - self.launch_x[ids, None], 0.0),
                torch.where(hit, hit_time - begin[:, None], 0.0),
                torch.where(hit, hit_position - self.start_x[ids, None], 0.0),
            ),
            -1,
        )


WINDOW_COLUMNS = 7 + 6 * len(SPEEDS)


def report(count, data, *, receive=False):
    caught, catch_time, raised, raise_time, launched, valid_start, height_start = data[:7]
    result = dict(
        offered_episodes=int(count),
        actual_height_reached_episodes=int(raised),
        actual_raise_time_s=raise_time / raised if raised else None,
        eligible_entry_height_episodes=int(valid_start),
        actual_entry_height_m=height_start / valid_start if valid_start else None,
        launch_offered_by_schedule_episodes=int(launched),
        speed_thresholds=[],
    )
    if receive:
        result.update(
            catch_deadline_s=CATCH_DEADLINE_S,
            caught_episodes=int(caught),
            catch_fraction=caught / count if count else None,
            actual_catch_time_s=catch_time / caught if caught else None,
        )
    rates = zip(*(data[i : i + 3] for i in range(7, WINDOW_COLUMNS, 3)), strict=True)
    for speed, (offered, hit, launch_t, launch_m, initial_t, initial_m) in zip(
        SPEEDS, rates, strict=True
    ):
        result["speed_thresholds"].append(
            dict(
                threshold_mps=speed,
                attempted_episodes=int(offered),
                reached_episodes=int(hit),
                reached_fraction=hit / offered if offered else None,
                time_from_launch_s=launch_t / hit if hit else None,
                forward_travel_from_launch_m=launch_m / hit if hit else None,
                time_from_entry_s=initial_t / hit if hit else None,
                forward_travel_from_entry_m=initial_m / hit if hit else None,
            )
        )
    return result


def _wide_narrow(error, wide, narrow):
    return 0.75 / (1 + (error / wide).square()) + 0.25 * torch.exp(-(error / narrow).square())


def reward(result, age, cohort, state, posture, load, load_fraction, command, endpoints, response):
    # Time in low/unstable posture costs reward; actual support grades all three
    # signals. A projected command height or unsupported jump earns no speed bonus.
    focus = (cohort > 0) & result["eligible"]
    _, rise, _, _ = relay_times(cohort, age)
    begin = torch.where(cohort == 4, 0.0, rise)
    receive = cohort == 4
    reach = focus & (age >= begin) & (age - begin <= 2.3)
    balance = (load.amin(-1) / 8.0).clamp(0, 1) * (load_fraction / LOAD_FRACTION).clamp(0, 1)
    balance *= _wide_narrow(posture[:, :2].norm(dim=-1), 0.14, 0.045)
    catch = receive & reach & (response.catch < 0)
    # A bounded capture cue pays for both wheels accepting weight in a level pose.
    density = torch.where(catch, 2.8 * balance - 0.5, 0.0)
    raise_active = reach & (cohort != 3) & (~receive | (response.rise >= 0))
    height_error = state[:, 6] - 0.40
    density += torch.where(
        raise_active, 3.0 * balance * _wide_narrow(height_error, 0.06, 0.012) - 0.4, 0.0
    )
    launched = response.launch >= 0
    # Smooth progress matters for low-speed starts. Limit over-speed credit with
    # the tracking kernel; keep the existing effort and high-frequency penalties.
    speed_error = state[:, 7] - command[:, 0]
    speed_progress = (state[:, 7] / endpoints.clamp_min(0.1)).clamp(0, 1)
    height_gate = _wide_narrow(height_error, 0.045, 0.015)
    density += torch.where(
        reach & launched,
        3.0 * balance * height_gate * speed_progress * _wide_narrow(speed_error, 0.65, 0.20),
        0.0,
    )
    # A small bounded cost on forward travel during unready receive, not a
    # brake command. It cannot be reduced by moving backward.
    density -= torch.where(
        receive & reach & ~launched,
        0.4 * (response.distance / 0.50).clamp(0, 1),
        0.0,
    )
    # Reuse established scalable height reward column; keep the named density
    # separately available without changing the common reward storage shape.
    old = result["density"][:, result["fields"].index("height")].clone()
    replace_density(result, "height", old + density)
    result["motion_relay_density"] = density
