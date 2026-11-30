"""Motion's ordered, real-contact downhill curriculum and policy-step rewards."""

from __future__ import annotations

import math

import torch

AXIS = "downhill020"
RISERS = (1, 3, 6, 10)
MAX_RISERS = RISERS[-1]
RISE_M = 0.20
TREAD_M = 0.30
WIDTH_M = 2.4
APPROACH_M = 2.2
RUNOUT_M = 4.0
EXTENDED_RUNOUT_M = 8.0
SPAWN_DISTANCE_M = (0.85, 1.30)
SPEED_MPS = 1.0
PROGRESSIVE_STAGES = ((1, 0.5), (3, 0.5), (3, 0.8), (6, 0.8), (6, 1.0), (10, 1.0))
OUTCOME_SPEED_MPS = 2.0
OUTCOME_STAGES = tuple((n, OUTCOME_SPEED_MPS) for n in RISERS)
# The neutral 0.275 m pose reaches 0.206 m behind the base, below the
# preceding high tread. Keep that linkage clear before approaching the next lip.
TRANSITION_SPAWN_M = (0.035, 0.067)
REBOUND_LIMIT_MPS = 0.25
REBOUND_WINDOW_MS = 350
HEIGHT_M = 0.34
SUPPORT_DWELL_MS = 20
AIR_LIMIT_MS = 300
FLIGHT_DIAGNOSTIC_MS = 500
LIP_CONTACT_HISTORY_MS = 25
BUFFER_MS = 180
FINISH_DWELL_STEPS = 50
FINISH_WINDOW_MS = 10 * FINISH_DWELL_STEPS
FINISH_MIN_SUPPORT_MS = 470  # >=94% of 1 kHz ticks in 500 ms window
FINISH_MAX_UNLOADED_GAP_MS = 15
FINISH_DEADLINE_MS = 1000
RUNOUT_DEADLINE_MS = 2000
SPEED_TOLERANCE_MPS = 0.20
ANGLE_PEAK = math.radians(12)
ANGLE_RMS = math.radians(5)
FINAL_ANGLE_PEAK = math.radians(5)
WHEEL_MIN_N = 2.0
BODY_MIN_N = 2.0
WEIGHT_FRACTION = 0.60
SCENE_KEY = "motion_downhill_scene"
EVIDENCE_KEY = "motion_downhill_physical_evidence"
METRICS = (
    "all_treads",
    "body_contact",
    "guide_contact",
    "skipped",
    "long_air",
    "distance_m",
    "observed_speed",
    "speed_mps",
    "speed_mae_mps",
    "roll_rms_rad",
    "pitch_rms_rad",
    "roll_peak_rad",
    "pitch_peak_rad",
    "wheel_force_peak_N",
    "settled",
    "settle_s",
    "final_speed_mps",
    *(f"tread_{i}_confirmed" for i in range(1, MAX_RISERS + 1)),
)
PROGRESSIVE_METRICS = (
    "actual_final_tread",
    "lip_windows",
    "lip_to_contact_ms",
    "rebound_peak_mps",
    "rebound_height_m",
)
OUTCOME_METRICS = (
    "runout_reached",
    "runout_dual_loaded",
    "fall_risers_peak",
    "max_unloaded_ms",
    "skipped_contact_treads",
)


def geometry_configuration(*, extended_runout=False):
    return {
        "version": "motion_downhill020x030_v2" if extended_runout else "motion_downhill020x030_v1",
        "risers": list(RISERS),
        "rise_m": RISE_M,
        "tread_m": TREAD_M,
        "width_m": WIDTH_M,
        "approach_m": APPROACH_M,
        "runout_m": EXTENDED_RUNOUT_M if extended_runout else RUNOUT_M,
        "spawn_distance_m": list(SPAWN_DISTANCE_M),
    }


def reward_configuration(*, progressive=False, outcome=False, jitter_tolerant=False):
    fields = {
        "version": "motion_downhill_contact_catch_v1",
        "speed_mps": SPEED_MPS,
        "height_m": HEIGHT_M,
        "support_wheel_min_N": WHEEL_MIN_N,
        "support_weight_fraction": WEIGHT_FRACTION,
        "support_dwell_ms": SUPPORT_DWELL_MS,
        "absorption_ms": BUFFER_MS,
        "unsupported_limit_ms": AIR_LIMIT_MS,
        "finish_hold_ms": FINISH_DWELL_STEPS * 10,
        "finish_deadline_ms": FINISH_DEADLINE_MS,
        "speed_tolerance_mps": SPEED_TOLERANCE_MPS,
        "descent_roll_pitch_rms_deg": 5,
        "descent_roll_pitch_peak_deg": 12,
        "finish_roll_pitch_peak_deg": 5,
    }
    if progressive or outcome:
        del fields["speed_mps"]
        fields.update(
            version="motion_downhill_contact_catch_v2",
            stages=[list(x) for x in PROGRESSIVE_STAGES],
            transition_spawn_before_lip_m=list(TRANSITION_SPAWN_M),
            wheel_contact="rigid",
            rebound_window_ms=REBOUND_WINDOW_MS,
            rebound_limit_mps=REBOUND_LIMIT_MPS,
        )
    if outcome:
        for key in (
            "unsupported_limit_ms",
            "descent_roll_pitch_rms_deg",
            "descent_roll_pitch_peak_deg",
        ):
            del fields[key]
        fields.update(
            version=(
                "motion_downhill_bidirectional_runout_catch_v5"
                if jitter_tolerant
                else "motion_downhill_bidirectional_runout_catch_v4"
            ),
            stages=[list(x) for x in OUTCOME_STAGES],
            command_directions=[-1, 1],
            finish_deadline_ms=RUNOUT_DEADLINE_MS,
            long_air_diagnostic_ms=FLIGHT_DIAGNOSTIC_MS,
            speed_tolerance_fraction=0.20,
            acceptance_surface="both_main_wheels_on_bottom_runout",
            skipped_treads_are_diagnostic=True,
        )
        if jitter_tolerant:
            fields.update(
                finish_support_window_ms=FINISH_WINDOW_MS,
                finish_support_min_ms=FINISH_MIN_SUPPORT_MS,
                finish_max_unloaded_gap_ms=FINISH_MAX_UNLOADED_GAP_MS,
            )
    return fields


def episode_steps(risers, start_tread, speed, *, outcome=False):
    """Upper bound from the worst reset distance plus roll-out and landing time."""
    distance = TRANSITION_SPAWN_M[1] if start_tread > 0 else SPAWN_DISTANCE_M[1]
    extra = 300 if outcome else 200  # 1 s traversal slack + 2 s runout in v7
    return math.ceil(extra + 100 * (distance + (risers - start_tread - 1) * TREAD_M) / abs(speed))


def tread_index(forward, risers):
    # At the edge the height directly below is the lower tread. The tiny
    # tolerance absorbs world-origin rounding; exact riser contact is separate.
    return (torch.floor((forward + 1e-6) / TREAD_M).long() + 1).clamp_min(0).minimum(risers)


class Progress:
    """Rows are the fixed downhill cohort, updated on the existing 1 ms clock."""

    def __init__(self, risers, *, speed=SPEED_MPS, start_tread=None, outcome=False):
        self.risers = risers
        self.speed = speed
        self.progressive = start_tread is not None
        self.outcome = outcome
        self.air_limit_ms = FLIGHT_DIAGNOSTIC_MS if outcome else AIR_LIMIT_MS
        self.speed_tolerance = (
            (speed.abs() * 0.20).clamp_min(SPEED_TOLERANCE_MPS) if outcome else SPEED_TOLERANCE_MPS
        )
        self.start_tread = torch.zeros_like(risers) if start_tread is None else start_tread
        z = torch.zeros_like
        self.started = z(risers, dtype=torch.bool)
        self.fresh_tick = z(risers)
        self.confirmed = z(risers)
        self.rewarded = z(risers)
        self.streak = z(risers)
        self.touched = z(risers)
        self.touch_tick = z(risers).fill_(-1)
        self.final_touch_tick = self.touch_tick.clone()
        self.final_tick = self.touch_tick.clone()
        self.final_streak = z(risers)
        self.final_support_ms = z(risers)
        self.final_support_samples = z(risers)
        self.final_support_cursor = z(risers)
        self.final_support_window = risers.new_zeros(
            (len(risers), FINISH_WINDOW_MS), dtype=torch.bool
        )
        self.final_unloaded_streak = z(risers)
        self.air_streak = z(risers)
        self.air_tread = z(risers)
        self.airborne_since = self.touch_tick.clone()
        self.last_main_tick = self.touch_tick.clone()
        self.last_main_tread = z(risers)
        self.long_air = self.started.clone()
        self.body_hit = self.started.clone()
        self.guide_hit = self.started.clone()
        self.skipped = self.started.clone()
        self.invalid = self.started.clone()
        self.final_rewarded = self.started.clone()
        self.air = self.started.clone()
        self.buffer = self.started.clone()
        self.height_transition = self.started.clone()
        f = self.risers.new_zeros(self.risers.shape, dtype=torch.float32)
        self.final_speed = f.clone()
        self.guide = f.clone()
        self.peak_force = f.clone()
        self.step_peak_force = f.clone()
        self.initial_y = f.clone()
        self.forward_distance = f.clone()
        self.speed_count = f.clone()
        self.speed_sum = f.clone()
        self.speed_error_sum = f.clone()
        self.load = f.new_zeros(len(f), 2)
        self.next_load = self.load.clone()
        self.buffer_load = self.load.clone()
        self.final_load = self.load.clone()
        self.angle_sq_sum = self.load.clone()
        self.angle_peak = self.load.clone()
        self.columns = torch.arange(MAX_RISERS + 1, device=f.device)
        self._time_fields = (
            self.touch_tick,
            self.final_touch_tick,
            self.final_tick,
            self.airborne_since,
            self.last_main_tick,
        )
        self._reset_fields = (
            self.started,
            self.confirmed,
            self.rewarded,
            self.streak,
            self.touched,
            self.final_streak,
            self.final_support_ms,
            self.final_support_samples,
            self.final_support_cursor,
            self.final_support_window,
            self.final_unloaded_streak,
            self.air_streak,
            self.air_tread,
            self.last_main_tread,
            self.long_air,
            self.body_hit,
            self.guide_hit,
            self.skipped,
            self.invalid,
            self.final_rewarded,
            self.air,
            self.buffer,
            self.height_transition,
            self.final_speed,
            self.guide,
            self.peak_force,
            self.step_peak_force,
            self.forward_distance,
            self.speed_count,
            self.speed_sum,
            self.speed_error_sum,
            self.load,
            self.next_load,
            self.buffer_load,
            self.final_load,
            self.angle_sq_sum,
            self.angle_peak,
        )
        if self.progressive:
            self.lip_tick = self.touch_tick.clone()
            self.lip_leaving = self.started.clone()
            self.rebound_window = self.started.clone()
            self.lip_windows = z(risers)
            self.lip_to_contact = f.clone()
            self.rebound_speed = f.clone()
            self.rebound_height = f.clone()
            self.step_rebound_speed = f.clone()
            self.step_rebound_height = f.clone()
            self._time_fields += (self.lip_tick,)
            self._reset_fields += (
                self.lip_leaving,
                self.rebound_window,
                self.lip_windows,
                self.lip_to_contact,
                self.rebound_speed,
                self.rebound_height,
                self.step_rebound_speed,
                self.step_rebound_height,
            )

        if outcome:
            self.tread_ticks = z(risers[:, None].expand(-1, MAX_RISERS + 1))
            self.tread_seen = z(self.tread_ticks, dtype=torch.bool)
            self.deepest = z(risers)
            self.runout_reached = self.started.clone()
            self.runout_loaded = self.started.clone()
            self.fall_risers_peak = z(risers)
            self.runout_tick = self.touch_tick.clone()
            self.max_unloaded_ms = z(risers)
            self._time_fields += (self.runout_tick,)
            self._reset_fields += (
                self.tread_ticks,
                self.tread_seen,
                self.deepest,
                self.runout_reached,
                self.runout_loaded,
                self.fall_risers_peak,
                self.max_unloaded_ms,
            )

    def reset(self, ids, tick, y):
        for field in self._time_fields:
            field[ids] = -1
        for field in self._reset_fields:
            field[ids] = 0
        self.fresh_tick[ids] = tick
        self.initial_y[ids] = y
        if self.progressive:
            # This is the start surface, never a confirmed tread or touchdown.
            self.touched[ids] = self.start_tread[ids]
        if self.outcome:
            self.deepest[ids] = self.start_tread[ids]
            self.rewarded[ids] = self.start_tread[ids]

    def supported(self, loads, weight):
        return (loads >= WHEEL_MIN_N).all(-1) & (loads.sum(-1) >= WEIGHT_FRACTION * weight)

    def native(
        self,
        tick,
        *,
        loads,
        body,
        guide,
        invalid,
        base_y,
        wheel_y,
        vz,
        weight,
        base_z=None,
        runout_load=None,
    ):
        fresh = tick > self.fresh_tick
        self.invalid |= fresh & invalid
        self.body_hit |= fresh & (body > BODY_MIN_N)
        self.guide_hit |= fresh & (guide > BODY_MIN_N)
        self.guide.copy_(torch.where(fresh, guide, 0.0))
        loads = torch.where((fresh & ~invalid)[:, None, None], loads, 0.0)
        self.load.copy_(loads.sum(-1))
        combined = self.load.sum(-1)
        self.peak_force.copy_(torch.maximum(self.peak_force, combined))
        self.step_peak_force.copy_(torch.maximum(self.step_peak_force, combined))

        last_confirmed = self.deepest if self.outcome else self.start_tread + self.confirmed
        next_tread = (last_confirmed + 1).minimum(self.risers)
        pending = last_confirmed < self.risers
        self.next_load.copy_(loads.gather(2, next_tread[:, None, None].expand(-1, 2, 1))[:, :, 0])
        if self.outcome:
            native_runout = torch.where((fresh & ~invalid)[:, None], runout_load, 0.0)
            self.final_load.copy_(native_runout)
            arrived = fresh & ~invalid & (base_y >= self.risers * TREAD_M)
            arrived &= (wheel_y.amin(-1) >= self.risers * TREAD_M) & ~self.failed()
            self.runout_reached |= arrived
            # Passing the vertical plane in flight is not physical arrival.
            # Start the recovery clock only at a real main-wheel touchdown.
            first_support = self.runout_reached & (native_runout >= WHEEL_MIN_N).any(-1)
            self.runout_tick.copy_(
                torch.where(first_support & (self.runout_tick < 0), tick, self.runout_tick)
            )
            # Both filtered physical contact points must lie on the runout,
            # even if the root or a wheel center is already beyond the lip.
            self.runout_loaded |= fresh & self.supported(native_runout, weight)
        else:
            self.final_load.copy_(
                loads.gather(2, self.risers[:, None, None].expand(-1, 2, 1))[:, :, 0]
            )
        final_supported = fresh & self.supported(self.final_load, weight)
        self.final_unloaded_streak.copy_(
            torch.where(
                fresh,
                torch.where(final_supported, 0, self.final_unloaded_streak + 1),
                self.final_unloaded_streak,
            )
        )
        reset_support = fresh & (self.final_unloaded_streak > FINISH_MAX_UNLOADED_GAP_MS)
        if reset_support.any():
            self.final_support_window[reset_support] = False
            self.final_support_samples.masked_fill_(reset_support, 0)
            self.final_support_cursor.masked_fill_(reset_support, 0)
            self.final_support_ms.masked_fill_(reset_support, 0)
        active_support = fresh & ~reset_support
        if active_support.any():
            idx = active_support.nonzero(as_tuple=True)[0]
            cur = self.final_support_cursor[idx]
            self.final_support_window[idx, cur] = final_supported[idx]
            self.final_support_cursor[idx] = (cur + 1) % FINISH_WINDOW_MS
            self.final_support_samples[idx] = (self.final_support_samples[idx] + 1).clamp_max(
                FINISH_WINDOW_MS
            )
            self.final_support_ms[idx] = self.final_support_window[idx].sum(-1)
        supported = self.supported(loads.transpose(1, 2), weight[:, None])
        if self.outcome:
            ready = supported & (self.columns > self.start_tread[:, None]) & ~self.failed()[:, None]
            self.tread_ticks.copy_(torch.where(ready, self.tread_ticks + 1, 0))
            self.tread_seen |= self.tread_ticks >= SUPPORT_DWELL_MS
            self.confirmed.copy_(self.tread_seen.sum(-1))
            self.deepest.copy_(
                torch.where(self.tread_seen, self.columns, self.start_tread[:, None]).amax(-1)
            )
            self.skipped |= self.deepest - self.start_tread > self.confirmed
        else:
            jumped_over = (supported & (self.columns > next_tread[:, None])).any(-1)
            self.skipped |= fresh & pending & jumped_over & ~self.failed()
            ready = pending & self.supported(self.next_load, weight) & ~self.failed()
            self.streak.copy_(torch.where(ready, self.streak + 1, 0))
            advanced = self.streak >= SUPPORT_DWELL_MS
            self.confirmed.add_(advanced)
            self.streak.masked_fill_(advanced, 0)

        # Each genuinely contacted lower surface can trigger the cushion once.
        # Old tread contacts, contact chatter and reversals cannot extend it.
        touched = torch.where((loads > WHEEL_MIN_N).any(1), self.columns, 0).amax(-1)
        new_surface = touched > self.touched
        self.touch_tick.copy_(torch.where(new_surface, tick, self.touch_tick))
        self.touched.copy_(torch.maximum(touched, self.touched))
        self.buffer_load.copy_(
            loads.gather(2, self.touched[:, None, None].expand(-1, 2, 1))[:, :, 0]
        )
        final_landing = (touched == self.risers) & (self.final_touch_tick < 0)
        self.final_touch_tick.copy_(torch.where(final_landing, tick, self.final_touch_tick))

        earliest = torch.minimum(base_y, wheel_y.amin(-1))
        furthest = torch.maximum(base_y, wheel_y.amax(-1))
        self.started |= fresh & (furthest >= self.start_tread * TREAD_M)
        next_lip = (next_tread - 1) * TREAD_M
        unloaded = (self.load < WHEEL_MIN_N).all(-1)
        rear_wheel = wheel_y.amin(-1)
        carrying_surfaces = loads.amax(dim=1) >= WHEEL_MIN_N
        highest = torch.where(carrying_surfaces, self.columns, MAX_RISERS + 1).amin(-1)
        on_main = highest <= self.risers
        self.last_main_tick.copy_(torch.where(on_main, tick, self.last_main_tick))
        self.last_main_tread.copy_(torch.where(on_main, highest, self.last_main_tread))
        recent_main = (self.last_main_tick >= 0) & (
            tick - self.last_main_tick <= LIP_CONTACT_HISTORY_MS
        )
        # A low force on the approach or a bounce on this tread cannot start
        # another grace window. Both wheels have to leave the next real lip.
        if self.outcome:
            # A lower landing can skip earlier unconfirmed treads. Only a
            # later real upper contact can start a new bounded flight.
            departure_tread = self.last_main_tread + 1
            next_lip = self.last_main_tread * TREAD_M
            upper_history = recent_main & (self.last_main_tread < self.risers)
        else:
            departure_tread = next_tread
            upper_history = recent_main & (self.last_main_tread == next_tread - 1)
        left_lip = (rear_wheel >= next_lip) & (rear_wheel < next_lip + TREAD_M)
        begin_fall = (
            fresh
            & pending
            & unloaded
            & left_lip
            & (vz < 0)
            & upper_history
            & (self.air_tread < departure_tread)
            & ~self.failed()
        )
        self.air_tread.copy_(torch.where(begin_fall, departure_tread, self.air_tread))
        self.airborne_since.copy_(torch.where(begin_fall, tick, self.airborne_since))
        losing_support = fresh & unloaded & self.started
        if self.outcome:
            losing_support &= ~self.failed()
        self.air_streak.copy_(torch.where(losing_support, self.air_streak + 1, 0))
        overdue = self.air_streak > self.air_limit_ms
        if self.outcome:
            self.max_unloaded_ms.copy_(torch.maximum(self.max_unloaded_ms, self.air_streak))
            flight = (self.airborne_since >= 0) & (self.touched < self.air_tread)
            overdue |= flight & unloaded & (tick - self.airborne_since >= self.air_limit_ms)
            overdue &= ~self.failed()
            landed = new_surface & (self.airborne_since >= 0) & (touched >= self.air_tread)
            fall = torch.where(landed, touched - self.air_tread + 1, 0)
            self.fall_risers_peak.copy_(torch.maximum(self.fall_risers_peak, fall))
        self.long_air |= overdue & (self.final_tick < 0)
        # Brief upper-lip recontact doesn't reset this clock or re-arm it.
        in_flight = (
            fresh
            & unloaded
            & ~self.failed()
            & (self.airborne_since >= 0)
            & (self.touched < self.air_tread)
        )
        self.air.copy_(
            in_flight
            if self.outcome
            else in_flight & (tick - self.airborne_since < self.air_limit_ms)
        )
        self.buffer.copy_((self.touch_tick >= 0) & (tick - self.touch_tick < BUFFER_MS))
        base_tread = tread_index(base_y, self.risers)
        upper_contact = recent_main & (self.last_main_tread == base_tread - 1)
        after_lip = base_y - (base_tread - 1) * TREAD_M
        # On the lip, the point vertically below the root can already be on
        # the lower tread while a main wheel is still carrying load on the
        # upper surface. Don't apply the flat height gate to that jump in
        # coordinates; the measured height, body contacts and gaps stay real.
        straddled = tread_index(earliest, self.risers) != tread_index(furthest, self.risers)
        still_on_upper_lip = upper_contact & (after_lip >= 0) & (after_lip < 0.12)
        self.height_transition.copy_(fresh & ~self.failed() & (straddled | still_on_upper_lip))
        if self.progressive:
            self._transition(
                tick,
                fresh,
                pending,
                next_lip,
                rear_wheel,
                upper_history=upper_history,
                target=departure_tread,
                new_surface=new_surface,
                vz=vz,
                base_z=base_z,
            )

    def _transition(
        self,
        tick,
        fresh,
        pending,
        lip,
        rear_wheel,
        *,
        upper_history,
        target,
        new_surface,
        vz,
        base_z,
    ):
        # Prompt clearance near a real lip. Once the lower surface is touched,
        # switch to contact feedback; a stationary pose on the lip earns no bonus.
        since_lip = (tick - self.lip_tick).clamp_min(0)
        departing = fresh & pending & upper_history & (rear_wheel >= lip) & (self.touched < target)
        self.lip_tick.copy_(torch.where(departing & (self.lip_tick < 0), tick, self.lip_tick))
        first_contact = new_surface & (self.lip_tick >= 0) & ~self.failed()
        self.lip_windows.add_(first_contact)
        self.lip_to_contact.add_(torch.where(first_contact, tick - self.lip_tick, 0))
        approaching = upper_history & (rear_wheel < lip) & (rear_wheel >= lip - 0.06)
        crossing = (
            (self.lip_tick >= 0) & (since_lip <= self.air_limit_ms) & (rear_wheel < lip + TREAD_M)
        )
        if self.outcome:
            crossing |= self.air
        self.lip_leaving.copy_(
            fresh & pending & (self.touched < target) & (approaching | crossing) & ~self.failed()
        )
        # Measure rebound relative to the last load-bearing tread. A change
        # of the surface directly below the root is not upward rebound.
        self.rebound_window.copy_(
            fresh & (self.touch_tick >= 0) & (tick - self.touch_tick < REBOUND_WINDOW_MS)
        )
        rebound_speed = torch.where(self.rebound_window, vz.clamp_min(0), 0)
        rebound_height = torch.where(
            self.rebound_window, (base_z + self.touched * RISE_M - HEIGHT_M).clamp_min(0), 0
        )
        self.step_rebound_speed.copy_(torch.maximum(self.step_rebound_speed, rebound_speed))
        self.step_rebound_height.copy_(torch.maximum(self.step_rebound_height, rebound_height))
        self.rebound_speed.copy_(torch.maximum(self.rebound_speed, rebound_speed))
        self.rebound_height.copy_(torch.maximum(self.rebound_height, rebound_height))
        self.lip_tick.masked_fill_(new_surface, -1)

    def observe(
        self, tick, *, position, speed, lateral, height, posture, valid, weight, lane_speed=None
    ):
        active = self.started & valid
        self.forward_distance.copy_(
            torch.where(valid, position - self.initial_y, self.forward_distance)
        )
        self.speed_count.add_(active)
        self.speed_sum.add_(torch.where(active, speed, 0))
        self.speed_error_sum.add_(torch.where(active, (speed - self.speed).abs(), 0))
        angles = torch.where(active[:, None], posture[:, :2], 0)
        self.angle_peak.copy_(torch.maximum(self.angle_peak, angles.abs()))
        self.angle_sq_sum.add_(angles.square())
        route = (
            self.runout_reached
            if self.outcome
            else (self.start_tread + self.confirmed == self.risers)
        )
        stable = (
            valid
            & route
            & (self.final_unloaded_streak <= FINISH_MAX_UNLOADED_GAP_MS)
            & (self.final_support_samples > 0)
            & ~self.failed()
            & (posture[:, :2].abs() <= FINAL_ANGLE_PEAK).all(-1)
            & (posture[:, 9] <= 0.55)
            & ((speed - self.speed).abs() <= self.speed_tolerance)
            & (lateral.abs() <= 0.15)
            & ((height - HEIGHT_M).abs() <= 0.02)
        )
        if self.outcome:
            stable &= (lane_speed - self.speed.abs()).abs() <= self.speed_tolerance
            stable &= (self.runout_tick >= 0) & (tick - self.runout_tick <= RUNOUT_DEADLINE_MS)
        self.final_streak.copy_(torch.where(stable, self.final_streak + 1, 0))
        just_settled = (
            (self.final_streak >= FINISH_DWELL_STEPS)
            & (self.final_support_samples >= FINISH_WINDOW_MS)
            & (self.final_support_ms >= FINISH_MIN_SUPPORT_MS)
            & (self.final_tick < 0)
        )
        self.final_tick.copy_(torch.where(just_settled, tick, self.final_tick))
        self.final_speed.copy_(torch.where(just_settled, speed, self.final_speed))

    def failed(self):
        failed = self.body_hit | self.invalid
        return failed if self.outcome else failed | self.long_air | self.skipped

    def reward_terms(self, *, vz, angular, leg_length, weight, vx=None):
        # Each transient term has a small bounded contribution relative to the
        # ordinary forward speed, posture and effort terms.
        load = self.buffer_load
        support = (load.amin(-1) / 8.0).clamp(0, 1) * (
            load.sum(-1) / (WEIGHT_FRACTION * weight)
        ).clamp(0, 1)
        compress_error = torch.relu(0.19 - leg_length) + torch.relu(leg_length - 0.24)
        compliant = support / (1 + (compress_error / 0.035).square())
        quiet_load = support / (1 + (vz / 0.45).square())
        guide = (self.guide / weight).clamp(0, 1)
        angular = angular.square().sum(-1).clamp(max=4)
        absorption = 1.25 * compliant + 0.60 * quiet_load - 0.25 * angular
        if not self.outcome:
            absorption -= 0.40 * torch.relu(vz - 0.25).square().clamp(max=2)
            absorption -= (self.step_peak_force / weight - 4.0).clamp(0, 20) * 0.015
        density = torch.where(
            self.buffer & (~self.failed() if self.outcome else ~self.skipped),
            absorption,
            0.0,
        )
        density -= 0.5 * guide
        if self.progressive:
            compact = 1 / (1 + ((leg_length - 0.25) / 0.035).square())
            keep_moving = (
                (vx * self.speed > 0) / (1 + ((vx - self.speed) / self.speed_tolerance).square())
                if self.outcome
                else (vx / self.speed).clamp(0, 1)
            )
            density += 0.55 * compact * keep_moving * self.lip_leaving
            # Pay for early real lower-tread support and discourage upward
            # bounce even between consecutive Actor/PD observations.
            density += torch.where(self.buffer, 0.8 * support / (1 + (vz / 0.40).square()), 0.0)
            if not self.outcome:
                density -= 1.2 * torch.relu(
                    self.step_rebound_speed - REBOUND_LIMIT_MPS
                ).square().clamp_max(2) + 0.8 * (
                    torch.relu(self.step_rebound_height - 0.02) / 0.08
                ).clamp_max(2)
            self.step_rebound_speed.zero_()
            self.step_rebound_height.zero_()
        settled = self.final_tick >= 0
        arrival = self.runout_tick if self.outcome else self.final_touch_tick
        time_s = (self.final_tick - arrival) * 0.001
        quick = torch.exp(-((time_s - 0.50).clamp_min(0.0) / 0.35).square())
        if self.outcome:
            progress = 0.25 * (self.deepest - self.rewarded) / (self.risers - self.start_tread)
            self.rewarded.copy_(self.deepest)
        else:
            progress = 0.25 * (self.confirmed - self.rewarded)
            self.rewarded.copy_(self.confirmed)
        bonus = progress + 0.75 * quick * (settled & ~self.final_rewarded)
        self.final_rewarded |= settled
        self.step_peak_force.zero_()
        return density, bonus

    def summary(self, ids, *, terminated):
        arrival = self.runout_tick if self.outcome else self.final_touch_tick
        settled = (self.final_tick[ids] >= 0) & (arrival[ids] >= 0)
        settle_time = torch.where(settled, (self.final_tick[ids] - arrival[ids]) * 0.001, 0.0)
        peak = self.angle_peak[ids]
        observed = self.speed_count[ids] > 0
        samples = self.speed_count[ids].clamp_min(1)
        rms = (self.angle_sq_sum[ids] / samples[:, None]).sqrt()
        mae = self.speed_error_sum[ids] / samples
        first = self.start_tread[ids]
        last = first + self.confirmed[ids]
        full_segment = last == self.risers[ids]
        route = full_segment
        confirmed_treads = (last[:, None] >= self.columns[1:]) & (first[:, None] < self.columns[1:])
        if self.outcome:
            route = self.runout_reached[ids] & self.runout_loaded[ids]
            confirmed_treads = self.tread_seen[ids, 1:]
        passed = ~terminated & ~self.failed()[ids] & route & settled
        if self.outcome:
            passed &= settle_time <= RUNOUT_DEADLINE_MS * 0.001
        else:
            passed &= (settle_time <= FINISH_DEADLINE_MS * 0.001) & observed
            passed &= (mae <= self.speed_tolerance) & (peak <= ANGLE_PEAK).all(-1)
            passed &= (rms <= ANGLE_RMS).all(-1)
        packed = torch.cat(
            (
                torch.stack(
                    (
                        full_segment & (first == 0),
                        self.body_hit[ids],
                        self.guide_hit[ids],
                        self.skipped[ids],
                        self.long_air[ids],
                        self.forward_distance[ids],
                        observed,
                        self.speed_sum[ids] / samples,
                        mae,
                        rms[:, 1],
                        rms[:, 0],
                        peak[:, 1],
                        peak[:, 0],
                        self.peak_force[ids],
                        settled,
                        settle_time,
                        self.final_speed[ids],
                    ),
                    -1,
                ),
                confirmed_treads,
            ),
            -1,
        )
        if self.progressive:
            packed = torch.cat(
                (
                    packed,
                    torch.stack(
                        (
                            full_segment,
                            self.lip_windows[ids],
                            self.lip_to_contact[ids],
                            self.rebound_speed[ids],
                            self.rebound_height[ids],
                        ),
                        -1,
                    ),
                ),
                -1,
            )
        if self.outcome:
            outcomes = torch.stack(
                (
                    self.runout_reached[ids],
                    self.runout_loaded[ids],
                    self.fall_risers_peak[ids],
                    self.max_unloaded_ms[ids],
                    (self.deepest[ids] - first - self.confirmed[ids]).clamp_min(0),
                ),
                -1,
            )
            packed = torch.cat((packed, outcomes), -1)
        return passed, packed


def report(episodes, values, risers, *, speed=SPEED_MPS, start_tread=None, outcome=False):
    fields = METRICS if start_tread is None else (*METRICS, *PROGRESSIVE_METRICS)
    if outcome:
        fields = (*fields, *OUTCOME_METRICS)
    sums = dict(zip(fields, values, strict=True))

    def average(key, count):
        return sums[key] / count if count else None

    seen = int(sums["observed_speed"])
    settled = int(sums["settled"])
    result = dict(
        risers=risers,
        rise_m=RISE_M,
        tread_m=TREAD_M,
        offered_episodes=episodes,
        all_treads_supported_episodes=int(sums["all_treads"]),
        body_contact_episodes=int(sums["body_contact"]),
        guide_contact_episodes=int(sums["guide_contact"]),
        skipped_tread_episodes=int(sums["skipped"]),
        long_air_episodes=int(sums["long_air"]),
        supported_episodes_per_tread=[
            int(sums[f"tread_{i}_confirmed"]) for i in range(1, risers + 1)
        ],
        mean_forward_distance_m=average("distance_m", episodes),
        mean_speed_mps=average("speed_mps", seen),
        speed_MAE_mps=average("speed_mae_mps", seen),
        roll_RMS_rad=average("roll_rms_rad", seen),
        pitch_RMS_rad=average("pitch_rms_rad", seen),
        mean_roll_peak_rad=average("roll_peak_rad", seen),
        mean_pitch_peak_rad=average("pitch_peak_rad", seen),
        mean_peak_main_wheel_load_N=average("wheel_force_peak_N", episodes),
        final_settled_episodes=settled,
        final_settle_time_s=average("settle_s", settled),
        final_settled_speed_mps=average("final_speed_mps", settled),
    )
    if start_tread is not None:
        result.update(
            start_tread=start_tread,
            target_speed_mps=speed,
            supported_remaining_treads_episodes=int(sums["actual_final_tread"]),
            observed_lip_to_contact_windows=int(sums["lip_windows"]),
            mean_lip_to_contact_ms=average("lip_to_contact_ms", sums["lip_windows"]),
            mean_peak_rebound_mps=average("rebound_peak_mps", episodes),
            mean_peak_height_overshoot_m=average("rebound_height_m", episodes),
        )
    if outcome:
        result.update(
            reached_runout_episodes=int(sums["runout_reached"]),
            runout_double_support_episodes=int(sums["runout_dual_loaded"]),
            mean_max_fall_risers=average("fall_risers_peak", episodes),
            speed_tolerance_mps=max(SPEED_TOLERANCE_MPS, 0.20 * abs(speed)),
            skip_is_failure=False,
            long_air_is_failure=False,
            mean_max_unloaded_ms=average("max_unloaded_ms", episodes),
            mean_skipped_supported_treads=average("skipped_contact_treads", episodes),
        )
    return result
