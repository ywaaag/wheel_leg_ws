"""Causal launch telemetry, dual catch scoring and flat height courses."""

import torch

from . import relay

HEIGHT_TARGETS_M = (0.12, 0.15, 0.18)
HIGH_JUMP_M = 0.14
READY_DWELL_MS = 100


class LaunchProgress:
    """Use the actual capped motor, excluding spring and NET, at the pre-step dq."""

    def __init__(self, ref):
        self.floor = ref.new_zeros((len(ref), 2))
        self.extension = torch.zeros_like(self.floor)
        self.spring_initial = torch.zeros_like(self.floor)
        self.spring_min = torch.zeros_like(self.spring_initial)
        self.work = torch.zeros_like(self.spring_initial)
        self.capacity = torch.zeros_like(self.spring_initial)
        self.supported_work = torch.zeros_like(self.spring_initial)

    def start(self, sample):
        self.floor.copy_(sample["length"])
        self.extension.copy_(self.floor)
        self.spring_initial.copy_(sample["spring"])
        self.spring_min.copy_(self.spring_initial)

    def tick(self, before, after, valid, motor, dq):
        supported = (
            valid
            & (before["normal"] > 2.0).all(-1)
            & ~before["restricted"]
            & ~before["guide_contact"]
        )[:, None]
        self.spring_min.copy_(
            torch.where(
                supported, torch.minimum(self.spring_min, before["spring"]), self.spring_min
            )
        )
        work = 0.001 * (motor * dq).clamp_min(0.0).reshape(-1, 2, 2).sum(-1)
        limit = 0.04 * dq.abs().reshape(-1, 2, 2).sum(-1)  # 1 ms at 40 Nm
        self.supported_work.add_(torch.where(supported, work, 0.0))

        length = after["length"]
        lower = supported & (length < self.floor)
        self.floor.copy_(torch.where(lower, length, self.floor))
        self.work.masked_fill_(lower, 0.0)
        self.capacity.masked_fill_(lower, 0.0)
        # Credit only the newly extended part of each leg's stroke. A deeper
        # crouch drops the prior stroke's credit. Repeated or stalled work is
        # still observable in telemetry but cannot earn the launch bonus.
        previous = before["length"]
        fresh = (length - torch.maximum(previous, self.extension)).clamp_min(0.0)
        share = (fresh / (length - previous).clamp_min(1e-7)).clamp_max(1.0)
        share.masked_fill_(~supported, 0.0)
        self.work.add_(share * work)
        self.capacity.add_(share * limit)
        self.extension.copy_(
            torch.where(
                lower,
                length,
                torch.where(supported, torch.maximum(self.extension, length), self.extension),
            )
        )

    def utilization(self):
        return (self.work / self.capacity.clamp_min(1e-6)).clamp(0.0, 1.0)

    def spring_compression(self):
        return (self.spring_initial - self.spring_min).clamp_min(0.0)

    def memory(self, departure_vz):
        return torch.cat(
            (
                self.floor,
                self.extension,
                self.spring_compression(),
                self.work / 30.0,
                self.capacity / 30.0,
                departure_vz[:, None],
            ),
            -1,
        )


class CatchWindow:
    def __init__(self, ref, end_ms, stable_ms):
        self.end_ms, self.stable_ms = end_ms, stable_ms
        self.good = torch.zeros_like(ref, dtype=torch.long)
        self.dual = torch.zeros_like(self.good)
        self.passed = torch.zeros_like(ref, dtype=torch.bool)

    def tick(self, ms, good, dual, valid):
        if self.end_ms - self.stable_ms < ms <= self.end_ms:
            self.good.add_(good & valid)
            self.dual.add_(dual & valid)
            if ms == self.end_ms:
                self.passed.copy_(
                    valid
                    & good
                    & (self.good * 100 >= 95 * self.stable_ms)
                    & (self.dual * 5 > 3 * self.stable_ms)
                )


class DualCatch:
    """On fresh cohorts, compare two labels on the same uninterrupted motion."""

    def __init__(self, ref, rule, *, reused, force_full=False):
        self.short = CatchWindow(ref, rule["reused_catch_ms"], rule["reused_catch_stable_ms"])
        self.full = (
            CatchWindow(ref, rule["catch_ms"], relay.STABLE_MS)
            if not reused or force_full
            else None
        )
        if self.full is not None and (self.short.end_ms, self.short.stable_ms) == (
            self.full.end_ms,
            self.full.stable_ms,
        ):
            self.short = self.full
        self.selected = self.full if self.full is not None else self.short
        self.dwell = torch.zeros_like(self.short.good)
        self.ready_since = torch.zeros_like(self.short.good)

    def tick(self, sample, ms, forward, command, lateral, valid):
        good = relay.catch_pose_ok(sample, forward, command, lateral)
        dual = (sample["normal"] > 2.0).all(-1)
        self.short.tick(ms, good, dual, valid)
        if self.full is not None and self.full is not self.short:
            self.full.tick(ms, good, dual, valid)
        self.dwell.copy_(torch.where(valid & good & dual, self.dwell + 1, 0))
        self.ready_since.copy_(
            torch.where(
                (self.ready_since == 0) & (self.dwell == READY_DWELL_MS),
                ms + 1 - READY_DWELL_MS,
                self.ready_since,
            )
        )

    def success(self, air, valid):
        return self.selected.passed & air.taken & air.landed & valid


class HeightCourseWindow(relay.TeacherCourseWindow):
    """Three light-DR height gates on exact 0/1/2 m/s anchors, then hard DR."""

    version = relay.HEIGHT_COURSE
    fields = relay.HEIGHT_OUTCOME_FIELDS
    levels = ("light_height_12cm", "light_height_15cm", "light_height_18cm", "full_height_dr")
    hard_level = 3

    @property
    def target_m(self):
        return HEIGHT_TARGETS_M[min(self.level, len(HEIGHT_TARGETS_M) - 1)]

    def commands(self, rng, n):
        speed = rng.uniform(0.0, 2.0, n)
        for vx in (0, 1, 2):
            speed[vx::4] = vx
        return speed

    def _qualifies(self):
        for speed, row in enumerate(self.counts):
            c = dict(zip(self.fields, row, strict=True))
            n = c["height_anchor_attempted"]
            if (
                n < 128
                or c["height_anchor_caught"] * 10 < 9 * n
                or c["height_anchor_caught_tuck_at_target"] * 10 < 3 * n
                or c["height_anchor_plant_fault"] * 100 > n
                or (speed == 2 and c["height_anchor_expected_entry"] * 100 < 55 * n)
            ):
                return False
        return True


class WholeHeightProgress(relay.AirProgress):
    """Score the simultaneous lower envelope over the first real flight only."""

    def __init__(self, ref):
        super().__init__(ref, tuck_course=True, extended_tuck=True, teacher=True, high=True)
        self.whole = torch.zeros_like(ref)
        self.entry_peak = torch.zeros_like(self.form_peak)
        self.lead_paid = torch.zeros_like(ref)
        self.process_ticks = torch.zeros_like(self.streak)

    def observe_entry(self, sample, leg_q, valid):
        peak = self.form_errors(sample, leg_q).abs()
        self.entry_peak.copy_(torch.maximum(self.entry_peak, torch.where(valid[:, None], peak, 0)))

    def pending_flight(self):
        return (self.taken | (self.streak > 0)) & ~self.landed

    def _flight(self, sample, ms, valid, forward, *, allow_start):
        z, vz = sample["COM"][:, 2], sample["COMv"][:, 2]
        whole = sample["whole_clearance"]
        present = sample["normal"] > 2.0
        clean = ~sample["restricted"] & ~sample["guide_contact"] & valid
        self.supported |= clean & present.all(-1)
        airborne = clean & ~present.any(-1) & (whole > 0.005)
        start = (
            allow_start & airborne & self.supported & (self.streak == 0) & ~self.taken & (vz > 0.15)
        )
        counting = airborne & (start | (self.streak > 0)) & ~self.taken
        self.streak.copy_(torch.where(counting, self.streak + 1, 0))
        self.start_z.copy_(torch.where(start, z, self.start_z))
        self.departure_vz.copy_(torch.where(start, vz, self.departure_vz))
        self.takeoff_speed.copy_(torch.where(start, forward, self.takeoff_speed))
        lift = counting & (self.streak == 20)
        self.takeoff_ms.copy_(torch.where(lift, ms - 19, self.takeoff_ms))
        self.taken |= lift
        self.track_landing(sample, ms, valid)
        record = (counting | self.taken) & airborne & ~self.landed
        for peak, sample_value in (
            (self.rise, z - self.start_z),
            (self.wheel, sample["clearance"].amin(-1)),
            (self.whole, whole),
        ):
            # The first 19 ms belong to the flight once it qualifies. An
            # aborted attempt must never seed the next candidate's records.
            peak.masked_fill_(start, 0)
            peak.copy_(torch.where(record, torch.maximum(peak, sample_value), peak))
        self.in_clearance.copy_(record)
        return record, lift

    def tick(self, sample, ms, jump_ms, valid, forward, command, *, leg_q, observed, launch):
        flying, lift = self._flight(sample, ms, valid, forward, allow_start=True)
        if ms <= relay.BLEND_MS:
            self.observe_entry(sample, leg_q, observed)
        form = self.observe_form(sample, leg_q, observed & (flying | (ms > relay.BLEND_MS)))
        self.process_ticks.add_(observed)
        error = (forward - command).abs()
        self.forward_loss.copy_(
            torch.where(flying, torch.maximum(self.forward_loss, error), self.forward_loss)
        )
        window = (
            flying
            & self.taken
            & (sample["COMv"][:, 2] >= relay.EXTENDED_TUCK_MIN_VZ)
            & (ms <= jump_ms - relay.PREPARE_LANDING_MS)
        )
        tucked = self._tuck_progress(
            sample["clearance"].amin(-1), sample["guide_clearance"], sample, window
        )
        self.tuck.copy_(torch.maximum(self.tuck, torch.where(window, tucked, 0)))
        # Each term requires real work from both legs in new extension while
        # both wheels carried load. Spring and NET do not enter launch.work.
        lead = (
            relay.WHOLE_LEAD
            * (launch.work.amin(-1) / 8.0).clamp(0.0, 1.0)
            * ((self.departure_vz - 0.15) / 1.85).clamp(0.0, 1.0)
        )
        lead = torch.where(lift, lead, 0)
        self.lead_paid.add_(lead)
        return lead + self.process_reward(sample, ms, jump_ms, observed, error, form)

    def return_flight(self, sample, ms, valid, forward, leg_q):
        flying, _ = self._flight(sample, ms, valid, forward, allow_start=False)
        self.observe_form(sample, leg_q, flying)

    def settle_interrupted_process_cost(self, ended, jump_ms):
        missing = (jump_ms - self.process_ticks).clamp(0, jump_ms)
        rate = 0.001 * relay.PROCESS_COST_RATE_BOUND * relay.process_time_scale(jump_ms, True)
        debit = torch.where(ended, missing * rate, 0.0)
        self.process_cost.add_(debit)
        return debit

    def terminal_reward(self, success, mass, *, launch=None):
        h = self.rise
        principal = (
            relay.HEIGHT_RISE * h
            + relay.HEIGHT_EXCESS * (h - 0.12).clamp_min(0.0)
            + relay.WHOLE_RISE_EXCESS * (h - 0.20).clamp_min(0.0)
            + relay.WHOLE_CLEARANCE * self.whole
        )
        impact = ((self.land_peak / (9.81 * mass) - relay.WHOLE_IMPACT_BW) / 12.0).clamp(0, 3)
        return (
            torch.where(
                success, relay.TEACHER_CATCH + self.form_quality()[2] * principal, relay.FAILURE
            )
            + relay.IMPACT * impact
        )

    def memory(self):
        vals = super().memory()
        return torch.cat(
            (
                vals[:, :10],
                torch.stack((self.lead_paid, self.process_ticks / 850.0), -1),
                vals[:, 12:],
            ),
            -1,
        )

    def whole_memory(self, current):
        return torch.cat((current[:, None], self.whole[:, None], self.entry_peak), -1)


class WholeHeightCourseWindow(relay.TeacherCourseWindow):
    """Promote on both heights and full catches, using independent fresh starts."""

    version = relay.WHOLE_COURSE
    fields = relay.WHOLE_OUTCOME_FIELDS
    levels = ("light_dual_height", "medium_dual_height_turn", "heavy_dual_height_dr")
    height_targets = (0.15, 0.18, 0.20)
    clearance_targets = (0.22, 0.28, 0.32)
    moving_fraction = 0.78
    hard_level = 2

    def __init__(self):
        super().__init__()
        self.force_full_catch = False

    @property
    def target_m(self):
        return self.height_targets[self.level]

    @property
    def clearance_target_m(self):
        return self.clearance_targets[self.level]

    def commands(self, rng, n):
        import numpy as np

        moving = round(self.moving_fraction * n)
        slow = rng.uniform(0.15, 1.0, n - moving)
        fast = rng.uniform(1.0, 2.0, moving)
        slow[: max(1, n // 10)] = 0.0
        anchors = min(max(1, n // 8), moving // 2)
        fast[:anchors] = 1.0
        fast[anchors : 2 * anchors] = 2.0
        return rng.permutation(np.concatenate((slow, fast)))

    def _qualifies(self):
        for speed, row in enumerate(self.counts):
            c = dict(zip(self.fields, row, strict=True))
            n = c["height_anchor_attempted"]
            # Starting and stop behavior at 0 m/s have a separate retention
            # gate. It must not block the deliberate emphasis on moving jumps.
            if (
                n < 128
                or c["height_anchor_caught"] * 100 < (75 if speed == 0 else 90) * n
                or c["height_anchor_caught_dual_height"] * 100 < (15 if speed == 0 else 30) * n
                or c["height_anchor_plant_fault"] * 100 > n
                or (speed == 2 and c["height_anchor_expected_entry"] * 100 < 55 * n)
            ):
                return False
        return True

    def record(self, rows):
        if self.level == self.hard_level:
            paired = sum(row[self.fields.index("short_shadow_paired")] for row in rows)
            false = sum(row[self.fields.index("short_shadow_false_positive")] for row in rows)
            if 25 * false > paired:
                self.force_full_catch = True
        super().record(rows)

    def state_dict(self):
        return {**super().state_dict(), "force_full_catch": self.force_full_catch}

    def restore(self, state):
        force = state.get("force_full_catch")
        if type(force) is not bool or (force and state.get("level") != self.hard_level):
            raise ValueError("Jump v8 saved short-window guard differs")
        super().restore(state)
        self.force_full_catch = force
