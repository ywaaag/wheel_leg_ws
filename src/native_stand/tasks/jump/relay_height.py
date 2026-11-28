"""Causal launch telemetry, dual catch scoring and the v7 height ladder."""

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

    def __init__(self, ref, rule, *, reused):
        self.short = CatchWindow(ref, rule["reused_catch_ms"], rule["reused_catch_stable_ms"])
        self.full = None if reused else CatchWindow(ref, rule["catch_ms"], relay.STABLE_MS)
        self.selected = self.short if reused else self.full
        self.dwell = torch.zeros_like(self.short.good)
        self.ready_since = torch.zeros_like(self.short.good)

    def tick(self, sample, ms, forward, command, lateral, valid):
        good = relay.catch_pose_ok(sample, forward, command, lateral)
        dual = (sample["normal"] > 2.0).all(-1)
        self.short.tick(ms, good, dual, valid)
        if self.full is not None:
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
