"""Versioned M09 receiver sampling and post-contact evidence."""

import math

import torch

COURSE = "motion050_core_maneuver_m09_branch_v11"
SCORING = "motion050_segmented_outcomes_m09_v6"
POSE_ASSET = "motion_m09_poses"
POSE_VERSION = "motion050_m09_closed_chain_poses_v1"
DEPTHS_CM = (20, 25, 30)
# (pitch, roll), in degrees. The first five isolate one attitude axis at a time.
ATTITUDES = ((0, 0), (-5, 0), (5, 0), (0, -2), (0, 2), (-5, -2), (5, 2))
TARGETS = [[v, 0.0, 0.34] for v in (2.5, 3.0, 3.0, 3.6, 3.6)]
HORIZON_MS, TAIL_MS = 1700, 800
SIDE_MPS, FORWARD_MPS = 0.25, 0.35
TILT_RAD = math.radians(5)
BODY_N = 1.0
METRICS = (
    "early_pass",
    "window_complete",
    "support_pass",
    "pose_pass",
    "side_pass",
    "guide_hit",
    "body_hit",
    "invalid",
)


def variants(level):
    """Keep the low-speed receivers and the original quiet/slow drop rehearsal."""
    low = [(v, cm, -1) for v in (2.0, 2.5) for cm in DEPTHS_CM]
    high = []
    if level == 1:
        high = [(3.0, 20, pose) for pose in range(5)]
    if level >= 2:
        high = [(3.0, cm, -1) for cm in DEPTHS_CM]
    if level == 3:
        high += [(3.6, 20, pose) for pose in range(5)]
    if level == 4:
        high += [(3.6, cm, -1) for cm in DEPTHS_CM]
    rehearsal = [(f"legacy_{v:g}_{h:g}", (v, 0, h), None) for v in (0.0, 1.0) for h in (0.34, 0.40)]
    cases = [
        (f"{v:g}_{cm}cm_{'mixed' if pose < 0 else pose}", (v, 0, 0.34), (cm, pose))
        for v, cm, pose in (*low, *high)
    ]
    return [(tag, command, 0.8 / len(cases), case) for tag, command, case in cases] + [
        (tag, command, 0.2 / len(rehearsal), case) for tag, command, case in rehearsal
    ]


def configuration():
    return dict(
        horizon_ms=HORIZON_MS,
        tail_samples=TAIL_MS,
        nominal_sample_dt_s=0.001,
        good_samples=760,
        dual_support_samples_strictly_above=480,
        main_wheel_n_strictly_above=2.0,
        non_main_wheel_n_strictly_above=BODY_N,
        forward_error_mps=FORWARD_MPS,
        lateral_speed_mps=SIDE_MPS,
        tilt_deg=5.0,
        angular_speed_rad_s=0.55,
        vertical_speed_mps=0.18,
        height_error_m=0.05,
        targets=TARGETS,
        drop_cm=list(DEPTHS_CM),
        pitch_roll_deg=[list(pose) for pose in ATTITUDES],
    )


class Window:
    """Count physical ticks relative to first support; reset state per episode."""

    def __init__(self, count, device):
        tick = torch.zeros(count, device=device, dtype=torch.long)
        self.last_tick = tick.clone().fill_(-1)
        self.samples = tick.clone()
        self.good = tick.clone()
        self.dual = tick.clone()
        self.side = tick.clone()
        self.last_good = tick.bool()
        self.last_side = tick.bool()
        self.guide = tick.bool()
        self.body = tick.bool()
        self.invalid = tick.bool()

    def reset(self, ids, tick):
        for field in (
            self.samples,
            self.good,
            self.dual,
            self.side,
            self.last_good,
            self.last_side,
            self.guide,
            self.body,
            self.invalid,
        ):
            field[ids] = 0
        self.last_tick[ids] = tick

    def record(
        self, ids, tick, touch, load, tilt, omega, velocity, height, command, guide, body, invalid
    ):
        fresh = tick > self.last_tick[ids]
        age = tick - touch
        live = fresh & ((touch < 0) | (age <= HORIZON_MS))
        tail = live & (touch >= 0) & (age > HORIZON_MS - TAIL_MS)
        side_ok = velocity[:, 0].abs() <= SIDE_MPS  # fixed world +Y receiver lane
        good = (
            side_ok
            & ((velocity[:, 1] - command).abs() <= FORWARD_MPS)
            & (velocity[:, 2].abs() <= 0.18)
            & ((height - 0.34).abs() <= 0.05)
            & (tilt.abs().amax(-1) <= TILT_RAD)
            & (omega.norm(dim=-1) <= 0.55)
        )
        self.last_tick[ids] = torch.where(fresh, tick, self.last_tick[ids])
        self.guide[ids] |= live & guide
        self.body[ids] |= live & body
        self.invalid[ids] |= live & invalid
        self.samples[ids] += tail
        self.good[ids] += tail & good
        self.dual[ids] += tail & (load > 2.0).all(-1)
        self.side[ids] += tail & side_ok
        self.last_good[ids] = torch.where(tail, good, self.last_good[ids])
        self.last_side[ids] = torch.where(tail, side_ok, self.last_side[ids])

    def outcomes(self, ids, *, early_pass):
        complete = self.samples[ids] == TAIL_MS
        support = complete & (self.dual[ids] > 480)
        pose = complete & (self.good[ids] >= 760) & self.last_good[ids]
        side = complete & (self.side[ids] >= 760) & self.last_side[ids]
        clear = ~(self.guide[ids] | self.body[ids] | self.invalid[ids])
        stats = torch.stack(
            (
                early_pass,
                complete,
                support,
                pose,
                side,
                self.guide[ids],
                self.body[ids],
                self.invalid[ids],
            ),
            -1,
        )
        return early_pass & support & pose & clear, stats
