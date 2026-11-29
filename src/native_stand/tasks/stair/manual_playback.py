"""Manual two-step routing on the physical clock; no engine or actor dependency."""

import math
from dataclasses import dataclass

import numpy as np

BASE_HEIGHT = 0.25
HIGH_HEIGHT = 0.40
RISE_MS = 500
BLEND_MS = 30
IMPACT_N = 5.0
ADOPTION_MS = (15, 40)
REAR_WINDOW_M = (0.05, 0.08)
MODEL_SELECTIONS = ("Auto", "Motion", "Stair")


@dataclass(frozen=True)
class ReturnGate:
    dwell_ms: int
    min_each_wheel_N: float
    min_main_weight_fraction: float
    min_main_support_share: float
    wheel_fore_offset_max_m: float
    wheel_rear_margin_m: float
    height_tolerance_m: float
    min_forward_mps: float
    max_forward_mps: float
    max_lateral_mps: float
    max_fore_asym_m: float
    max_length_asym_m: float
    pitch_max_deg: float
    roll_max_deg: float
    max_angular_rad_s: float

    def carries(self, s, step):
        load = s.top_N[step]
        return bool(
            (s.wheel_rear >= s.edges[step] - 0.005).all()
            and (s.wheel_bottom >= s.tops[step] - 0.010).all()
            and load.min() >= self.min_each_wheel_N
            and load.sum() >= self.min_main_weight_fraction * s.weight_N
            and load.sum() >= self.min_main_support_share * s.up_N
        )

    def accepts(self, s, step):
        return (
            self.carries(s, step)
            and s.wheel_rear.min() - s.edges[step] >= self.wheel_rear_margin_m
            and abs(s.fore).max() <= self.wheel_fore_offset_max_m
            and abs(s.fore[0] - s.fore[1]) <= self.max_fore_asym_m
            and abs(s.length[0] - s.length[1]) <= self.max_length_asym_m
            and abs(s.z - s.tops[step] - BASE_HEIGHT) <= self.height_tolerance_m + 1e-12
            and abs(s.pitch) <= math.radians(self.pitch_max_deg)
            and abs(s.roll) <= math.radians(self.roll_max_deg)
            and self.min_forward_mps <= s.vx <= self.max_forward_mps
            and abs(s.vy) <= self.max_lateral_mps
            and s.omega <= self.max_angular_rad_s
        )


def first_policy_tick(impact_tick, target_ms):
    """Select a deterministic midpoint of the original aligned adoption window."""
    low, high = ADOPTION_MS
    first = max((impact_tick + 9) // 10, (impact_tick + low - target_ms + 9) // 10)
    last = (impact_tick + high - target_ms) // 10
    if first > last:
        raise ValueError("Stair 首包采用窗口与策略时钟不兼容")
    return 10 * ((first + last) // 2)


class ManualHandoff:
    def __init__(self, gate, target_ms):
        self.gate = gate
        self.target_ms = target_ms
        self.owner = "Motion"
        self.selection = "Auto"
        self.route_revision = 0
        self.completed = 0
        self.touch = np.zeros(2, dtype=bool)
        self.main_touch = self.touch.copy()
        self.events = []
        self.sample = None
        self.impact = self.stair_at = self.rise_at = None
        self.dwell = 0
        self.neutral_for_second = self.armed_second = False
        self.pilot = (0.0, 0.0)

    def event(self, kind, tick, **fields):
        self.events.append(dict(event=kind, tick=tick, step=min(2, self.completed + 1), **fields))

    def select_model(self, selection, tick):
        if selection not in MODEL_SELECTIONS:
            raise ValueError("选模须为 Auto、Motion 或 Stair")
        if selection == self.selection:
            return False
        self.selection = selection
        self.route_revision += 1
        # The old route may have issued a pending packet. Cancel its routing
        # decisions without resetting physical or execution state.
        self.impact = self.stair_at = self.rise_at = None
        self.dwell = 0
        self.neutral_for_second = self.armed_second = False
        self.event("model_selection", tick, selection=selection, current_owner=self.owner)
        return True

    def lift_block(self, vx, yaw):
        s = self.sample
        if self.selection != "Auto":
            return "手动锁定中；Motion 可编辑高度，自动抬升须先恢复自动"
        if self.owner != "Motion" or self.completed != 1:
            return "等待首阶交回 Motion"
        if self.rise_at is not None:
            return "抬升已触发"
        if not s.clear_of_second:
            return "先倒离第二立面"
        if not REAR_WINDOW_M[0] <= min(s.wheel_rear) - s.edges[0] <= REAR_WINDOW_M[1]:
            return "把后轮余量调到 5–8 cm"
        if vx or yaw or max(abs(s.vx), abs(s.vy)) > 0.05 or s.omega > 0.35:
            return "回中并等车停稳"
        if not self.gate.carries(s, 0) or abs(s.z - s.tops[0] - BASE_HEIGHT) > 0.025:
            return "等待首阶双主轮承重和低姿稳定"
        return None

    def update_pilot(self, tick, vx, yaw, raise_requested):
        s = self.sample
        self.pilot = (vx, yaw)
        if raise_requested:
            reason = self.lift_block(vx, yaw)
            if reason is None:
                self.rise_at = 10 * ((tick + 9) // 10)
                self.event("manual_raise", tick, ramp_start_tick=self.rise_at, duration_ms=RISE_MS)
            else:
                self.event("raise_rejected", tick, reason=reason)
        if (
            self.selection != "Auto"
            or self.completed != 1
            or self.owner != "Motion"
            or not self.rise_finished(tick)
        ):
            return
        if vx <= 0:
            self.armed_second = False
            self.neutral_for_second = bool(s.clear_of_second)
        elif self.neutral_for_second:
            self.neutral_for_second = False
            if s.clear_of_second:
                self.armed_second = True
                self.event("second_push", tick, vx_m_s=vx)

    def rise_finished(self, tick):
        return self.rise_at is not None and tick >= self.rise_at + RISE_MS

    def role(self, tick):
        if self.selection != "Auto":
            return self.selection
        if self.owner == "Stair":
            return "Motion" if self.dwell >= self.gate.dwell_ms else "Stair"
        return "Stair" if self.stair_at is not None and tick >= self.stair_at else "Motion"

    def command(self, role, tick, initial_height):
        if role == "Stair" or self.owner == "Stair":
            return (0.0, 0.0, BASE_HEIGHT)
        height = initial_height
        if self.selection == "Auto" and self.completed:
            age = 0 if self.rise_at is None else min(RISE_MS, max(0, tick - self.rise_at))
            height = BASE_HEIGHT + (HIGH_HEIGHT - BASE_HEIGHT) * age / RISE_MS
        return (*self.pilot, height)

    def observe(self, sample):
        t = sample.tick
        touches = (sample.wall_N >= IMPACT_N) | sample.wall_loaded_closed
        main = sample.riser_N.max(axis=1) >= IMPACT_N
        for step in np.flatnonzero(touches & ~self.touch):
            self.event(
                "wall_contact",
                t,
                wall=int(step) + 1,
                force_N=float(sample.wall_N[step]),
                main_wheels_N=sample.riser_N[step].tolist(),
                before_second_push=bool(step == 1 and not self.armed_second and self.completed < 2),
                owner=self.owner,
            )
        step = self.completed
        if (
            self.selection == "Auto"
            and self.owner == "Motion"
            and self.stair_at is None
            and step < 2
            and (step == 0 or self.armed_second)
            and self.pilot[0] > 0
            and main[step]
            and not self.main_touch[step]
        ):
            self.impact = t
            self.stair_at = first_policy_tick(t, self.target_ms)
            self.event("main_wheel_impact", t, planned_policy_tick=self.stair_at)
        if self.selection == "Auto" and self.owner == "Stair" and step < 2:
            self.dwell = self.dwell + 1 if self.gate.accepts(sample, step) else 0
            if self.dwell == self.gate.dwell_ms:
                self.event(
                    "return_gate", t, dwell_ms=self.dwell, top_wheel_N=sample.top_N[step].tolist()
                )
        self.sample, self.touch, self.main_touch = sample, touches, main

    def adopted(self, role, tick):
        if role == self.owner:
            return False
        if self.selection != "Auto":
            self.event("manual_model_adopted", tick, previous_owner=self.owner, owner=role)
            if role == "Motion":
                self.pilot = (0.0, 0.0)
        elif role == "Stair":
            delay = tick - self.impact
            if not ADOPTION_MS[0] <= delay <= ADOPTION_MS[1]:
                raise ValueError("Stair 首包实际采用超出 15–40 ms")
            self.event("stair_adopted", tick, impact_to_adoption_ms=delay)
        else:
            self.event("motion_adopted", tick, dwell_ms=self.dwell)
            self.completed += 1
            self.stair_at = self.impact = self.rise_at = None
            self.neutral_for_second = self.armed_second = False
            self.dwell = 0
            self.pilot = (0.0, 0.0)
        self.owner = role
        return role == "Motion"
