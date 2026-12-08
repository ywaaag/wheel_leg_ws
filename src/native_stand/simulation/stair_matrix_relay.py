"""Scripted pilot and paired C/physical routing for the Stair matrix probe."""

import math

import numpy as np
import torch

from native_stand.tasks.stair import capability_v2 as v2
from native_stand.tasks.stair.atomic import task_vector

from .stair_probe_firmware import FirmwareProbe
from .stair_probe_readback import StairProbeReadback

FIELDS = (
    "tick",
    "step",
    "owner",
    "x_m",
    "y_m",
    "z_m",
    "com_z_m",
    "vx_mps",
    "vy_mps",
    "vz_mps",
    "pitch_rad",
    "roll_rad",
    "heading_deg",
    "omega_rad_s",
    "front_m",
    "wheel_rear_L_m",
    "wheel_rear_R_m",
    "wheel_bottom_L_m",
    "wheel_bottom_R_m",
    "wheel_fore_L_m",
    "wheel_fore_R_m",
    "leg_L_m",
    "leg_R_m",
    "tread_L_N",
    "tread_R_N",
    "top1_L_N",
    "top1_R_N",
    "top2_L_N",
    "top2_R_N",
    "chassis_up_N",
    "chassis_normal_N",
    "up_N",
    "support_ms",
    "returned",
    "cmd_vx",
    "cmd_yaw",
    "cmd_h",
    "packet_seq",
    "physical_protection",
    "riser_L_N",
    "riser_R_N",
    "wall1_N",
    "wall2_N",
)
PILOT = {
    "version": "stair_v2_flexible_pilot_v3",
    "initial_zero_ms": 220,
    "height_ramp_ms": 500,
    "low_timeout_ms": 6500,
    "high_timeout_ms": 5000,
    "launch_mps": 2.0,
    "rear_target_min_m": 0.16,
    "rear_target_max_m": 0.30,
    "rear_yaw_reference_deg": 4.0,
}


class MatrixRelay:
    def __init__(self, stair, case, *, host_library=None, firmware_window=None, flat=None):
        self.stair = stair.actor
        self.case = case
        self.host_library = host_library
        self.flat = flat
        self.firmware_window = firmware_window
        self.entry_min = firmware_window["approach_command_min_vx_mps"] if firmware_window else 1.50
        self.entry_cut_name = "command_le_1_50" if self.entry_min == 1.50 else "command_le_1_20"
        self.entry_other_name = (
            "command_gt_1_50_other_gate" if self.entry_min == 1.50 else "command_gt_1_20_other_gate"
        )
        self.wheel_scale_rad_s = stair.spec.output_contract["wheel_scale_rad_s"]
        self.stair_task = task_vector(torch.empty(0)).numpy()
        self.frames, self.poses, self.adopted_targets, self.decodes = [], [], [], []
        self.contacts, self.packets = [], []
        self.chassis_post = []
        self.role = "Motion"
        self.end = self.first_failure = None
        self.issue_stage = None
        self.unsafe_return = False
        self.stage_index = self.seq = 0
        self.entry = self.last_applied = self.first_stair_tick = None
        self.switch_seen = False
        self.command_now = (0.0, 0.0, 0.34)
        self.fw = None
        self.cancelled = 0
        self.command_tick = -1

    def state(self, s):
        idx = self.stage_index
        return dict(
            tick=s.tick,
            role=self.role,
            height_m=s.z - self.readback.tops[idx],
            com_height_m=s.com_z - self.readback.tops[idx],
            vx_mps=s.vx,
            vy_mps=s.vy,
            pitch_rad=s.pitch,
            roll_rad=s.roll,
            heading_deg=s.heading,
            omega_rad_s=s.omega,
            wheel_rear_m=float(s.wheel_rear.min() - self.readback.edges[idx]),
            wheel_fore_m=s.fore.tolist(),
            wheel_top_N=s.top_N[idx].tolist(),
            chassis_up_N=s.chassis_up,
            front_m=s.front - self.readback.edges[idx],
        )

    def mark(self, key, s, **kwargs):
        self.events.setdefault(key, {**self.state(s), **kwargs})

    @property
    def events(self):
        return self.stages[self.stage_index]["events"]

    @property
    def firmware_samples(self):
        return self.fw.samples if self.fw else ()

    def reset(self, player):
        # Called by MotionPlayer. The runner sets the explicit initial pose once
        # before begin(); there are no resets between the levels.
        self.readback = StairProbeReadback(player)

    def begin(self, player):
        count = len(self.readback.tops)
        self.stages = [dict(events={}, max_rear_swing_m=0.0) for _ in range(count)]
        self.loads = [v2.LoadWindow() for _ in range(count)]
        self.low, self.high = v2.StandWindow(), v2.StandWindow()
        self.last = self.readback.sample(player)
        self.y_target = self.ramp = self.push = None
        self.wall_free = self.drop_ms = 0
        self.trim = 0.0
        self.align = True
        self.denied_speed = False
        if self.host_library:
            self.fw = FirmwareProbe(self.host_library, player)
        self.save_frame(player, self.last)

    def fail(self, reason):
        if self.first_failure is None:
            self.first_failure, self.issue_stage = reason, self.stage_index + 1

    def finish(self, reason):
        if self.end is None:
            self.end = reason
        if reason != "complete":
            self.fail(reason)

    def close(self):
        self.fw = None

    def joystick(self, t):
        if self.flat:
            return self.flat.command(t)
        s = self.last
        st = self.events
        if "motion_adopt" in st:
            if t - st["motion_adopt"]["tick"] < PILOT["initial_zero_ms"]:
                return 0.0, 0.0, 0.25
            h = (
                0.25
                if self.ramp is None
                else 0.25 + 0.15 * np.clip((t - self.ramp) / PILOT["height_ramp_ms"], 0, 1)
            )
            if self.y_target is None or self.ramp is not None:
                return 0.0, 0.0, float(h)
            yaw = 0.0
            if self.align and self.stage_index == 0 and len(self.stages) > 1:
                yaw = float(np.clip(1.0 * math.radians(s.heading), -0.26, 0.26))
            v = float(np.clip(1.15 * (self.y_target - s.y) - 0.16 * s.vx + self.trim, -0.16, 0.12))
            return v, yaw, float(h)
        if self.role == "Stair" or (self.fw and self.fw.frame and self.fw.frame.phase in (1, 2)):
            return 0.0, 0.0, 0.25
        if self.push is not None:
            return PILOT["launch_mps"], 0.0, 0.40
        h = 0.34 + 0.06 * np.clip((t - 1500) / 2000, 0, 1)
        v = self.case["requested_mps"] * np.clip((t - 5500) / 2000, 0, 1)
        return float(v), 0.0, float(h)

    def update_pilot(self, player, controls):
        t = player.execution.tick
        if self.command_tick == t:
            return
        self.command_tick = t
        self.command_now = self.joystick(t)
        if self.flat:
            self.flat.disturb(player, t)
        if self.fw:
            self.fw.before(player, self.command_now)
            a = self.fw.frame
            if a.phase == 1 and not self.switch_seen:
                self.mark("c_detect", self.last, impact_tick=a.impact_tick)
                self.switch_seen = True
            if a.phase == 2:
                self.mark("c_ready", self.last, estimated_loaded_ms=a.loaded_ms)
            if (
                (a.owner not in (1, 2) or a.fault or a.control_fault)
                and t >= 100
                and self.end is None
            ):
                self.mark(
                    "c_protection",
                    self.last,
                    phase=a.phase,
                    c_owner=a.owner,
                    fault=a.fault,
                    control_fault=a.control_fault,
                )
                self.finish("c_not_admitted_command" if self.denied_speed else "c_protection")

    def command(self, tick, height):
        return self.command_now

    @torch.inference_mode()
    def select(self, player, observation, command):
        if self.fw:
            return self.fw.select(player, observation, player.actor, self.stair, command)
        e = player.execution
        t = e.tick
        role = self.role
        if (
            self.first_stair_tick is not None
            and t >= self.first_stair_tick
            and "stair_adopt" not in self.events
        ):
            role = "Stair"
        elif self.role == "Stair" and self.loads[self.stage_index].eligible(
            self.rear_margin(self.last)
        ):
            role = "Motion"
        obs = observation.copy()
        inputs = torch.from_numpy(obs[None])
        if role == "Stair":
            obs[22:] = self.stair_task
            physical, logits = self.stair.mean_and_logits(inputs)
            raw, target = logits[0].tanh().numpy(), physical[0].numpy()
        else:
            raw = player.actor.mean(inputs)[0].numpy()
            target = e.core.decode(raw, float(command[2]))
        if role != self.role:
            anchor, start = e.core.adopted.copy(), t
        elif self.entry is not None:
            anchor, start = self.entry
        else:
            anchor, start = target, t - 30
        fraction = min(1.0, (t - start + 10) / 30)
        requested = target if fraction == 1 else anchor + fraction * (target - anchor)
        self.seq += 1
        packet = dict(
            seq=self.seq,
            tick=t,
            role=role,
            command=tuple(map(float, command)),
            blend=fraction,
            anchor=anchor,
            rejected=False,
        )
        return role, obs, raw, requested, packet

    def rear_margin(self, s):
        return float(s.wheel_rear.min() - self.readback.edges[self.stage_index])

    def admit(self, packet, tick):
        if self.fw or packet is None or packet["role"] != "Motion" or self.role != "Stair":
            return True
        if packet["rejected"]:
            return False
        if not self.loads[self.stage_index].eligible(self.rear_margin(self.last)):
            packet["rejected"] = True
            self.cancelled += 1
            return False
        return True

    def adoption(self, player, controls):
        e = player.execution
        if (
            self.fw
            and self.fw.frame is not None
            and not np.array_equal(e.core.adopted, self.fw.frame.target)
        ):
            raise ValueError("V4 actual target differs from the archived firmware target")
        packet = e.adopted_tag
        if packet is None or packet is self.last_applied:
            return
        t = self.last.tick
        info = dict(
            seq=packet["seq"],
            role=packet["role"],
            tick=t,
            submit_tick=packet["tick"],
            command=packet["command"],
            target=e.core.adopted.tolist(),
        )
        self.packets.append(info)
        self.last_applied = packet
        if packet["role"] == self.role:
            if (
                self.push is not None
                and self.stage_index == 1
                and packet["command"][0] == PILOT["launch_mps"]
            ):
                self.mark("second_forward_adopt", self.last, packet=info)
            return
        self.role = packet["role"]
        if not self.fw:
            self.entry = (packet["anchor"], packet["tick"])
        if self.role == "Stair":
            self.mark("stair_adopt", self.last, packet=info)
            if "impact" not in self.events:
                self.fail("stair_adopt_before_true_impact")
        else:
            w = self.loads[self.stage_index]
            reasons = w.violations(self.rear_margin(self.last))
            self.mark(
                "motion_adopt", self.last, packet=info, support_ms=w.held_ms, violations=reasons
            )
            self.unsafe_return |= w.held_ms == 0
            if reasons:
                self.fail(reasons[0])
            elif "impact" in self.events:
                self.mark("qualified_adopt", self.last)

    def impact(self, s, idx):
        for j, label in enumerate(("left_hit", "right_hit")):
            if s.riser_N[idx, j] >= v2.IMPACT_N:
                self.mark(label, s)
        if (
            "impact" in self.events
            or s.riser_N[idx].max() < v2.IMPACT_N
            or (
                idx == 1
                and (
                    "second_forward_adopt" not in self.events
                    or self.last.riser_N[idx].max() >= v2.IMPACT_N
                )
            )
        ):
            return
        t_hit = max(0, s.tick - 1)
        self.mark(
            "impact",
            s,
            tick=t_hit,
            reported_at_tick=s.tick,
            before_mps=self.frames[max(0, t_hit - 1)][7],
            command_mps=self.command_now[0],
            before_pitch_rad=self.last.pitch,
            before_roll_rad=self.last.roll,
            before_heading_deg=self.last.heading,
            before_height_m=self.last.z - (0.20 * idx),
            c_can_enter=bool(self.fw.frame.can_enter) if self.fw else None,
        )
        if self.fw and self.command_now[0] <= self.entry_min:
            self.denied_speed = True
            self.fail("c_not_admitted_command")
        if not self.fw:
            delay = 5
            low = (t_hit + 15 - delay + 9) // 10
            high = (t_hit + 40 - delay) // 10
            self.first_stair_tick = 10 * (
                low + min(int(self.case["delay_draw"] * (high - low + 1)), high - low)
            )

    def observe(self, player):
        s = self.readback.sample(player)
        if self.flat:
            outcome = self.flat.observe(s, self.readback.weight, self.events)
            if outcome is not None:
                self.mark("flat_exposure_end", s)
                self.finish(outcome)
            self.save_frame(player, s)
            self.last = s
            return
        idx = self.stage_index
        edge, top = self.readback.edges[idx], self.readback.tops[idx]
        w = self.loads[idx]
        clear, full = v2.clear_and_supported(
            s.wheel_rear, s.wheel_bottom, edge, top, s.top_N[idx], s.up, self.readback.weight
        )
        self.impact(s, idx)
        if "impact" in self.events and "clear" not in self.events:
            self.stages[idx]["max_rear_swing_m"] = max(
                self.stages[idx]["max_rear_swing_m"], float(-s.fore.min())
            )
            if clear:
                self.mark("clear", s)
        if "clear" in self.events:
            w.observe(s.tick, full)
            if w.first == s.tick:
                self.mark("first_support", s)
            if w.first50 == s.tick:
                self.mark("support50", s)
        if self.stage_index == 0 and len(self.stages) > 1:
            free = not s.near_face[1] and s.wall_N[1] < 0.05
            self.wall_free = self.wall_free + 1 if free else 0
            if not free:
                self.mark("touched_second_before_launch", s, wall_N=float(s.wall_N[1]))
        self.guard(player, s, edge, top)
        next_stage = False
        if self.end is None:
            next_stage = self.progress(s, full, top)
        self.save_frame(player, s)
        self.last = s
        if next_stage:
            self.stage_index += 1
            self.ramp = self.y_target = self.first_stair_tick = self.entry = None
            self.switch_seen = self.denied_speed = False
            self.low, self.high = v2.StandWindow(), v2.StandWindow()
            self.trim = 0.0
            self.align = True
            self.drop_ms = 0

    def guard(self, player, s, edge, top):
        if abs(s.pitch) >= v2.PITCH_GUARD or abs(s.roll) >= v2.ROLL_GUARD:
            self.mark("attitude_guard", s)
            self.finish("attitude_guard")
        if "clear" in self.events and (
            s.z - top < 0.11 or s.chassis_up >= 0.30 * self.readback.weight
        ):
            self.chassis_post = self.readback.forces(player.data, details=True)["closed"]
            self.mark(
                "chassis_guard",
                s,
                body_drop=bool(s.z - top < 0.11),
                load_guard=bool(s.chassis_up >= 0.30 * self.readback.weight),
            )
            self.finish(
                "chassis_load" if s.chassis_up >= 0.30 * self.readback.weight else "body_drop"
            )
        prev_supported = self.loads[self.stage_index].first is not None
        if self.stage_index == 1 and not prev_supported:
            edge, top, prev_supported = 0.0, 0.20, True
        if prev_supported:
            dropped = ((s.wheel_rear < edge - 0.005) & (s.wheel_bottom < top - 0.025)).any()
            self.drop_ms = self.drop_ms + 1 if dropped else 0
            if self.drop_ms >= 10:
                self.mark("wheel_drop", s, edge_m=float(edge))
                self.finish("wheel_dropped")

    def progress(self, s, full, top):
        st = self.events
        if "motion_adopt" not in st:
            if "impact" not in st:
                if s.tick >= (12400 if self.push is None else self.push + 3000):
                    self.finish("no_impact")
            elif s.tick - st["impact"]["tick"] >= 3000:
                if self.denied_speed:
                    fail = "c_not_admitted_command"
                elif "stair_adopt" not in st:
                    fail = (
                        "c_did_not_detect" if "c_detect" not in st else "c_stair_packet_not_adopted"
                    )
                elif "clear" not in st:
                    fail = "no_clear"
                elif "support50" not in st:
                    fail = "no_continuous_support50"
                else:
                    fail = "c_no_motion_return" if self.fw else "no_eligible_motion_return"
                self.finish(fail)
            if self.denied_speed and s.tick - st["impact"]["tick"] >= 500:
                self.finish("c_not_admitted_command")
            return False
        since = s.tick - st["motion_adopt"]["tick"]
        if len(self.stages) == 1:
            if since >= 30:
                self.finish("complete")
            return False
        rear = self.rear_margin(s)
        first = self.stage_index == 0
        if (
            self.y_target is None
            and since >= PILOT["initial_zero_ms"]
            and ((abs(s.vx) < 0.18 and s.omega < 1.5) or since >= 650)
        ):
            dest = (
                rear
                if not first
                else float(np.clip(rear, PILOT["rear_target_min_m"], PILOT["rear_target_max_m"]))
            )
            if first and s.front + dest - rear > self.readback.edges[1] - 0.085:
                dest -= s.front + dest - rear - self.readback.edges[1] + 0.085
            self.y_target = s.y + dest - rear
            self.mark("pilot_position", s, target_y_m=float(self.y_target))
        if self.y_target is not None:
            if first:
                self.align = abs(s.heading) > (
                    PILOT["rear_yaw_reference_deg"] if self.align else 8.0
                )
            if abs(s.vx) < 0.22:
                self.trim = float(np.clip(self.trim + 0.00025 * (self.y_target - s.y), -0.08, 0.10))
        if self.ramp is None:
            if self.low.observe(s, top=top, supported=full and since >= PILOT["initial_zero_ms"]):
                self.mark("stand_low", s)
                if not first:
                    self.finish("complete")
                elif self.wall_free >= 50 and abs(s.heading) <= 8.0:
                    self.ramp = s.tick
                    self.mark("ramp_start", s)
            if since >= PILOT["low_timeout_ms"] and self.ramp is None and self.end is None:
                self.finish("pilot_low_or_align_timeout" if first else "motion_final_stop_timeout")
            return False
        if self.high.observe(s, top=top, supported=full and s.tick >= self.ramp + 500, high=True):
            self.mark("stand_high", s)
            if self.wall_free >= 50 and abs(s.heading) <= 12.0:
                self.push = s.tick
                self.mark("second_push", s)
                return True
        if s.tick - self.ramp >= PILOT["high_timeout_ms"]:
            self.finish("motion_raise_timeout")
        return False

    def save_frame(self, player, s):
        idx = self.stage_index
        pair = s.top_N[1] if len(self.stages) > 1 else (0.0, 0.0)
        wall2 = s.wall_N[1] if len(self.stages) > 1 else 0.0
        row = (
            s.tick,
            idx + 1,
            int(self.role == "Stair"),
            s.x,
            s.y,
            s.z,
            s.com_z,
            s.vx,
            s.vy,
            s.vz,
            s.pitch,
            s.roll,
            s.heading,
            s.omega,
            s.front,
            *s.wheel_rear,
            *s.wheel_bottom,
            *s.fore,
            *s.length,
            *s.top_N[idx],
            *s.top_N[0],
            *pair,
            s.chassis_up,
            s.chassis_normal,
            s.up,
            self.loads[idx].held_ms,
            int("motion_adopt" in self.events),
            *self.command_now,
            self.last_applied["seq"] if self.last_applied else 0,
            int(any(k in self.events for k in ("attitude_guard", "chassis_guard", "wheel_drop"))),
            *s.riser_N[idx],
            s.wall_N[0],
            wall2,
        )
        self.frames.append(row)
        self.poses.append(player.data.qpos.copy())
        self.adopted_targets.append(player.execution.core.adopted.copy())
        self.decodes.append(player.execution.requested.copy())
        self.contacts.extend((s.tick, *c) for c in s.closed)

    def result(self):
        for st, w in zip(self.stages, self.loads, strict=True):
            e = st["events"]
            impact = e.get("impact")
            st.update(
                contact_side=v2.contact_side(
                    e.get("left_hit", {}).get("tick"), e.get("right_hit", {}).get("tick")
                ),
                speed_bucket=v2.speed_bucket(impact["before_mps"] if impact else None),
                entry=(
                    "no_impact"
                    if impact is None
                    else "truth"
                    if not self.fw
                    else self.entry_cut_name
                    if impact["command_mps"] <= self.entry_min
                    else "admitted"
                    if impact["c_can_enter"]
                    else self.entry_other_name
                ),
                longest_support_ms=w.peak_ms,
                timing_ms={
                    k: e[k]["tick"] - impact["tick"]
                    for k in (
                        "clear",
                        "first_support",
                        "support50",
                        "stair_adopt",
                        "motion_adopt",
                        "qualified_adopt",
                    )
                    if impact and k in e
                },
            )
        return dict(
            case=self.case,
            terminal=self.end,
            first_failure=self.first_failure,
            first_failure_step=self.issue_stage,
            complete=self.end == "complete"
            and self.first_failure is None
            and all("qualified_adopt" in s["events"] for s in self.stages),
            unsafe_return=self.unsafe_return,
            firmware_window=self.firmware_window,
            flat_negative=self.flat.result(self.last, self.fw.samples, self.events)
            if self.flat
            else None,
            truth_return_cancellations=self.cancelled,
            stages=self.stages,
            geometry_names=self.readback.geometry_names(),
        )
