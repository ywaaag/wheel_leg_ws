#!/usr/bin/env python3
"""Bounded fixed-weight Isaac evidence for the shared firmware Stair controller."""

import argparse
import time
import traceback
from functools import partial
from pathlib import Path

import numpy as np
import torch

from native_stand.artifacts.checkpoint import load_actor_source, load_full, load_source
from native_stand.artifacts.io import file_sha256, identified_digest, read_json, write_json_new
from native_stand.experiments.config import job_from_record
from native_stand.learning.inference import InferenceSpec, from_source
from native_stand.learning.ppo.assembly import ACTOR_KEY
from native_stand.learning.ppo.networks import StudentNetwork
from native_stand.learning.ppo.stair_atomic import StairAtomicActor, inference_spec
from native_stand.simulation.isaac.stair_backend import make_measured_env
from native_stand.simulation.isaac.stair_relay_skill import FirmwareStairSkill
from native_stand.simulation.stair_firmware import MOTION_ACTOR, Feedback, Input, Readback
from native_stand.tasks.motion.action_contract import ActionDecoder
from native_stand.tasks.motion.encoding import GEOMETRIC_CHANNELS, INPUT_VERSION
from native_stand.tasks.motion.spec import WIDE_OUTPUT_VERSION
from native_stand.tasks.stair.spec import CONTACT_PATCH

WEIGHTS = {
    "u493": "ae512948d1a65a9f1f245e1785558dd093ee4e5a750d591f473fa0413a38bd30",
    "u200": "8545f4b965167c9cb8d22cb745b26dc9b5ed78a8a5648683d761954184aad7b9",
}
DEPLOYED = {
    "motion050": "7fd4d391803638279840ee2fd614c234e45977913eae804419c93844f9173687",
    "stair63": "a997d3620b9aec50f4b7870e306ed1098af93c5145838404e859af2f7eb6005c",
    "stair63_export": "b9c192886de5feb802b04fa1f58cdae08dd91f0f10065c9a13c406a3765af239",
}
# Whole episode counter ranges, disjoint even under asynchronous reset.
SPLITS = {
    "smoke": 101,
    "dev": 641031,
    "holdout": 831071,
    "deployed_dev": 1732977,
    "deployed_holdout": 2931077,
}
PROFILES = ("matched", "height", "speed", "yaw", "slip", "impulse")
TRUTH = (
    "vx_w",
    "vy_w",
    "vz_w",
    "root_z",
    "first_top_z",
    "main_0_clear",
    "main_1_clear",
    "whole_rear_rel_first_edge",
    "whole_front_rel_first_edge",
    "pitch_rad",
    "roll_rad",
    "omega_rad_s",
    "active",
    "weight_N",
    "left_wheel_up_N",
    "right_wheel_up_N",
)
PAIR_FIELDS = ("top_N", "wall_N", "paired_N", "raw_pair_N", "raw_front_N", "raw_up_N", "count")


def load_deployed(root, reference):
    sources = {k: load_actor_source(root / (k + ".pt")) for k in DEPLOYED}
    if {k: source.sha256 for k, source in sources.items()} != DEPLOYED:
        raise ValueError("Deployment Actor file SHAs differ")
    motion, stair, export = (sources[k] for k in DEPLOYED)
    m, s = [InferenceSpec.from_record(x.payload["inference_spec"]) for x in (motion, stair)]
    a = ActionDecoder.from_contract(m.output_contract)
    expected = ActionDecoder.from_contract(reference)
    heights = torch.tensor([0.25, 0.34, 0.40])
    centers = a.center.centers(heights)
    if (
        any((x.input_dim, x.hidden_dims, x.output_dim) != (31, (256, 128, 64), 6) for x in (m, s))
        or m.kind != "tanh"
        or m.input_contract["version"] != INPUT_VERSION
        or (a.leg_scale, a.wheel_scale) != (0.5, 80.0)
        or m.output_contract["action_version"] != WIDE_OUTPUT_VERSION
        or m.output_contract["output_order_geometric"] != list(GEOMETRIC_CHANNELS)
        or m.output_contract["center_formula"] != reference["center_formula"]
        or m.output_contract["support_offset_table"] != reference["support_offset_table"]
        or not torch.equal(centers, expected.center.centers(heights))
        or s.kind != "stair_atomic_physical"
        or s.output_contract["center_rad"] != centers[0].tolist()
        or export.payload["source_sha256"] != stair.sha256
        or s != InferenceSpec.from_record(export.payload["inference_spec"])
        or any(
            not torch.equal(t, export.payload["actor"][k])
            for k, t in stair.payload["actor"].items()
        )
    ):
        raise ValueError("Deployment Actor semantics or exported Stair tensors differ")
    return (
        from_source(motion, m).actor,
        from_source(stair, s).actor,
        {
            "actor_files_sha256": DEPLOYED,
            "motion_inference": m.record(),
            "stair_inference": s.record(),
            "motion_centers_model_rad": dict(
                zip(("0.25", "0.34", "0.40"), centers.tolist(), strict=True)
            ),
        },
    )


def load_pair(root, job, tag, reference):
    if tag == "deploy":
        return load_deployed(root, reference)
    path = root / (tag + ".pt")
    if file_sha256(path) != WEIGHTS[tag]:
        raise ValueError(f"{tag} checkpoint SHA differs")
    state = load_full(path)
    motion = state["paired_motion"]
    spec = inference_spec(job)
    if (
        identified_digest(state["inference_spec"]) != identified_digest(spec.record())
        or identified_digest(state["output_contract"]) != identified_digest(spec.output_contract)
        or motion["interface_version"] != INPUT_VERSION
        or motion["action_version"] != WIDE_OUTPUT_VERSION
        or identified_digest(motion["output_contract"]) != identified_digest(reference)
        or motion["execution_timing"] != job.assets["delayed_execution"]
        or motion["output_contract"]["output_order_geometric"] != list(GEOMETRIC_CHANNELS)
    ):
        raise ValueError(f"{tag} pair inference identity differs from the frozen V4 reference")
    decoder = ActionDecoder.from_contract(motion["output_contract"])
    centers = decoder.center.centers(torch.tensor([0.25, 0.34, 0.40])).tolist()
    if centers[0] != spec.output_contract["center_rad"]:
        raise ValueError("Stair center differs from frozen control contract")
    net = StudentNetwork(
        actor=True,
        input_dim=31,
        hidden_dims=motion["network_architecture"]["actor_hidden_dims"],
        output_dim=6,
        init_std=torch.ones(6),
    )
    stair = StairAtomicActor(spec)
    net.load_state_dict(motion["actor"], strict=True)
    stair.load_state_dict(state["actor"], strict=True)
    receipt = {
        "pair_sha256": WEIGHTS[tag],
        "run_record_sha256": file_sha256(root / (tag + ".run.json")),
        "stair_inference": spec.record(),
        "motion_network": motion["network_architecture"],
        "motion_output": motion["output_contract"],
        "motion_centers_model_rad": dict(zip(("0.25", "0.34", "0.40"), centers, strict=True)),
    }
    return net.eval().requires_grad_(False), stair.eval().requires_grad_(False), receipt


def load_comparison_sources(plan, job):
    """Validate the fixed receiver and each Stair Actor before opening a plant."""
    if plan["approach"] != job.assets["motion_controller"]:
        raise ValueError("Approach checkpoint differs from the Isaac plant binding")

    def checkpoint(ref):
        source = load_source(ref["path"])
        if source.sha256 != ref["sha256"]:
            raise ValueError("Fixed calibration source SHA differs")
        return source

    approach = checkpoint(plan["approach"]).payload
    receiver = checkpoint(plan["receive"]).payload["paired_motion"]
    layout = receiver["network_architecture"]
    for key in ("interface_version", "action_version", "output_contract", "execution_timing"):
        if identified_digest(receiver[key]) != identified_digest(approach[key]):
            raise ValueError(f"Fixed Motion receiver and approach differ in {key}")
    if (
        layout["actor_input"] != 31
        or layout["hidden_activation"] != "ELU(alpha=1)"
        or layout["mean_output"] != "Tanh"
    ):
        raise ValueError("Fixed Motion receiver network contract differs")
    motion = StudentNetwork(
        actor=True,
        input_dim=31,
        hidden_dims=layout["actor_hidden_dims"],
        output_dim=6,
        init_std=torch.ones(6),
    )
    motion.load_state_dict(receiver["actor"], strict=True)
    spec = inference_spec(job)
    stairs = {}
    for tag, ref in plan["stairs"].items():
        if not tag or Path(tag).name != tag or tag in (".", ".."):
            raise ValueError("Invalid fixed Stair label")
        stairs[tag] = from_source(checkpoint(ref), spec).actor
    if not 1 <= len(stairs) <= 8:
        raise ValueError("Expected 1–8 fixed Stair candidates")
    return motion.eval().requires_grad_(False), stairs


class CalibrationSkill(FirmwareStairSkill):
    """Keep both original C and V4 safety; isolate rows and record pre-reset events."""

    def __init__(self, *args, suite, near, far, off_rows, hold, fast, separate_motion=False, **kwargs):
        # No frozen approach override and no training-only flat/early-return termination.
        super().__init__(*args, paired_settings=None, **kwargs)
        self.suite = suite
        self.near = near
        self.far = far
        self.pilot = suite == "pilot20"
        self.off_rows = off_rows
        self.hold = hold
        self.fast = fast
        self.separate_motion = separate_motion
        self.rec = None

    def motion_packet(self, inputs):
        receiver = super().motion_packet(inputs)
        if not self.separate_motion:
            return receiver
        return torch.where(self.motion_receiver[:, None], receiver, self.motion_actor.mean(inputs))

    def attach(self, env):
        super().attach(env)
        self.episode = torch.full_like(self.starts, -1)
        self.reset_tick = self.episode.clone()
        self.row = torch.arange(env.num_envs, device=env.device)
        self.profile = self.row.clone().zero_()
        self.pre_yaw = self.speed.clone().zero_()
        self.initial_adopted = self.entry_target.clone()
        self.horizon = 5500 if self.scene_level == 0 else 8500
        self.step_n = 2 if self.scene_level else 1
        self.impulse = self.speed.clone().zero_()
        self.distance = self.speed.clone().zero_()
        self.pd_enabled = self.flat.clone().zero_()
        self.capture_plant = False
        if self.suite in ("single20", "pilot20"):
            env.stage_spec["stair_calibration_near"] = list(self.near)
        if self.pilot:
            env.stage_spec["stair_calibration_far"] = list(self.far)
        if self.fast:
            env.stage_spec["stair_calibration_far_only"] = True
        n_stair = int(env.stage_spec["slot_counts"][0])
        # Preassigned operator sequences. They never depend on the simulated
        # wheel contact, stair phase, attitude, height or observed success.
        local = torch.where(self.flat, self.row - n_stair, self.row)
        size = torch.where(self.flat, env.num_envs - n_stair, n_stair)
        self.change_l = 2 * (local < size - self.off_rows).int()
        stick_release = [1675, 2525, 1780, 4100] if self.hold else [2225, 3350, 2600, 3700]
        self.pilot_off_ms = self.starts.new_tensor(stick_release)[local % 4]
        if self.fast:
            self.pilot_off_ms.fill_(4100)
            self.pilot_tow = self.speed.new_tensor([0.0, 28.0, 48.0, 68.0])[local % 4]
            self.tow_force = self.speed.new_zeros(env.num_envs, 1, 3)
            self.tow_body = self.row.new_tensor([env.robot.body_names.index("robot")]).int()
        if self.suite in ("stress", "single20", "pilot20"):
            robot = env.robot
            self.slip_views = []
            for side in ("left_wheel", "right_wheel"):
                (path,) = [p for p in robot.root_view.link_paths[0] if p.endswith("/" + side)]
                view = robot._physics_sim_view.create_rigid_body_view(
                    path.replace("/env_0/", "/env_*/")
                )
                if view.count != env.num_envs or view.max_shapes != 1:
                    raise RuntimeError("Flat slip wheel view row/shape mapping differs")
                self.slip_views.append(view)

    def reset(self, env, ids):
        super().reset(env, ids)
        self.episode[ids] += 1
        tick = env.motion_timing.base.tick
        self.reset_tick[ids] = tick
        self.initial_adopted[ids] = env.motion_timing.base.adopted[ids]
        counter = env.identified_dr.episodes[ids]
        from runtime_support import noise

        self.distance[ids] = env.motion_stair_edges[ids] - env.robot.data.root_pos_w.torch[ids, 1]
        # Same heading experiment on corresponding stair and matched-flat lanes.
        n_stair = int(env.stage_spec["slot_counts"][0])
        local = self.row[ids] % n_stair
        self.speed[ids] = (1.9 + 0.30 * noise(counter, local, 1, 94817)[:, 0]).clamp(1.6, 2.2)
        pattern = (local + counter) % 3
        self.pre_yaw[ids] = (pattern - 1) * 0.16
        if self.pilot:
            self.speed[ids] = torch.where(local % 4 >= 2, 2.20, self.speed[ids])
        if self.fast:
            self.speed[ids] = 2.20
        if self.suite in ("stress", "single20", "pilot20"):
            pattern = local if self.suite == "stress" else local + counter % len(PROFILES)
            self.profile[ids] = torch.where(self.flat[ids], pattern % len(PROFILES), 0)
            self.set_slip_material(ids[self.profile[ids] == 4])
        self.impulse[ids] = torch.where(counter % 2 == 0, 1.0, -1.0)

    def set_slip_material(self, ids):
        if not len(ids):
            return
        from native_stand.simulation.isaac.contact_materials import (
            physics_tensor,
            read_native,
            write_native,
        )

        host = ids.cpu().int()
        for view in self.slip_views:
            src = read_native(view, "get_material_properties")
            props = physics_tensor(src).cpu().clone()
            props[host.long(), :, :2] = 0.07
            write_native(view, "set_material_properties", (props, host), material_source=src)
            after = physics_tensor(read_native(view, "get_material_properties")).cpu()
            torch.testing.assert_close(after[host.long(), :, :2], props[host.long(), :, :2])

    def initial_command(self, age):
        vx, _, h = super().initial_command(age)
        yaw = torch.where((age >= 600) & (age < 2000), self.pre_yaw, 0.0)
        plateau = ((age - 1400) / 150).clamp(0, 1) * ((2250 - age) / 200).clamp(0, 1)
        if self.suite in ("stress", "single20", "pilot20"):
            h = h - 0.04 * plateau * (self.profile == 1)
            vx = torch.where(self.profile == 2, vx + (1.6 - vx) * plateau, vx)
            yaw = torch.where(self.profile == 3, self.impulse * 0.48 * plateau, yaw)
        return vx, yaw, h

    def update_operator_feedback(self, tick, normal, age):
        if not self.pilot:
            return super().update_operator_feedback(tick, normal, age)
        vx, yaw, height = self.initial_command(age)
        # Scripted stick release, wait, then push, based on the operator's
        # chosen lane/time only. There is no actual return event in this law.
        stop = ((self.pilot_off_ms + 100 - age) / 100).clamp(0, 1)
        push = ((age - self.pilot_off_ms - 1400) / 300).clamp(0, 1)
        travel = ((4900 - age) / 100).clamp(0, 1)
        vx_stair = vx * stop
        if not self.hold:
            vx_stair += 1.15 * push * travel
        command = self.command_out
        command[:, 0] = torch.where(normal, torch.where(self.flat, vx, vx_stair), 0.0)
        command[:, 1] = torch.where(normal, yaw, 0.0)
        command[:, 2] = torch.where(normal, height, 0.34)
        self.feedback.sample(tick, command)
        self.c.feedback["driving"].copy_(3 | (self.change_l << 8))

    def sample(self):
        tick = self.env.motion_timing.base.tick
        if tick == self.last_tick:
            return
        self.last_tick = tick
        if self.contact_pairs is None:
            from native_stand.simulation.isaac.stair_contacts import StairContactPairs

            self.contact_pairs = StairContactPairs(self.env, CONTACT_PATCH, audit=True)
            if self.lesson.second:
                self.second_pairs = StairContactPairs(
                    self.env, CONTACT_PATCH, second=True, audit=True
                )
        top, wall, paired = self.read_step_pairs()
        self.wheel_top.copy_(top[:, self.env.wheel_sensor_ids])
        self.wheel_wall.copy_(wall[:, self.env.wheel_sensor_ids])
        # Preserve invalid-contact protection. PPO progress and rewards are
        # unused; independent traces carry scoring instead.
        invalid = ((paired < 0) | ~torch.isfinite(paired) | ~torch.isfinite(top)).any(-1)
        self.progress.contact_fault |= invalid & self.ordinary(self.env)
        if self.rec is not None:
            self.rec.physics(self)

    def before_v4_apply(self):
        env = self.env
        tick = env.motion_timing.base.tick
        if self.fast and tick >= 2100:
            # A preset external forward pull on the raised robot, never an
            # edit to encoders, root state, packet or controller input.
            age = tick - self.reset_tick
            scale = ((age - 2100) / 100).clamp(0, 1) * ((2700 - age) / 100).clamp(0, 1)
            self.tow_force[:, 0, 1].copy_(scale * self.pilot_tow)
            env.robot.instantaneous_wrench_composer.set_forces_and_torques_index(
                forces=self.tow_force, body_ids=self.tow_body, is_global=True
            )
        if self.suite in ("stress", "single20", "pilot20") and tick % 10 == 0:
            # A fixed impulse schedule, with no reaction to scored contact or controller state.
            ids = ((self.profile == 5) & (tick - self.reset_tick == 1700)).nonzero(as_tuple=True)[0]
            if len(ids):
                vel = env.robot.data.root_com_vel_w.torch[ids].clone()
                vel[:, 0] += self.impulse[ids] * 0.23
                vel[:, 1] -= 0.32
                env.robot.write_root_com_velocity_to_sim_index(
                    root_velocity=vel, env_ids=ids.to(torch.int32)
                )
        self.capture_plant = tick % 5 == 0 and self.rec is not None
        if self.capture_plant:
            self.pd_enabled.copy_(self.active_firmware_rows())
        return super().before_v4_apply()

    def after_v4_apply(self):
        super().after_v4_apply()
        if self.capture_plant:
            base = self.env.motion_timing.base
            self.rec.applied(base.tick - 1, base.adopted)

    def actions(self, env, raw):
        result = super().actions(env, raw)
        if self.rec is not None:
            self.rec.policy(self)
        return result

    def after_native_adoption(self, frame, tick, controlled):
        if self.pilot:
            # On return the C snapshot still requests 0.25 m. On the next
            # PD/policy frame, the original operator command resumes directly.
            returned = self.motion_owned & (frame["return_tick"] == tick) & (tick > 0)
            self.first_motion_returns |= returned
            self.returns.add_(returned)
        else:
            super().after_native_adoption(frame, tick, controlled)
        if self.rec is not None:
            fresh = self.pd_enabled & (self.starts == tick)
            self.initial_adopted.copy_(
                torch.where(
                    fresh[:, None], self.env.motion_timing.base.adopted, self.initial_adopted
                )
            )
            self.rec.pd(self, tick, controlled)

    def _terminal_and_next_motion(self, safety_end, guards):
        # The same safety inputs end the episode. Preserve the offending row before
        # reset, and never stop a flat test merely because it detected Stair.
        guards = (
            *guards,
            ("C bridge status", self.bad_native_status),
            ("inhibited owner", self.stopped),
        )
        faults = sum(mask.to(torch.int32) << i for i, (_, mask) in enumerate(guards))
        age = self.env.motion_timing.base.tick - self.reset_tick
        timeout = age >= self.horizon
        done = safety_end | (faults != 0) | timeout
        if self.rec is not None:
            self.rec.terminal(self, faults, safety_end, timeout)
        return done, torch.zeros_like(done)


class Trace:
    def __init__(self, skill, steps):
        self.zero = skill.env.motion_timing.base.tick
        self.steps = steps
        self.rows = n = skill.env.num_envs
        self.bodies = names = list(skill.env.sensor.body_names)
        self.groups = skill.env.motion_stair_readback["tread_contact_body_groups"]
        self.wheels = skill.env.wheel_sensor_ids
        device = skill.env.device

        def allocate(frames, cols, *, integer=False):
            dtype = torch.int32 if integer else torch.float32
            return torch.zeros((frames, n, *cols), dtype=dtype, device=device)

        self.arrays = {
            "truth": allocate(steps * 10 + 1, (len(TRUTH),)),
            "contact_1": allocate(steps * 10 + 1, (len(names), len(PAIR_FIELDS))),
            "terminal": allocate(steps + 1, (3,), integer=True),
            "feedback": allocate(steps * 2 + 1, (len(skill.c.feedback.words[0]),), integer=True),
            "readback": allocate(steps * 2 + 1, (len(skill.c.frame.words[0]),), integer=True),
            "pd_meta": allocate(steps * 2 + 1, (7,), integer=True),
            "gate": allocate(steps * 2 + 1, (7,)),
            "policy_meta": allocate(steps + 1, (3,), integer=True),
            "policy_input": allocate(steps + 1, (len(skill.c.input.words[0]),), integer=True),
            "aged_feedback": allocate(
                steps + 1, (len(skill.feedback.aged.words[0]),), integer=True
            ),
            "packet": allocate(steps + 1, (12,)),
            "reset_target": allocate(steps * 2 + 1, (6,)),
            "plant_adopted": allocate(steps * 2 + 1, (6,)),
        }
        if skill.lesson.second:
            self.arrays["contact_2"] = torch.zeros_like(self.arrays["contact_1"])
        self.begin = {
            "first_episode": skill.episode.tolist(),
            "first_reset_tick": skill.reset_tick.tolist(),
            "is_flat": skill.flat.tolist(),
            "profile": skill.profile.tolist(),
            "speed_cmd_mps": skill.speed.tolist(),
            "reset_distance_proxy_m": skill.distance.tolist(),
            "lateral_sign": skill.impulse.tolist(),
            "yaw_cmd_rad_s": skill.pre_yaw.tolist(),
            "edges_w": skill.env.motion_stair_edges.tolist(),
            "stage_readback": skill.env.motion_stair_readback,
            "command_style": "pilot_clock_only" if skill.pilot else "raise_gate_research",
            "pilot_repush": not skill.hold if skill.pilot else None,
            "pilot_forward_force_N_by_row": skill.pilot_tow.tolist() if skill.fast else None,
            "pilot_forward_force_schedule_ms": [2100, 2200, 2600, 2700] if skill.fast else None,
            "change_l_by_row": skill.change_l.tolist() if skill.pilot else None,
            "pilot_stick_release_ms_by_row": skill.pilot_off_ms.tolist() if skill.pilot else None,
        }
        self.arrays["pos_first"] = allocate(steps * 10 + 1, (2,))
        if skill.separate_motion:
            self.arrays["support_geometry"] = allocate(steps * 10 + 1, (3,))
            self.arrays["motion_packet_source"] = allocate(steps + 1, (), integer=True)

    def physics(self, skill):
        env = skill.env
        idx = env.motion_timing.base.tick - self.zero
        a = self.arrays
        a["contact_1"][idx].copy_(skill.contact_pairs.pairs)
        if skill.second_pairs is not None:
            a["contact_2"][idx].copy_(skill.second_pairs.pairs)
        data = env.robot.data
        # Use first riser's fixed reference on every 1 ms sample. Retain the
        # two true wheel AABB tails; a later lesson cannot move this edge.
        low, high = skill.bounds()
        edge = env.motion_stair_edges
        sample = skill._measure()
        a["truth"][idx].copy_(
            torch.column_stack(
                (
                    data.root_lin_vel_w.torch,
                    data.root_pos_w.torch[:, 2],
                    env.scene.env_origins[:, 2] + env.motion_stair_rise,
                    low[:, skill.wheel_shapes, 1] - edge[:, None],
                    low[..., 1].amin(-1) - edge,
                    high[..., 1].amax(-1) - edge,
                    sample["angles_rad"],
                    sample["angular_speed_rad_s"],
                    skill.ordinary(env),
                    skill.body_weight_N,
                    sample["wheel_up_N"],
                )
            )
        )
        a["pos_first"][idx].copy_(data.root_pos_w.torch[:, :2])
        if skill.separate_motion:
            a["support_geometry"][idx].copy_(
                torch.column_stack((sample["wheel_fore_offset_m"], sample["other_up_N"]))
            )

    def pd(self, skill, tick, controlled):
        i = (tick - self.zero) // 5
        a = self.arrays
        a["feedback"][i].copy_(skill.c.feedback.words)
        a["readback"][i].copy_(skill.c.frame.words)
        a["pd_meta"][i].copy_(
            torch.column_stack(
                (
                    skill.episode,
                    skill.starts,
                    controlled,
                    skill.c.status,
                    skill.stopped,
                    skill.reset_tick,
                    skill.pd_enabled,
                )
            )
        )
        a["gate"][i].copy_(
            torch.column_stack(
                (
                    skill.gate.return_ms,
                    skill.gate.ready_since,
                    skill.gate.release_ms,
                    skill.command_out,
                    skill.returns,
                )
            )
        )
        a["reset_target"][i].copy_(skill.initial_adopted)

    def applied(self, tick, target):
        self.arrays["plant_adopted"][(tick - self.zero) // 5].copy_(target)

    def policy(self, skill):
        i = (skill.env.motion_timing.base.tick - self.zero) // 10
        a = self.arrays
        a["policy_meta"][i].copy_(
            torch.column_stack((skill.episode, skill.enabled, skill.c.status))
        )
        a["policy_input"][i].copy_(skill.c.input.words)
        a["aged_feedback"][i].copy_(skill.feedback.aged.words)
        a["packet"][i].copy_(skill.c.packet)
        if skill.separate_motion:
            motion = skill.enabled & (skill.c.input["actor"] == MOTION_ACTOR)
            a["motion_packet_source"][i].copy_(motion * (1 + skill.motion_receiver.int()))

    def terminal(self, skill, faults, safety_end, timeout):
        i = (skill.env.motion_timing.base.tick - self.zero) // 10
        self.arrays["terminal"][i].copy_(torch.column_stack((faults, safety_end, timeout)))

    def save(self, folder, metadata):
        meta = {
            **metadata,
            **self.begin,
            "tick_origin_ms": self.zero,
            "simulated_ms": self.steps * 10,
            "truth_fields": TRUTH,
            "sensor_bodies": self.bodies,
            "main_wheels": [int(i) for i in self.wheels],
            "body_groups": self.groups,
            "pair_fields": PAIR_FIELDS,
            "profiles": PROFILES,
            "pd_meta_fields": [
                "episode",
                "starts",
                "controlled",
                "status",
                "stopped",
                "reset_tick",
                "enabled",
            ],
            "gate_fields": [
                "return_ms",
                "ready_since_ms",
                "release_ms",
                "cmd_vx",
                "cmd_yaw",
                "cmd_h",
                "returns",
            ],
            "policy_meta_fields": ["episode", "enabled", "status"],
            **(
                {
                    "motion_packet_sources": {"1": "approach", "2": "receive"},
                    "support_geometry_fields": ["wheel_0_fore_m", "wheel_1_fore_m", "other_up_N"],
                }
                if "motion_packet_source" in self.arrays
                else {}
            ),
            "terminal_flags": [
                "runtime fault",
                "initialization rejected",
                "contact buffer",
                "owner mismatch",
                "nonfinite score",
                "C bridge",
                "C inhibited",
            ],
            "raw_abi": {
                s.__name__: [name for name, _ in s._fields_] for s in (Feedback, Input, Readback)
            },
        }
        folder.mkdir(exist_ok=False)
        path = folder / "signals.npz"
        np.savez_compressed(path, **{k: x.cpu().numpy() for k, x in self.arrays.items()})
        write_json_new(folder / "trace.json", {**meta, "signals_sha256": file_sha256(path)})


def run(args):
    root = args.inputs
    source = read_json(root / "u200.run.json")
    job = job_from_record(source["config"])
    policy_set = read_json(args.policy_set) if args.policy_set else None
    if policy_set is not None:
        receiver, candidates = load_comparison_sources(policy_set, job)
    tags = args.pairs or (list(candidates) if policy_set is not None else list(WEIGHTS))
    if set(tags) - (candidates.keys() if policy_set is not None else {*WEIGHTS, "deploy"}):
        raise ValueError("Unknown fixed calibration policy label")
    seed = SPLITS[args.split] + args.batch * 4096
    binding = {"path": str(args.device), "sha256": file_sha256(args.device)}
    receipt = read_json(args.device.with_name("receipt.json"))
    if binding["sha256"] != receipt["library_sha256"]:
        raise ValueError("CUDA C library SHA does not match its build receipt")
    meta = {
        "seed": seed,
        "split": args.split,
        "batch": args.batch,
        "suite": args.suite,
        "level": args.level,
        "device_binding": binding,
        "firmware_commit": receipt["firmware_commit"],
        "device_receipt_sha256": file_sha256(args.device.with_name("receipt.json")),
        "PPO_updates": 0,
        "model_selection": "deterministic means from separately bound 31D deployment Actors"
        if args.pairs == ["deploy"]
        else "both full checkpoint deterministic means",
        "near_distance_m": args.near if args.suite in ("single20", "pilot20") else None,
        "far_distance_m": args.far if args.suite == "pilot20" else None,
        "off_rows_per_terrain": args.off_rows,
        "fast_coverage_only": args.pilot_fast_coverage,
        "diagnostic_script_sha256": file_sha256(Path(__file__)),
        "split_counter_base": SPLITS[args.split],
    }
    if policy_set is not None:
        meta.update(
            model_selection="fixed approach and receiver; deterministic Stair candidate means",
            policy_set_sha256=file_sha256(args.policy_set),
            motion_approach=policy_set["approach"],
            motion_receive={**policy_set["receive"], "component": "paired_motion.actor"},
        )
    args.output.mkdir(parents=True, exist_ok=False)
    write_json_new(
        args.output / "plan.json",
        {**meta, "input": str(root), "envs": args.envs, "steps": args.steps, "pairs": tags},
    )
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("highest")
    env = make_measured_env(
        job,
        None,
        probe_envs=args.envs,
        relay_level=args.level,
        probe_flat_rows=args.flat_rows,
        probe_seed=seed,
        skill_factory=partial(
            CalibrationSkill,
            binding=binding,
            suite=args.suite,
            near=args.near,
            far=args.far,
            off_rows=args.off_rows,
            hold=args.pilot_hold,
            fast=args.pilot_fast_coverage,
            separate_motion=policy_set is not None,
        ),
    )
    try:
        baseline_dr = env.core.identified_dr.episodes.clone()
        for tag in tags:
            print("PAIR", tag, "seed", seed, "stage", args.level, flush=True)
            ref = env.motion_source["output_contract"]
            if policy_set is None:
                motion, stair, contract = load_pair(root, job, tag, ref)
            else:
                motion, stair = receiver, candidates[tag]
                contract = {
                    "stair_checkpoint": policy_set["stairs"][tag],
                    "stair_inference": inference_spec(job).record(),
                    "motion_output": ref,
                }
            motion.to(env.core.device)
            stair.to(env.core.device)
            started = time.monotonic()
            skill = env.skill
            with torch.inference_mode():
                env.core.identified_dr.episodes.copy_(baseline_dr + seed)
                torch.manual_seed(seed)
                env.reset()
                skill.rec = Trace(skill, args.steps)
                for i in range(args.steps):
                    obs = env.paired_observations()
                    env.step_pair(
                        {
                            "motion": motion.mean(obs["motion"][ACTOR_KEY]),
                            "stair": stair.mean(obs["stair"][ACTOR_KEY]),
                        }
                    )
                    if (i + 1) % 100 == 0:
                        print(
                            tag,
                            (i + 1) * 10,
                            "ms",
                            round(time.monotonic() - started, 1),
                            "wall s",
                            flush=True,
                        )
            skill.rec.save(
                args.output / tag,
                {**meta, "pair": tag, "contract": contract, "wall_s": time.monotonic() - started},
            )
            skill.rec = None
    except BaseException:
        traceback.print_exc()
        with torch.inference_mode():
            env.core.close()
        env.app.close(exit_code=1)
        raise
    else:
        with torch.inference_mode():
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--device", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", nargs="+")
    parser.add_argument(
        "--policy-set", type=Path, help="SHA-bound approach, receiver and Stair sources"
    )
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--level", type=int, choices=range(5), default=0)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--flat-rows", type=int)
    parser.add_argument("--off-rows", type=int, default=0)
    parser.add_argument("--steps", type=int, default=570)
    parser.add_argument(
        "--suite", choices=("matched", "stress", "single20", "pilot20"), default="matched"
    )
    parser.add_argument("--near", nargs=2, type=float, default=(0.50, 1.12))
    parser.add_argument("--far", nargs=2, type=float, default=(2.85, 3.55))
    parser.add_argument("--pilot-hold", action="store_true")
    parser.add_argument("--pilot-fast-coverage", action="store_true")
    args = parser.parse_args()
    if args.flat_rows is None:
        args.flat_rows = args.envs // 2
    if (
        not 4 <= args.envs <= 96
        or not 1 <= args.flat_rows < args.envs
        or not 1 <= args.steps <= 3500
        or not 0 <= args.batch <= 19
        or not 0.40 <= args.near[0] < args.near[1] <= 1.65
        or not 2.85 <= args.far[0] < args.far[1] <= 5.25
        or not 0 <= args.off_rows < min(args.flat_rows, args.envs - args.flat_rows)
    ):
        parser.error("Out of bounds: use 4–96 rows, 1–3500 steps, and batch 0–19")
    if args.suite in ("single20", "pilot20") and (args.level != 0 or args.pairs != ["deploy"]):
        parser.error("single20 and pilot20 use only the deployed Actors at level zero")
    if (args.off_rows or args.pilot_hold) and args.suite != "pilot20":
        parser.error("off-rows and pilot-hold require the manual pilot20 operator")
    if args.pilot_fast_coverage and (
        args.suite != "pilot20" or not args.pilot_hold or args.off_rows
    ):
        parser.error("pilot-fast-coverage is a labeled push test with the switch on and pilot hold")
    run(args)


if __name__ == "__main__":
    main()
