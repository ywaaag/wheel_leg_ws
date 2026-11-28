"""Bounded single-riser check of real C target adoption in the actual V4 plant."""

import torch

from native_stand.simulation.stair_cuda_control import StairCudaControl
from native_stand.simulation.stair_firmware import (
    MOTION_ACTOR,
    MOTION_OWNER,
    STAIR_ACTOR,
    STAIR_OWNER,
)
from native_stand.tasks.stair.firmware_relay import RaiseGate

from .stair_relay_feedback import RelayFeedback
from .stair_skill import StairSkill, StairStepFault


class FirmwareStairProbe(StairSkill):
    """Keep existing single-riser observations/scoring; only C can assign control."""

    def __init__(self, *args, binding, **kwargs):
        super().__init__(*args, **kwargs)
        self.binding = binding

    def attach(self, env):
        super().attach(env)
        self.c = StairCudaControl(
            self.binding["path"], self.binding["sha256"], env.num_envs, env.device
        )
        self.feedback = RelayFeedback(env, self.c)
        self.gate = RaiseGate(env.num_envs, device=env.device)
        self.starts = self.gate.return_ms.clone()
        self.command_out = self.wheel_top.new_zeros(env.num_envs, 3)
        self.command_out[:, 2] = 0.34
        self.published = self.starts.new_zeros(env.num_envs)
        self.actual_sample = self.starts.bool().zero_()
        self.actual_motion = self.actual_sample.clone()
        self.native_pd_ticks = 0
        self.enabled = self.actual_sample.clone()
        self.first_motion_returns = self.actual_sample.clone()
        self.motion_receiver = self.actual_sample.clone()
        self.raised = self.actual_sample.clone()

    def reset(self, env, ids):
        super().reset(env, ids)
        t = env.motion_timing
        # C is the only queue accepting sampled targets. Transport remains one
        # 5 ms wait in packet publication, and V4 sees the committed target.
        t.dr.target_delay[ids] = 0
        self.c.reset(ids, tick=t.base.tick, height=0.34, adopted=t.base.adopted[ids])
        self.feedback.reset(ids)
        self.gate.reset(ids)
        self.starts[ids] = -1
        self.enabled[ids] = self.raised[ids] = self.first_motion_returns[ids] = False
        self.motion_receiver[ids] = False
        self.command_out[ids] = self.command_out.new_tensor([0, 0, 0.34])

    def command(self, _target, _age, _training):
        self.env.height_adapter.target.copy_(self.command_out[:, 2])
        return self.command_out

    def c_actor_frame(self, normal_motion, fallback_stair):
        self.enabled.copy_(self.active_firmware_rows() & (self.c.feedback["sequence"] > 0))
        inp = self.c.observe(self.enabled, aged=self.feedback.delayed_actor_frame(normal_motion))
        self.enabled &= self.c.status == 0
        use = self.enabled & (inp["actor"] == STAIR_ACTOR)
        return torch.where(use[:, None], inp["observation"], fallback_stair)

    def motion_frame(self):
        return self.c.input["observation"].clone(), self.enabled & ~self.actor_valid(self.env)

    def actor_valid(self, env):
        if not hasattr(self, "c"):
            return super().actor_valid(env)
        return self.enabled & (self.c.input["actor"] == STAIR_ACTOR)

    def actions(self, env, raw):
        self.verify_observation()
        self.progress.begin_policy_step()
        # The raw Stair Gaussian remains the learner sample. Its bounded
        # physical target is the packet payload; only adoption verifies credit.
        stair = self.actor_valid(env)
        motion = self.enabled & ~stair
        inp = self.c.input["observation"]
        with torch.no_grad():
            motion_mean = self.motion_packet(inp)
        physical = raw.clamp(-self.bridge_scale, self.bridge_scale)
        mean = torch.where(motion[:, None], motion_mean, physical / self.bridge_scale)
        self.c.publish(
            self.enabled, tick=env.motion_timing.tick + 5, mean=mean, stair_physical=physical
        )
        self.actual_sample.zero_()
        self.actual_motion.zero_()
        self.published.copy_(torch.where(self.enabled, self.c.input["sequence"], 0))
        # The held plant target before this step is only a fallback for the
        # parent's pre-physics bookkeeping. C replaces it at the PD boundary.
        return env.motion_timing.base.adopted / self.bridge_scale, self.stair_owned.clone()

    def motion_packet(self, inputs):
        return self.motion_actor.mean(inputs)

    def initial_command(self, age):
        return (
            self.approach_speed() * ((age - 250) / 300).clamp(0, 1),
            0.0,
            0.34 + 0.06 * (age / 250).clamp(0, 1),
        )

    def update_operator_feedback(self, tick, normal, age):
        approaching = self.gate.return_ms < 0
        command = self.command_out
        x, yaw, height = self.initial_command(age)
        command[:, 0] = torch.where(approaching, x, command[:, 0])
        command[:, 1] = torch.where(approaching, yaw, 0.0)
        command[:, 2] = torch.where(approaching, height, command[:, 2])
        engaged = (self.c.frame["phase"] == 1) | (self.c.frame["phase"] == 2)
        command[:, 0].masked_fill_(engaged | ~normal, 0.0)
        command[:, 2].masked_fill_(~normal, 0.34)
        self.feedback.sample(tick, command)

    def before_v4_apply(self):
        env = self.env
        t = env.motion_timing
        tick = t.base.tick
        if tick % 5:
            return
        normal = self.active_firmware_rows()
        fresh = normal & (self.starts < 0)
        ids = fresh.nonzero(as_tuple=True)[0]
        if ids.numel():
            self.c.reset(ids, tick=tick, height=0.34, adopted=t.base.adopted[ids])
        self.starts.masked_fill_(fresh, tick)
        age = (tick - self.starts).clamp_min(0)
        self.update_operator_feedback(tick, normal, age)
        frame = self.c.pd(normal)
        controlled = normal & ((frame["owner"] == MOTION_OWNER) | (frame["owner"] == STAIR_OWNER))
        invalid = normal & (~controlled | (self.c.status != 0) | (frame["control_fault"] != 0))
        self.handle_native_invalid(invalid, frame, tick)
        controlled &= ~invalid
        self.motion_owned.copy_(controlled & (frame["owner"] == MOTION_OWNER))
        self.stair_owned.copy_(controlled & (frame["owner"] == STAIR_OWNER))
        env.student_actor_valid.copy_(self.stair_owned)
        t.base.requested.copy_(torch.where(controlled[:, None], frame["target"], t.base.requested))
        adopted = (
            (frame["adopted_now"] != 0)
            & (self.published != 0)
            & (frame["adopted_sequence"] == self.published)
        )
        self.actual_sample |= self.stair_owned & adopted
        self.actual_motion |= self.motion_owned & adopted
        self.after_native_adoption(frame, tick, controlled)
        self.native_pd_ticks += 1

    def active_firmware_rows(self):
        return self.ordinary(self.env)

    def approach_speed(self):
        return 2.0

    def handle_native_invalid(self, invalid, frame, tick):
        if bool(invalid.any()):
            chosen = invalid.nonzero(as_tuple=True)[0][:8]
            raise StairStepFault(
                "C stopped or no eligible policy owner before V4 actuation",
                {
                    "tick": tick,
                    "fault": frame["fault"][chosen].tolist(),
                    "control_fault": frame["control_fault"][chosen].tolist(),
                    "owner": frame["owner"][chosen].tolist(),
                    "status": self.c.status[chosen].tolist(),
                },
            )

    def after_native_adoption(self, frame, tick, controlled):
        # At RETURNING, C requests Motion before adopting any Motion packet.
        # Select its receiver on the request, and keep it for the episode.
        self.motion_receiver |= (
            controlled & (frame["ready_tick"] != 0) & (frame["request"] == MOTION_ACTOR)
        )
        command = self.command_out
        first = self.motion_owned & (frame["return_tick"] == tick) & (tick > 0)
        self.first_motion_returns |= first
        io = self.c.feedback
        h, vx, release = self.gate.step(
            tick,
            first_motion_adoption=first,
            motion_owns=self.motion_owned,
            feedback_fresh=controlled,
            adopted_height_m=frame["adopted_height_m"],
            wheel_to_root_m=frame["wheel_to_root_m"],
            estimated_wheel_N=frame["load_estimate"],
            estimated_vx=frame["vx_estimate"],
            tilt_rad=torch.stack((io["pitch"], io["roll"]), -1),
            angular_rate_rad_s=io["gyro"],
            nominal_weight_N=19.50405 * 9.81,
            approach_command_mps=self.approach_speed(),
        )
        returning = self.gate.return_ms >= 0
        command[:, 2] = torch.where(returning, h, command[:, 2])
        command[:, 0] = torch.where(returning, vx, command[:, 0])
        self.raised |= release
        return first, release
