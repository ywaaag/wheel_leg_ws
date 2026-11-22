"""Timed Jump relay contract and contact-only-in-training objective."""

from dataclasses import dataclass

import torch

from native_stand.tasks.jump.geometry import CHANNELS
from native_stand.tasks.motion.execution_limits import MotorLimits

ACTION = "jump_relay_150_80_v1"
INTERFACE = "jump_motion31_time33_v1"
CRITIC = "jump_relay_v4_causal576_v1"
COURSE = "jump_relay_flat_dr_v1"
REWARD = "jump_relay_air_progress_motion_catch_v1"
PROTOCOL = "jump_relay_training_only_v1"
EXECUTION = "jump_relay_timed_candidate_c_equivalent_v1"
ACTOR_DIM = 33
BLEND_MS = 30
POLICY_MS = 10
QUICK_MS = 350
HEIGHT = 0.34

# Explicit checkpoint layout. All histories contain past ticks, never future inputs.
FIELDS = (
    ("policy", 33),
    ("true_sensor", 16),
    ("root_velocity", 3),
    ("root_height", 1),
    ("wheel_normal", 2),
    ("adopted", 6),
    ("requested", 6),
    ("target_history20ms", 120),
    ("held_joint_sensor", 8),
    ("motor", 6),
    ("equivalent_spring", 6),
    ("v4_net", 6),
    ("modal_response24ms", 96),
    ("joint_sensor_history10ms", 80),
    ("wheel_torque_history15ms", 30),
    ("actor_sensor_history3steps", 48),
    ("v4_fit", 26),
    ("v4_reference", 4),
    ("timing_and_dr", 21),
    ("reward_memory", 18),
    ("geometry", 12),
    ("modal_motor_and_equivalent", 8),
    ("blend_anchor", 6),
    ("physical_stroke", 2),
    ("controller_state", 12),
)
CRITIC_DIM = sum(n for _, n in FIELDS)

# Grounded launch velocity, true takeoff, air rise, wheel clearance, tucked clearance,
# keep moving, symmetric, alignment, clean Motion catch, failure, impact.
WEIGHTS = (1.4, 2.5, 20.0, 16.0, 7.0, -1.2, -0.75, -0.8, 14.0, -4.0, -0.8)
OUTCOME_FIELDS = (
    "attempted",
    "eligible",
    "took_off",
    "fast",
    "caught",
    "virtual_clear",
    "plant_fault",
)


def contract(job):
    rule = job.assets["jump_relay"]
    return dict(
        action_version=ACTION,
        input_version=INTERFACE,
        mean_activation="Tanh",
        actor_columns=["Motion31 unchanged", "jump_time_seconds", "jump_time_fraction"],
        output_order_model=list(CHANNELS),
        leg_halfwidth_rad=1.5,
        wheel_halfwidth_rad_s=80.0,
        input_leg_q_and_previous_scale_rad=1.5,
        input_wheel_previous_scale_rad_s=100.0,
        leg_target="current adopted legs + 1.5*clipped raw; hard absolute envelope [-1.5,1.5]",
        wheel_target="current adopted wheel speed + 80*clipped raw; absolute cap ±80 rad/s",
        previous_source="actual locally adopted V4 target",
        schedule=dict(
            trigger="rising user key (training: simulated clock)",
            turnback="unconditional fixed clock on the 10ms boundary",
            jump_ms=rule["jump_ms"],
            catch_ms=rule["catch_ms"],
            blend_ms=BLEND_MS,
        ),
        motion_actor_sha256=job.assets.get("jump_bindings", {})
        .get("motion_actor", {})
        .get("sha256"),
        training_contact="rewards, safety, telemetry and Critic only",
        physical_effort_caps_Nm=list(job.control.effort_limits_nm),
        equivalent_exec=EXECUTION,
        deployment_verified=False,
    )


@dataclass(frozen=True)
class RelayTask:
    job: object
    contract: dict

    def evaluation_protocol(self):
        return dict(version=PROTOCOL, conditions=[], capability_accepted=False)


def build_task(job):
    rule = job.assets.get("jump_relay", {})
    jump, catch = rule.get("jump_ms"), rule.get("catch_ms")
    if (
        (job.task, job.algorithm, job.backend) != ("jump", "ppo", "isaac")
        or vars(job.observation)
        != dict(
            frame_dim=22,
            actor_dim=ACTOR_DIM,
            critic_dim=CRITIC_DIM,
            leg_input_scale_rad=1.5,
            wheel_input_scale_rad_s=100.0,
        )
        or (
            job.model.interface,
            job.model.actor_input,
            job.model.critic_input,
            job.model.critic_privileged_version,
            job.model.action_version,
        )
        != (INTERFACE, ACTOR_DIM, CRITIC_DIM, CRITIC, ACTION)
        or (
            job.action.version,
            job.action.order,
            job.action.leg_scale_rad,
            job.action.wheel_scale_rad_s,
        )
        != (ACTION, CHANNELS, 1.5, 80.0)
        or (
            job.control.physics_dt_s,
            job.control.pd_dt_s,
            job.control.policy_dt_s,
            job.control.leg_kp,
            job.control.leg_kd,
            job.control.wheel_kv,
            job.control.height_command_m,
            job.control.effort_limits_nm,
        )
        != (0.001, 0.005, 0.01, 40.0, 2.0, 0.2, HEIGHT, MotorLimits().caps)
        or (job.reward.version, job.reward.weights, job.reward.dt) != (REWARD, WEIGHTS, 0.01)
        or job.reward.fields
        or (job.curriculum.version, job.curriculum.stage) != (COURSE, 0)
        or job.curriculum.stages
        or job.evaluation.protocol_version != PROTOCOL
        or job.evaluation.conditions
        or job.initialization.mode != "scratch"
        or job.ppo.critic_warmup_updates
        or job.ppo.dq_gain_coefficient
        or job.ppo.boundary_coefficient
        or job.runtime.device != "cuda:0"
        or not job.runtime.headless
        or set(rule) != {"version", "jump_ms", "catch_ms"}
        or rule.get("version") != EXECUTION
        or type(jump) is not int
        or not 550 <= jump <= 750
        or jump % POLICY_MS
        or type(catch) is not int
        or not 1750 <= catch <= 2000
        or catch % POLICY_MS
        or job.runtime.steps_per_env * POLICY_MS != jump
        or any(
            x in job.assets
            for x in (
                "jump_contact_feedback",
                "jump_launch_shape",
                "jump_motor_request",
                "jump_physics_transition",
            )
        )
    ):
        raise ValueError(
            "Jump relay needs its explicit time33/causal576, fixed-time and scratch contract"
        )
    return RelayTask(job, contract(job))


def actor_input(motion, elapsed_ms, jump_ms):
    age = motion.new_full((len(motion), 1), elapsed_ms * 0.001)
    return torch.cat((motion, age, age * (1000.0 / jump_ms)), -1)


def blend_target(anchor, target, elapsed_ms):
    """Same local, actually adopted starting target and 3-policy-step blend as Stair."""
    return anchor.lerp(target, min(1.0, (elapsed_ms + POLICY_MS) / BLEND_MS))


def jump_target(raw, adopted):
    """An explicit increment in model channels; both physical caps still apply."""
    scales = raw.new_tensor([1.5, 1.5, 80.0, 1.5, 1.5, 80.0])
    target = adopted + raw.clamp(-1, 1) * scales
    return target.clamp(-scales, scales)


class AirProgress:
    """Each episode credits one genuine takeoff and one first flight."""

    def __init__(self, reference):
        n = len(reference)
        marks = dict(device=reference.device, dtype=torch.bool)
        for name in ("supported", "taken", "landed"):
            setattr(self, name, torch.zeros(n, **marks))
        for name in ("streak", "takeoff_ms", "first_land_ms"):
            setattr(self, name, torch.zeros(n, dtype=torch.long, device=reference.device))
        for name in (
            "start_z",
            "rise",
            "wheel",
            "tuck",
            "push",
            "segment_start",
            "span",
            "land_peak",
            "touchdown_tilt",
            "touchdown_down",
            "takeoff_speed",
            "forward_loss",
        ):
            setattr(self, name, reference.new_zeros(n))
        self.in_clearance = torch.zeros(n, **marks)

    def track_landing(self, sample, elapsed_ms, valid):
        contact = (sample["normal"] > 2.0).any(-1) | sample["guide_contact"] | sample["restricted"]
        first = valid & self.taken & ~self.landed & contact
        self.first_land_ms.copy_(torch.where(first, elapsed_ms, self.first_land_ms))
        self.touchdown_tilt.copy_(
            torch.where(first, sample["tilt"].abs().amax(-1), self.touchdown_tilt)
        )
        self.touchdown_down.copy_(torch.where(first, -sample["COMv"][:, 2], self.touchdown_down))
        self.landed |= first
        window = self.landed & (elapsed_ms - self.first_land_ms < 20) & valid
        self.land_peak.copy_(
            torch.where(
                window, torch.maximum(self.land_peak, sample["normal"].sum(-1)), self.land_peak
            )
        )

    def tick(self, sample, elapsed_ms, valid, forward, command):
        w = WEIGHTS
        z = sample["COM"][:, 2]
        vz = sample["COMv"][:, 2]
        present = sample["normal"] > 2.0
        ground = present.all(-1) & ~sample["restricted"] & ~sample["guide_contact"] & valid
        self.supported |= ground
        wheel = sample["clearance"].amin(-1)
        guide = sample["guide_clearance"]
        air = ~present.any(-1) & (wheel > 0.005) & (guide > 0.005) & ~sample["guide_contact"]
        air &= ~sample["restricted"] & valid
        start = (self.streak == 0) & air & self.supported & ~self.taken & (vz > 0.15)
        counted = air & (start | (self.streak > 0))
        self.streak.copy_(torch.where(counted & ~self.taken, self.streak + 1, 0))
        self.start_z.copy_(torch.where(start, z, self.start_z))
        self.takeoff_speed.copy_(torch.where(start, forward, self.takeoff_speed))
        lift = counted & (self.streak == 20) & ~self.taken
        self.takeoff_ms.copy_(torch.where(lift, elapsed_ms - 19, self.takeoff_ms))
        self.taken |= lift
        self.track_landing(sample, elapsed_ms, valid)
        first_flight = air & self.taken & ~self.landed

        def credit(record, value, mask):
            delta = torch.where(mask, (value - record).clamp_min(0), 0.0)
            record.add_(delta)
            return delta

        forward_error = (forward - command).abs()
        self.forward_loss.copy_(
            torch.where(
                first_flight, torch.maximum(self.forward_loss, forward_error), self.forward_loss
            )
        )
        passed = first_flight & (wheel >= 0.05) & (guide >= 0.05)
        self.segment_start.copy_(
            torch.where(passed & ~self.in_clearance, sample["root"][:, 1], self.segment_start)
        )
        self.span.copy_(
            torch.where(
                passed,
                torch.maximum(self.span, sample["root"][:, 1] - self.segment_start),
                self.span,
            )
        )
        self.in_clearance.copy_(passed)
        dx = sample["length"][:, 0] - sample["length"][:, 1]
        da = sample["swing"][:, 0] - sample["swing"][:, 1]
        da = torch.atan2(da.sin(), da.cos())
        symmetric = ((dx / 0.05).square() + (da / 0.25).square()).clamp_max(4.0)
        aligned = (sample["tilt"] / 0.35).square().sum(-1).clamp_max(5.0)
        close_guide = (1.0 - (guide - wheel).abs() / 0.08).clamp_min(0.0)
        short = ((0.31 - sample["length"].amax(-1)) / 0.12).clamp(0, 1)
        rear = ((-sample["swing"].amax(-1) + 0.12) / 0.60).clamp(0, 1)
        tucked = wheel.clamp_min(0) * close_guide * (0.25 + 0.40 * short + 0.35 * rear)
        return (
            w[0]
            * credit(self.push, vz.clamp(0, 2.4), ground & ~self.taken & (elapsed_ms <= QUICK_MS))
            + w[1] * lift * (0.25 + 0.75 * (1.0 - self.takeoff_ms / 500.0).clamp(0, 1))
            + w[2] * credit(self.rise, (z - self.start_z).clamp_min(0), first_flight)
            + w[3] * credit(self.wheel, wheel, first_flight)
            + w[4] * credit(self.tuck, tucked, first_flight)
            + 0.001
            * valid
            * (w[5] * forward_error.clamp_max(2.0) + w[6] * symmetric + w[7] * aligned)
        )

    def memory(self):
        return torch.stack(
            (
                self.supported,
                self.taken,
                self.landed,
                self.streak / 20.0,
                self.takeoff_ms / 1000.0,
                self.first_land_ms / 1000.0,
                self.start_z,
                self.rise,
                self.wheel,
                self.tuck,
                self.push,
                self.segment_start / 5.0,
                self.span,
                self.land_peak / 1000.0,
                self.touchdown_tilt,
                self.touchdown_down,
                self.takeoff_speed,
                self.forward_loss,
            ),
            -1,
        )


class Catch:
    """Measurable Motion check after the switch; never used to select the next owner."""

    def __init__(self, ref):
        self.good = torch.zeros_like(ref, dtype=torch.long)
        self.dual = torch.zeros_like(self.good)

    def tick(self, sample, elapsed_ms, catch_ms, forward, command):
        if elapsed_ms > catch_ms - 1500:
            self.dual.add_((sample["normal"] > 2.0).all(-1).long())
        if elapsed_ms > catch_ms - 500:
            self.good.add_(
                (
                    (sample["tilt"].abs().amax(-1) <= 0.13962634)
                    & (sample["omega"].norm(dim=-1) <= 0.55)
                    & (sample["COMv"][:, 2].abs() <= 0.18)
                    & ((sample["root"][:, 2] - HEIGHT).abs() <= 0.05)
                    & ((forward - command).abs() <= 0.35)
                    & (sample["COMv"][:, 0].abs() <= 0.25)
                ).long()
            )

    def success(self, air, valid):
        return valid & air.taken & air.landed & (self.dual > 900) & (self.good >= 475)


class CourseWindow:
    """Advance DR only on completed relay episodes, in all sampled speed bands."""

    def __init__(self):
        self.level = 0
        self.cohorts = 0
        self.counts = [[0] * len(OUTCOME_FIELDS) for _ in range(3)]

    def record(self, rows):
        self.cohorts += 1
        self.counts = [
            [a + b for a, b in zip(x, y, strict=True)]
            for x, y in zip(self.counts, rows, strict=True)
        ]
        if (
            self.level == 0
            and self.cohorts >= 20
            and all(
                seen >= 128
                and fast >= 0.60 * seen
                and success >= 0.45 * seen
                and (i == 0 or virtual >= 0.30 * seen)
                and faults <= 0.01 * seen
                for i, (seen, _, _, fast, success, virtual, faults) in enumerate(self.counts)
            )
        ):
            self.level = 1
        if self.cohorts >= 20:
            self.cohorts = 0
            self.counts = [[0] * len(OUTCOME_FIELDS) for _ in range(3)]

    def state_dict(self):
        return dict(
            version=COURSE,
            level=self.level,
            cohorts=self.cohorts,
            counts=[list(x) for x in self.counts],
        )

    def restore(self, state):
        rows = state["counts"]
        if (
            state.get("version") != COURSE
            or state["level"] not in (0, 1)
            or not 0 <= state["cohorts"] < 20
            or len(rows) != 3
            or any(
                len(row) != len(OUTCOME_FIELDS) or any(type(x) is not int or x < 0 for x in row)
                for row in rows
            )
        ):
            raise ValueError("Jump relay saved course differs")
        self.level, self.cohorts = state["level"], state["cohorts"]
        self.counts = [list(x) for x in rows]
