"""Causal Stair Teacher features; controller code must provide committed 1 ms snapshots."""

import torch

from native_stand.tasks.motion.encoding import (
    INPUT_LEG_SCALE_RAD,
    INPUT_WHEEL_SCALE_RAD_S,
    LEGS,
    WHEELS,
)

from . import phase2 as p

ACTOR_FIELDS = (
    ("v4_gyro_xyz", 3, 4.0, "body"),
    ("v4_projected_gravity_xyz", 3, 1.0, "body"),
    ("v4_leg_q_minus_reference_Lh_La_Rh_Ra", 4, 1.5, "body"),
    ("v4_dq_Lh_La_Lw_Rh_Ra_Rw", 6, 20.0, "body"),
    ("actual_previous_leg_minus_reference_Lh_La_Rh_Ra", 4, 1.5, "adopted"),
    ("actual_previous_wheel_L_R", 2, 100.0, "adopted"),
    ("vx_yaw_height_actual_command", 3, (4.0, 4.0, 0.5), "command"),
    ("base_velocity_body_forward_left_up", 3, 2.0, "snapshot"),
    ("main_wheel_riser_force_L_R", 2, 100.0, "hit"),
    ("main_wheel_tread_force_L_R", 2, 100.0, "hit"),
    ("chassis_force_body_forward_left_up", 3, 100.0, "snapshot_ground_plus_hit_obstacle"),
    ("dr_mass_ratio_minus_one", 1, 0.20, "snapshot"),
    ("dr_wheel_friction_ratio_minus_one_L_R", 2, 0.30, "snapshot"),
    ("dr_com_offset_body_forward_left_up", 3, 0.03, "snapshot"),
    ("contacted_lip_valid", 1, 1.0, "geometry"),
    ("wheel_bottom_minus_contacted_lip_height_L_R", 2, 0.25, "geometry"),
    ("wheel_center_minus_contacted_lip_plane_L_R", 2, 0.25, "geometry"),
    ("contacted_rise", 1, 0.25, "geometry"),
)
CRITIC_FIELDS = (
    ("com_velocity_initial_heading_forward_left_world_up", 3, 2.0, "snapshot"),
    ("com_displacement_world_up", 1, 0.20, "hit"),
    ("root_height_above_contacted_tread", 1, 0.40, "geometry"),
    ("wheel_body_forward_left_up_L_R", 6, 0.30, "snapshot"),
    ("front_of_robot_minus_contacted_lip", 1, 0.50, "geometry"),
    ("rearmost_main_wheel_minus_contacted_lip", 1, 0.15, "geometry"),
    ("actual_effort_Lh_La_Lw_Rh_Ra_Rw", 6, p.TORQUE_LIMITS, "snapshot"),
    ("main_wheel_up_load_L_R_over_weight", 2, 1.0, "snapshot_ground_plus_hit_obstacle"),
    ("nonmain_up_load_over_weight", 1, 1.0, "snapshot_ground_plus_hit_obstacle"),
    ("measured_leg_lengths_L_R", 2, 0.35, "snapshot"),
    ("adopted_leg_lengths_L_R", 2, 0.35, "snapshot"),
    ("time_since_hit_s", 1, 0.75, "hit"),
    ("time_since_clear_s", 1, 0.40, "clear"),
    ("raw_load_dwell_s", 1, 0.05, "geometry"),
    ("time_since_first_hold_s", 1, 0.40, "hold"),
    ("main_up_support_fraction", 1, 1.0, "snapshot_ground_plus_hit_obstacle"),
    ("forward_highwater_since_clear", 1, 0.50, "clear"),
    ("rear_sweep_highwater_until_clear", 1, 0.25, "hit"),
    ("com_drop_and_rise_peaks", 2, 0.10, "hit"),
    ("first_hold_latched", 1, 1.0, "hold"),
    ("raw_load_time_in_hold_s", 1, 0.40, "hold"),
)
assert sum(row[1] for row in ACTOR_FIELDS) == p.ACTOR_DIM
assert sum(row[1] for row in CRITIC_FIELDS) == p.CRITIC_DIM - p.ACTOR_DIM


def describe(fields):
    return [
        dict(
            name=name,
            width=width,
            divisor=list(scale) if isinstance(scale, tuple) else scale,
            gate=gate,
        )
        for name, width, scale, gate in fields
    ]


def input_contract():
    return dict(
        version=p.ACTOR,
        fields=describe(ACTOR_FIELDS),
        period_s=0.010,
        usable_history_for_future_student_cols=list(range(25)),
        obstacle_permission="first_solved_main_wheel_riser_5N_and_causal_source_tick",
        privileged_sample_clock="1ms; oldest available V4 IMU/wheel/leg source",
        prefix="V4 gyro/gravity/q; true joint dq at privileged source; adopted previous; real command",
        frame="native V4 for first 22; body forward/left/up for named vector fields",
    )


def visible_prefix(sensor, adopted, reference, command, *, true_dq=None):
    """The V4 factors do not depend on the low-posture action decoder."""
    encoder_dq = sensor[..., 10:16] if true_dq is None else true_dq * 0.05
    return torch.cat(
        (
            sensor[..., :10],
            encoder_dq,
            (adopted[..., LEGS] - reference[..., LEGS]) / INPUT_LEG_SCALE_RAD,
            adopted[..., WHEELS] / INPUT_WHEEL_SCALE_RAD_S,
            command / command.new_tensor([4.0, 4.0, 0.5]),
        ),
        dim=-1,
    )


class ContactedLip:
    """Single contacted obstacle, with a neutral row for every pre-hit lookup.

    Static scene metadata can be cached at scene setup; query only selects real
    rows for an authorized physical sample. No future obstacle lookup exists.
    """

    def __init__(self, surface):
        # Columns: riser world Y, upper world Z, lower world Z.
        self.surface = torch.cat((torch.zeros_like(surface[:1]), surface), dim=0)
        self.rows = torch.arange(1, len(surface) + 1, device=surface.device)

    def resolve(self, source_tick, hit_tick, valid):
        allowed = valid & (hit_tick >= 0) & (source_tick >= hit_tick)
        return allowed, self.surface.index_select(0, torch.where(allowed, self.rows, 0))


def _pack(fields, values, gates):
    result = []
    for name, width, divisor, gate in fields:
        raw = values[name]
        raw = raw.reshape(-1, width)
        if gate in gates:
            raw = torch.where(gates[gate][:, None], raw, 0.0)
        result.append(raw / (raw.new_tensor(divisor) if isinstance(divisor, tuple) else divisor))
    return torch.cat(result, dim=-1)


def encode_snapshot(values, *, observed_tick, hit_tick, clear_tick, hold_tick, geometry_valid):
    """Pack only source-stamped values; forbidden features are bitwise +0.0."""
    hit = (hit_tick >= 0) & (observed_tick >= hit_tick)
    geo = hit & geometry_valid
    gates = {
        "hit": hit,
        "geometry": geo,
        "clear": geo & (clear_tick >= 0) & (observed_tick >= clear_tick),
        "hold": geo & (hold_tick >= 0) & (observed_tick >= hold_tick),
    }
    return torch.cat(
        (_pack(ACTOR_FIELDS[7:], values, gates), _pack(CRITIC_FIELDS, values, gates)), dim=-1
    )


class SnapshotHistory:
    """Per-row source stamps prevent rendering a different episode's history."""

    def __init__(self, batch, *, capacity=81):
        self.values = batch.new_zeros((capacity, len(batch), p.CRITIC_DIM - 25))
        self.joint_dq = batch.new_zeros((capacity, len(batch), 6))
        self.stamp = torch.full((capacity, len(batch)), -1, device=batch.device, dtype=torch.long)
        self.rows = torch.arange(len(batch), device=batch.device)

    def reset(self, ids):
        self.stamp[:, ids] = -1

    def write(self, tick, features, true_dq):
        slot = tick % len(self.values)
        self.values[slot].copy_(features)
        self.joint_dq[slot].copy_(true_dq)
        self.stamp[slot].fill_(tick)

    def read(self, ticks):
        slots = ticks % len(self.values)
        available = (ticks >= 0) & (self.stamp[slots, self.rows] == ticks)
        return torch.where(available[:, None], self.values[slots, self.rows], 0.0)

    def measured_dq(self, ticks, fallback):
        slots = ticks % len(self.values)
        available = (ticks >= 0) & (self.stamp[slots, self.rows] == ticks)
        return torch.where(available[:, None], self.joint_dq[slots, self.rows], fallback)
