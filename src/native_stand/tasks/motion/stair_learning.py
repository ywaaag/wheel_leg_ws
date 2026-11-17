"""Causal physical stair learning signals; no Actor input, controller or IO."""

from __future__ import annotations

import math

import torch

VERSION = "motion040_stair_broad_narrow_reward_v1"


def configuration():
    return dict(
        version=VERSION,
        physics_dt_s=0.001,
        policy_dt_s=0.01,
        widths=dict(
            unload=[0.50, 0.15],
            lift_m=[0.10, 0.025],
            edge_m=[0.20, 0.04],
            height_m=[0.06, 0.015],
            attitude_rad=[0.20, 0.05235987755982989],
        ),
        narrow_mix=0.25,
        progress_weights=[1.0, 3.0, 5.0],
        recovery_density_weight=4.0,
        contact_bonus=0.25,
        success_bonus=10.0,
        failure_cost=-8.0,
        precontact_window_ms=100,
        impact_speed_mps=[1.7, 2.3],
        impact_height_m=[0.365, 0.435],
        contact_force_N=5.0,
        upper_support_force_N=2.0,
        wheel_radius_m=0.06,
        clearance_m=0.03,
        whole_rear_clearance_m=0.02,
        wheel_bottom_tolerance_m=0.015,
        hold_ms=1000,
        postcontact_limit_s=4.0,
        maximum_airborne_s=0.6,
        contact_pitch_limit_rad=math.pi / 3,
        roll_limit_rad=0.5,
        final_angle_peak_rad=math.radians(5),
        final_angle_rms_rad=math.radians(3),
        final_height_error_m=0.035,
        failure_root_height_m=[0.12, 0.90],
        chassis_force_limit_N=150.0,
        forbidden_force_limit_N=200.0,
        guide_force_cost_scale_N=1500.0,
        guide_force_cost_weight=0.5,
        episode_seconds=14.0,
        task_clock="physical1ms; pre-reset snapshots; no phase information in Actor",
        progress="bounded monotone maximum deltas; no terminal cancellation, no repeated rocking bonus",
        physical_HF="retain original integrated1ms cost exactly once",
        actor_contract="unchanged31D/050/80",
    )


def wide_narrow(error, widths, mix=0.25):
    return (1 - mix) / (1 + (error / widths[0]).square()) + mix * torch.exp(
        -(error / widths[1]).square()
    )


class StairLearning:
    """One state per physical episode. Reset only selected rows; no fake phase births."""

    def __init__(self, n, device, config):
        if config != configuration():
            raise ValueError("Explicit frozen stair reward configuration required")
        self.config = config
        self.progress_weights = torch.tensor(config["progress_weights"], device=device)

        def z(*shape):
            return torch.zeros(*shape, device=device)

        self.age = z(n)
        self.contact_age = z(n) - 1
        self.qualified = torch.zeros(n, device=device, dtype=torch.bool)
        self.contacted = self.qualified.clone()
        self.success = self.qualified.clone()
        self.failed = self.qualified.clone()
        self.sent = self.qualified.clone()
        self.best = z(n, 3)
        self.event = z(n)
        self.recovery = z(n)
        self.force_cost = z(n)
        self.hold = z(n)
        self.airborne = z(n)
        self.pose_sq = z(n, 2)
        self.ring = z(100, n, 4)  # speed, height, both wheel vertical force, admissible approach
        self.ring_sum = z(n, 4)
        self.cursor = 0
        self.history = torch.zeros(n, device=device, dtype=torch.long)
        self.impact_speed = z(n)
        self.impact_height = z(n)
        self.impact_force = z(n)
        self.peak_guide = z(n)
        self.peak_wheel_bottom = z(n, 2)
        self.final = None

    def reset(self, ids):
        for name in (
            "age",
            "best",
            "event",
            "recovery",
            "force_cost",
            "hold",
            "airborne",
            "pose_sq",
            "history",
            "ring_sum",
            "impact_speed",
            "impact_height",
            "impact_force",
            "peak_guide",
            "peak_wheel_bottom",
            "qualified",
            "contacted",
            "success",
            "failed",
            "sent",
        ):
            getattr(self, name)[ids] = 0
        self.contact_age[ids] = -1
        self.ring[:, ids] = 0

    def observe(self, x, active):
        c = self.config
        dt = c["physics_dt_s"]
        self.age += active * dt
        seen = active & ~self.contacted & x["riser_contact"]
        count = self.history.clamp_min(1)
        mean = self.ring_sum / count[:, None]
        qualified = (self.history >= 100) & (self.ring_sum[:, 3] >= 100)
        self.qualified |= seen & qualified
        self.impact_speed = torch.where(seen, mean[:, 0], self.impact_speed)
        self.impact_height = torch.where(seen, mean[:, 1], self.impact_height)
        self.impact_force = torch.where(seen, mean[:, 2], self.impact_force)
        self.contact_age = torch.where(seen, self.age, self.contact_age)
        self.contacted |= seen
        self.event += seen.float() * c["contact_bonus"]
        # Insert only after qualifying the PRE-impact window.
        valid = (
            (x["speed"] >= c["impact_speed_mps"][0])
            & (x["speed"] <= c["impact_speed_mps"][1])
            & (x["height"] >= c["impact_height_m"][0])
            & (x["height"] <= c["impact_height_m"][1])
            & active
        )
        sample = torch.stack(
            (x["speed"], x["height"], x["wheel_force"].mean(-1), valid.float()), -1
        )
        self.ring_sum += sample - self.ring[self.cursor]
        self.ring[self.cursor].copy_(sample)
        self.cursor = (self.cursor + 1) % 100
        self.history = torch.where(active, (self.history + 1).clamp_max(100), self.history)
        elapsed = self.age - self.contact_age
        engaged = active & self.contacted & ~self.failed
        both_air = (x["wheel_force"] <= 2).all(-1)
        self.airborne = torch.where(engaged & both_air, self.airborne + dt, 0)
        min_bottom = x["wheel_bottom"].amin(-1)
        lift = (min_bottom / x["rise"].clamp_min(0.01)).clamp(0, 1) * wide_narrow(
            torch.relu(x["rise"] + 0.025 - min_bottom), c["widths"]["lift_m"]
        )
        unloaded = (1 - x["wheel_force"].mean(-1) / self.impact_force.clamp_min(2)).clamp(0, 1)
        unload = (
            unloaded
            * wide_narrow(x["wheel_effort"], c["widths"]["unload"])
            * (lift / 0.25).clamp(0, 1)
        )
        edge = (
            ((x["wheel_rear"].amin(-1) + 0.12) / (0.12 + c["clearance_m"])).clamp(0, 1)
            * lift
            * wide_narrow(
                torch.relu(c["clearance_m"] - x["wheel_rear"].amin(-1)), c["widths"]["edge_m"]
            )
        )
        progress = torch.stack((unload, lift, edge), -1) * engaged[:, None]
        delta = (progress - self.best).clamp_min(0)
        self.best = torch.maximum(self.best, progress)
        self.event += (delta * self.progress_weights).sum(-1)
        clear = (
            (x["wheel_rear"] >= c["clearance_m"]).all(-1)
            & (x["whole_rear"] >= c["whole_rear_clearance_m"])
            & (x["wheel_bottom"] >= x["rise"][:, None] - c["wheel_bottom_tolerance_m"]).all(-1)
        )
        upper = (x["upper_force"] > c["upper_support_force_N"]).all(-1)
        angles = x["angles"]
        height_error = x["height"] - x["rise"] - 0.4
        good = (
            engaged
            & self.qualified
            & clear
            & upper
            & (angles.abs() <= c["final_angle_peak_rad"]).all(-1)
            & (height_error.abs() <= c["final_height_error_m"])
            & (x["speed"].abs() <= 0.2)
            & (x["yaw"].abs() <= 0.3)
            & (x["chassis_force"] <= c["chassis_force_limit_N"])
            & (x["forbidden_force"] <= c["forbidden_force_limit_N"])
        )
        self.hold = torch.where(good, self.hold + 1, 0)
        self.pose_sq = torch.where(good[:, None], self.pose_sq + angles.square(), 0)
        stable = (
            good
            & (self.hold >= c["hold_ms"])
            & (
                (self.pose_sq / self.hold.clamp_min(1)[:, None]).sqrt() <= c["final_angle_rms_rad"]
            ).all(-1)
        )
        new = stable & ~self.sent
        self.event += new * c["success_bonus"]
        self.sent |= stable
        self.success.copy_(stable)
        unsafe = (
            (angles[:, 0].abs() >= c["contact_pitch_limit_rad"])
            | (angles[:, 1].abs() > c["roll_limit_rad"])
            | (x["height"] < c["failure_root_height_m"][0])
            | (x["height"] > c["failure_root_height_m"][1])
            | (x["chassis_force"] > c["chassis_force_limit_N"])
            | (x["forbidden_force"] > c["forbidden_force_limit_N"])
            | (self.airborne > c["maximum_airborne_s"])
            | (engaged & (elapsed > c["postcontact_limit_s"]) & ~clear)
            | ((self.age >= c["episode_seconds"] - 0.001) & ~stable)
        )
        failure = active & unsafe & ~self.failed
        self.event += failure * c["failure_cost"]
        self.failed |= active & unsafe
        pose = wide_narrow(angles.abs().amax(-1), c["widths"]["attitude_rad"])
        self.recovery = (
            clear
            * upper
            * engaged
            * pose
            * wide_narrow(height_error, c["widths"]["height_m"])
            * c["recovery_density_weight"]
        )
        self.force_cost = (
            engaged
            * c["guide_force_cost_weight"]
            * (x["guide_force"] / c["guide_force_cost_scale_N"]).square().clamp_max(4)
        )
        self.peak_guide = torch.maximum(self.peak_guide, x["guide_force"] * active)
        self.peak_wheel_bottom = torch.maximum(
            self.peak_wheel_bottom, x["wheel_bottom"] * active[:, None]
        )
        self.final = x

    def reward(self):
        value = self.event + (self.recovery - self.force_cost) * self.config["policy_dt_s"]
        self.event.zero_()
        return value
