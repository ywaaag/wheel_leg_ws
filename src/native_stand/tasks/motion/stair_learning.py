"""Causal physical stair learning signals; no Actor input, controller or IO."""

from __future__ import annotations

import math

import torch

VERSION = "motion040_stair_broad_narrow_reward_v1"
PHASED_VERSION = "motion040_stair_qualified_progress_reward_v2"
SUPPORT_VERSION = "motion040_stair_supported_transfer_reward_v3"
CRUISE_VERSION = "motion040_stair_supported_cruise_reward_v4"
SPEED_RECOVERY_VERSION = "motion040_stair_continuous_speed_reward_v5"
CONTACT_TUCK_VERSION = "motion040_stair_contact_tuck_reward_v6"
SPEED_RECOVERY_VERSIONS = (SPEED_RECOVERY_VERSION, CONTACT_TUCK_VERSION)
CRUISE_VERSIONS = (CRUISE_VERSION, *SPEED_RECOVERY_VERSIONS)
SUPPORT_VERSIONS = (SUPPORT_VERSION, *CRUISE_VERSIONS)
PHASED_VERSIONS = (PHASED_VERSION, *SUPPORT_VERSIONS)


def configuration(version=VERSION):
    base = dict(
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
    if version == VERSION:
        return base
    if version not in PHASED_VERSIONS:
        raise ValueError("Unknown stair reward version")
    phased = dict(
        {
            **base,
            "version": PHASED_VERSION,
            "progress_weights": [0.25, 0.75, 2.5],
            "contact_bonus": 1.5,
            "recovery_density_weight": 1.0,
            "progress": "qualified contact; separate wheel and body forward progress; confirmed hold ends episode",
        },
        approach=dict(
            distance_m=1.2,
            reward=2.0,
            speed_cost=2.0,
            height_cost=1.2,
            heading_cost=0.8,
            time_cost=0.25,
            speed_widths=[0.55, 0.18],
            lateral_widths=[0.25, 0.08],
        ),
        crossing=dict(wheel_start_m=-0.12, body_start_m=-0.38, body_weight=2.5),
        support_hold_reward=1.0,
        postcontact_time_cost=0.35,
        task_horizon_s=10.5,
        force_cost="log1p squared guide force ratio, integrated at physical dt",
    )
    if version in SUPPORT_VERSIONS:
        phased.update(
            version=version,
            progress="causal stair-pair support, unloading, clearance, upper main-wheel support and recovery",
            contact_bonus=0.0,
            contact_geometry=dict(normal_min=0.7, point_margin_m=0.008, separation_m=0.005),
            support_transfer=dict(
                load_N=15.0,
                dwell_ms=20,
                unload_fraction=0.25,
                approach_to_top_m=0.08,
                lift_error_widths_m=[0.08, 0.02],
                support_weight=2.0,
                milestone_bonus=3.0,
            ),
        )
        phased["crossing"]["wheel_start_m"] = -0.27
    if version in CRUISE_VERSIONS:
        phased["tread_cruise"] = dict(
            target_speed_mps=2.0, forward_tolerance_mps=0.30, lateral_tolerance_mps=0.20
        )
    if version in SPEED_RECOVERY_VERSIONS:
        phased["approach"]["speed_cost"] = 0.0  # Keep ordinary follow-through instead.
        phased["speed_tracking"] = dict(climb_gain=0.20, transfer_hold_ms=250)
    if version == CONTACT_TUCK_VERSION:
        # Replace the old world-height-only lift and unloading bonuses.
        phased["progress_weights"] = [0.0, 0.0, 2.5]
        phased["contact_tuck"] = dict(
            obstruction_rear_m=0.025,
            # Dimensions are changes from the last unobstructed physical sample.
            shorten_target_m=0.065,
            shorten_widths_m=[0.06, 0.02],
            rear_target_m=0.065,
            rear_widths_m=[0.06, 0.02],
            minimum_shorten_m=0.035,
            minimum_rear_m=0.025,
            tuck_hold_ms=20,
            face_widths_m=[0.16, 0.06],
            milestone_face_gap_m=0.12,
            credit_pitch_limit_rad=0.78,
            credit_pitch_rate_limit_rad_s=6.0,
            pitch_deadband_rad=0.45,
            pitch_rate_deadband_rad_s=2.8,
            upright_cost_per_s=0.8,
            upright_cost_pitch_scale_rad=0.33,
            upright_cost_rate_scale_rad_s=3.0,
            level_pitch_widths_rad=[0.25, 0.075],
            level_roll_widths_rad=[0.13, 0.045],
            level_cost_per_s=0.9,
            return_load_target_N=10.0,
            progress_weights=[0.55, 1.3, 1.4, 2.0, 1.7],
            # Unloading, shortening, rear swing, lift near the face, tread load.
        )
        phased["progress"] = (
            "causal loaded riser and wheel recoil; body-frame shortening and rear swing; "
            "lift near the face; actual upper wheel support and moving recovery"
        )
    return phased


def wide_narrow(error, widths, mix=0.25):
    return (1 - mix) / (1 + (error / widths[0]).square()) + mix * torch.exp(
        -(error / widths[1]).square()
    )


class ContactTuckProgress:
    """One physical episode's response to a loaded stair riser, on device."""

    def __init__(self, age, config, entry_force):
        self.config = config
        self.entry_force = entry_force
        self.before = age.new_zeros((len(age), 2, 2))  # Hip-wheel length and rear distance.
        self.has_before = torch.zeros_like(age, dtype=torch.bool)
        self.riser_seen = self.has_before.clone()
        self.acquired = self.has_before.clone()
        self.recoil_m = torch.zeros_like(age)
        self.retracted_m = torch.zeros_like(age)
        self.rear_both_m = torch.zeros_like(age)
        self.hold = torch.zeros_like(age, dtype=torch.int32)
        self.pose_ticks = torch.zeros_like(age, dtype=torch.int32)
        self.pose_squares = age.new_zeros((len(age), 2))
        self.pose_peaks = torch.zeros_like(self.pose_squares)
        self.best = age.new_zeros((len(age), 5))
        self.weights = age.new_tensor(config["progress_weights"])
        self.zero_score = {
            name: wide_narrow(
                age.new_tensor(config[f"{name}_target_m"]), config[f"{name}_widths_m"]
            )
            for name in ("shorten", "rear")
        }

    def reset(self, ids):
        for values in (
            self.before,
            self.has_before,
            self.riser_seen,
            self.acquired,
            self.recoil_m,
            self.retracted_m,
            self.rear_both_m,
            self.hold,
            self.pose_ticks,
            self.pose_squares,
            self.pose_peaks,
            self.best,
        ):
            values[ids] = 0

    def _merit(self, gain, name):
        c = self.config
        response = wide_narrow((c[f"{name}_target_m"] - gain).clamp_min(0), c[f"{name}_widths_m"])
        zero = self.zero_score[name]
        return ((response - zero) / (1 - zero)).clamp(0, 1)

    def observe(self, x, *, active, approach, climbing, stepping, front_supported, unloading):
        c = self.config
        # Use the last sample before any registered step contact, never a contact pose.
        pose = x["tuck_hip_to_wheel"]
        self.before.copy_(torch.where(approach[:, None, None], pose, self.before))
        self.has_before |= approach
        retract = (self.before[..., 0] - pose[..., 0]).clamp_min(0)
        rear = (pose[..., 1] - self.before[..., 1]).clamp_min(0)
        self.riser_seen |= climbing & x["riser_contact"]

        angles = torch.where(active[:, None], x["angles"].abs(), 0)
        self.pose_ticks.add_(active)
        self.pose_squares.add_(angles.square())
        self.pose_peaks.copy_(torch.maximum(self.pose_peaks, angles))
        pitch, roll = angles.unbind(-1)
        level = wide_narrow(pitch, c["level_pitch_widths_rad"]) * wide_narrow(
            roll, c["level_roll_widths_rad"]
        )
        pitch_error = (pitch - c["pitch_deadband_rad"]).clamp_min(0)
        pitch_rate = x["tuck_pitch_rate_rad_s"].abs()
        rate_error = (pitch_rate - c["pitch_rate_deadband_rad_s"]).clamp_min(0)
        balance = 1 / (
            1
            + (pitch_error / c["upright_cost_pitch_scale_rad"]).square()
            + (rate_error / c["upright_cost_rate_scale_rad_s"]).square()
        )
        good_pose = (pitch <= c["credit_pitch_limit_rad"]) & (
            pitch_rate <= c["credit_pitch_rate_limit_rad_s"]
        )
        entry = climbing & self.has_before & good_pose & self.riser_seen
        self.recoil_m.copy_(torch.maximum(self.recoil_m, torch.where(entry, rear.amax(-1), 0)))
        cue = (self.recoil_m / c["obstruction_rear_m"]).clamp_max(1)
        after_recoil = entry & (cue >= 1)
        self.retracted_m.copy_(
            torch.maximum(self.retracted_m, torch.where(after_recoil, retract.amin(-1), 0))
        )
        self.rear_both_m.copy_(
            torch.maximum(self.rear_both_m, torch.where(after_recoil, rear.amin(-1), 0))
        )

        release = (unloading / self.entry_force["unload_fraction"]).clamp(0, 1)
        fold = (
            self._merit(retract, "shorten")
            * (entry * balance * cue * (0.25 + 0.75 * release))[:, None]
        )
        swing = fold * self._merit(rear, "rear")
        # Measure separation from the face and actual wheel height, not contact force.
        face_gap = torch.maximum(-x["tuck_wheel_front_m"], x["wheel_rear"]).clamp_min(0)
        face = wide_narrow(face_gap, c["face_widths_m"])
        up = (x["wheel_bottom"] / x["rise"][:, None].clamp_min(0.01)).clamp(0, 1)
        returned = (x["upper_force"].amin(-1) / c["return_load_target_N"]).clamp(0, 1)
        progress = torch.stack(
            (
                release * entry * balance,
                fold.mean(-1),
                swing.mean(-1),
                (swing * face * up).mean(-1),
                returned * stepping * good_pose * balance,
            ),
            -1,
        )
        gain = ((progress - self.best).clamp_min(0) * self.weights).sum(-1)
        self.best.copy_(torch.maximum(self.best, progress))

        tuck = (
            after_recoil
            & front_supported
            & (release >= 1)
            & (retract >= c["minimum_shorten_m"]).all(-1)
            & (rear >= c["minimum_rear_m"]).all(-1)
            & (face_gap <= c["milestone_face_gap_m"]).all(-1)
            & (
                x["wheel_bottom"] >= (x["rise"] - self.entry_force["approach_to_top_m"])[:, None]
            ).all(-1)
        )
        self.hold.copy_(torch.where(tuck, self.hold + 1, 0))
        self.acquired |= self.hold >= c["tuck_hold_ms"]
        cost = c["level_cost_per_s"] * (1 - level) + c["upright_cost_per_s"] * climbing * (
            1 - balance
        )
        return gain, cost, good_pose


class StairLearning:
    """One state per physical episode. Reset only selected rows; no fake phase births."""

    version = VERSION

    def __init__(self, n, device, config):
        if config != configuration(self.version):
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


class QualifiedStairLearning(StairLearning):
    """Commit the same success to reward and episode score at the policy boundary."""

    version = PHASED_VERSION

    def __init__(self, n, device, config):
        super().__init__(n, device, config)
        self.approach_best = torch.zeros_like(self.age)
        self.body_best = torch.zeros_like(self.age)
        self.hold_best = torch.zeros_like(self.age)
        self.density_integral = torch.zeros_like(self.age)
        self.drive_started = torch.zeros_like(self.contacted)
        self.wheels_cleared = torch.zeros_like(self.contacted)
        self.body_cleared = torch.zeros_like(self.contacted)
        self.supported_upper = torch.zeros_like(self.contacted)
        self.task_completed = torch.zeros_like(self.contacted)
        self.counted_success = torch.zeros_like(self.contacted)
        self.approach_checks = torch.zeros((n, 4), dtype=torch.bool, device=device)
        self.entry_checks = torch.zeros((self.ring.shape[0], n, 2), dtype=torch.bool, device=device)
        self.entry_counts = torch.zeros((n, 2), dtype=torch.int32, device=device)
        self.elapsed_ticks = torch.zeros(n, dtype=torch.int32, device=device)
        self.transfer = config.get("support_transfer")
        self.tread_cruise = config.get("tread_cruise")
        self.speed_tracking = config.get("speed_tracking")
        tuck = config.get("contact_tuck")
        self.tuck = ContactTuckProgress(self.age, tuck, self.transfer) if tuck is not None else None
        if self.speed_tracking is not None:
            self.first_approach_speed_s = torch.full_like(self.age, -1.0)
            self.cruise_resumed_now = torch.zeros_like(self.contacted)
            self.cruise_resumed = torch.zeros_like(self.contacted)
        if self.transfer is not None:
            self.support_age = torch.zeros_like(self.elapsed_ticks)
            self.upper_age = torch.zeros_like(self.elapsed_ticks)
            self.support_best = torch.zeros_like(self.age)
            self.peak_guide_top = torch.zeros_like(self.age)
            self.peak_chassis_top = torch.zeros_like(self.age)
            self.riser_seen = torch.zeros_like(self.contacted)
            self.invalid_contact_seen = torch.zeros_like(self.contacted)
            self.support_seen = torch.zeros_like(self.contacted)
            self.support_acquired = torch.zeros_like(self.contacted)
            self.transfer_done = torch.zeros_like(self.contacted)
            self.counted_milestone = torch.zeros_like(self.contacted)

    def reset(self, ids):
        super().reset(ids)
        for values in (
            self.approach_best,
            self.body_best,
            self.hold_best,
            self.density_integral,
            self.drive_started,
            self.wheels_cleared,
            self.body_cleared,
            self.supported_upper,
            self.task_completed,
            self.counted_success,
            self.approach_checks,
            self.entry_counts,
            self.elapsed_ticks,
        ):
            values[ids] = 0
        self.entry_checks[:, ids] = False
        if self.transfer is not None:
            for values in (
                self.support_age,
                self.upper_age,
                self.support_best,
                self.peak_guide_top,
                self.peak_chassis_top,
                self.riser_seen,
                self.invalid_contact_seen,
                self.support_seen,
                self.support_acquired,
                self.transfer_done,
                self.counted_milestone,
            ):
                values[ids] = 0
        if self.speed_tracking is not None:
            self.first_approach_speed_s[ids] = -1.0
            self.cruise_resumed_now[ids] = False
            self.cruise_resumed[ids] = False
        if self.tuck is not None:
            self.tuck.reset(ids)

    def observe(self, x, active):
        c = self.config
        dt = c["physics_dt_s"]
        active = active & ~self.failed
        self.elapsed_ticks += active
        self.age.copy_(self.elapsed_ticks * dt)
        self.drive_started |= active & x["drive_commanded"]
        hit = x["riser_contact"] if self.transfer is None else x["step_contact"]
        seen = active & ~self.contacted & hit
        ready = self.history == c["precontact_window_ms"]
        admissible = self.entry_counts == c["precontact_window_ms"]
        in_time = self.drive_started & ~x["approach_deadline"]
        entry = torch.cat((ready[:, None], admissible, in_time[:, None]), dim=-1)
        self.approach_checks.copy_(torch.where(seen[:, None], entry, self.approach_checks))
        qualified_now = seen & entry.all(-1)
        self.qualified |= qualified_now
        mean = self.ring_sum / self.history.clamp_min(1)[:, None]
        self.impact_speed = torch.where(seen, mean[:, 0], self.impact_speed)
        self.impact_height = torch.where(seen, mean[:, 1], self.impact_height)
        self.impact_force = torch.where(seen, mean[:, 2], self.impact_force)
        self.contact_age = torch.where(seen, self.age, self.contact_age)
        self.contacted |= seen
        speed, height = x["speed"], x["height"]
        checks = (
            torch.stack(
                (
                    (speed >= c["impact_speed_mps"][0]) & (speed <= c["impact_speed_mps"][1]),
                    (height >= c["impact_height_m"][0]) & (height <= c["impact_height_m"][1]),
                ),
                -1,
            )
            & active[:, None]
        )
        sample = torch.stack((speed, height, x["wheel_force"].mean(-1), checks.all(-1)), -1)
        self.ring_sum += sample - self.ring[self.cursor]
        self.entry_counts += checks.int() - self.entry_checks[self.cursor].int()
        self.ring[self.cursor].copy_(sample)
        self.entry_checks[self.cursor].copy_(checks)
        self.cursor = (self.cursor + 1) % self.ring.shape[0]
        self.history = torch.where(
            active, (self.history + 1).clamp_max(self.ring.shape[0]), self.history
        )

        approach = c["approach"]
        approaching = active & self.drive_started & ~self.contacted
        if self.speed_tracking is not None:
            reached = (
                approaching
                & (speed >= c["impact_speed_mps"][0])
                & (self.first_approach_speed_s < 0)
            )
            self.first_approach_speed_s.copy_(
                torch.where(reached, self.age, self.first_approach_speed_s)
            )
        near = (1 - x["riser_distance"] / approach["distance_m"]).clamp(0, 1)
        speed_merit = wide_narrow(speed - 2.0, approach["speed_widths"])
        height_merit = wide_narrow(height - 0.40, c["widths"]["height_m"])
        heading_merit = wide_narrow(x["yaw"], (0.5, 0.2)) * wide_narrow(
            x["lateral_speed"], approach["lateral_widths"]
        )
        entry_progress = near * speed_merit * height_merit * heading_merit * approaching
        self.event += approach["reward"] * (entry_progress - self.approach_best).clamp_min(0)
        self.approach_best = torch.maximum(self.approach_best, entry_progress)
        speed_cost = (
            approach["speed_cost"]
            * (1 - wide_narrow(speed - x["command_speed"], approach["speed_widths"]))
            if approach["speed_cost"]
            else 0.0
        )
        approach_cost = (
            speed_cost
            + approach["height_cost"] * (1 - height_merit)
            + approach["heading_cost"] * (1 - heading_merit)
            + approach["time_cost"]
        )

        engaged = active & self.qualified
        min_bottom = x["wheel_bottom"].amin(-1)
        min_rear = x["wheel_rear"].amin(-1)
        floor_tolerance = (0.25 * x["rise"]).clamp_max(c["wheel_bottom_tolerance_m"])
        lift = (min_bottom / (x["rise"] + 0.02)).clamp(0, 1)
        unloading = (1 - x["wheel_force"].mean(-1) / self.impact_force.clamp_min(2)).clamp(0, 1)
        unloading_merit = unloading * lift * wide_narrow(x["wheel_effort"], c["widths"]["unload"])
        crossing = c["crossing"]
        wheels = (
            (min_rear - crossing["wheel_start_m"]) / (c["clearance_m"] - crossing["wheel_start_m"])
        ).clamp(0, 1)
        body = (
            (x["whole_rear"] - crossing["body_start_m"])
            / (c["whole_rear_clearance_m"] - crossing["body_start_m"])
        ).clamp(0, 1)
        wheels_clear = (min_rear >= c["clearance_m"]) & (min_bottom >= x["rise"] - floor_tolerance)
        body_clear = x["whole_rear"] >= c["whole_rear_clearance_m"]
        upper = (x["upper_force"] > c["upper_support_force_N"]).all(-1)
        clear = wheels_clear & body_clear
        if self.tuck is None:
            self.wheels_cleared |= engaged & wheels_clear
            self.body_cleared |= engaged & clear
            self.supported_upper |= engaged & clear & upper
        angles = x["angles"]
        height_error = height - x["rise"] - 0.40
        unsupported = (x["wheel_force"] <= 2).all(-1)
        if self.transfer is not None:
            top_load = x["guide_top_N"] + x["chassis_top_N"]
            supported = top_load >= self.transfer["load_N"]
            unsupported &= ~supported
            wheels *= wide_narrow(
                (x["rise"] - min_bottom).clamp_min(0), self.transfer["lift_error_widths_m"]
            )
        self.airborne = torch.where(engaged & unsupported, self.airborne + dt, 0)
        unsafe = active & (
            (angles[:, 0].abs() >= c["contact_pitch_limit_rad"])
            | (angles[:, 1].abs() > c["roll_limit_rad"])
            | (height < c["failure_root_height_m"][0])
            | (height > c["failure_root_height_m"][1])
            | (x["chassis_force"] > c["chassis_force_limit_N"])
            | (x["forbidden_force"] > c["forbidden_force_limit_N"])
            | (self.airborne > c["maximum_airborne_s"])
        )
        if self.transfer is not None:
            invalid = active & x["invalid_contact_buffer"]
            self.invalid_contact_seen |= invalid
            unsafe |= invalid
        if (cruise := self.tread_cruise) is None:
            linear_ok = x["planar_speed"] <= 0.20
            linear_merit = wide_narrow(x["planar_speed"], (0.35, 0.15))
        else:
            speed_error = speed - cruise["target_speed_mps"]
            lateral = x["lateral_speed"]
            linear_ok = (
                (x["command_speed"] == cruise["target_speed_mps"])
                & (speed_error.abs() <= cruise["forward_tolerance_mps"])
                & (lateral.abs() <= cruise["lateral_tolerance_mps"])
            )
            linear_merit = wide_narrow(lateral, approach["lateral_widths"])
            if self.speed_tracking is None:
                linear_merit = wide_narrow(speed_error, approach["speed_widths"]) * linear_merit
        good = (
            engaged
            & ~unsafe
            & clear
            & upper
            & (angles.abs() <= c["final_angle_peak_rad"]).all(-1)
            & (height_error.abs() <= c["final_height_error_m"])
            & linear_ok
            & (x["yaw"].abs() <= 0.30)
        )
        self.hold = torch.where(good, self.hold + 1, 0)
        self.pose_sq = torch.where(good[:, None], self.pose_sq + angles.square(), 0)
        pose_stable = (
            (self.pose_sq / self.hold.clamp_min(1)[:, None]).sqrt() <= c["final_angle_rms_rad"]
        ).all(-1)
        stable = good & (self.hold >= c["hold_ms"]) & pose_stable
        if self.speed_tracking is not None:
            self.cruise_resumed_now.copy_(
                good & (self.hold >= self.speed_tracking["transfer_hold_ms"]) & pose_stable
            )
            self.cruise_resumed |= self.cruise_resumed_now
        self.success.copy_(stable)
        task_failed = (
            active
            & ~stable
            & (
                (seen & ~qualified_now)
                | (~self.contacted & x["approach_deadline"])
                | (engaged & ~clear & (self.age - self.contact_age > c["postcontact_limit_s"]))
                | (self.age >= c["task_horizon_s"])
            )
        )
        self.task_completed |= task_failed & ~unsafe
        failed = unsafe | task_failed
        self.failed |= failed
        self.event += qualified_now * ~unsafe * c["contact_bonus"] + failed * c["failure_cost"]

        progressing = engaged & ~failed
        if self.transfer is not None:
            self._observe_transfer(x, active, progressing, supported, unloading, clear & upper)
        if self.tuck is not None:
            pay, cost, upright = self.tuck.observe(
                x,
                active=active,
                approach=active & ~self.contacted,
                climbing=progressing & ~self.transfer_done,
                stepping=progressing & clear,
                front_supported=self.support_age >= self.transfer["dwell_ms"],
                unloading=unloading,
            )
            self.event += pay
            self.density_integral -= dt * cost
            self.wheels_cleared |= progressing & upright & wheels_clear
            self.body_cleared |= progressing & upright & clear
            self.supported_upper |= progressing & upright & clear & upper
            unloading_merit, lift = self.tuck.best[:, 0], self.tuck.best[:, 3]
            wheels = wheels * upright
        progress = torch.stack((unloading_merit, lift, wheels), -1)
        body = body * wheels
        self.best.copy_(torch.where(qualified_now[:, None], progress, self.best))
        self.body_best.copy_(torch.where(qualified_now, body, self.body_best))
        progress *= progressing[:, None]
        body *= progressing
        self.event += ((progress - self.best).clamp_min(0) * self.progress_weights).sum(-1)
        self.event += (body - self.body_best).clamp_min(0) * crossing["body_weight"]
        self.best = torch.maximum(self.best, progress)
        self.body_best = torch.maximum(self.body_best, body)
        dwell = (self.hold / c["hold_ms"]).clamp(0, 1)
        self.event += (dwell - self.hold_best).clamp_min(0) * c["support_hold_reward"]
        self.hold_best = torch.maximum(self.hold_best, dwell)

        recover_cost = 1 - (
            wide_narrow(height_error, c["widths"]["height_m"])
            * wide_narrow(angles.abs().amax(-1), c["widths"]["attitude_rad"])
            * linear_merit
            * wide_narrow(x["yaw"], (0.5, 0.2))
            * upper
        )
        force = c["guide_force_cost_weight"] * torch.log1p(
            (x["guide_force"] / c["guide_force_cost_scale_N"]).square()
        )
        self.density_integral -= dt * (
            approaching * approach_cost
            + engaged * c["postcontact_time_cost"]
            + engaged * clear * c["recovery_density_weight"] * recover_cost
            + active * self.contacted * force
        )
        self.peak_guide = torch.maximum(self.peak_guide, x["guide_force"] * active)
        self.peak_wheel_bottom = torch.maximum(
            self.peak_wheel_bottom, x["wheel_bottom"] * active[:, None]
        )
        self.final = x

    def _observe_transfer(self, x, active, progressing, supported, unloading, upper):
        rule = self.transfer
        self.riser_seen |= active & x["riser_contact"]
        self.peak_guide_top = torch.maximum(self.peak_guide_top, x["guide_top_N"] * active)
        self.peak_chassis_top = torch.maximum(self.peak_chassis_top, x["chassis_top_N"] * active)
        self.support_age = torch.where(progressing & supported, self.support_age + 1, 0)
        self.upper_age = torch.where(progressing & upper, self.upper_age + 1, 0)
        confirmed = self.support_age >= rule["dwell_ms"]
        self.support_seen |= confirmed
        lifted = x["wheel_bottom"].amin(-1) >= x["rise"] - rule["approach_to_top_m"]
        self.support_acquired |= confirmed & lifted & (unloading >= rule["unload_fraction"])
        self.transfer_done |= self.upper_age >= rule["dwell_ms"]
        merit = (self.support_age / rule["dwell_ms"]).clamp_max(1)
        self.event += (merit - self.support_best).clamp_min(0) * rule["support_weight"]
        self.support_best = torch.maximum(self.support_best, merit)

    def finalize(self, base_terminated, *, phase=None):
        self.counted_success.copy_(self.success & ~self.failed & ~base_terminated)
        self.task_completed &= ~base_terminated
        if self.transfer is not None:
            transferred = self.transfer_done
            if self.speed_tracking is not None:
                transferred = transferred & self.cruise_resumed_now
            milestones = {
                "acquire_support": self.support_acquired,
                "transfer_to_main_wheels": transferred,
                "full_single_step": self.counted_success,
            }
            if self.tuck is not None:
                milestones["tuck_and_lift"] = self.tuck.acquired
            milestone = milestones[phase]
            self.counted_milestone.copy_(
                milestone & ~self.failed & ~base_terminated & ~self.counted_success
            )
            return self.counted_success | self.counted_milestone
        return self.counted_success

    def reward(self):
        new_success = self.counted_success & ~self.sent
        self.sent |= new_success
        result = self.event + self.density_integral + new_success * self.config["success_bonus"]
        if self.transfer is not None:
            new_milestone = self.counted_milestone & ~self.sent
            self.sent |= new_milestone
            result += new_milestone * self.transfer["milestone_bonus"]
        self.event.zero_()
        self.density_integral.zero_()
        return result


class SupportedStairLearning(QualifiedStairLearning):
    version = SUPPORT_VERSION


class CruiseStairLearning(SupportedStairLearning):
    version = CRUISE_VERSION


class SpeedRecoveryStairLearning(CruiseStairLearning):
    version = SPEED_RECOVERY_VERSION


class ContactTuckStairLearning(SpeedRecoveryStairLearning):
    version = CONTACT_TUCK_VERSION
