"""Pure fixed-Actor replication metrics; explicit windows, no physical execution."""

from __future__ import annotations

import numpy as np

LEGS = [0, 1, 3, 4]


def transition_fidelity(trace, spec):
    """Score each declared hold and transient independently at 1 kHz."""
    time = np.asarray(trace["time"])
    roll, pitch = (np.asarray(trace[key]) for key in ("roll", "pitch"))
    command, vx = np.asarray(trace["command"]), np.asarray(trace["vx"])
    rows = []
    for start, stop in spec["windows_s"]:
        used = (time >= start) & (time < stop)
        expected = int(round((stop - start) * 1000))
        reached = int(used.sum())
        if reached < expected - 1 or reached < 10:
            rows.append(dict(window_s=[start, stop], samples=reached, passed=False))
            continue
        r, p = roll[used], pitch[used]
        checks = dict(
            roll_peak=float(np.abs(r).max()),
            pitch_peak=float(np.abs(p).max()),
            vx_mae=float(np.abs(vx[used] - command[used, 0]).mean()),
        )
        passed = checks["roll_peak"] <= spec["roll_peak_rad"] and (
            checks["pitch_peak"] <= spec["pitch_peak_rad"]
        )
        if spec.get("steady"):
            q = np.asarray(trace["q"])[used][:, LEGS]
            mirror = q[:, :2] - q[:, 2:] * [-1, 1]
            target = command[used, 0]
            checks.update(
                roll_rms=float(np.sqrt(np.mean(r**2))),
                pitch_rms=float(np.sqrt(np.mean(p**2))),
                mirror_rms=float(np.sqrt(np.mean(mirror**2, axis=0)).max()),
            )
            passed &= (
                max(checks["roll_rms"], checks["pitch_rms"]) <= np.deg2rad(3)
                and checks["mirror_rms"] <= 0.06
                and checks["vx_mae"] <= max(0.20, 0.15 * float(np.abs(target).mean()))
            )
        rows.append(dict(window_s=[start, stop], samples=reached, passed=bool(passed), **checks))
    return dict(passed=bool(rows) and all(row["passed"] for row in rows), windows=rows)


def validate_turn_fidelity(config):
    """Opt-in contract; frozen cases without it retain their original meaning."""
    keys = {
        "version",
        "min_command_vx_mps",
        "min_command_yaw_rad_s",
        "min_inward_roll_rad",
        "min_inward_fraction",
        "min_response_fraction",
        "min_yaw_gain",
        "max_yaw_gain",
        "minimum_samples",
    }
    if set(config) != keys or config["version"] != "motion_signed_bank_v1":
        raise ValueError("Explicit motion_signed_bank_v1 turn contract required")
    if any(not np.isfinite(config[k]) or config[k] <= 0 for k in keys - {"version"}):
        raise ValueError("Positive finite turn thresholds required")
    if (
        max(config["min_inward_fraction"], config["min_response_fraction"]) > 1
        or config["min_yaw_gain"] > config["max_yaw_gain"]
        or type(config["minimum_samples"]) is not int
        or config["minimum_samples"] < 1000
    ):
        raise ValueError("Invalid turn fractions, gain or physical sample count")


def signed_turn_metrics(roll, vx, yaw, command, config):
    """FLU positive roll leans right; score bank and actual command response."""
    valid = (np.abs(command[:, 0]) >= config["min_command_vx_mps"]) & (
        np.abs(command[:, 1]) >= config["min_command_yaw_rad_s"]
    )
    samples = int(valid.sum())
    if samples < config["minimum_samples"]:
        return dict(
            version=config["version"],
            samples_1ms=samples,
            passed=False,
            reason="insufficient scored turning samples",
        )
    v, y = vx[valid], yaw[valid]
    target = command[valid]
    inward = roll[valid] * -np.sign(target[:, 0] * target[:, 1])
    response = (v * target[:, 0] > 0) & (y * target[:, 1] > 0)
    gain = float(np.mean(y / target[:, 1]))
    fraction = float((inward >= config["min_inward_roll_rad"]).mean())
    response_fraction = float(response.mean())
    return dict(
        version=config["version"],
        samples_1ms=samples,
        roll_mean_rad=float(roll[valid].mean()),
        inward_roll_mean_rad=float(inward.mean()),
        inward_fraction=fraction,
        response_fraction=response_fraction,
        yaw_gain=gain,
        outward_fraction=float((inward < 0).mean()),
        passed=bool(
            fraction >= config["min_inward_fraction"]
            and response_fraction >= config["min_response_fraction"]
            and config["min_yaw_gain"] <= gain <= config["max_yaw_gain"]
        ),
    )


def band_rms(value, rate=1000, low=10, high=40):
    value = np.asarray(value, dtype=float)
    if len(value) < rate // low:
        return None
    spectrum = np.fft.rfft(value - value.mean(0), axis=0)
    frequency = np.fft.rfftfreq(len(value), 1 / rate)
    spectrum[(frequency < low) | (frequency > high)] = 0
    filtered = np.fft.irfft(spectrum, n=len(value), axis=0)
    return np.sqrt(np.mean(filtered**2, axis=0)).tolist()


def longest(mask, dt=0.001):
    padded = np.r_[False, np.asarray(mask, bool), False]
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    return float(max(changes[1::2] - changes[::2], default=0) * dt)


def summarize(trace, case, termination, gates):
    t = np.asarray(trace["time"])
    window = case["score_window_s"]
    mask = (t >= window[0]) & (t < window[1])
    complete = termination is None and len(t) == round(case["duration_s"] * 1000)
    if mask.sum() < 1000:
        return dict(
            status="FAIL" if termination == "attitude_or_height_boundary" else "UNKNOWN",
            completed=complete,
            termination=termination,
            capability_accepted=False,
            reason="insufficient scored physical samples",
            teacher_eligible=False,
        )

    def take(k):
        return np.asarray(trace[k])[mask]

    velocity, command = take("vx"), take("command")
    dq, q = take("dq")[:, LEGS], take("q")[:, LEGS]
    support = (take("normal_force_N") > gates["support_force_N"]).all(1)
    hf = band_rms(dq)
    result = dict(
        status="OBSERVED",
        completed=complete,
        termination=termination,
        score_window_s=window,
        samples_1ms=int(mask.sum()),
        sampling_Hz=1000,
        bandpass_method="mean removal + rectangular FFT 10-40Hz inclusive; scored window only; not HP10",
        vx_mean_mps=float(velocity.mean()),
        vy_mean_mps=float(take("vy").mean()),
        vx_MAE_mps=float(np.abs(velocity - command[:, 0]).mean()),
        yaw_mean_rad_s=float(take("yaw").mean()),
        yaw_MAE_rad_s=float(np.abs(take("yaw") - command[:, 1]).mean()),
        height_MAE_m=float(np.abs(take("height") - command[:, 2]).mean()),
        roll_abs_peak_rad=float(np.abs(take("roll")).max()),
        pitch_abs_peak_rad=float(np.abs(take("pitch")).max()),
        dual_support_fraction=float(support.mean()),
        full_episode_dual_support_fraction=float(
            (np.asarray(trace["normal_force_N"]) > gates["support_force_N"]).all(1).mean()
        ),
        longest_support_loss_s=longest(~support),
        q_band10_40_RMS_rad=band_rms(q),
        dq_band10_40_RMS_rad_s=hf,
        dq_full_RMS_rad_s=np.sqrt((dq**2).mean(0)).tolist(),
        velocity_std_mps=float(velocity.std()),
        yaw_std_rad_s=float(take("yaw").std()),
        drift_distance_m=float(np.linalg.norm(take("position_xy")[-1] - take("position_xy")[0])),
        motor_saturation_fraction=float(
            (np.abs(take("motor")) >= np.array([40, 40, 4.8, 40, 40, 4.8]) * 0.999).mean()
        ),
        target_saturation_fraction=float((np.abs(take("raw")) >= 0.999).mean()),
        target_adoption_error_mean=float(np.abs(take("requested") - take("adopted")).mean()),
        mirror_leg_error_mean_rad=float(np.abs(q[:, [0, 1]] - q[:, [2, 3]] * [-1, 1]).mean()),
        capability_accepted=False,
    )
    support_pass = (
        result["dual_support_fraction"] > gates["dual_support_fraction"]
        if gates.get("support_fraction_comparison", "ge") == "gt"
        else result["dual_support_fraction"] >= gates["dual_support_fraction"]
    )
    quality = (
        complete
        and result["height_MAE_m"] <= gates["height_MAE_m"]
        and support_pass
        and result["longest_support_loss_s"] <= gates["longest_support_loss_s"]
        and max(result["roll_abs_peak_rad"], result["pitch_abs_peak_rad"]) <= gates["attitude_rad"]
    )
    task = (
        result["vx_MAE_mps"]
        <= max(
            gates["vx_MAE_floor_mps"],
            gates["vx_MAE_fraction"] * float(np.abs(command[:, 0]).mean()),
        )
        and result["yaw_MAE_rad_s"] <= gates["yaw_MAE_rad_s"]
    )
    result["teacher_eligible"] = bool(quality and task)
    if "turn_fidelity" in case:
        result["turn_fidelity"] = signed_turn_metrics(
            take("roll"), velocity, take("yaw"), command, case["turn_fidelity"]
        )
        result["teacher_eligible"] &= result["turn_fidelity"]["passed"]
    result["absolute_stationary_drift_pass"] = (
        bool(np.abs(velocity).mean() <= gates["absolute_stationary_speed_mps"])
        if np.all(command[:, :2] == 0)
        else None
    )
    # Per command phase: transient response and stopping must not disappear in a steady average.
    phases = []
    for start, end in zip(
        case["commands"], case["commands"][1:] + [[case["duration_s"], 0, 0, 0.34]], strict=True
    ):
        a, b = start[0], end[0]
        selected = (t >= a) & (t < b)
        if not selected.any():
            continue
        v = np.asarray(trace["vx"])[selected]
        target = start[1]
        error = np.abs(v - target)
        good = error <= gates["response_tolerance_mps"]
        stable = None
        for i in np.flatnonzero(good):
            if i + 1000 <= len(good) and good[i : i + 1000].all():
                stable = float(i * 0.001)
                break
        phases.append(
            dict(
                start_s=a,
                end_s=b,
                target_vx_mps=target,
                vx_MAE_mps=float(error.mean()),
                overshoot_mps=float(max(0, (np.sign(target) or 1) * v.max() - abs(target)))
                if target >= 0
                else float(max(0, -v.min() - abs(target))),
                settle_1s_s=stable,
                tail_velocity_mean_mps=float(v[-1000:].mean()),
            )
        )
    result["command_phases"] = phases
    events = []
    full_dq = np.asarray(trace["dq"])[:, LEGS]
    # Offline bandpass for event tails, with the same explicit FFT definition.
    spectrum = np.fft.rfft(full_dq - full_dq.mean(0), axis=0)
    hz = np.fft.rfftfreq(len(t), 0.001)
    spectrum[(hz < 10) | (hz > 40)] = 0
    filtered = np.fft.irfft(spectrum, n=len(t), axis=0)

    def smooth(x):
        return np.convolve(x, np.ones(100) / 100, mode="same")

    dq_energy = smooth((full_dq**2).mean(1))
    hf_energy = smooth((filtered**2).mean(1))
    quiet = (
        (dq_energy <= gates["quiet_dq_rad_s"] ** 2)
        & (hf_energy <= gates["quiet_hf_rad_s"] ** 2)
        & (np.asarray(trace["normal_force_N"]) > gates["support_force_N"]).all(1)
        & (np.hypot(trace["vx"], trace["vy"]) <= gates["quiet_speed_mps"])
        & (np.abs(trace["roll"]) <= gates["quiet_roll_rad"])
        & (np.abs(trace["pitch"]) <= gates["quiet_pitch_rad"])
    )
    for event in case.get("events", []):
        off = event["at_s"] + (event.get("duration_s", 0) if event["kind"] == "modal" else 0)
        after = np.flatnonzero(t >= off)
        confirmed = None
        for i in after:
            if i + 1000 <= len(t) - 50 and quiet[i : i + 1000].all():
                confirmed = float(t[i] - off)
                break
        events.append(
            dict(
                event=event,
                force_off_s=off,
                quiet_1s_recovery_s=confirmed,
                recovery_status="PASS"
                if confirmed is not None
                else "FAIL"
                if complete
                else "UNKNOWN",
                off_to_end_s=float(max(0, t[-1] - off)),
            )
        )
    result["events"] = events
    if events and any(e["recovery_status"] != "PASS" for e in events):
        result["teacher_eligible"] = False
    if "capability" in case:
        from .capability_matrix import metrics

        result["capability"] = metrics(trace, case, result)
        result["teacher_eligible"] = result["teacher_eligible"] and result["capability"]["passed"]
    if "transition_checks" in case:
        transitions = [transition_fidelity(trace, s) for s in case["transition_checks"]]
        result["transitions"] = transitions
        result["teacher_eligible"] &= all(row["passed"] for row in transitions)
    return result
