#!/usr/bin/env python3
"""Score raw fixed-weight Stair calibration trajectories, without changing control."""

import argparse
import ctypes as ct
import math
from collections import Counter
from pathlib import Path

import numpy as np

from native_stand.artifacts.io import file_sha256, read_json, write_json_new
from native_stand.simulation.stair_firmware import Feedback, Input, Readback
from native_stand.tasks.stair.short_tread import CATCH_MS, CONFIRM_MS, first_tread_drift_cost


def records(cls, words):
    dtype = []
    for name, kind in cls._fields_:
        scalar = kind._type_ if issubclass(kind, ct.Array) else kind
        dtype.append(
            (name, "<f4" if scalar is ct.c_float else "<u4", (kind._length_,))
            if issubclass(kind, ct.Array)
            else (name, "<f4" if kind is ct.c_float else "<u4")
        )
    wire = np.dtype(dtype)
    if wire.itemsize != ct.sizeof(cls) or words.shape[-1] * 4 != wire.itemsize:
        raise ValueError(f"{cls.__name__} ABI differs")
    return np.ascontiguousarray(words).view(wire)[..., 0]


def load(folder):
    folder = Path(folder)
    meta = read_json(folder / "trace.json")
    path = folder / "signals.npz"
    if file_sha256(path) != meta["signals_sha256"]:
        raise ValueError(f"Trace SHA differs: {path}")
    with np.load(path, allow_pickle=False) as arc:
        return meta, {k: arc[k] for k in arc.files}


def first(mask, *, start=0, end=None):
    valid = np.flatnonzero(mask[start:end])
    return start + int(valid[0]) if len(valid) else None


def longest_true(mask):
    starts = np.flatnonzero(np.diff(mask.astype(np.int8), prepend=0) == 1)
    ends = np.flatnonzero(np.diff(mask.astype(np.int8), append=0) == -1)
    return int((ends - starts + 1).max(initial=0))


def qualify(mask, dwell_ms):
    return (
        np.convolve(mask.astype(np.int32), np.ones(dwell_ms, dtype=np.int32), "full")[: len(mask)]
        == dwell_ms
    )


def event(series, *, after=0, before=np.iinfo(np.int64).max):
    candidates = series[(series > 0) & (series >= after) & (series < before)]
    return int(candidates.min()) if candidates.size else None


def gap(a, b):
    return None if a is None or b is None else a - b


def episodes(meta, data, row):
    last = meta["simulated_ms"] // 5
    states = data["pd_meta"][:last, row].astype(np.int64)
    if np.all(states[:, 0] == 0):
        return
    resets = np.flatnonzero(np.diff(states[:, 0], prepend=-1))
    for left, right in zip(resets, [*resets[1:], len(states)], strict=True):
        ep, _, _, _, _, begin = states[left, :6]
        end = min(right * 5, meta["simulated_ms"])
        left_local = int(left * 5)
        term = data["terminal"][end // 10, row] if right < len(states) or end % 10 == 0 else [0] * 3
        yield int(ep), int(begin), left_local, int(end), tuple(map(int, term))


def step_contact(
    contacts,
    z,
    r,
    motions,
    *,
    number,
    tread,
    wheels,
    guides,
    chassis,
    bodies,
    t0,
    end_abs,
    unsafe,
    raised_release,
    after=0,
    local_begin=0,
    cut=None,
):
    sub = z[:, 5:7] - (number - 1) * tread
    cleared = (sub >= -0.005).all(axis=1)
    w = contacts[:, wheels]
    pair_valid = (contacts[:, :, 2] >= 0).all(axis=1)
    main_top = w[:, :, 0]
    sufficiently_loaded = (
        pair_valid
        & (main_top >= 2).all(axis=1)
        & (main_top.sum(axis=1) >= 0.60 * z[:, 13])
        & (main_top.sum(axis=1) >= 0.70 * contacts[:, :, 0].sum(axis=1))
    )
    planted = sufficiently_loaded & cleared & (z[:, 12] > 0)
    stop = len(z) if cut is None else max(0, cut - t0)
    checked = slice(local_begin, stop)
    hit = first((w[:, :, 1] >= 5).any(axis=1), start=local_begin, end=stop)
    raw_hit = first((w[:, :, 4] >= 5).any(axis=1), start=local_begin, end=stop)
    guide = first((contacts[:, guides, 1] >= 5).any(axis=1), start=local_begin, end=stop)
    chassis_hit = first(contacts[:, chassis, 1] >= 5, start=local_begin, end=stop)
    phase_start = local_begin if hit is None else hit
    clear = first(cleared, start=phase_start, end=stop)
    support = first(sufficiently_loaded, start=phase_start, end=stop)
    support60 = first(qualify(planted, 60), start=phase_start, end=stop)
    detections = r["impact_tick"]
    limit_tick = t0 + stop
    det = event(detections, after=after, before=limit_tick)
    ad = event(r["stair_tick"], after=det if det is not None else end_abs + 1, before=limit_tick)
    req = event(r["ready_tick"], after=ad if ad is not None else end_abs + 1, before=limit_tick)
    ret = event(r["return_tick"], after=req if req is not None else end_abs + 1, before=limit_tick)
    first_stair_input = event(
        motions["tick"][motions["actor"] == 1],
        after=det if det is not None else end_abs + 1,
        before=limit_tick,
    )

    def true_pos(x):
        return None if x is None else x + t0

    prior = (
        None if hit is None else z[max(local_begin, hit - 60) : max(hit - 4, local_begin + 1), 1]
    )
    pre_speed = None if prior is None or not len(prior) else float(np.median(prior))
    hit_ms = true_pos(hit)
    if hit is None:
        if raw_hit is not None:
            classification = "raw_pair_needs_match_audit"
        elif guide is not None or chassis_hit is not None:
            classification = "aux_only_hit"
        elif np.max(z[checked, 8], initial=-1) < (number - 1) * tread:
            classification = "did_not_reach_edge"
        else:
            classification = "geometry_reached_no_main_wall_pair"
    elif det is None:
        classification = "missed_detection"
    elif det < hit_ms:
        classification = "early_detection"
    elif ad is None or ad >= t0 + stop:
        classification = "detected_not_adopted"
    else:
        classification = "matched_adoption"
    p = None if ret is None else ret - t0
    earliest_return = None if support60 is None else support60 + t0
    early_return = ret is not None and (
        earliest_return is None or ret < earliest_return or not planted[p]
    )
    late_return = support60 is not None and (
        (ret is None and stop - support60 >= 500)
        or (ret is not None and ret - t0 - support60 > 500)
    )
    limit = 500 if number == 1 else 650
    look_end = None if p is None else min(stop, p + limit)
    after_bad = False
    rise = restarts = progress = None
    if p is not None:
        after_support = planted[p:look_end]
        transient = z[p:look_end]
        after_bad = bool(
            longest_true(~after_support) >= 100
            or (np.abs(transient[:, 9:11]) > 0.35).any()
            or (unsafe and end_abs - ret <= limit)
        )
        height = z[:, 3] - z[:, 4] - (number - 1) * 0.20
        actual_height = planted & (height >= 0.385) & (height <= 0.415)
        rise = first(qualify(actual_height, 30), start=p, end=stop)
        if rise is not None:
            restarts = first(qualify(planted & (z[:, 1] >= 0.50), 40), start=rise, end=stop)
            progress = first(qualify(planted & (z[:, 1] >= 1.50), 40), start=rise, end=stop)
    lz = r["load_estimate"]
    load_eligible = (lz >= 2.0).all(axis=1) & (lz.sum(axis=1) >= 0.60 * 19.50405 * 9.81)
    upper_estimate = ((r["tread_estimate"] >= 0.12) & (r["tread_estimate"] <= 0.28)).all(axis=1)
    estimation_period = (r["owner"] == 2) & ((t0 + np.arange(len(r)) * 5) < limit_tick)
    delays = {
        "detect_from_contact": gap(det, hit_ms),
        "adopt_from_contact": gap(ad, hit_ms),
        "adopt_from_detect": gap(ad, det),
        "request_from_support60": gap(req, earliest_return),
        "return_from_request": gap(ret, req),
        "raise_from_return": gap(true_pos(rise), ret),
        "release_from_return": gap(raised_release, ret) if number == 1 else None,
        "restart_from_return": gap(true_pos(restarts), ret),
        "restart_15_from_return": gap(true_pos(progress), ret),
    }
    side = (
        None if hit is None else "+".join(bodies[wheels[j]] for j in range(2) if w[hit, j, 1] >= 5)
    )
    subr = slice(local_begin // 5, max(local_begin // 5, stop // 5))
    return {
        "classification": classification,
        "true_main_hit_ms": hit_ms,
        "detect_ms": det,
        "publish_feedback_tick_ms": first_stair_input,
        "adopt_ms": ad,
        "true_raw_front_first_ms": true_pos(raw_hit),
        "first_side_model": side,
        "preimpact_vy_mps": pre_speed,
        "guide_wall_ms": true_pos(guide),
        "chassis_wall_ms": true_pos(chassis_hit),
        "both_clear_ms": true_pos(clear),
        "true_main_top_bilateral_ms": true_pos(support),
        "true_support60_ms": earliest_return,
        "request_Motion_ms": req,
        "adopt_Motion_ms": ret,
        "true_040_ms": true_pos(rise),
        "true_restart_05_ms": true_pos(restarts),
        "true_restart_15_ms": true_pos(progress),
        "estimated_support_peak_ms": int(r["loaded_ms"][subr].max(initial=0)),
        "C_while_Stair_owns": {
            "pd_samples": int(np.count_nonzero(estimation_period)),
            "not_on_estimated_tread_samples": int(
                np.count_nonzero(estimation_period & ~upper_estimate)
            ),
            "not_bilaterally_loaded_samples": int(
                np.count_nonzero(estimation_period & ~load_eligible)
            ),
            "suspended_samples": int(
                np.count_nonzero(estimation_period & (r["support_suspended"] != 0))
            ),
        },
        "invalid_contact_ms": int(np.count_nonzero(~pair_valid[checked])),
        "raw_but_not_classified_ms": int(
            np.count_nonzero(
                ((w[:, :, 4] >= 5).any(axis=1) & ~(w[:, :, 1] >= 5).any(axis=1))[checked]
            )
        ),
        "possible_contact_match_miss": bool(
            raw_hit is not None and (hit is None or hit - raw_hit >= 3)
        ),
        "early_return": bool(early_return),
        "late_return": bool(late_return),
        "post_return_unstable": after_bad,
        "delays_ms": delays,
        "first_main_top_ms": true_pos(
            first((main_top > 2).any(axis=1), start=phase_start, end=stop)
        ),
        "first_guide_top_ms": true_pos(
            first((contacts[:, guides, 0] > 2).any(axis=1), start=phase_start, end=stop)
        ),
        "first_chassis_top_ms": true_pos(
            first(contacts[:, chassis, 0] > 2, start=phase_start, end=stop)
        ),
    }


def independent_handoff(
    one, z, contacts, geometry, pos, *, start, wheels, packet_source, raised_release, unsafe
):
    """Physical score for the fixed-Motion, independent Stair comparison."""
    hit = one["true_main_hit_ms"]
    if hit is None:
        return {"safe_complete": False, "confirmed_in_1s": False}
    w = contacts[:, wheels, 0]
    loads = w.sum(axis=1)
    # Include support elsewhere on the robot, not only contacts on this tread.
    other = np.maximum(geometry[:, 2], contacts[:, :, 0].sum(axis=1) - loads)
    loaded = (
        (contacts[:, :, 2] >= 0).all(axis=1)
        & (w >= 2.0).all(axis=1)
        & (loads >= 0.60 * z[:, 13])
        & (loads >= 0.70 * (loads + other))
    )
    centred = (np.abs(geometry[:, :2]) <= 0.10).all(axis=1)
    cleared = (z[:, 5:7] >= -0.005).all(axis=1)
    contact = loaded & centred & cleared & (z[:, 12] > 0)
    stand = (
        contact
        & (z[:, 7] >= 0)
        & (np.abs(z[:, 3] - z[:, 4] - 0.25) <= 0.025)
        & (np.abs(z[:, 9:11]) <= np.deg2rad(5)).all(axis=1)
        & (z[:, 11] <= 0.35)
        & (z[:, 1] >= -0.10)
        & (z[:, 1] <= 2.50)
        & (np.abs(z[:, 0]) <= 0.25)
    )
    adopted = one["adopt_ms"]
    returned = one["adopt_Motion_ms"]
    i_ret = None if returned is None else returned - start
    stair_begin = max(hit, adopted) - start if adopted is not None else len(z)
    i_catch = first(qualify(contact, CATCH_MS), start=stair_begin + CATCH_MS - 1, end=i_ret)
    angle2 = np.square(z[:, 9:11], dtype=np.float64)
    sums = np.vstack((np.zeros((1, 2)), angle2.cumsum(axis=0)))
    rms = np.zeros(len(z), dtype=bool)
    rms[CONFIRM_MS - 1 :] = (
        (sums[CONFIRM_MS:] - sums[:-CONFIRM_MS]) <= CONFIRM_MS * np.deg2rad(3) ** 2
    ).all(axis=1)
    confirmed = first(
        qualify(stand, CONFIRM_MS) & rms, start=stair_begin + CONFIRM_MS - 1, end=i_ret
    )
    at_return = i_ret is not None and bool(stand[i_ret])
    clean = bool(
        one["classification"] == "matched_adoption"
        and not unsafe
        and at_return
        and i_catch is not None
        and packet_source == "receive"
        and not one["post_return_unstable"]
        and one["true_040_ms"] is not None
        and raised_release is not None
        and one["true_restart_15_ms"] is not None
    )

    def distance(tick):
        return (
            None if i_ret is None or tick is None else float(pos[tick - start, 1] - pos[i_ret, 1])
        )

    advance = (
        None
        if i_catch is None or i_ret is None
        else float(z[i_catch : i_ret + 1, 8].max() - z[i_catch, 8])
    )
    return {
        "safe_complete": clean,
        "confirmed_in_1s": confirmed is not None and confirmed + start - hit <= 1000,
        "true_support_confirmed_ms": None if confirmed is None else confirmed + start,
        "underbody_catch60_ms": None if i_catch is None else i_catch + start,
        "clear_to_catch_ms": gap(
            None if i_catch is None else i_catch + start, one["both_clear_ms"]
        ),
        "catch_to_return_ms": gap(returned, None if i_catch is None else i_catch + start),
        "at_return_true_stand": at_return,
        "return_packet_source": packet_source,
        "front_over_edge_at_return_m": None if i_ret is None else float(z[i_ret, 8]),
        "rear_over_edge_at_return_m": None if i_ret is None else float(z[i_ret, 7]),
        "physical_length_at_return_m": None if i_ret is None else float(z[i_ret, 8] - z[i_ret, 7]),
        "post_catch_front_advance_m": advance,
        "proposed_route1_drift_cost": None if advance is None else first_tread_drift_cost(advance),
        "return_to_040_m": distance(one["true_040_ms"]),
        "return_to_15_m": distance(one["true_restart_15_ms"]),
    }


def score(folder):
    meta, a = load(folder)
    zero = meta["tick_origin_ms"]
    tread = meta["stage_readback"]["relay_geometry"]["first_tread_m"]
    wheels = meta["main_wheels"]
    groups = meta["body_groups"]
    bodies = meta["sensor_bodies"]
    guides = [bodies.index(n) for n in groups["guides"]]
    chassis = bodies.index(groups["chassis"])
    rb = records(Readback, a["readback"])
    fb = records(Feedback, a["feedback"])
    obs = records(Input, a["policy_input"])
    traces = []
    for row, flat in enumerate(meta["is_flat"]):
        for ep, reset, begin, end, terminal in episodes(meta, a, row):
            if end <= begin:
                continue
            z = a["truth"][begin : end + 1, row]
            r = rb[begin // 5 : end // 5, row]
            f = fb[begin // 5 : end // 5, row]
            g = a["gate"][begin // 5 : end // 5, row]
            pm = a["pd_meta"][begin // 5 : end // 5, row]
            enabled = pm[:, 6].astype(bool) if pm.shape[1] >= 7 else pm[:, 1] >= 0
            t0 = zero + begin
            end_abs = zero + end
            det = event(r["impact_tick"])
            raised_release = event(g[:, 2].astype(int))
            adopted = event(r["stair_tick"])
            returned = event(r["return_tick"])
            speed_cmd = f["command"][:, 0]
            result = {
                "row": row,
                "episode": ep,
                "begin_ms": t0,
                "reset_ms": reset,
                "end_ms": end_abs,
                "trace": str(folder),
                "seed": meta["seed"],
                "pair": meta["pair"],
                "level": meta["level"],
                "split": meta["split"],
                "flat": flat,
                "profile": meta["profiles"][meta["profile"][row]],
                "full": bool(any(terminal) or end < meta["simulated_ms"]),
                "firmware_enter_ever": bool(r["can_enter"].any()),
                "C_PD_active_samples": int(enabled.sum()),
                "terminal_flags": terminal[0],
                "physical_end": bool(terminal[1]),
                "timeout": bool(terminal[2]),
                "C_faults": sorted(map(int, set(r["fault"]) - {0})),
                "control_faults": sorted(map(int, set(r["control_fault"]) - {0})),
                "C_detect_ms": det,
                "C_Stair_adopt_ms": adopted,
                "C_Motion_adopt_ms": returned,
                "command_peak_mps": float(speed_cmd.max(initial=0)),
                "max_vy_mps": float(z[:, 1].max(initial=0)),
                "max_applicable_tick": end_abs,
                "unsafe": bool(terminal[0] or terminal[1]),
                "raise_gate_release_ms": raised_release,
                "firmware_commit": meta["firmware_commit"],
                "initial_cohort": ep == meta["first_episode"][row],
            }
            if meta.get("command_style") == "pilot_clock_only":
                result["change_l"] = meta["change_l_by_row"][row]
                result["pilot_stick_release_from_control_start_ms"] = (
                    meta["pilot_stick_release_ms_by_row"][row] if not flat else None
                )
                result["pilot_high_speed_feedback_ms"] = (
                    int(np.count_nonzero(enabled & (f["command"][:, 0] > 1.5))) * 5
                )
                if result["unsafe"]:
                    if terminal[0] & 0x1F:
                        cause = "V4_or_feedback_guard"
                    elif flat and det is not None:
                        cause = "after_false_Stair_request"
                    elif (r["fault"] == 2).any():
                        cause = "Stair_pose_guard"
                    elif returned is not None:
                        cause = "after_return_to_Motion"
                    elif adopted is None:
                        cause = "Motion_only_before_adoption"
                    else:
                        cause = "other_with_Stair"
                    result["termination_context"] = cause
            for label, adopted_tick in (("Stair", adopted), ("Motion", returned)):
                if adopted_tick is None:
                    continue
                ad_frame = r[(adopted_tick - t0) // 5]
                seq = ad_frame["adopted_sequence"]
                same_packet = (obs[:, row]["sequence"] == seq) & (
                    obs[:, row]["epoch"] == ad_frame["epoch"]
                )
                policy_i = first(same_packet, start=begin // 10, end=(end + 9) // 10)
                result[f"{label}_first_adoption_packet"] = {
                    "sequence": int(seq),
                    "epoch": int(ad_frame["epoch"]),
                    "observation_tick": None
                    if policy_i is None
                    else int(obs[policy_i, row]["tick"]),
                    "publication_policy_tick": None if policy_i is None else zero + policy_i * 10,
                    "output_tick": None if policy_i is None else zero + policy_i * 10 + 5,
                    "command": None
                    if policy_i is None
                    else (
                        obs[policy_i, row]["observation"][22:25]
                        * np.array([4.0, 4.0, 0.5], dtype=np.float32)
                    ).tolist(),
                }
                if "motion_packet_source" in a and label == "Motion" and policy_i is not None:
                    source = a["motion_packet_source"][policy_i, row]
                    result[f"{label}_first_adoption_packet"]["actor_source"] = meta[
                        "motion_packet_sources"
                    ].get(str(source))
            if a.get("plant_adopted") is not None and np.any(r["adopted_now"]):
                measured = a["plant_adopted"][begin // 5 : end // 5, row][r["adopted_now"] != 0]
                result["V4_vs_C_adopted_max_error"] = float(
                    np.max(np.abs(measured - r["target"][r["adopted_now"] != 0]))
                )
            if flat:
                valid = enabled & (f["command"][:, 0] > 1.5)
                slip = np.abs(-0.060 * f["dq"][:, [2, 5]] - z[::5][: len(f), 1, None])
                result["peak_wheel_ground_speed_delta_mps"] = float(slip[valid].max(initial=0))
                result["classification"] = (
                    "flat_false_detection" if det is not None else "flat_clear"
                )
                traces.append(result)
                continue

            next_boundary = None
            if "contact_2" in a:
                c2 = a["contact_2"][begin : end + 1, row]
                hit_2_any = first((c2[:, :, 1] >= 5).any(axis=1))
                next_boundary = None if hit_2_any is None else hit_2_any + t0
            motions = obs[(begin + 9) // 10 : (end + 9) // 10, row]
            context = dict(
                tread=tread,
                wheels=wheels,
                guides=guides,
                chassis=chassis,
                bodies=bodies,
                t0=t0,
                end_abs=end_abs,
                unsafe=result["unsafe"],
                raised_release=raised_release,
            )
            result["first_step"] = one = step_contact(
                a["contact_1"][begin : end + 1, row],
                z,
                r,
                motions,
                number=1,
                cut=next_boundary,
                **context,
            )
            if "support_geometry" in a and meta["level"] == 0:
                result["independent_handoff"] = independent_handoff(
                    one,
                    z,
                    a["contact_1"][begin : end + 1, row],
                    a["support_geometry"][begin : end + 1, row],
                    a["pos_first"][begin : end + 1, row],
                    start=t0,
                    wheels=wheels,
                    packet_source=result.get("Motion_first_adoption_packet", {}).get(
                        "actor_source"
                    ),
                    raised_release=raised_release,
                    unsafe=result["unsafe"],
                )
            if "contact_2" in a:
                result["obstruction_step_2_ms"] = next_boundary
                after = (one["adopt_Motion_ms"] or end_abs) + 1
                result["second_step"] = step_contact(
                    c2,
                    z,
                    r,
                    motions,
                    number=2,
                    after=after,
                    local_begin=max(0, after - t0),
                    **context,
                )
            result["classification"] = one["classification"]
            traces.append(result)
    return traces


def fraction(count, total):
    return {"n": count, "N": total, "rate": count / total if total else None}


def quantile(values):
    values = [v for v in values if v is not None]
    return (
        {
            "n": len(values),
            "P50": float(np.percentile(values, 50)),
            "P95": float(np.percentile(values, 95)),
        }
        if values
        else {"n": 0, "P50": None, "P95": None}
    )


def stats(rows):
    full = [r for r in rows if r["full"]]
    flats = [r for r in full if r["flat"] and r["C_PD_active_samples"] > 0]
    stairs = [r for r in full if not r["flat"]]
    impacts = [r for r in stairs if r["first_step"]["true_main_hit_ms"] is not None]
    adopted = [r for r in impacts if r["classification"] == "matched_adoption"]
    ret = [r for r in stairs if r["first_step"]["adopt_Motion_ms"] is not None]
    fa = sum(r["C_detect_ms"] is not None for r in flats)
    false_rate = fraction(fa, len(flats))
    if not fa and flats:
        false_rate["upper_95pct_if_independent"] = 1 - math.pow(0.05, 1 / len(flats))
    profiles = {}
    for profile in sorted({r["profile"] for r in flats}):
        cohort = [r for r in flats if r["profile"] == profile]
        profiles[profile] = fraction(sum(r["C_detect_ms"] is not None for r in cohort), len(cohort))

    def impact_bins(bounds):
        out = {}
        for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
            selected = [
                r
                for r in impacts
                if (v := r["first_step"]["preimpact_vy_mps"]) is not None and lo <= v < hi
            ]
            out[f"{lo}..{hi}"] = fraction(
                sum(r["classification"] == "matched_adoption" for r in selected), len(selected)
            )
        return out

    delay_keys = (
        "detect_from_contact",
        "adopt_from_contact",
        "adopt_from_detect",
        "request_from_support60",
        "return_from_request",
        "raise_from_return",
        "release_from_return",
        "restart_from_return",
        "restart_15_from_return",
    )
    fixed = [r["independent_handoff"] for r in impacts if "independent_handoff" in r]
    data_fields = (
        "clear_to_catch_ms",
        "catch_to_return_ms",
        "front_over_edge_at_return_m",
        "rear_over_edge_at_return_m",
        "physical_length_at_return_m",
        "post_catch_front_advance_m",
        "proposed_route1_drift_cost",
        "return_to_040_m",
        "return_to_15_m",
    )
    fixed_summary = (
        {
            "safe_complete_given_true_impact": fraction(
                sum(r["safe_complete"] for r in fixed), len(fixed)
            ),
            "one_second_confirmation_given_true_impact": fraction(
                sum(r["confirmed_in_1s"] for r in fixed), len(fixed)
            ),
            "receiving_packet_source": dict(
                Counter(
                    r["return_packet_source"]
                    for r in fixed
                    if r["return_packet_source"] is not None
                )
            ),
            **{key: quantile(r[key] for r in fixed) for key in data_fields},
        }
        if fixed
        else {}
    )
    return {
        "total_full": len(full),
        "incomplete_discarded": len(rows) - len(full),
        "flat_false_detection": false_rate,
        "flat_profiles": profiles,
        "flat_eligible_for_detection": fraction(
            sum(r["firmware_enter_ever"] for r in flats), len(flats)
        ),
        "impact_coverage": fraction(len(impacts), len(stairs)),
        "stair_C_detected_without_main_wall": fraction(
            sum(
                r["C_detect_ms"] is not None and r["first_step"]["true_main_hit_ms"] is None
                for r in stairs
            ),
            len(stairs),
        ),
        "impact_side_model_order": dict(
            Counter(r["first_step"]["first_side_model"] for r in impacts)
        ),
        "adoption_after_true_impact": fraction(len(adopted), len(impacts)),
        "adoption_by_actual_impact_speed_mps": impact_bins((-math.inf, 0.8, 1.2, 1.6, math.inf)),
        "pilot20_impact_speed_bins_mps": impact_bins((-math.inf, 1.2, 1.6, 1.9, 2.201, math.inf)),
        "pilot20_hold_and_return": fraction(
            sum(
                r["first_step"]["true_040_ms"] is not None
                and not r["first_step"]["post_return_unstable"]
                and not r["first_step"]["early_return"]
                for r in adopted
            ),
            len(impacts),
        ),
        "pilot20_protection_contexts": dict(
            Counter(r["termination_context"] for r in full if "termination_context" in r)
        ),
        "unmatched_contact_audit": fraction(
            sum(r["first_step"]["possible_contact_match_miss"] for r in stairs), len(stairs)
        ),
        "C_Motion_adopt": fraction(
            sum(r["first_step"]["adopt_Motion_ms"] is not None for r in impacts), len(impacts)
        ),
        "all_Motion_adoptions": fraction(len(ret), len(stairs)),
        "early_return": fraction(sum(r["first_step"]["early_return"] for r in ret), len(ret)),
        "late_or_absent_return_after_true_support": fraction(
            sum(r["first_step"]["late_return"] for r in stairs),
            sum(r["first_step"]["true_support60_ms"] is not None for r in stairs),
        ),
        "post_return_unstable": fraction(
            sum(r["first_step"]["post_return_unstable"] for r in ret), len(ret)
        ),
        "raise_actual_040_given_return": fraction(
            sum(r["first_step"]["true_040_ms"] is not None for r in ret), len(ret)
        ),
        "restart_15_given_return": fraction(
            sum(r["first_step"]["true_restart_15_ms"] is not None for r in ret), len(ret)
        ),
        "single_full_chain_given_impact": fraction(
            sum(
                r["first_step"]["true_restart_15_ms"] is not None
                and not r["first_step"]["post_return_unstable"]
                and not r["first_step"]["early_return"]
                for r in adopted
            ),
            len(impacts),
        ),
        "unsafe_stair": fraction(sum(r["unsafe"] for r in stairs), len(stairs)),
        "safety_end_flat": fraction(sum(r["unsafe"] for r in flats), len(flats)),
        "classifications": dict(Counter(r["classification"] for r in full)),
        "delays_ms": {
            k: quantile(r["first_step"]["delays_ms"][k] for r in adopted) for k in delay_keys
        },
        **({"fixed_motion_independent_stair": fixed_summary} if fixed else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = [r for folder in args.traces for r in score(folder)]
    groups = {}
    for r in rows:
        key = f'{r["firmware_commit"][:10]}/{r["split"]}/{r["pair"]}/level{r["level"]}'
        if "change_l" in r:
            key += "/on" if r["change_l"] == 2 else "/off"
        groups.setdefault(key, []).append(r)
    write_json_new(
        args.output,
        {
            "metrics_initial_cohort": {
                k: stats([r for r in v if r["initial_cohort"]]) for k, v in groups.items()
            },
            "metrics_all_complete_episodes": {k: stats(v) for k, v in groups.items()},
            "episodes": rows,
        },
    )


if __name__ == "__main__":
    main()
