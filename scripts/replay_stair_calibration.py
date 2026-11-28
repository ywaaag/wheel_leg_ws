#!/usr/bin/env python3
"""Replay Isaac telemetry through pinned host C, optionally comparing the CUDA build."""

import argparse
from pathlib import Path

import numpy as np
from score_stair_calibration import episodes, load, records, score

from native_stand.artifacts.io import file_sha256, read_json, write_json_new
from native_stand.simulation import stair_firmware as fw


def struct(cls, frame):
    return cls.from_buffer_copy(frame.tobytes())


class Comparison:
    def __init__(self):
        self.drift = []
        self.max_error = {}
        self.samples = 0

    def check(self, cls, ref, actual, *, tick, row):
        self.samples += 1
        ref = records(cls, np.frombuffer(bytes(ref), dtype="int32")[None, :])[0]
        for name in ref.dtype.names:
            x, y = ref[name], actual[name]
            if x.dtype.kind == "f":
                finite = np.isfinite(x) & np.isfinite(y)
                err = float(np.max(np.abs(x.astype(np.float64) - y), initial=0, where=finite))
                self.max_error[name] = max(err, self.max_error.get(name, 0))
                match = np.allclose(x, y, atol=0.00025, rtol=1e-5, equal_nan=True)
            else:
                match = np.array_equal(x, y)
            if not match and len(self.drift) < 40:
                self.drift.append((int(row), int(tick), name, str(x), str(y)))


def reference(folder, library, *, candidate=False):
    meta, a = load(folder)
    seen = score(folder)
    facts = {(r["row"], r["episode"]): r for r in seen}
    b = records(fw.Readback, a["readback"])
    p = records(fw.Input, a["policy_input"])
    phases = []
    check = Comparison()
    for row, is_flat in enumerate(meta["is_flat"]):
        for ep, _, start, end, _ in episodes(meta, a, row):
            record = facts.get((row, ep))
            if record is None:
                continue
            active = a["pd_meta"][start // 5 : end // 5, row, 6] > 0
            indices = np.flatnonzero(active) + start // 5
            if not len(indices):
                continue
            host = fw.Controller(library, 1)
            i0 = int(indices[0])
            fb = struct(fw.Feedback, a["feedback"][i0, row])
            # Restore the original control epoch, without state from other episodes.
            initial_epoch = int(b[i0, row]["epoch"])
            if fb.tick and b[i0, row]["impact_tick"] == fb.tick:
                initial_epoch -= 1
            for _ in range(initial_epoch or 1):
                host.reset(
                    0,
                    tick=fb.tick,
                    sequence=fb.tick // 5 + 1,
                    height=0.34,
                    adopted=a["reset_target"][i0, row],
                )
            result = {
                "row": row,
                "episode": ep,
                "split": meta["split"],
                "pair": meta["pair"],
                "flat": is_flat,
                "full": record["full"],
                "trace": str(folder),
                "baseline_detect_ms": record["C_detect_ms"],
                "baseline_return_ms": record["C_Motion_adopt_ms"],
                "true_hit_ms": None if is_flat else record["first_step"]["true_main_hit_ms"],
                "true_support60_ms": None if is_flat else record["first_step"]["true_support60_ms"],
                "first_divergence": None,
            }
            for i in map(int, indices):
                fb = struct(fw.Feedback, a["feedback"][i, row])
                tick = fb.tick
                out = host.pd(0, fb)
                old = b[i, row]
                if out.impact_tick == tick and tick:
                    result.setdefault("replay_detect_ms", tick)
                if out.ready_tick == tick and tick:
                    result.setdefault("replay_return_request_ms", tick)
                if out.return_tick:
                    result.setdefault("replay_return_ms", out.return_tick)
                if candidate and (
                    out.request != old["request"]
                    or out.phase != old["phase"]
                    or out.owner != old["owner"]
                ):
                    result["first_divergence"] = {
                        "tick_ms": tick,
                        "baseline_phase": int(old["phase"]),
                        "host_phase": out.phase,
                        "baseline_request": int(old["request"]),
                        "request": out.request,
                    }
                    break
                if not candidate:
                    check.check(fw.Readback, out, old, tick=tick, row=row)
                # C feedback at t=policy-5 was the most recent snapshot.
                local = i * 5 + 5
                if local % 10 or local > meta["simulated_ms"]:
                    continue
                j = local // 10
                if a["policy_meta"][j, row, 0] != ep or not a["policy_meta"][j, row, 1]:
                    continue
                aged = struct(fw.Feedback, a["aged_feedback"][j, row])
                obs = host.observation(0, aged=aged)
                if not candidate:
                    check.check(fw.Input, obs, p[j, row], tick=tick, row=row)
                if obs.actor != p[j, row]["actor"]:
                    break
                packet = a["packet"][j, row]
                host.publish(
                    0, obs, output_tick=tick + 10, mean=packet[:6], stair_physical=packet[6:]
                )
            phases.append(result)
    return {"trajectories": phases, **vars(check)}


def parity(trace_folder, build, *, limit):
    import torch

    from native_stand.simulation.stair_cuda_control import StairCudaControl, StructBatch

    meta, a = load(trace_folder)
    h = build / "host/stair_firmware.so"
    d = build / "device/stair_firmware_device.so"
    hh, dh = read_json(h.with_name("receipt.json")), read_json(d.with_name("receipt.json"))
    if (
        file_sha256(h) != hh["library_sha256"]
        or file_sha256(d) != dh["library_sha256"]
        or file_sha256(h.with_name("receipt.json")) != dh["host_receipt_sha256"]
        or hh["firmware_commit"] != dh["firmware_commit"]
    ):
        raise ValueError("Host and CUDA must be built from one identified C source")
    n_total = len(meta["is_flat"])
    n = min(n_total, limit)
    chosen = np.r_[np.arange(n // 2), np.arange(n_total - n + n // 2, n_total)]
    host = fw.Controller(h, n)
    dev = StairCudaControl(d, dh["library_sha256"], n, "cuda:0")
    scratch = StructBatch(fw.Feedback, n, "cuda:0")
    on = torch.zeros(n, dtype=torch.bool, device="cuda:0")
    first = np.full(n, False)
    check = Comparison()
    active_pd = policy = 0
    transitions = []
    prior = np.zeros((n, 3), dtype=np.int32)
    pm = a["pd_meta"]
    saved = records(fw.Input, a["policy_input"])
    for i in range(meta["simulated_ms"] // 5):
        tick = meta["tick_origin_ms"] + i * 5
        ep = pm[i, chosen, 0] == np.asarray(meta["first_episode"])[chosen]
        enabled = (pm[i, chosen, 6] != 0) & ep
        reset = np.flatnonzero(enabled & ~first)
        if len(reset):
            for k in reset:
                host.reset(
                    int(k),
                    tick=tick,
                    sequence=tick // 5 + 1,
                    height=0.34,
                    adopted=a["reset_target"][i, chosen[k]],
                )
            ids = torch.as_tensor(reset, device="cuda:0")
            dev.reset(
                ids,
                tick=tick,
                height=0.34,
                adopted=torch.from_numpy(a["reset_target"][i, chosen[reset]]).cuda(),
            )
            first[reset] = True
        if not enabled.any():
            continue
        on.copy_(torch.from_numpy(enabled))
        dev.feedback.words.copy_(torch.from_numpy(a["feedback"][i, chosen]))
        dev.pd(on)
        native = records(fw.Readback, dev.frame.words.cpu().numpy())
        for k in np.flatnonzero(enabled):
            f = struct(fw.Feedback, a["feedback"][i, chosen[k]])
            out = host.pd(int(k), f)
            check.check(fw.Readback, out, native[k], tick=tick, row=chosen[k])
            active_pd += 1
            t = (out.phase, out.owner, out.request)
            if tuple(prior[k]) != t:
                prior[k] = t
                transitions.append((int(chosen[k]), tick, *t))
        if (i * 5 + 5) % 10:
            continue
        j = (i * 5 + 5) // 10
        pp = enabled & (a["policy_meta"][j, chosen, 1] != 0)
        if not pp.any():
            continue
        on.copy_(torch.from_numpy(pp))
        scratch.words.copy_(torch.from_numpy(a["aged_feedback"][j, chosen]))
        dev.observe(on, aged=scratch)
        ct_inputs = records(fw.Input, dev.input.words.cpu().numpy())
        publish = pp.copy()
        for k in np.flatnonzero(pp):
            row = chosen[k]
            try:
                obs = host.observation(int(k), aged=struct(fw.Feedback, a["aged_feedback"][j, row]))
            except ValueError:
                publish[k] = False
                if not int(dev.status[k]):
                    check.drift.append((int(row), tick, "observe_status"))
                continue
            check.check(fw.Input, obs, ct_inputs[k], tick=tick, row=row)
            if obs.actor != saved[j, row]["actor"]:
                publish[k] = False
                continue
            x = a["packet"][j, row]
            host.publish(int(k), obs, output_tick=tick + 10, mean=x[:6], stair_physical=x[6:])
            policy += 1
        pk = torch.from_numpy(a["packet"][j, chosen]).cuda()
        on.copy_(torch.from_numpy(publish))
        dev.publish(on, tick=tick + 10, mean=pk[:, :6], stair_physical=pk[:, 6:])
    return {
        "build": str(build),
        "firmware_commit": hh["firmware_commit"],
        "host_sha256": hh["library_sha256"],
        "cuda_sha256": dh["library_sha256"],
        "trace": str(trace_folder),
        "trace_sha256": meta["signals_sha256"],
        "pd_samples": active_pd,
        "publications": policy,
        "owner_changes": transitions,
        "passed": not check.drift,
        **vars(check),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--parity-rows", type=int, default=8)
    args = parser.parse_args()
    lib = args.build / "host/stair_firmware.so"
    receipt = read_json(lib.with_name("receipt.json"))
    if file_sha256(lib) != receipt["library_sha256"]:
        raise ValueError("Host C SHA differs from receipt")
    runs = (
        [parity(p, args.build, limit=args.parity_rows) for p in args.traces]
        if args.parity
        else [reference(p, lib, candidate=args.candidate) for p in args.traces]
    )
    record = {"build": receipt, "candidate_cut_at_first_change": args.candidate, "runs": runs}
    write_json_new(args.output, record)
    if any(r.get("drift") or r.get("passed") is False for r in runs):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
