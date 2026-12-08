"""Read-only fixed-model Stair evaluations on the shared MuJoCo/V4 player."""

import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np

from native_stand.artifacts.io import file_sha256, read_json, write_json_new, write_npz
from native_stand.tasks.stair import capability_v2 as v2

from .motion_vm1_plant import SOLVER_PROFILE, load_contract
from .stair_flat_probe import FLAT_CASES, FLAT_VERSION, FlatNegative, flat_summary
from .stair_matrix_relay import FIELDS, PILOT, MatrixRelay
from .stair_probe_firmware import C_FIELDS
from .stair_probe_readback import CONTACT_FIELDS
from .stair_scene import TWO_STEP, TWO_STEP_080

VERSION = "stair_mujoco_capability_probe_v2"
GROUPS = ("truth", "c")
CONTACT_DIAGNOSTICS = {
    "soft_damped": ([0.018, 1.35], [0.90, 0.95, 0.003, 0.5, 2.0]),
    "softer_damped": ([0.030, 1.70], [0.80, 0.93, 0.005, 0.5, 2.0]),
}
_CONTEXT = None


def ref(path):
    path = Path(path).resolve(strict=True)
    return dict(path=str(path), sha256=file_sha256(path))


def verify(reference):
    path = Path(reference["path"]).resolve(strict=True)
    if file_sha256(path) != reference["sha256"]:
        raise ValueError(f"Stair input SHA mismatch: {path}")
    return path


def firmware_window(receipt):
    """Read the measured release's thresholds; legacy archives predate profile receipts."""
    profile = receipt.get("experiment_profile")
    if profile is None:
        return dict(support_window_ms=500, support_min_ms=475, approach_command_min_vx_mps=1.50)
    window = profile["support_window_ms"]
    minimum = profile["support_min_ms"]
    command = profile["approach_command_min_vx_mps"]
    if (
        type(window) is not int
        or type(minimum) is not int
        or not 0 < minimum <= window <= 500
        or command not in (1.20, 1.50)
        or receipt.get("approach_operator") != "vx_cmd > min_vx"
    ):
        raise ValueError("Invalid Stair probe firmware profile")
    return dict(
        support_window_ms=window, support_min_ms=minimum, approach_command_min_vx_mps=command
    )


def _load_inputs(cfg):
    from native_stand.artifacts.checkpoint import load_actor_source
    from native_stand.learning.inference import InferenceSpec, from_source, spec_for_job

    from .playback import plan as playback_plan
    from .stair_firmware import Controller

    if cfg["version"] != VERSION:
        raise ValueError("Explicit Stair capability probe version required")
    overlay = cfg["overlay"]
    if overlay not in (None, TWO_STEP, TWO_STEP_080):
        raise ValueError("Unsupported Stair capability probe overlay")
    core = cfg["control_core"]
    verify(core)
    vm1 = cfg["motion_vm1_contract"]
    load_contract(vm1)
    if "c" in cfg["owners"]:
        host = verify(cfg["host"])
        receipt = read_json(verify(cfg["host_receipt"]))
        if (
            receipt["firmware_commit"] != cfg["host_commit"]
            or receipt["library_sha256"] != cfg["host"]["sha256"]
        ):
            raise ValueError("Stair firmware host receipt differs")
        Controller(host, 1)
        fw_window = firmware_window(receipt)
    else:
        host = None
        fw_window = None
    records = {}
    sources = {}
    for name in ("motion", "stair"):
        row = cfg[name]
        r = read_json(verify(row["run"]))
        src = load_actor_source(verify(row["checkpoint"]))
        job = r["config"]
        if (
            job["task"] != name
            or src.payload["update"] != row["update"]
            or src.payload["logical_run_id"] != r["logical_run_id"]
            or src.payload["action_version"] != job["model"]["action_version"]
            or src.payload["interface_version"] != job["model"]["interface"]
            or tuple(
                job["observation"][k]
                for k in ("actor_dim", "leg_input_scale_rad", "wheel_input_scale_rad_s")
            )
            != (31, 1.5, 100.0)
        ):
            raise ValueError("Incompatible Stair probe model identity or physical contract")
        records[name], sources[name] = r, src
    mr, sr = (records[name]["config"] for name in ("motion", "stair"))
    if {k: v for k, v in mr["control"].items() if k != "height_command_m"} != {
        k: v for k, v in sr["control"].items() if k != "height_command_m"
    } or mr["assets"]["delayed_execution"] != sr["assets"]["delayed_execution"]:
        raise ValueError("Reference Motion and Stair V4 execution differs")
    p = playback_plan(
        Path(cfg["motion"]["run"]["path"]).parent,
        sources["motion"].path,
        checkpoint_sha256=sources["motion"].sha256,
        solver_profile=SOLVER_PROFILE,
    )
    if p.output_contract != sources["motion"].payload["output_contract"]:
        raise ValueError("Reference Motion decoder differs from the checkpoint")
    stair_spec = InferenceSpec.from_record(sources["stair"].payload["inference_spec"])
    if (
        stair_spec.kind != "stair_atomic_physical"
        or stair_spec.input_dim != 31
        or stair_spec.output_dim != 6
        or stair_spec.record()
        != InferenceSpec.from_record(sr["assets"]["stair_atomic_policy"]).record()
        or stair_spec.output_contract != sources["stair"].payload["output_contract"]
    ):
        raise ValueError("Stair checkpoint must keep its frozen 31D / 0.25 m physical contract")
    p = replace(
        p,
        job=replace(
            p.job, assets={k: v for k, v in p.job.assets.items() if not k.startswith("prefix_")}
        ),
        assets={
            **p.assets,
            "motion_vm1_contract": vm1,
            "stair_scene": None if cfg.get("flat_negative") else sr["assets"]["stair_scene"],
            "stair_overlay": overlay,
        },
    )
    return dict(
        plan=p,
        host=host,
        firmware_window=fw_window,
        flat_negative=cfg.get("flat_negative"),
        core=core,
        payload=sources["motion"].payload,
        motion=from_source(sources["motion"], spec_for_job(p.job, p.output_contract)).actor,
        stair=from_source(sources["stair"], stair_spec),
    )


def _validate(cfg):
    owners = cfg["owners"]
    cases = cfg["cases"]
    flat = cfg.get("flat_negative")
    if flat is not None and (
        flat != FLAT_VERSION
        or cfg["overlay"] is not None
        or owners != ["c"]
        or cfg.get("contact_diagnostic")
    ):
        raise ValueError("Bound flat negatives run only on the frozen plane with actual C")
    if (
        not owners
        or not set(owners) <= set(GROUPS)
        or len(set(owners)) != len(owners)
        or not cases
        or len({c["id"] for c in cases}) != len(cases)
        or not 1 <= cfg.get("workers", 4) <= 8
        or len(cases) > 300
        or not 1 <= cfg.get("wall_s", 900) <= 3600
    ):
        raise ValueError("Invalid bounded Stair probe cohort")
    for c in cases:
        if (
            not c["id"].replace("_", "").replace("-", "").isalnum()
            or not 0 <= c["delay_draw"] < 1
            or not 1.2 <= c["requested_mps"] <= 2.25
            or not -5.9 <= c["spawn"][1] <= -1.5
            or abs(c["spawn"][0]) > 1
            or not math.isfinite(c["initial_heading_deg"])
            or abs(c["initial_heading_deg"]) > 25
            or (flat and c.get("flat_case") not in FLAT_CASES)
            or (not flat and "flat_case" in c)
        ):
            raise ValueError(f"Invalid Stair probe case: {c['id']}")
    diag = cfg.get("contact_diagnostic")
    if diag:
        if diag["profile"] not in CONTACT_DIAGNOSTICS or set(diag["onsets_ms"]) != {
            c["id"] for c in cases
        }:
            raise ValueError("Contact sensitivity requires an explicit baseline trigger per seed")
        if any(not isinstance(t, int) or not 1 <= t <= 33000 for t in diag["onsets_ms"].values()):
            raise ValueError("Invalid diagnostic switch tick")
    return _load_inputs(cfg)


def plan(cfg):
    inputs = _validate(cfg)
    return dict(
        version=VERSION,
        matrix=v2.VERSION,
        physics=inputs["plan"].record(),
        owners=cfg["owners"],
        overlay=cfg["overlay"],
        cases=len(cfg["cases"]),
        flat_negative=inputs["flat_negative"],
        firmware_window=inputs["firmware_window"],
        contact_diagnostic=cfg.get("contact_diagnostic"),
        pilot=PILOT,
        writes=False,
        starts_engine=False,
        PPO_updates=0,
        BC_rounds=0,
        capability_accepted=False,
        hardware="NOT_RUN",
    )


def _init(cfg):
    import torch

    global _CONTEXT
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _CONTEXT = _load_inputs(cfg)


def new_player(inputs, case, owner, *, relay_factory=MatrixRelay):
    from .control_core import ControlCore
    from .mujoco_playback import MotionPlayer

    p = inputs["plan"]
    is_flat = bool(inputs["flat_negative"])
    window = inputs["firmware_window"] if owner == "c" else None
    relay = relay_factory(
        inputs["stair"],
        case,
        host_library=inputs["host"] if owner == "c" else None,
        firmware_window=window,
        flat=FlatNegative(case) if is_flat else None,
    )
    player = MotionPlayer(
        p,
        inputs["payload"],
        ControlCore(inputs["core"], p.output_contract),
        actor=inputs["motion"],
        playback_controller=relay,
    )
    if not is_flat:
        player.terrain.spawns["flat"] = case["spawn"]
    player.recording = False
    player.reset()
    if is_flat:
        player.data.qpos[:2] = case["spawn"]
    rot = np.zeros(4)
    yaw = -math.radians(case["initial_heading_deg"])
    heading = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    player.mj.mju_mulQuat(rot, heading, player.data.qpos[3:7])
    player.data.qpos[3:7] = rot
    seed = np.random.default_rng(case["seed"])
    player.data.qvel[:6] = seed.uniform(-0.002, 0.002, 6)
    player.mj.mj_forward(player.model, player.data)
    relay.begin(player)
    return player, relay


def _contact_params(player, relay):
    model = player.model
    wheel = relay.readback.wheel_geoms
    surface = relay.readback.ground_ids
    data = {
        key: getattr(model, f"geom_{key}")[np.r_[wheel, surface]].tolist()
        for key in ("solref", "solimp", "margin", "gap", "priority", "solmix")
    }
    data["geom_ids"] = [*map(int, wheel), *map(int, surface)]
    return data


def _diagnostic(player, relay, profile):
    before = _contact_params(player, relay)
    wheel = relay.readback.wheel_geoms
    solref, solimp = CONTACT_DIAGNOSTICS[profile]
    player.model.geom_solref[wheel] = solref
    player.model.geom_solimp[wheel] = solimp
    return dict(profile=profile, before=before, after=_contact_params(player, relay))


def _trial(root, owner, case, deadline, diag, *, relay_factory=MatrixRelay):
    from .playback import Controls

    player, relay = new_player(_CONTEXT, case, owner, relay_factory=relay_factory)
    meta = _contact_params(player, relay)
    effective = dict(baseline={}, diagnostic={})
    reset_count = player.reset_count
    start = time.monotonic()
    change = None
    controls = Controls()
    try:
        for t in range(34000):
            if relay.end is not None:
                break
            if t % 100 == 0 and time.monotonic() >= deadline:
                raise TimeoutError("Bounded Stair capability test expired")
            if diag and diag["onsets_ms"][case["id"]] == t:
                change = dict(tick=t, **_diagnostic(player, relay, diag["profile"]))
            relay.update_pilot(player, controls)
            if relay.end is not None:
                break
            player.step(controls)
            if t % 25 == 0:
                effective["diagnostic" if change else "baseline"].update(
                    relay.readback.effective_wheel_contacts(player.data)
                )
        if relay.end is None:
            relay.finish("step_limit")
        if player.reset_count != reset_count:
            raise ValueError("Stair matrix validation cannot reset between the levels")
        values = np.asarray(relay.frames)
        np.testing.assert_array_equal(values[:, 0], np.arange(len(values)))
        folder = root / owner / case["id"]
        folder.mkdir()
        trace = write_npz(
            folder / "trace.npz",
            dict(
                fields=np.asarray(FIELDS),
                values=values,
                qpos=np.asarray(relay.poses),
                adopted_target=np.asarray(relay.adopted_targets),
                requested_target=np.asarray(relay.decodes),
                c_fields=np.asarray(C_FIELDS),
                c_values=np.asarray(relay.firmware_samples).reshape(-1, len(C_FIELDS)),
                contact_fields=np.asarray(CONTACT_FIELDS),
                contacts=np.asarray(relay.contacts).reshape(-1, len(CONTACT_FIELDS)),
                terminal_post_contacts=np.asarray(relay.chassis_post).reshape(
                    -1, len(CONTACT_FIELDS) - 1
                ),
            ),
        )
        packets = write_json_new(folder / "packets.json", relay.packets)
        row = relay.result()
        row.update(
            owner=owner,
            simulation_s=round(time.monotonic() - start, 3),
            geometry=dict(
                edges_m=relay.readback.edges.tolist(),
                tops_m=relay.readback.tops.tolist(),
                weight_N=relay.readback.weight,
                integrated_forces="step solving interval [tick-1,tick], sampled with geometry at tick",
            ),
            solver=player.solver_readback,
            contact_baseline=meta,
            contact_diagnostic=change,
            effective_wheel_contact=effective,
            wheel_self_contact_samples=int(relay.readback.wheel_self_body_contacts),
            trace=ref(trace),
            packets=ref(packets),
        )
        write_json_new(folder / "result.json", row)
        return row
    finally:
        player.close()


def run(cfg, output):
    record = plan(cfg)
    root = Path(output or cfg["output"]).resolve()
    root.mkdir(parents=True)
    write_json_new(root / "protocol.json", {**cfg, "resolved": record})
    for owner in cfg["owners"]:
        (root / owner).mkdir()
    deadline = time.monotonic() + cfg.get("wall_s", 900)
    jobs = [(o, c) for c in cfg["cases"] for o in cfg["owners"]]
    rows = {}
    with ProcessPoolExecutor(
        max_workers=cfg.get("workers", 4), initializer=_init, initargs=(cfg,)
    ) as pool:
        run_ids = {
            pool.submit(_trial, root, o, c, deadline, cfg.get("contact_diagnostic")): (o, c["id"])
            for o, c in jobs
        }
        for f in as_completed(run_ids):
            o, cid = run_ids[f]
            row = rows[o, cid] = f.result()
            print(
                f"{o} {cid}: {row['terminal']}, {row['simulation_s']:.1f}s",
                file=sys.stderr,
                flush=True,
            )
    groups = {o: [rows[o, c["id"]] for c in cfg["cases"]] for o in cfg["owners"]}
    return write_results(root, record, groups)


def write_results(root, record, groups):
    summary = {
        k: flat_summary(rows)
        if record.get("flat_negative")
        else v2.summary(rows, two_step=record["overlay"] is not None)
        for k, rows in groups.items()
    }
    file = write_json_new(root / "results.json", dict(plan=record, groups=groups, summary=summary))
    return {
        **record,
        "writes": True,
        "starts_engine": True,
        "output": str(file),
        "summary": summary,
    }
