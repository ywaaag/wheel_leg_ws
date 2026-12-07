"""Identified v9 predecessor and the matched zero-update Motion gate."""

from pathlib import Path

import numpy as np

from native_stand.artifacts.io import file_sha256, json_digest, read_json
from native_stand.artifacts.runtime_paths import RuntimePaths
from native_stand.tasks.jump import relay

MODELS = {
    "d23d1814": (
        "d23d18142723215935820acbaae0cc12ac55a34aaf0ca306e424b795de33620a",
        [256, 128, 64],
    ),
    "u2900": (
        "b030b6c79641aa5b210cb4d31b44be538a151a8dd83ea0bb5d0b61bc1bbd5232",
        [2048, 1024, 512],
    ),
}
MINIMUM = dict(no_hard_fault=160, caught=145, caught_2mps=26, caught_30ms=35)
SCENE = dict(
    solver="TGS",
    position_iterations=128,
    velocity_iterations=8,
    ground="native_plane_v1",
    hard_knee_stops=True,
    physics_ms=1,
    jump_ms=850,
    catch_ms=1200,
)


def identified(ref):
    if file_sha256(ref["path"]) != ref["sha256"]:
        raise ValueError("Jump v9 evidence SHA differs: " + ref["path"])
    return ref["path"]


def validate_motion(job, refs, gate, export, geometry, *, gate_seed_sha256=None):
    evidence = read_json(refs["motion_gate_evidence"]["path"])
    if (
        evidence.get("version") != "jump_v9_motion_isaac_160_v1"
        or evidence.get("status") != "ZERO_PPO_MATCHED_160"
        or evidence.get("PPO_updates") != 0
        or evidence.get("optimizer_steps") != 0
        or evidence.get("settings") != SCENE
        or evidence.get("thresholds") != MINIMUM
        or set(evidence.get("models", {})) != MODELS.keys()
        or evidence.get("cpu_inference_max_abs_error") != 0.0
        or evidence.get("motion_actor") != refs["motion_actor"]
        or evidence.get("motion_export") != refs["motion_export"]
        or gate.get("version") != "jump_relay_motion_field_gate_v3"
        or gate.get("paired_evidence_sha256") != refs["motion_gate_evidence"]["sha256"]
        or gate.get("hardware_verified") is not False
        or export["execution"]["control"] != job.as_run_record()["control"]
        or (len(geometry["bodies"]), len(geometry["collision_shapes"])) != (39, 40)
    ):
        raise ValueError("Jump v9 Motion identity or paired physical configuration differs")
    candidates = {}
    rows = None
    for name, (sha, _) in MODELS.items():
        rec = evidence["models"][name]
        result = read_json(identified(rec["result"]))
        if (
            result.get("count") != 160
            or result.get("PPO_updates") != 0
            or result.get("optimizer_steps") != 0
            or result.get("catch_ms") != SCENE["catch_ms"]
            or result.get("physics_ticks_per_env") != 3850
            or result.get("per_env") != rec["per_environment"]
            or result.get("loaded_jump", {}).get("sha256")
            != (gate_seed_sha256 or job.initialization.sha256)
            or result.get("loaded_motion") != rec["tested_motion"]
            or rec["tested_motion"]["sha256"] != sha
        ):
            raise ValueError("Jump v9 needs the actual matched zero-PPO Motion gate")
        same_rows = result["requested_rows"]
        if rows is not None and rows != same_rows:
            raise ValueError("Jump v9 Motion comparison did not use the same 160 cases")
        rows = same_rows
        speeds = np.array([row["speed"] for row in rows])
        ages = np.array([row["age"] for row in rows])
        fastest, oldest = speeds == 2, ages == 30
        with np.load(identified(rec["per_environment"]), allow_pickle=False) as data:
            caught, fault, tick = (
                data[k] for k in ("caught", "plant_fault", "first_plant_fault_tick")
            )
            if (
                any(a.shape != (160,) for a in (caught, fault, tick, ages))
                or caught.dtype != np.bool_
                or fault.dtype != np.bool_
                or not np.array_equal(data["effective_actor_age_at_end"], ages)
                or fastest.sum() != 32
                or oldest.sum() != 40
            ):
                raise ValueError("Jump v9 Motion gate rows or age readback differ")
            actual = dict(
                no_hard_fault=int((~fault & (tick == 0)).sum()),
                caught=int(caught.sum()),
                caught_2mps=int(caught[fastest].sum()),
                caught_30ms=int(caught[oldest].sum()),
            )
        if rec.get("count") != 160 or any(rec.get(k) != v for k, v in actual.items()):
            raise ValueError("Jump v9 Motion gate receipt differs from the measured counts")
        candidates[name] = all(actual[k] >= v for k, v in MINIMUM.items())
    selected = "d23d1814" if candidates["d23d1814"] else "u2900"
    tested_sha, dims = MODELS[selected]
    # The fallback was tested on its exported Actor; the small candidate was
    # tested on the source of its numerically identical inference export.
    same_weights = (
        export["source"]["sha256"] == tested_sha
        if selected == "d23d1814"
        else refs["motion_actor"]["sha256"] == tested_sha
    )
    if (
        not candidates[selected]
        or gate.get("source_model") != selected
        or evidence.get("chosen_model") != selected
        or gate.get("tested_checkpoint_sha256") != tested_sha
        or gate.get("source_checkpoint_sha256") != export["source"]["sha256"]
        or export["inference_spec"]["hidden_dims"] != dims
        or not same_weights
    ):
        raise ValueError("Jump v9 Motion selection differs from the authorized ordered gate")


def validate_seed(job, grant, source, binding_for):
    from native_stand.artifacts.checkpoint import load_source
    from native_stand.experiments.config import job_from_record

    prior = grant["prior_allocation"]
    paths = RuntimePaths.from_assets({"path_mapping": prior["path_mapping"]})
    before, state = (read_json(identified(prior[k])) for k in ("run", "state"))
    previous = job_from_record(before["config"])
    p = source.payload
    last = state.get("latest_model") or {}
    latest_path = Path(identified(prior["checkpoint"])).resolve()
    run = Path(prior["run"]["path"]).resolve().parent
    last_payload = load_source(latest_path).payload
    logical = before["logical_run_id"]
    original = Path(last["checkpoint"]).parent.parent
    physics = (
        "asset",
        "description",
        "spring_geometry",
        "mechanics",
        "V4",
        "execution_manifest",
        "execution_jump_response",
    )
    if (
        state["status"] != "STOPPED_BOUNDED"
        or state.get("failure") is not None
        or state["run_id"] != before["run_id"]
        or state["run_id"] != prior["run_id"]
        or state["updates_used"] != last.get("update")
        or p.get("update") != 1100
        or not 1100
        <= last["update"]
        == last_payload["counters"]["updates"]
        == last_payload["update"]
        or last.get("sha256") != prior["checkpoint"]["sha256"]
        or Path(paths.resolve(last["checkpoint"])).resolve() != latest_path
        or latest_path != run / "checkpoints" / f"model_update_{last['update']}.pt"
        or Path(prior["state"]["path"]).resolve() != run / "state.json"
        or Path(prior["budget"]["path"]).resolve() != run / "budget.json"
        or Path(paths.resolve(original / "checkpoints/model_update_1100.pt")).resolve()
        != source.path
        or previous.curriculum.version != relay.WHOLE_COURSE
        or previous.reward.version != relay.WHOLE_REWARD
        or job.assets["jump_relay"]["jump_ms"] != previous.assets["jump_relay"]["jump_ms"]
        or any(
            x.get("logical_run_id") != logical
            or x.get("source_identity") != before["source"]
            or Path(x.get("run_identity", "")) != original
            or x.get("output_contract") != relay.contract(previous)
            or x.get("relay_binding") != binding_for(previous)
            for x in (p, last_payload)
        )
        or any(
            previous.assets["jump_bindings"][key]["sha256"]
            != job.assets["jump_bindings"][key]["sha256"]
            for key in physics
        )
    ):
        raise ValueError(
            "Jump v9 seed or paid stopped predecessor differs from the frozen v8 lineage"
        )


def validate_hardening_source(job, grant, source, binding_for):
    """Verify the paid v9 B learner before the explicitly different C recipe."""
    from native_stand.artifacts.handoff import validate_resume_identity
    from native_stand.experiments.config import job_from_record
    from native_stand.tasks.jump.relay_robust import RobustCourse

    prior = grant["prior_allocation"]
    before, terminal = (read_json(identified(prior[k])) for k in ("run", "state"))
    budget = read_json(identified(prior["budget"]))
    run = Path(prior["run"]["path"]).resolve().parent
    recorded = before["config"]
    previous = job_from_record(recorded)
    current = job.as_run_record()
    p = source.payload
    latest = terminal.get("latest_model") or {}
    runtime = p.get("runtime_state", {})
    course = RobustCourse()
    course.restore(runtime["course"])
    stable_keys = ("model", "observation", "action", "control", "ppo")
    prior_keys = (*stable_keys, "reward", "curriculum")
    old_assets, new_assets = previous.assets, job.assets
    preserve_assets = (
        "jump_bindings",
        "jump_ground",
        "jump_mechanical_stops",
        "jump_relay_fast_tick",
    )
    old_contract, new_contract = relay.contract(previous), relay.contract(job)
    expected = {
        **old_contract,
        "schedule": {
            **old_contract["schedule"],
            "training_approach_ms": [2000, 2200],
        },
    }
    init = dict(path=str(job.initialization.checkpoint), sha256=job.initialization.sha256)
    validate_resume_identity(source, run)
    if (
        before["run_id"] != terminal["run_id"]
        or terminal["run_id"] != prior["run_id"]
        or terminal["status"] != "COMPLETED"
        or terminal.get("failure") is not None
        or p.get("stage") != "formal"
        or p.get("update") != 500
        or latest.get("update") != 500
        or terminal["updates_used"] != budget["used"]["formal"]
        or budget["used"]["formal"] != 500
        or p["counters"]["updates"] != 500
        or any(a["status"] == "RUNNING" for a in budget["attempts"].values())
        or prior["checkpoint"] != init
        or init != grant["full_initialization"]
        or source.sha256 != latest["sha256"]
        or source.sha256 != init["sha256"]
        or source.path != Path(latest["checkpoint"]).resolve()
        or source.path != run / "checkpoints/model_update_500.pt"
        or Path(prior["state"]["path"]).resolve() != run / "state.json"
        or Path(prior["budget"]["path"]).resolve() != run / "budget.json"
        or grant["source_allocation"] != old_assets["relay_authorization"]
        or grant["qualification_seed_sha256"] != previous.initialization.sha256
        or previous.reward.version != relay.ROBUST_REWARD
        or previous.curriculum.version != relay.ROBUST_COURSE
        or course.level != 1
        or runtime.get("version") != relay.EXECUTION
        or runtime.get("physical_restore") is not False
        or not runtime.get("nominal_rng")
        or p["output_contract"] != old_contract
        or new_contract != expected
        or p["action_version"] != previous.action.version
        or p["critic_privileged_version"] != previous.model.critic_privileged_version
        or p.get("source_identity") != before["source"]
        or p["relay_binding"] != binding_for(previous)
        or p["config_contract_sha256"] != json_digest({k: recorded[k] for k in prior_keys})
        or any(current[k] != recorded[k] for k in stable_keys)
        or any(new_assets.get(k) != old_assets.get(k) for k in preserve_assets)
        or any(
            current["runtime"][k] != recorded["runtime"][k]
            for k in ("envs", "steps_per_env", "device", "seed")
        )
        or p.get("warmup_updates_done") != job.ppo.critic_warmup_updates
        or not p.get("actor_update_enabled")
        or not p.get("training_rng")
        or len(p["optimizer"]["param_groups"]) != 2
        or not p["optimizer"]["state"]
    ):
        raise ValueError("Jump v9 targeted C continuation differs from the complete paid u500")
