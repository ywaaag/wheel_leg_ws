"""Stair physical evidence adapter for the shared collect/label/fit/compare flow."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from native_stand.artifacts.io import file_sha256, read_json, write_json, write_npz
from native_stand.simulation.isaac import stair_replay

from .diagnostic_batch import immutable_json, plan_attempt, reference

VERSION = "stair_atomic_distill_v1"
PHASE_COLUMN = "stair_focus"


def replay_from_file(path, *, dry_run=False, stop_requested=None):
    plan_path = Path(path).resolve()
    protocol = read_json(plan_path)
    plant = stair_replay.validate(protocol)
    output = Path(protocol["output"])
    if dry_run:
        return dict(
            action="stair-isaac-replay-plan",
            partition=protocol["partition"],
            models=[m["name"] for m in protocol["models"]],
            source_release=plant["source"]["release"],
            episodes=len(protocol["models"]) * sum(len(g["counters"]) for g in protocol["groups"]),
            max_policy_steps=protocol["max_policy_steps"],
            wall_s=protocol["wall_s"],
            output=str(output),
            loads_model=False,
            writes=False,
        )
    if shutil.disk_usage(output.parent).free < protocol["minimum_free_bytes"]:
        raise ValueError("Insufficient disk reserve for Stair replay")
    output.mkdir()
    env = {
        **os.environ,
        "PYTHONPATH": plant["source"]["root"],
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": protocol["gpu_uuid"],
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    if len(protocol["models"]) == 1 and len(protocol["groups"]) == 1:
        _one_replay(plan_path, output, env, protocol["wall_s"], stop_requested)
        result = read_json(output / "result.json")
    else:
        result = _paired_replay(plan_path, output, protocol, env, stop_requested)
    if result["protocol_sha256"] != file_sha256(plan_path):
        raise ValueError("Stair replay result does not bind this exact protocol")
    return result


def _one_replay(path, output, env, wall_s, stop_requested, *, identity_file=None):
    from .owner import run_frozen_diagnostic

    run_frozen_diagnostic(
        stair_replay.__file__,
        "execute_frozen_replay",
        path,
        output,
        env=env,
        wall_s=wall_s,
        stop_requested=stop_requested,
        identity_file=identity_file,
    )
    result = read_json(output / "result.json")
    if result["protocol_sha256"] != file_sha256(path):
        raise ValueError("Stair child receipt does not bind this protocol")
    return result


def _paired_replay(path, output, protocol, env, stop_requested):
    """Each model/case batch starts at the same frozen simulator clock.

    The released sensor hash uses absolute ticks. A fresh plant is needed to
    pair the noise sequence as well as reset counters and DR parameters.
    """
    from native_stand.artifacts.io import tree_bytes

    started = time.monotonic()
    results, child_receipts, total = [], [], 0
    common, stopped = None, False
    for mi, model in enumerate(protocol["models"]):
        groups = []
        for gi, group in enumerate(protocol["groups"]):
            wall = protocol["wall_s"] - (time.monotonic() - started)
            if (
                wall < 30
                or (stop_requested is not None and stop_requested())
                or tree_bytes(output) >= protocol["max_output_bytes"] - 8 * 2**20
            ):
                stopped = True
                break
            child = output / f"model_{mi:02d}_group_{gi:02d}"
            document = child.with_suffix(".json")
            immutable_json(
                document, {**protocol, "models": [model], "groups": [group], "output": str(child)}
            )
            child.mkdir()
            try:
                row = _one_replay(
                    document,
                    child,
                    env,
                    wall,
                    stop_requested,
                    identity_file=path.with_suffix(".process.json"),
                )
            except BaseException:
                progress = read_json(child / "progress.json", {})
                if progress:
                    write_json(
                        output / "progress.json",
                        dict(
                            physics_steps=total + progress["physics_steps"],
                            child=str(document),
                        ),
                    )
                raise
            if common is None:
                common = {
                    k: row[k]
                    for k in (
                        "version",
                        "partition",
                        "task",
                        "source_release",
                        "execution_contract",
                        "frozen_motion",
                        "physics",
                        "gpu",
                        "deterministic_actor_mean",
                        "hardware",
                    )
                }
            total += row["physics_steps"]
            child_receipts.append(reference(child / "result.json"))
            write_json(
                output / "progress.json", dict(physics_steps=total, children=len(child_receipts))
            )
            if not row["all_cases_executed"]:
                stopped = True
                break
            groups.extend(row["results"][0]["groups"])
        results.append(
            dict(
                model=model,
                groups=groups,
                summary=stair_replay.summarize(
                    [episode for receipt in groups for episode in receipt["episodes"]]
                ),
            )
        )
        if stopped:
            break
    if common is None:
        common = dict(version=stair_replay.VERSION, partition=protocol["partition"], task="stair")
    if not stopped:
        for candidate in results[1:]:
            require_same_plant_rows(results[0], candidate)
    ranking = sorted(results, key=lambda row: stair_replay.score(row["summary"]), reverse=True)
    result = dict(
        **common,
        protocol_sha256=file_sha256(path),
        all_cases_executed=not stopped,
        physics_steps=total,
        results=results,
        ranking=[r["model"]["name"] for r in ranking],
        aligned_disturbance_clock=True,
        child_receipts=child_receipts,
    )
    immutable_json(output / "result.json", result)
    return result


def configuration(job):
    return job.assets.get("stair_distillation")


def validate(job):
    cfg = configuration(job)
    if cfg is None:
        return
    if cfg["version"] != VERSION or not 1 <= cfg["patience"] <= 4:
        raise ValueError("Explicit bounded Stair supervision contract required")
    design = read_json(stair_replay.bound(cfg["design"]))
    if any(
        design[k] != cfg[k]
        for k in (
            "version",
            "patience",
            "replay",
            "train_groups",
            "development_groups",
            "holdout_groups",
        )
    ):
        raise ValueError("Stair experiment differs from its frozen design")
    qual = read_json(stair_replay.bound(cfg["qualification"]))
    if qual.get("partition") != "qualification" or not qual["all_cases_executed"]:
        raise ValueError("Complete fixed-weight Stair Teacher qualification required")
    name = qual["ranking"][0]
    chosen = next(r for r in qual["results"] if r["model"]["name"] == name)
    teacher = job.supervision.teachers[0]
    if (
        teacher.name != name
        or teacher.sha256 != chosen["model"]["checkpoint"]["sha256"]
        or not chosen["summary"]["rolling_confirmed"]
    ):
        raise ValueError("Stair Teacher differs from the paired closed-loop ranking")
    origin = read_json(stair_replay.bound(cfg["envelope"]))
    if (
        origin["teacher_sha256"] != teacher.sha256
        or origin["dataset_sha256"] != job.supervision.dataset["sha256"]
        or origin["execution_contract"] != qual["execution_contract"]
    ):
        raise ValueError("Stair observation envelope differs from qualified training anchors")
    anchor_counters = set(origin["reset_counters"])
    qualification_counters = {ep["reset_counter"] for r in chosen["groups"] for ep in r["episodes"]}
    roles = []
    for name in ("train_groups", "development_groups", "holdout_groups"):
        sets = cfg[name]
        flattened = [
            c
            for g in (sets if name != "train_groups" else [g for block in sets for g in block])
            for c in g["counters"]
        ]
        if not flattened or len(flattened) != len(set(flattened)):
            raise ValueError("Stair reset counters must be unique per partition")
        roles.append(set(flattened))
    partitions = [anchor_counters, qualification_counters, *roles]
    if any(a & b for i, a in enumerate(partitions) for b in partitions[i + 1 :]):
        raise ValueError("Stair qualification, train, dev, and final seeds must be disjoint")
    if len(cfg["train_groups"]) != sum(p.operation == "collect" for p in job.supervision.phases):
        raise ValueError("Each Stair DAgger collection requires distinct bounded cases")
    bounds = replay_bounds(design)
    physical = iter(bounds)
    for phase in job.supervision.phases:
        if phase.operation in ("collect", "compare") and phase.steps != next(physical):
            raise ValueError("Stair phase physical allocation differs from its replay groups")
    plan = {
        **cfg["replay"],
        "partition": "development",
        "groups": cfg["development_groups"],
        "models": [
            dict(name=teacher.name, checkpoint=dict(path=teacher.path, sha256=teacher.sha256))
        ],
    }
    for groups in [*cfg["train_groups"], cfg["development_groups"], cfg["holdout_groups"]]:
        stair_replay.validate({**plan, "groups": groups})
    if (
        len(job.supervision.teachers) != 1
        or job.supervision.repetitions != 1
        or job.supervision.phases[-1].operation != "compare"
        or not job.supervision.phases[-1].final
        or not any(p.operation == "collect" for p in job.supervision.phases)
    ):
        raise ValueError("Stair workflow must finish with a separate frozen holdout")


def replay_bounds(design):
    """Worst-case actual 1 kHz row-steps for each physical phase."""
    tick_cap = design["replay"]["max_policy_steps"] * 10
    train = iter(design["train_groups"])
    for phase in design["phases"]:
        if phase["operation"] == "collect":
            yield tick_cap * sum(len(g["counters"]) for g in next(train))
        elif phase["operation"] == "compare":
            final = phase.get("final", False)
            key = "holdout_groups" if final else "development_groups"
            yield (2 if final else 3) * tick_cap * sum(len(g["counters"]) for g in design[key])


def evidence_dependencies(job):
    cfg = configuration(job)
    plant = cfg["replay"]["plant"]
    envelope = read_json(stair_replay.bound(cfg["envelope"]))
    frozen = read_json(stair_replay.bound(plant))
    return [
        cfg["qualification"],
        cfg["envelope"],
        cfg["design"],
        envelope["source"],
        plant,
        frozen["source"]["release"],
        frozen["config"]["assets"]["motion_controller"],
    ]


def _episodes(candidate):
    return [ep for group in candidate["groups"] for ep in group["episodes"]]


def _world_case(ep):
    return (ep["level"], ep["reset_counter"], ep["row"])


def require_same_plant_rows(teacher, student):
    import numpy as np

    for a, b in zip(teacher["groups"], student["groups"], strict=True):
        with (
            np.load(stair_replay.bound(a["trace"]), allow_pickle=False) as x,
            np.load(stair_replay.bound(b["trace"]), allow_pickle=False) as y,
        ):
            if (
                a["noise_clock_start_tick"] != b["noise_clock_start_tick"]
                or not np.array_equal(x["reset_counters"], y["reset_counters"])
                or not np.allclose(x["initial"], y["initial"], rtol=0, atol=2e-5)
                or not np.array_equal(x["perturbation"], y["perturbation"])
            ):
                raise ValueError(
                    "Stair fixed-weight comparison reset/perturbation readback differs"
                )


def paired(teacher, student):
    a = {_world_case(r): r for r in _episodes(teacher)}
    b = {_world_case(r): r for r in _episodes(student)}
    if set(a) != set(b) or not a:
        raise ValueError("Stair comparison has missing same-reset cases")
    source_gaps = [a[k] for k in a if not a[k]["rolling"]]
    retained = sum(a[k]["rolling"] and b[k]["rolling"] for k in a)
    developed = len(a) - len(source_gaps)
    metrics = student["summary"]
    score = (
        -metrics["safety_ended"] - (len(b) - metrics["terminal"]),
        retained,
        *stair_replay.score(metrics)[1:],
    )
    accepted = (
        not source_gaps
        and developed == retained
        and metrics["terminal"] == len(a)
        and metrics["safety_ended"] == 0
    )
    quick_source = teacher["summary"]["within_1s"]
    quick_student = student["summary"]["within_1s"]
    return dict(
        teacher_qualified=developed,
        retained=retained,
        source_gaps=source_gaps,
        episodes=len(a),
        score=list(score),
        limited_isaac_pass=accepted,
        confirm_within_1s=dict(
            teacher=quick_source,
            student=quick_student,
            source_gap=quick_source < len(a),
            all_cases_met=quick_student == len(a),
        ),
    )


def _materialize(candidate, directory, *, role=None, roles=None, envelope=None, anchors=False):
    import numpy as np

    chunks = []
    denied = 0
    for group in candidate["groups"]:
        with np.load(stair_replay.bound(group["trace"]), allow_pickle=False) as src:
            x, row = src["states"], src["row"]
            telemetry = src["telemetry"]
            counters = src["reset_counters"][row]
            ticks = src["pre_action_policy_tick"]
            accepted = np.ones(len(x), dtype=bool)
            if anchors:
                # Qualified behavior provides coverage; a nonrolling episode
                # is preserved in the probe but cannot become a Teacher anchor.
                accepted &= np.array([ep["rolling"] for ep in group["episodes"]])[row]
            if envelope:
                accepted &= (x >= envelope["lower"]).all(-1) & (x <= envelope["upper"]).all(-1)
            denied += int((~accepted).sum())
            if not len(x):
                continue
            state_phase = np.select(
                (
                    telemetry[:, 2] > 0,
                    telemetry[:, 7] > 0,
                    telemetry[:, 6] > 0,
                    telemetry[:, 5] > 0,
                ),
                (4, 3, 2, 1),
                default=0,
            ).astype(np.int64)
            partitions = [role] * len(row) if role else [roles[int(k)] for k in counters]
            # Synthetic reset counter names are identities for real, disjoint
            # seed allocations, not additional observations to the Actor.
            key = [
                f"stair-isaac-v5:{group['level']}:{int(i)}:{int(j)}"
                for i, j in zip(counters, row, strict=True)
            ]
            chunks.append(
                dict(
                    states=x,
                    episodes=counters,
                    roles=np.asarray(partitions),
                    physical_episode_keys=np.asarray(key),
                    sample_ids=np.asarray(
                        [f"{k}:{int(t)}" for k, t in zip(key, ticks, strict=True)]
                    ),
                    control_owner=np.full(len(row), 2, dtype=np.int64),
                    transition_valid=accepted,
                    condition_stair_focus=state_phase,
                )
            )
    if not chunks:
        return None, denied
    arrays = {key: np.concatenate([v[key] for v in chunks]) for key in chunks[0]}
    ref = reference(write_npz(directory / "observations.npz", arrays))
    return ref, denied


def make_anchor_dataset(qualification, anchor_result, roles, out):
    """Bind only successfully rolling Teacher episodes; dev and final seeds stay separate."""
    import numpy as np

    qual = read_json(stair_replay.bound(qualification))
    result = read_json(stair_replay.bound(anchor_result))
    teacher = result["results"][0]
    if (
        result["partition"] != "train"
        or len(result["results"]) != 1
        or result["execution_contract"] != qual["execution_contract"]
        or teacher["model"]["name"] != qual["ranking"][0]
        or not result["all_cases_executed"]
    ):
        raise ValueError("Stair anchor source does not bind the qualified Teacher and plant")
    out = Path(out)
    out.mkdir()
    collection, denied = _materialize(teacher, out, roles=roles, anchors=True)
    if collection is None:
        raise ValueError("No genuine Stair-owned observations for Teacher anchors")
    with np.load(collection["path"], allow_pickle=False) as raw:
        train = raw["transition_valid"] & (raw["roles"] == "train")
        x = raw["states"][train]
        counts = {
            role: int((raw["transition_valid"] & (raw["roles"] == role)).sum())
            for role in ("train", "development", "holdout")
        }
    if not all(counts.values()):
        raise ValueError("Teacher source gap in a disjoint BC data partition")
    lower, upper = x.min(0), x.max(0)
    pad = 0.05 * (upper - lower)
    pad[22:] = 0  # The frozen MCU task vector must match exactly.
    envelope = immutable_json(
        out / "envelope.json",
        dict(
            teacher_sha256=teacher["model"]["checkpoint"]["sha256"],
            dataset_sha256=collection["sha256"],
            execution_contract=result["execution_contract"],
            reset_counters=list(roles),
            lower=(lower - pad).tolist(),
            upper=(upper + pad).tolist(),
            role_rows=counts,
            rejected_anchor_rows=denied,
            source=anchor_result,
        ),
    )
    return collection, envelope


def _run(job, folder, partition, groups, candidates, stop_requested, account):
    cfg = configuration(job)
    proto = {**cfg["replay"], "partition": partition, "groups": groups, "models": candidates}
    path, result = plan_attempt(folder, "isaac", proto, account=account)
    if result is None:
        try:
            result = replay_from_file(path, stop_requested=stop_requested)
        except BaseException:
            progress = read_json(path.with_suffix("") / "progress.json") or {}
            if progress:
                account(str(path.resolve()), progress["physics_steps"])
            raise
        account(str(path.resolve()), result["physics_steps"])
    return result if result["all_cases_executed"] else None


def collect(job, source, folder, cursor, stop_requested, account):
    cfg = configuration(job)
    block = sum(p.operation == "collect" for p in job.supervision.phases[:cursor])
    result = _run(
        job,
        folder,
        "train",
        cfg["train_groups"][block],
        [dict(name="student", checkpoint=source)],
        stop_requested,
        account,
    )
    if result is None:
        return None
    envelope = read_json(stair_replay.bound(cfg["envelope"]))
    collection, denied = _materialize(result["results"][0], folder, role="train", envelope=envelope)
    from collections import Counter

    import numpy as np

    focus = Counter()
    if collection:
        with np.load(collection["path"], allow_pickle=False) as data:
            focus.update(str(k) for k in data["condition_stair_focus"][data["transition_valid"]])
    write_json(
        folder / "coverage.json",
        dict(
            unknown_rows=denied,
            admitted_rows=sum(focus.values()),
            admitted_by_focus=dict(focus),
            collection=collection,
            behavior=result["results"][0]["summary"],
            plant=result["execution_contract"],
        ),
    )
    # A physically failed candidate can lose ownership before any controllable
    # frame. Preserve the result and continue from existing qualified anchors.
    return collection or {**job.supervision.dataset, "complete": True}


def _register_evaluation(root, folder, receipt, assessment, *, final):
    from native_stand.artifacts import evaluation

    evidence = assessment["evidence"]
    candidate = assessment["chosen"]["model"]["checkpoint"]
    selected = next(r for r in evidence["results"] if r["model"] == assessment["chosen"]["model"])
    kind = "final" if final else "best"
    record = evaluation.build_result(
        kind=kind,
        model=dict(checkpoint=candidate["path"], sha256=candidate["sha256"]),
        protocol=dict(
            version=stair_replay.VERSION,
            scope=evidence["partition"],
            plant=evidence["execution_contract"],
            comparison=receipt,
        ),
        conditions=[
            dict(
                condition=f"Stair_20cm_level_{r['level']}", per_env=r["episodes"], trace=r["trace"]
            )
            for r in selected["groups"]
        ],
    )
    record["capability_accepted"] = final and assessment["capability"] == "ACCEPTED_LIMITED_ISAAC"
    path = root.parent / "evaluations" / f"stair_{folder.name}.json"
    immutable_json(path, record)
    evaluation.register(root.parent / "evaluations", kind=kind, path=path, result=record)


def compare(job, folder, root, state, final, stop_requested, account):
    cfg = configuration(job)
    teacher = job.supervision.teachers[0]
    candidates = [dict(name="teacher", checkpoint=dict(path=teacher.path, sha256=teacher.sha256))]
    if final:
        incumbent = state["closed_loop_candidate"]
        frozen = immutable_json(
            root / "candidate_freeze.json",
            dict(
                actor=incumbent,
                best_closed_loop=state["best_closed_loop"],
                reason=state.get("stair_finalize", "BLOCK_LIMIT"),
                teacher=candidates[0]["checkpoint"],
                development=state["stair_development"],
            ),
        )
        candidates.append(dict(name="student_frozen", checkpoint=incumbent))
    else:
        candidates.append(dict(name="student_offline_best", checkpoint=state["selected"]))
        # Keep the complete latest learner separate; same-round offline best
        # is already the same weights and need not consume another Isaac rollout.
        import torch

        full = torch.load(state["latest"]["path"], map_location="cpu", weights_only=False)
        if full["best"]["round"] != full["round"]:
            candidates.append(dict(name="student_latest", checkpoint=state["latest"]))
    cached = state.get("stair_development_teacher") if not final else None
    result = _run(
        job,
        folder,
        "holdout" if final else "development",
        cfg["holdout_groups" if final else "development_groups"],
        candidates[1:] if cached else candidates,
        stop_requested,
        account,
    )
    if result is None:
        return False
    if cached:
        prior = read_json(stair_replay.bound(cached))
        if (
            prior["execution_contract"] != result["execution_contract"]
            or prior["source_release"] != result["source_release"]
        ):
            raise ValueError("Cached Stair Teacher does not bind this development plant")
        ref_teacher, learners = prior["results"][0], result["results"]
        for learner in learners:
            require_same_plant_rows(ref_teacher, learner)
    else:
        ref_teacher, *learners = result["results"]
    rows = [
        dict(model=m["model"], metrics=m["summary"], paired=paired(ref_teacher, m))
        for m in learners
    ]
    best = max(rows, key=lambda m: m["paired"]["score"])
    record = dict(
        partition=result["partition"],
        teacher=ref_teacher,
        candidates=rows,
        chosen=best,
        evidence=result,
    )
    if final:
        record["candidate_freeze"] = frozen
        record["capability"] = (
            "ACCEPTED_LIMITED_ISAAC"
            if best["paired"]["limited_isaac_pass"]
            else "SOURCE_GAP"
            if best["paired"]["source_gaps"]
            else "NOT_ACCEPTED"
        )
        state["stair_final"] = immutable_json(root / "independent_final.json", record)
        _register_evaluation(root, folder, state["stair_final"], record, final=True)
    else:
        if not cached:
            state["stair_development_teacher"] = immutable_json(
                folder / "teacher_reference.json", result
            )
        result_ref = immutable_json(folder / "closed_loop.json", record)
        score = best["paired"]["score"]
        if "best_closed_loop" not in state or score > state["best_closed_loop"]:
            _register_evaluation(root, folder, result_ref, record, final=False)
            state.update(
                best_closed_loop=score,
                closed_loop_candidate=best["model"]["checkpoint"],
                no_improvement=0,
                stair_development=result_ref,
            )
        else:
            state["no_improvement"] += 1
        if best["paired"]["limited_isaac_pass"] and len(state["collections"]) > 1:
            state["stair_finalize"] = "DEVELOPMENT_PASS"
        elif state["no_improvement"] >= cfg["patience"]:
            state["stair_finalize"] = "PLATEAU_REVIEW"
            coverage = [read_json(p) for p in sorted(root.glob("phase_*_collect/coverage.json"))]
            unknown = sum(c["unknown_rows"] for c in coverage)
            admitted = sum(c["admitted_rows"] for c in coverage)
            immutable_json(
                root / "plateau_review.json",
                dict(
                    development=result_ref,
                    source_gap=bool(best["paired"]["source_gaps"]),
                    best=state["closed_loop_candidate"],
                    data_coverage=dict(
                        admitted=admitted,
                        unknown=unknown,
                        unknown_fraction=unknown / max(1, admitted + unknown),
                        blocks=coverage,
                    ),
                    capacity="UNRESOLVED; needs a same-data wider Actor comparison",
                ),
            )
    return True
