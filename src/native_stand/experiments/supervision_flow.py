"""Ordered supervision phases inside the existing worker; BC math stays in loop.py."""

from pathlib import Path

from native_stand.artifacts.checkpoint import load_actor_source
from native_stand.artifacts.io import file_sha256, read_json, write_json, write_npz
from native_stand.learning.distillation.loop import load_dataset, run_distillation
from native_stand.learning.distillation.routing import ActionLabels, Teacher, label
from native_stand.learning.inference import InferenceSpec, load_model

from .supervision import precomputed_validator, semantic_identity


def execute(
    job,
    directory,
    *,
    stop_requested,
    on_round_complete,
    on_round_saved,
    on_physical_steps=None,
    account_physics=None,
    collector=None,
    index=None,
    logical_run_id=None,
    round_base=0,
):
    import json

    import numpy as np
    import torch

    from native_stand.artifacts.deployment import export_package
    from native_stand.artifacts.runtime_paths import RuntimePaths, execution_job
    from native_stand.learning.distillation.splits import EpisodeSplit

    paths = RuntimePaths.from_assets(job.assets)
    job = execution_job(job)
    recipe = job.supervision
    stair = None
    if job.assets.get("stair_distillation"):
        from . import stair_supervision as stair

        if account_physics is None:
            raise ValueError("Stair supervision requires durable physical accounting")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    state_file = root / "supervision_state.json"
    state = paths.view(read_json(state_file)) or dict(
        version="supervision_flow_v2",
        logical_run_id=logical_run_id or __import__("uuid").uuid4().hex,
        identity=semantic_identity(recipe),
        phase_cursor=0,
        committed=[],
        rounds=round_base,
        latest=None,
        dataset=recipe.dataset,
        collections=[recipe.dataset],
    )
    if logical_run_id is not None and state.get("logical_run_id") != logical_run_id:
        raise ValueError("Supervision logical run identity differs")
    if state.get("version") != "supervision_flow_v2":
        raise ValueError("Old supervision state needs an explicit collection/split import")
    if state["identity"] != semantic_identity(recipe):
        raise ValueError("Teacher/data/routing/label semantics changed on resume")
    if state.get("review_required"):
        return state, False
    state.setdefault("collections", [recipe.dataset])
    if job.assets.get("recovery_mujoco"):
        from native_stand.simulation.recovery_mujoco import prepare_resources

        prepare_resources(job)
    teachers = [
        Teacher(
            t.name,
            load_model(t.path, InferenceSpec.from_record(t.inference), sha256=t.sha256),
            ActionLabels(**t.labels),
            t.priority,
            t.conditions or {},
            t.qualified,
            observation_domain=t.observation_domain,
            observation_adapter=t.observation_adapter,
            action_adapter=t.action_adapter,
        )
        for t in recipe.teachers
    ]
    for teacher in teachers:
        teacher.model.actor.to(job.runtime.device)
    dependencies = [dict(path=t.path, sha256=t.sha256) for t in recipe.teachers]
    dependencies += [
        dict(recipe.dataset),
        *recipe.rehearsal,
        *recipe.dataset.get("label_sources", ()),
    ]
    if recipe.initial_student:
        dependencies.append(recipe.initial_student)
    if recipe.dataset.get("kind") == "episode_dataset_view_v1":
        dependencies.extend(read_json(recipe.dataset["path"])["sources"])
    if stair is not None:
        dependencies.extend(stair.evidence_dependencies(job))
    if index:
        from native_stand.artifacts.model_refs import ModelReference

        references = []
        for ref in dependencies:
            if file_sha256(ref["path"]) != ref["sha256"]:
                raise ValueError("Supervision dependency SHA differs")
            references.append(
                ModelReference(
                    ref["sha256"],
                    ref["path"],
                    ("distillation",),
                    run=root.parent.name if stair is not None else str(root),
                )
            )
        index.register_many(references)
    environment = None
    phases = list(recipe.phases) * recipe.repetitions
    try:
        for cursor in range(state["phase_cursor"], len(phases)):
            if stop_requested():
                return state, False
            phase = phases[cursor]
            if stair is not None and state.get("stair_finalize") and not phase.final:
                state["phase_cursor"] = cursor + 1
                write_json(state_file, state)
                continue
            folder = root / f"phase_{cursor:03d}_{phase.operation}"
            folder.mkdir(exist_ok=True)
            if phase.operation == "collect" and stair is not None:
                ref = stair.collect(
                    job,
                    state["closed_loop_candidate"],
                    folder,
                    cursor,
                    stop_requested,
                    account_physics,
                )
                if ref is None:
                    return state, False
                state["dataset"] = ref
                state["collections"].append(ref)
                if index:
                    index.register(
                        ModelReference(
                            ref["sha256"],
                            ref["path"],
                            ("distillation",),
                            run=root.parent.name,
                            kind="collection_chunk",
                        )
                    )
            elif phase.operation == "collect":
                if collector is None:
                    from native_stand.simulation.collection import collect

                    collector = collect
                # Roll out the published incumbent; latest remains the full Adam/RNG continuation.
                source = (
                    state.get("closed_loop_candidate")
                    or state.get("selected")
                    or state.get("latest")
                    or recipe.initial_student
                )
                behavior_spec = recipe.student
                if phase.policy != "student":
                    behavior = next(t for t in recipe.teachers if t.name == phase.policy)
                    source = dict(path=behavior.path, sha256=behavior.sha256)
                    behavior_spec = behavior.inference
                if source is None:
                    raise ValueError("Student collection requires explicit incumbent")
                options = {}
                if collector.__module__ == "native_stand.simulation.collection":
                    options = dict(
                        stop_requested=stop_requested,
                        required_conditions=tuple(
                            set().union(*(t.required_conditions() for t in teachers))
                        ),
                    )
                if collector.__module__ == "native_stand.simulation.collection" and (
                    job.backend == "isaac_recovery" or job.assets.get("recovery_mujoco")
                ):
                    if environment is None:
                        from native_stand.simulation.collection import make_environment

                        environment = make_environment(job)
                    else:
                        reset = getattr(environment, "reset_collection", None)
                        if reset is None:
                            raise ValueError("Backend lacks explicit fresh collection reset")
                        reset()
                    options["environment"] = environment
                ref = collector(
                    job, source, behavior_spec, phase.steps, folder, on_physical_steps, **options
                )
                state["dataset"] = ref
                if not ref.get("complete", True):
                    write_json(state_file, state)
                    if index:
                        from native_stand.artifacts.dataset import expand_sources
                        from native_stand.artifacts.model_refs import ModelReference

                        for chunk in expand_sources(ref, paths=paths):
                            index.register(
                                ModelReference(
                                    chunk["sha256"],
                                    chunk["path"],
                                    ("distillation",),
                                    run=str(root),
                                    kind="collection_chunk",
                                )
                            )
                    return state, False
                state["collections"].append(ref)
            elif phase.operation == "label":
                from native_stand.artifacts.dataset import (
                    expand_sources,
                    read_source,
                    rehearsal_sources,
                    unique_sources,
                )

                sources = []
                for ref in state["collections"]:
                    if ref.get("kind") == "legacy_episode_index_v1":
                        from native_stand.artifacts.dataset import import_episode_index

                        sources.extend(
                            import_episode_index(
                                ref["path"], folder / "imported_view.json", paths=paths
                            )["sources"]
                        )
                    else:
                        sources.extend(expand_sources(ref, paths=paths))
                for ref in recipe.rehearsal:
                    sources.extend(rehearsal_sources(ref, paths=paths))
                sources = unique_sources(sources)
                chunks = [read_source(r) for r in sources]
                # Sources may carry different extra telemetry. Only the conditions
                # actually used by this Teacher set must exist in every source;
                # missing routing evidence is still rejected, never filled with 0.
                names = set().union(*(teacher.required_conditions() for teacher in teachers))
                if recipe.objective:
                    names.add(stair.PHASE_COLUMN if stair is not None else "recovery_phase")
                autonomous_stair = recipe.student["kind"] == "stair_autonomous_physical"
                if autonomous_stair:
                    from native_stand.tasks.stair import autonomous_supervision

                    names.update(autonomous_supervision.ADMISSION_CONDITIONS)
                if any(not names <= chunk["conditions"].keys() for chunk in chunks):
                    raise ValueError("Rehearsal routing conditions are incomplete")
                from native_stand.artifacts.dataset import physical_keys, sample_keys

                # Deduplicate actual samples, including aliases reached through views.
                seen = set()
                for ref, chunk in zip(sources, chunks, strict=True):
                    ids = sample_keys(ref, chunk)
                    mask = np.array(
                        [key not in seen and not seen.add(key) for key in ids], dtype=bool
                    )
                    for key in (
                        "states",
                        "episodes",
                        "physical_episode_keys",
                        "roles",
                        "sample_ids",
                        "control_owner",
                        "behavior_valid",
                    ):
                        if chunk.get(key) is not None:
                            chunk[key] = chunk[key][mask]
                    chunk["conditions"] = {k: v[mask] for k, v in chunk["conditions"].items()}
                # Same physical episode keeps the same global key across Teachers.
                episode_keys = []
                for r, chunk in zip(sources, chunks, strict=True):
                    episode_keys.extend(physical_keys(r, chunk))
                key_ids = {key: i for i, key in enumerate(sorted(set(episode_keys)))}
                data = dict(
                    states=np.concatenate([c["states"] for c in chunks]),
                    episodes=np.array([key_ids[k] for k in episode_keys]),
                )
                conditions = {
                    key: np.concatenate([c["conditions"][key] for c in chunks]) for key in names
                }
                if recipe.student["kind"] == "stair_recovery_physical":
                    from native_stand.tasks.stair.bridge_supervision import phase_columns

                    phase_columns(data["states"], conditions["recovery_phase"])
                elif autonomous_stair:
                    autonomous_supervision.phase_columns(
                        data["states"], conditions["recovery_phase"]
                    )
                behavior_valid = np.concatenate(
                    [
                        c["behavior_valid"]
                        if c.get("behavior_valid") is not None
                        else np.ones(len(c["states"]), dtype=bool)
                        for c in chunks
                    ]
                )
                if autonomous_stair:
                    autonomous_supervision.require_late_admission(behavior_valid, conditions)
                labels, owner, valid = label(
                    teachers,
                    torch.as_tensor(data["states"], device=job.runtime.device),
                    conditions,
                    ActionLabels(**recipe.student_labels),
                    student_kind=recipe.student["kind"],
                    row_valid=behavior_valid,
                )
                from native_stand.artifacts.dataset import create_view

                normalized = [
                    {**r, "collection_id": r.get("collection_id", r["sha256"])} for r in sources
                ]
                if any(r.get("role") == "holdout" for r in recipe.rehearsal):
                    raise ValueError("Final holdout cannot be rehearsal")
                if (
                    state.get("aggregate")
                    and file_sha256(state["aggregate"]["path"]) != state["aggregate"]["sha256"]
                ):
                    raise ValueError("Accumulated split/view identity differs")
                previous = (
                    paths.view(read_json(state["aggregate"]["path"]))
                    if state.get("aggregate")
                    else None
                )
                view = create_view(
                    folder / "view.json",
                    normalized,
                    previous=previous,
                    seed=job.runtime.seed,
                    fractions=(
                        1 - recipe.validation_fraction - recipe.holdout_fraction,
                        recipe.validation_fraction,
                        recipe.holdout_fraction,
                    ),
                )
                state["aggregate"] = dict(
                    path=str((folder / "view.json").resolve()),
                    sha256=file_sha256(folder / "view.json"),
                    kind="episode_dataset_view_v1",
                )
                roles = np.array([view["episode_roles"][key] for key in episode_keys])
                teacher_records = [
                    dict(
                        name=t.name,
                        sha256=t.model.source.sha256,
                        input_contract=t.model.spec.input_contract,
                        output_contract=t.model.spec.output_contract,
                        label_transform=recipe.teachers[i].labels,
                        observation_domain=recipe.teachers[i].observation_domain,
                        observation_adapter=recipe.teachers[i].observation_adapter,
                        action_adapter=recipe.teachers[i].action_adapter,
                    )
                    for i, t in enumerate(teachers)
                ]
                provenance = dict(
                    teachers=teacher_records,
                    actual_owner_column="teacher_owner",
                    label_space=recipe.student_labels,
                    input_version=job.model.interface,
                    action_version=job.action.version,
                    action_units="policy_output",
                    action_dim=job.action.dim,
                    teacher_set=state["identity"],
                )
                sampling = {}
                if any("training_weight" in r for r in sources):
                    from collections import Counter

                    if recipe.objective is not None:
                        raise ValueError("Episode mass cannot override Recovery phase sampling")
                    mass = {}
                    for ref, chunk in zip(sources, chunks, strict=True):
                        weight = ref.get("training_weight", 1.0)
                        if not np.isfinite(weight) or weight <= 0:
                            raise ValueError("Positive finite episode training_weight required")
                        for key in set(physical_keys(ref, chunk)):
                            if mass.setdefault(key, weight) != weight:
                                raise ValueError(
                                    "Conflicting sampling mass for the same physical episode"
                                )
                    counts = Counter(
                        key
                        for key, known in zip(episode_keys, valid.cpu().numpy(), strict=True)
                        if known
                    )
                    sampling["sampling_weight"] = np.array(
                        [mass[key] / max(1, counts[key]) for key in episode_keys]
                    )
                    provenance["sampling"] = "episode_mass_v1"
                local_response = {}
                sensitivity = (recipe.loss or {}).get("sensitivity")
                if sensitivity is not None:
                    from native_stand.learning.distillation.sensitivity import (
                        make_directions,
                        teacher_targets,
                    )

                    observed = torch.as_tensor(data["states"], device=job.runtime.device)
                    directions = make_directions(observed, sensitivity, job.runtime.seed)
                    targets = teacher_targets(
                        teachers,
                        observed,
                        owner,
                        ActionLabels(**recipe.student_labels),
                        directions,
                        sensitivity,
                    )
                    local_response = dict(
                        response_directions=directions.cpu().numpy(),
                        teacher_response=targets.cpu().numpy(),
                    )
                    provenance["local_response"] = dict(
                        config=sensitivity,
                        seed=job.runtime.seed,
                        source="exact Teacher derivative at actual observations and actual owner; no physical perturbations",
                    )
                output = folder / "labels.npz"
                write_npz(
                    output,
                    dict(
                        states=data["states"],
                        episodes=np.array(data["episodes"]),
                        teacher_actions=labels.cpu().numpy(),
                        valid=valid.cpu().numpy(),
                        teacher_owner=owner.cpu().numpy(),
                        roles=roles,
                        physical_episode_keys=np.array(episode_keys),
                        sample_ids=np.array(
                            [
                                key
                                for r, c in zip(sources, chunks, strict=True)
                                for key in sample_keys(r, c)
                            ]
                        ),
                        control_owner=np.concatenate(
                            [
                                c["control_owner"]
                                if c.get("control_owner") is not None
                                else np.full(len(c["states"]), 2)
                                for c in chunks
                            ]
                        ),
                        transition_valid=behavior_valid,
                        label_quality=np.where(valid.cpu().numpy(), "UNKNOWN", "UNLABELLED"),
                        **{"condition_" + k: v for k, v in conditions.items()},
                        label_provenance=np.array(json.dumps(provenance)),
                        **local_response,
                        **sampling,
                    ),
                )
                state["dataset"] = dict(path=str(output), sha256=file_sha256(output))
                if stair is not None and index:
                    index.register(
                        ModelReference(
                            state["dataset"]["sha256"],
                            state["dataset"]["path"],
                            ("distillation",),
                            run=root.parent.name,
                            kind="stair_labels",
                        )
                    )
            elif phase.operation == "fit":
                ref = state["dataset"]
                if file_sha256(ref["path"]) != ref["sha256"]:
                    raise ValueError("Fit dataset SHA differs")
                data = load_dataset(ref["path"])
                with np.load(ref["path"], allow_pickle=False) as raw:
                    valid, roles = raw["valid"], raw["roles"]
                validate_labels = precomputed_validator(job)
                if validate_labels is not None:
                    validate_labels(job, data, valid, roles)
                for key in (
                    "states",
                    "teacher_actions",
                    "phases",
                    "response_directions",
                    "teacher_response",
                    "sampling_weight",
                ):
                    if data.get(key) is None:
                        continue
                    data[key] = data[key][valid]
                data["episodes"] = np.asarray(data["episodes"])[valid].tolist()
                roles = roles[valid]
                split = EpisodeSplit(
                    *(
                        tuple(sorted(set(np.array(data["episodes"])[roles == r].tolist())))
                        for r in ("train", "development", "holdout")
                    )
                )
                latest = folder / "distillation_latest.pt"
                resume = (
                    torch.load(latest, map_location="cpu", weights_only=False)
                    if latest.exists()
                    else None
                )
                base = state.setdefault("fit_base", state["rounds"])
                write_json(state_file, state)
                done = (resume["round"] - base) if resume else 0
                initial = state.get("latest") or recipe.initial_student
                initial_state = (
                    load_actor_source(initial["path"]).payload["actor"] if initial else None
                )
                prepared = dict(
                    data=data,
                    split=split,
                    student_spec=recipe.student,
                    initial_student=initial_state,
                    identity=state["identity"],
                    logical_run_id=state["logical_run_id"],
                    loss=recipe.loss,
                    round_base=base,
                )
                # Across phase boundaries retain Adam/RNG while a new aggregate supplies new data/split.
                if resume is None and state.get("latest"):
                    resume = torch.load(
                        state["latest"]["path"], map_location="cpu", weights_only=False
                    )
                    prepared["new_comparison_domain"] = (
                        resume["dataset_sha256"] != ref["sha256"]
                        or resume["split"] != split.as_record()
                    )
                    prepared["previous_domain"] = dict(
                        dataset_sha256=resume["dataset_sha256"],
                        split=resume["split"],
                        best={k: resume["best"][k] for k in ("round", "validation_loss")},
                        full_state=state["latest"],
                        best_state_field="best.state",
                    )
                    resume = {**resume, "dataset_sha256": ref["sha256"], "split": split.as_record()}
                if done < phase.rounds:
                    run_distillation(
                        job,
                        dataset_path=ref["path"],
                        teacher_checkpoint=recipe.teachers[0].path,
                        output_dir=folder,
                        rounds=phase.rounds - done,
                        batch_size=recipe.batch_size,
                        learning_rate=recipe.learning_rate,
                        seed=job.runtime.seed,
                        prepared=prepared,
                        resume_state=resume,
                        stop_requested=stop_requested,
                        on_round_complete=on_round_complete,
                        on_round_saved=on_round_saved,
                    )
                saved = torch.load(latest, map_location="cpu", weights_only=False)
                selected = folder / "student_actor.pt"
                if selected.is_file():
                    state["selected"] = dict(path=str(selected), sha256=file_sha256(selected))
                state["rounds"] = saved["round"]
                state["latest"] = dict(path=str(latest), sha256=file_sha256(latest))
                write_json(state_file, state)
                if saved["round"] - base < phase.rounds:
                    return state, False
                state.pop("fit_base", None)
            elif phase.operation == "compare" and stair is not None:
                if not stair.compare(
                    job, folder, root, state, phase.final, stop_requested, account_physics
                ):
                    return state, False
            elif phase.operation == "compare":
                if phase.steps:
                    from native_stand.artifacts.dataset import expand_sources
                    from native_stand.simulation.collection import collect, make_environment
                    from native_stand.tasks.recovery.distillation_metrics import (
                        paired_retention,
                        summarize,
                    )

                    if environment is None:
                        environment = make_environment(job)
                    reports = {}
                    refs = {}
                    for name, source, spec in [
                        (
                            "teacher",
                            dict(path=recipe.teachers[0].path, sha256=recipe.teachers[0].sha256),
                            recipe.teachers[0].inference,
                        ),
                        (
                            "student",
                            state.get("closed_loop_candidate", state["selected"])
                            if phase.final
                            else state["selected"],
                            recipe.student,
                        ),
                    ]:
                        environment.reset_collection(
                            fresh=True, seed_offset=100000 if phase.final else 50000
                        )
                        ref = collect(
                            job,
                            source,
                            spec,
                            phase.steps,
                            folder / name,
                            on_physical_steps,
                            environment=environment,
                            stop_requested=stop_requested,
                        )
                        refs[name] = ref
                        parts = []
                        for chunk in expand_sources(ref):
                            with np.load(chunk["path"], allow_pickle=False) as raw:
                                parts.append(dict(raw))
                        arrays = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
                        reports[name] = summarize(arrays)
                        if not ref["complete"]:
                            write_json(
                                folder / "closed_loop.json", dict(reports=reports, complete=False)
                            )
                            return state, False
                    # Fidelity is measured on real student states, without advancing Teacher execution caches.
                    model = load_model(
                        (
                            state.get("closed_loop_candidate", state["selected"])
                            if phase.final
                            else state["selected"]
                        )["path"],
                        InferenceSpec.from_record(recipe.student),
                        sha256=(
                            state.get("closed_loop_candidate", state["selected"])
                            if phase.final
                            else state["selected"]
                        )["sha256"],
                    )
                    residuals = []
                    teacher = teachers[0]
                    for chunk in expand_sources(refs["student"]):
                        with np.load(chunk["path"], allow_pickle=False) as raw:
                            x = torch.from_numpy(raw["states"])
                        target = teacher.model.mean(x.to(job.runtime.device)).cpu()
                        residuals.append((model.mean(x) - target).numpy())
                    error = np.concatenate(residuals)
                    paired = paired_retention(reports["teacher"], reports["student"])
                    write_json(
                        folder / "closed_loop.json",
                        dict(
                            reports=reports,
                            paired_retention=paired,
                            collections=refs,
                            complete=True,
                            teacher_fidelity=dict(
                                leg_MAE_rad=float(np.abs(error[:, [0, 1, 3, 4]]).mean()),
                                wheel_MAE_rad_s=float(np.abs(error[:, [2, 5]]).mean()),
                            ),
                            hardware="OFF",
                            independent_delay_sweep="Same-reset declared cohorts; actual delay readback retained",
                            partition="final_holdout" if phase.final else "development",
                        ),
                    )
                    score = tuple(
                        (paired[metric] if metric in paired else reports["student"][metric]) or 0
                        for metric in recipe.selection_metrics
                    )
                    best = tuple(state.get("best_closed_loop", [-1, -1]))
                    if not phase.final and score > best:
                        state["best_closed_loop"] = list(score)
                        state["closed_loop_candidate"] = state["selected"]
                        state["no_improvement"] = 0
                    elif not phase.final:
                        state["no_improvement"] = state.get("no_improvement", 0) + 1
                    if state["no_improvement"] >= 2:
                        state["review_required"] = (
                            "Two closed-loop checks without improvement; inspect phase coverage, Teacher suitability, physical errors and timing before more BC"
                        )
                        state["phase_cursor"] = cursor + 1
                        write_json(state_file, state)
                        return state, False
                # Existing fit development evidence only; never extra simulation.
                if not state.get("latest"):
                    raise ValueError("Compare requires fitted development evidence")
                value = torch.load(state["latest"]["path"], map_location="cpu", weights_only=False)
                write_json(
                    folder / "comparison.json",
                    dict(
                        validation_loss=value["validation_loss"],
                        extra_simulation_steps=sum(
                            read_json(ref["path"]).get("physical_steps", 0) for ref in refs.values()
                        )
                        if phase.steps
                        else 0,
                        independent_certificate=False,
                    ),
                )
            elif phase.operation == "export":
                value = torch.load(state["latest"]["path"], map_location="cpu", weights_only=False)
                actor = folder / "selected.pt"
                if not actor.exists():
                    weights = value["best"]["state"]
                    if recipe.objective and state.get("closed_loop_candidate"):
                        weights = load_actor_source(state["closed_loop_candidate"]["path"]).payload[
                            "actor"
                        ]
                    torch.save(
                        dict(
                            actor=weights,
                            inference_spec=recipe.student,
                            output_contract=recipe.student["output_contract"],
                        ),
                        actor,
                    )
                from native_stand.artifacts.deployment import job_dependencies

                golden = None
                if recipe.objective:
                    ref = state["dataset"]
                    with np.load(ref["path"], allow_pickle=False) as raw:
                        mask = raw["valid"] & (raw["roles"] == "holdout")
                        indices = np.flatnonzero(mask)
                        golden = dict(
                            **ref, indices=indices[:: max(1, len(indices) // 128)][:128].tolist()
                        )
                    if not golden["indices"]:
                        raise ValueError("Real holdout golden states required")
                export_package(
                    load_actor_source(actor),
                    InferenceSpec.from_record(recipe.student),
                    folder / "package",
                    execution=dict(
                        control=job.as_run_record()["control"],
                        observation=job.as_run_record()["observation"],
                        timing=__import__(
                            "native_stand.simulation.recovery_isaac.execution",
                            fromlist=["nominal_timing"],
                        ).nominal_timing(),
                        C_core="rl_policy_core_v1",
                        hardware_output="OFF",
                    )
                    if recipe.objective
                    else job.as_run_record()["control"],
                    dependencies=job_dependencies(job) if recipe.objective else dependencies,
                    golden=golden,
                    onnx=bool(recipe.objective),
                    index=index,
                )
            if index:
                from native_stand.artifacts.dataset import expand_sources
                from native_stand.artifacts.model_refs import ModelReference

                refs = [state["dataset"]]
                if state.get("aggregate"):
                    refs.append(state["aggregate"])
                    refs.extend(expand_sources(state["aggregate"], paths=paths))
                if state.get("selected"):
                    refs.append(state["selected"])
                index.register_many(
                    [
                        ModelReference(
                            ref["sha256"],
                            ref["path"],
                            ("distillation",),
                            run=str(root),
                            kind="supervision_artifact",
                        )
                        for ref in refs
                    ]
                )
            state["phase_cursor"] = cursor + 1
            state["committed"].append(
                dict(phase=cursor, operation=phase.operation, dataset=state["dataset"])
            )
            write_json(state_file, state)
        return state, True
    finally:
        if environment is not None:
            environment.close()
