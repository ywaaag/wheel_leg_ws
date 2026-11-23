"""Evidence binding for the single atomic Stair Actor export."""

from pathlib import Path

from .io import file_sha256, read_json, write_json, write_npz


def binding(run, checkpoint, golden, *, onnx):
    """An arbitrary Stair PPO or an unfinished BC job is not an export source."""
    root = Path(run) / "supervision"
    freeze = root / "candidate_freeze.json"
    final = root / "independent_final.json"
    frozen, report = read_json(freeze), read_json(final)
    if not frozen or not report or not onnx or not golden:
        raise ValueError(
            "Stair export requires a frozen Actor, completed holdout, ONNX and real golden"
        )
    frozen_sha = file_sha256(freeze)
    selected = frozen["actor"]
    if (
        report["candidate_freeze"]["sha256"] != frozen_sha
        or selected["sha256"] != file_sha256(checkpoint)
        or report["chosen"]["model"]["checkpoint"]["sha256"] != selected["sha256"]
        or report["partition"] != "holdout"
        or report["capability"] not in ("ACCEPTED_LIMITED_ISAAC", "NOT_ACCEPTED", "SOURCE_GAP")
    ):
        raise ValueError("Stair export does not match the frozen evaluated Actor")
    probe = report["evidence"]
    actor = next(m for m in probe["results"] if m["model"]["name"] == "student_frozen")
    if actor["model"]["checkpoint"]["sha256"] != selected["sha256"] or not any(
        g["trace"]["sha256"] == golden["sha256"] for g in actor["groups"]
    ):
        raise ValueError("Stair golden must be real observations from the frozen Student")
    execution = dict(
        version="stair_atomic_handoff_candidate_v1",
        task="stair",
        model_input="stair_mcu31_goal025_v1",
        action_version="stair_atomic_physical025_v1",
        approach=dict(height_m=0.40, command_mps=2.0, model=probe["frozen_motion"]),
        activation="latched actual main-wheel riser contact; detector qualification external",
        blend=dict(
            seconds=0.03, source="last actually adopted physical target", state_external=True
        ),
        decoder="one fixed-center cubic decoder inside PT/ONNX/StairActorPhysical",
        previous="write only on actual transport adoption; never write for shadow inference",
        isaac_scope=report["capability"],
        confirm_within_1s=(report["chosen"].get("paired") or {}).get("confirm_within_1s"),
        deployable=False,
        live_recognition="NOT_RUN",
        return_to_motion="NOT_RUN",
        arm_latency="NOT_RUN",
        arm_memory="NOT_RUN",
        hardware_closed_loop="NOT_RUN",
        candidate_freeze_sha256=frozen_sha,
        final_report_sha256=file_sha256(final),
    )
    deps = [
        dict(path=str(freeze), sha256=frozen_sha, role="stair_candidate_freeze"),
        dict(path=str(final), sha256=file_sha256(final), role="stair_final"),
    ]
    return execution, deps


def check_execution(directory, core, x, y, source, caps):
    """Exercise shared C encoding, protections and first handoff on real samples."""
    import numpy as np

    def max_error(left, right):
        return float(np.abs(left - right).max())

    with np.load(source["path"], allow_pickle=False) as trace:
        indices = np.array(source["indices"])
        actual_previous = trace["previous_adopted"][indices]
        actual_after = trace["post_step_adopted"][indices]
        observed_target = trace["behavior_physical"][indices]
        row = trace["row"]
        ticks = trace["pre_action_policy_tick"]
        first = np.array([ticks[i] == ticks[row == row[i]].min() for i in indices])
        entry = trace["entry_target"][indices]
    if not first.any():
        raise ValueError("Stair golden must include a real first owned control frame")
    np.testing.assert_allclose(y, observed_target, atol=3e-4, rtol=1e-5)

    legs = [0, 1, 3, 4]
    lower = np.array([-1.5, -1.5, -100.0, -1.5, -1.5, -100.0], dtype=np.float32)
    upper = -lower
    observation_error, pd_error, protect_error = 0.0, 0.0, 0.0
    for obs, before, after, requested in zip(x, actual_previous, actual_after, y, strict=True):
        q, dq = obs[6:10] * 1.5, obs[10:16] * 20
        gyro, gravity = obs[:3] * 4, obs[3:6]
        command = obs[22:25] * [4, 4, 0.5]
        core.adopted[:] = before
        encoded = core.encode(
            gyro,
            gravity,
            q,
            dq,
            command,
            skill=int(obs[25:28].argmax()),
            jump=int(obs[28:31].argmax()),
        )
        np.testing.assert_allclose(encoded, obs, atol=3e-6, rtol=1e-6)
        observation_error = max(observation_error, max_error(encoded, obs))
        # A shadow decode cannot write the adoption cache. Exercise bounded
        # protection on a separate hypothetical request to hit both limits.
        synthetic = requested + np.array([2, -2, 200, -2, 2, -200], np.float32)
        hypothetical = np.clip(synthetic, lower, upper)
        saved = core.adopted.copy()
        protected = np.empty(6, np.float32)
        if core.lib.RLPolicyProtect(
            synthetic.ctypes.data, lower.ctypes.data, upper.ctypes.data, protected.ctypes.data
        ):
            raise ValueError("C target protection rejected finite input")
        np.testing.assert_array_equal(core.adopted, saved)
        np.testing.assert_allclose(protected, hypothetical, atol=1e-6, rtol=0)
        protect_error = max(protect_error, max_error(protected, hypothetical))
        adopted = core.adopt(after, lower, upper)
        np.testing.assert_allclose(adopted, after, atol=1e-6, rtol=0)
        request, limited = core.pd(q, dq, caps=caps)
        expected = 0.2 * (adopted - dq)
        expected[legs] = 40 * (adopted[legs] - q) - 2 * dq[legs]
        np.testing.assert_allclose(request, expected, atol=3e-5, rtol=1e-6)
        np.testing.assert_allclose(
            limited, expected.clip(-np.asarray(caps), caps), atol=3e-5, rtol=1e-6
        )
        pd_error = max(pd_error, max_error(request, expected))

    np.testing.assert_allclose(entry[first], actual_previous[first], atol=3e-6, rtol=0)
    first_requested = entry[first] + (np.clip(y[first], lower, upper) - entry[first]) / 3
    # Verify the exact handoff request using the Isaac transport value at the
    # next policy observation; the first tick has completed the existing FIFO.
    np.testing.assert_allclose(actual_after[first], first_requested, atol=3e-4, rtol=1e-5)
    result = dict(
        real_rows=len(x),
        first_owned_rows=int(first.sum()),
        behavior_physical_max_abs_error=max_error(y, observed_target),
        previous_and_input_max_abs_error=observation_error,
        protection_max_abs_error=protect_error,
        pd_max_abs_error_nm=pd_error,
        first_handoff_entry_max_abs_error=max_error(entry[first], actual_previous[first]),
        first_handoff_adopted_max_abs_error=max_error(actual_after[first], first_requested),
        first_handoff_delta_budget="existing 1/3 blend; no independent detector or switch-back tested",
        physical_capture="fixed-weight Isaac; host shared C; not firmware or hardware",
    )
    write_npz(
        Path(directory) / "stair_transport_golden.npz",
        dict(
            source_indices=indices,
            observation=x,
            physical_actor_output=observed_target,
            previous_adopted=actual_previous,
            entry_target=entry,
            post_step_adopted=actual_after,
            first_owned=first,
        ),
    )
    write_json(Path(directory) / "stair_execution_golden.json", result)
    return result
