"""选中完整模型的新目标分支视图；权重/优化器/RNG不重建。"""

from __future__ import annotations

import copy

from native_stand.artifacts.io import json_digest

from .complete_matrix import SCENE
from .course_strategy import resolve
from .drop_receive import POSE_ASSET


def confirmation_execution_identity(job):
    """与位置无关的实际执行/观测合同，供课程连续确认绑定。"""
    record = job.as_run_record()

    def semantic(value):
        if isinstance(value, dict):
            return {
                k: semantic(v) for k, v in value.items() if not (k == "path" and "sha256" in value)
            }
        if isinstance(value, list):
            return [semantic(v) for v in value]
        return value

    v3 = record["assets"].get("motion_unified_level")
    return json_digest(
        dict(
            version="motion_split_confirmation_execution_v1",
            control=record["control"],
            observation=record["observation"],
            action=record["action"],
            physics={
                k: record["assets"][k]
                for k in (
                    "output_contract_sha256",
                    "runtime_template_sha256",
                    "delayed_execution",
                    "motor_limits",
                    "center_definition_canonical_json_sha256",
                )
            },
            **(
                {"terrain": semantic(record["assets"]["terrain_scene"])}
                if record["assets"].get("terrain_scene")
                else {}
            ),
            **(
                {"wheel_contact": record["assets"]["wheel_contact_dr"]}
                if record["assets"].get("wheel_contact_dr")
                else {}
            ),
            **(
                {
                    "relay_receive_bank": semantic(record["assets"]["motion_relay_receive_bank"]),
                    "relay_reward": record["reward"]["version"],
                }
                if record["assets"].get("motion_relay_receive_bank")
                else {}
            ),
            **(
                {
                    "unified_level": semantic({k: v3[k] for k in ("receive", "drop", "solver")}),
                    "unified_reward": record["reward"]["version"],
                }
                if v3
                else {}
            ),
            **(
                {
                    "motion_downhill_scene": record["assets"]["motion_downhill_scene"],
                    "downhill_reward": record["reward"]["fields"].get("downhill"),
                }
                if record["assets"].get("motion_downhill_scene")
                else {}
            ),
            **(
                {"outcome_scoring": record["reward"]["fields"]["outcome_scoring"]}
                if "outcome_scoring" in record["reward"]["fields"]
                else {}
            ),
            **({SCENE: record["assets"][SCENE]} if SCENE in record["assets"] else {}),
            **(
                {POSE_ASSET: semantic(record["assets"][POSE_ASSET])}
                if POSE_ASSET in record["assets"]
                else {}
            ),
            **(
                {
                    "stair_scene": semantic(record["assets"]["stair_scene"]),
                    "stair_reward": record["reward"].get("fields", {}).get("stair"),
                }
                if record["assets"].get("stair_scene")
                else {}
            ),
        )
    )


def prepare_branch_source(source, job, record):
    from native_stand.artifacts.branch_initialization import COURSE_RECORDS, M09_GRADE_REPAIRS

    if record["version"] not in COURSE_RECORDS:
        from .height_extension import extend_source

        source = extend_source(source, job)
        from .contact_randomization import extend_source as extend_contact

        source = extend_contact(source, job)
    configuration = job.assets["branch_course"]
    if configuration != job.curriculum.stages[0] or configuration["branch"] != record["branch"]:
        raise ValueError("分支课程、目标和来源选择不一致")
    if configuration["confirmation_execution_sha256"] != confirmation_execution_identity(job):
        raise ValueError("分支连续确认执行合同与实际作业不一致")
    value = dict(source)
    strategy = resolve(job.curriculum.version)
    if record.get("preserve_course") is True:
        state = copy.deepcopy(source["motion_course_state"])
        if record.get("m09_transition", {}).get("version") in M09_GRADE_REPAIRS:
            if state["configuration"] != {
                **configuration,
                "confirmation_execution_sha256": state["configuration"][
                    "confirmation_execution_sha256"
                ],
            }:
                raise ValueError("A slope solver repair cannot alter the preserved course")
            strategy.implementation.rebind_execution(state, configuration, envs=job.runtime.envs)
        elif state["configuration"] != configuration:
            raise ValueError("保留课程进度要求相同课程配置")
        # Carried course time addresses already consumed curriculum reviews.
        # Fresh physical episodes and the new run's reporting window start below.
        value["course_updates"] = source.get("course_updates", source["recipe_updates"])
        for name in ("reward_refinement_state", "symmetry_mix_state"):
            value[name] = copy.deepcopy(source[name])
    else:
        state = strategy.implementation.initial_state(configuration, source["motion_course_state"])
        stage = strategy.stage_config(0, job.runtime.envs, state=state)
        state["assessment_keys"] = stage["cohort_keys"]
        value.update(
            reward_refinement_state=strategy.implementation.mixtures(stage),
            symmetry_mix_state=strategy.implementation.mixtures(stage, symmetry=True),
            course_updates=0,
        )
    value.update(
        motion_course_state=state,
        model_online_updates=record.get(
            "source_model_progress_updates", record["source_model_online_updates"]
        ),
        branch_initialization_record=copy.deepcopy(record),
        source_course_history=dict(
            checkpoint_sha256=record["selected"]["sha256"],
            course=copy.deepcopy(source["motion_course_state"]),
            evidence_is_legacy=True,
        ),
    )
    # 新 run 不承接旧窗口、部分回合或待发布排名。
    for key in (
        "completed_episode_statistics",
        "pending_training_candidate",
        "training_window_start_update",
    ):
        value.pop(key, None)
    return value
