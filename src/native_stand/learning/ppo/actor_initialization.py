"""监督Actor到新PPO的明确初始化；绝不导入教师Critic、Adam、RNG或旧课程。"""

from __future__ import annotations

import copy

import torch

from .networks import StudentNetwork

ACTION = "motion_multiheight_support_center_015_80_v1"


def validate_actor(payload, job, contract, *, preview=False):
    wide = job.action.version == "motion_multiheight020_support_center_050_80_v1"
    if (not wide and payload.get("actor_only") is not True) or any(
        k in payload for k in ("critic", "optimizer", "training_rng")
    ):
        raise ValueError("actor_only初始化只接受监督Actor，不能拼接旧PPO状态")
    architecture = payload.get("network_architecture", {})
    if (
        architecture.get("actor_input")
        if not wide
        else payload.get("inference_spec", {}).get("input_dim")
    ) != job.model.actor_input or tuple(
        architecture.get("actor_hidden_dims", ())
    ) != job.model.actor_hidden_dims:
        raise ValueError("大Actor真实架构与新作业不一致")
    if contract.get("actor_dimensions") != [31, *job.model.actor_hidden_dims, 6]:
        raise ValueError("大Actor合同必须声明实际大网络维数")
    action = "motion_multiheight020_support_center_050_80_v1" if wide else ACTION
    if contract.get("action_version") != action or job.action.version != action:
        raise ValueError("Actor action contract differs")
    if wide:
        from native_stand.artifacts.motion_actor_admission import (
            validate_inference_payload,
            validate_payload,
        )

        if preview:
            validate_inference_payload(payload, job, contract)
        else:
            validate_payload(payload, job, contract)
    original = payload.get("output_contract", {})
    if original.get("actor_dimensions") != contract["actor_dimensions"]:
        raise ValueError("大Actor内嵌合同必须声明实际大网络维数；小合同仅作来源记录")
    if {k: v for k, v in original.items() if k != "actor_dimensions"} != {
        k: v for k, v in contract.items() if k != "actor_dimensions"
    }:
        raise ValueError("监督Actor物理接口与C0大合同不一致")
    if (
        contract.get("input_version") != "multiskill_mcu_v2"
        or contract.get("leg_halfwidth_rad") != (0.5 if wide else 0.15)
        or contract.get("wheel_halfwidth_rad_s") != 80.0
        or contract.get("input_leg_q_and_previous_scale_rad") != 1.5
        or contract.get("input_wheel_previous_scale_rad_s") != 100.0
    ):
        raise ValueError("C0输入/动作尺度不一致")
    return True


def physical_std(job):
    return torch.tensor(
        [
            job.ppo.exploration_wheel_rad_s / job.action.wheel_scale_rad_s
            if "wheel" in name
            else job.ppo.exploration_leg_rad / job.action.leg_scale_rad
            for name in job.action.order
        ],
        dtype=torch.float32,
    )


def models(job):
    actor = StudentNetwork(
        actor=True,
        input_dim=31,
        hidden_dims=job.model.actor_hidden_dims,
        output_dim=6,
        init_std=physical_std(job),
    )
    critic = StudentNetwork(
        actor=False,
        input_dim=job.model.critic_input,
        hidden_dims=job.model.critic_hidden_dims,
        output_dim=1,
    )
    return actor, critic


def _initialized_models(payload, job, contract, *, preview=False):
    validate_actor(payload, job, contract, preview=preview)
    actor, critic = models(job)
    weights = copy.deepcopy(payload["actor"])
    weights["log_std"] = physical_std(job).log()
    actor.load_state_dict(weights, strict=True)
    if not all(torch.isfinite(v).all() for v in actor.state_dict().values()):
        raise ValueError("大Actor包含非有限权重")
    return actor, critic


def verify_preview(job):
    """Validate the real initializer without an online grant or an engine."""
    from native_stand.artifacts.checkpoint import load_actor_source
    from native_stand.artifacts.io import file_sha256, read_json

    if (
        job.initialization.mode != "actor_only"
        or job.action.version != "motion_multiheight020_support_center_050_80_v1"
        or job.assets.get("preparation_only") is not True
        or job.limits.smoke_updates
        or job.limits.formal_updates
        or job.notifications.enabled
    ):
        raise ValueError("Motion Actor preview requires a zero-update preparation")
    path = job.assets["output_contract"]
    if file_sha256(path) != job.assets["output_contract_sha256"]:
        raise ValueError("Actor preview output contract SHA differs")
    source = load_actor_source(job.initialization.checkpoint)
    if source.sha256 != job.initialization.sha256:
        raise ValueError("Actor preview checkpoint SHA differs")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(job.runtime.seed)
        actor, critic = _initialized_models(source.payload, job, read_json(path), preview=True)
    return dict(
        mode="actor_only",
        loaded_sha256=source.sha256,
        actor_parameters=sum(p.numel() for p in actor.parameters()),
        critic_parameters=sum(p.numel() for p in critic.parameters()),
        fresh_critic=True,
        fresh_ppo_optimizers_required=True,
        critic_warmup_updates=job.ppo.critic_warmup_updates,
        online_grant_verified=False,
    )


def training_source(payload, job, contract, architecture):
    """调用方先设置本次新运行seed；本函数只构造新Critic与明确的环境metadata。"""
    actor, critic = _initialized_models(payload, job, contract)
    from native_stand.tasks.motion.course_strategy import resolve

    strategy = resolve(job.curriculum.version)
    state = strategy.initial_state(job.assets)
    value = dict(
        interface_version=job.model.interface,
        role="MotionZeroStudent",
        actor=actor.state_dict(),
        critic=critic.state_dict(),
        network_architecture=copy.deepcopy(architecture),
        critic_privileged_version=job.model.critic_privileged_version,
        output_contract=copy.deepcopy(contract),
        action_version=job.action.version,
        motion_course_state=state,
        reward_refinement_state=[],
        symmetry_mix_state=[],
        warmup_updates_done=0,
        recipe_updates=0,
        online_updates_including_smoke=0,
        update=0,
        dataset_sha256=payload.get("dataset_sha256"),
        manifest_sha256=payload.get("manifest_sha256"),
        asset_sha256=payload.get("asset_sha256"),
        initialization_record=dict(
            mode="actor_only",
            fresh_Critic=True,
            fresh_two_Adam=True,
            fresh_RNG=True,
            fresh_course=True,
            teacher_optimizer_imported=False,
            source_actor_sha256=job.initialization.sha256,
            output_contract_sha256=job.assets["output_contract_sha256"],
            source_C0_contract_sha256=job.assets["prefix_output_contract_sha256"],
            center_definition_canonical_json_sha256=job.assets[
                "center_definition_canonical_json_sha256"
            ],
        ),
    )

    if job.action.leg_scale_rad == 0.5:
        from native_stand.artifacts.motion_actor_admission import read_admission

        admission = read_admission(job)
        value["initialization_record"].update(wide_actor_admission=admission)
        value["source_anchor_actor"] = copy.deepcopy(actor.state_dict())
        value["source_anchor_identity"] = dict(
            path=str(job.initialization.checkpoint), sha256=job.initialization.sha256
        )
        value["source_policy_retention"] = copy.deepcopy(job.assets["source_policy_retention"])
        value["branch_initialization_record"] = admission
        value["model_online_updates"] = admission["source_model_progress_updates"]
        value["source_course_history"] = dict(BC_source_sha256=job.initialization.sha256)
        stage = strategy.stage_config(0, job.runtime.envs, state=state)
        state["assessment_keys"] = stage["cohort_keys"]
        value["reward_refinement_state"] = strategy.implementation.mixtures(stage)
        value["symmetry_mix_state"] = strategy.implementation.mixtures(stage, symmetry=True)
    return value
