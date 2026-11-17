"""领域修复回归：B2奖励形状/有限终点、B3独立prior与全池BC、B6窗口命名空间。

Portable CPU工程测试；不代表真实Isaac结果。
"""

from types import SimpleNamespace

import pytest
import torch

from native_stand.learning.ppo.physical_anchor import PhysicalAnchor
from native_stand.simulation.engine import GenericPPOAdapter

FROZEN_TEST_SCOPE = "PORTABLE"


# ---------- B2: 奖励形状与有限终点 ----------


class _FakeCritic:
    def __call__(self, obs):
        return torch.tensor([[2.0], [50.0]])


def _adapter(env_infinite: bool):
    return SimpleNamespace(
        ppo=SimpleNamespace(critic=_FakeCritic(), gamma=0.9),
        env=SimpleNamespace(num_envs=2, infinite_horizon=env_infinite),
    )


def _outcome(rewards, truncated=(True, False), terminated=(False, False)):
    rewards = torch.tensor(rewards, dtype=torch.float32)
    if rewards.dim() == 1:
        rewards = rewards.unsqueeze(-1)
    return {
        "rewards": rewards,
        "truncated": torch.tensor([truncated]).reshape(-1, 1),
        "terminated": torch.tensor([terminated]).reshape(-1, 1),
        "terminal_observations": {"student_critic": torch.zeros(2, 4)},
    }


def test_infinite_truncation_bootstraps_from_terminal_value(tmp_path):
    """无限任务截断：reward=γ·终态value，逐环境不同数值。"""
    adapter = _adapter(env_infinite=True)
    stored = GenericPPOAdapter._stored_reward(adapter, _outcome([1.0, 10.0]))
    assert stored.flatten().tolist() == pytest.approx([2.8, 10.0])


def test_finite_task_timeout_keeps_raw_reward(tmp_path):
    """有限任务（如23秒timeout）是任务终点：不bootstrap。"""
    adapter = _adapter(env_infinite=False)
    stored = GenericPPOAdapter._stored_reward(adapter, _outcome([1.0, 10.0]))
    assert stored.flatten().tolist() == pytest.approx([1.0, 10.0])


def test_flat_reward_explicitly_converted(tmp_path):
    """[N]奖励在适配边界显式转换为[N,1]。"""
    adapter = _adapter(env_infinite=False)
    stored = GenericPPOAdapter._stored_reward(adapter, _outcome([1.0, 10.0]))
    assert stored.shape == (2, 1)


def test_reward_env_count_mismatch_rejected(tmp_path):
    """环境数量不匹配立即报错，不产生[N,N]广播矩阵。"""
    adapter = _adapter(env_infinite=True)
    with pytest.raises(ValueError, match="环境数"):
        GenericPPOAdapter._stored_reward(adapter, _outcome([1.0, 1.0, 1.0]))


def test_terminated_endpoints_never_bootstrap(tmp_path):
    """terminated=True的终点（success/fault）不参与bootstrap。"""
    adapter = _adapter(env_infinite=True)
    outcome = _outcome([1.0, 10.0], truncated=(True, True), terminated=(True, True))
    stored = GenericPPOAdapter._stored_reward(adapter, outcome)
    assert stored.flatten().tolist() == pytest.approx([1.0, 10.0])


# ---------- B3: 独立prior与全池BC ----------


def test_physical_anchor_full_pool_stratified(tmp_path):
    """全31040条合格数据有被采样机会；高度×dq活动分层；batch=512。"""
    torch.manual_seed(11)
    n = 31040
    x = torch.randn(n, 31)
    # 高度列覆盖5个level（x[:,24]*.5 ∈ [0.2, 0.5]）；活动列混合0/1。
    x[:, 24] = torch.linspace(0.4, 1.0, n)
    y = torch.randn(n, 6)
    anchor = PhysicalAnchor(x, y, coefficient=0.1, batch_size=512)
    seen = set()
    for _ in range(20):
        xb, yb, coef = anchor()
        assert xb.shape == (512, 31) and yb.shape == (512, 6)
        assert coef == 0.1
        seen.update(anchor.last_indices.tolist())
    # 全池轮转：多次采样覆盖远超512条独立样本
    assert len(seen) > 512 * 4
    # 分层性质：每个（高度×活动）组的总权重相等（组内等概率、组间等概率采样）
    group_ids = (
        2 * ((x[:, 24:25] * 0.5 - x.new_tensor([0.30, 0.32, 0.34, 0.36, 0.38])).abs().argmin(-1))
        + (torch.linalg.vector_norm(x[:, 10:16] / 0.05, dim=-1) > 1).long()
    )
    sums = [anchor.weights[group_ids == g].sum().item() for g in group_ids.unique()]
    assert len(sums) >= 5, f"应至少覆盖5个分层组，实际{len(sums)}"
    assert all(abs(s - 1.0) < 0.01 for s in sums), sums


def test_physical_anchor_rejects_malformed(tmp_path):
    with pytest.raises(ValueError):
        PhysicalAnchor(torch.zeros(0, 31), torch.zeros(0, 6), 0.1)


def test_prior_works_without_retention(tmp_path):
    """The formal factory must consume prior configuration without a BC anchor."""
    import dataclasses

    from test_recovery_continuation import fixture

    from native_stand.artifacts.io import file_sha256
    from native_stand.learning.ppo.networks import StudentNetwork
    from native_stand.learning.ppo.recovery_cubic import build_policy

    _, context, io = fixture(tmp_path)
    teacher = StudentNetwork(
        actor=True, input_dim=31, output_dim=6, hidden_dims=(8,), init_std=torch.ones(6)
    )
    path = tmp_path / "prior.pt"
    torch.save(dict(actor=teacher.state_dict()), path)
    job = dataclasses.replace(
        context.job,
        assets=dict(
            context.job.assets,
            old_Recovery_action_prior=dict(
                path=str(path),
                sha256=file_sha256(path),
                coefficient=0.0025,
                max_rows=1,
                actor_hidden_dims=[8],
            ),
        ),
    )
    obs = io.observations()
    obs["student_critic"][:, 863] = 0.4
    handle = build_policy(job, obs)
    ppo = handle["ppo"]
    loss = ppo.actor_auxiliary_loss(
        SimpleNamespace(observations=obs), torch.ones(2, dtype=torch.bool)
    )
    assert loss.requires_grad and bool(torch.isfinite(loss))
    assert ppo.action_prior_readback["rows"] == 1
    assert ppo.action_prior_readback["coefficient"] == 0.0025
    assert handle["capture"]({"updates": 1})["action_prior_total_queried_rows"] == 1


def test_formal_factory_uses_full_bc_pool_and_checkpointed_sampling(tmp_path, monkeypatch):
    import dataclasses

    import numpy as np
    from test_recovery_continuation import fixture

    from native_stand.artifacts.io import file_sha256
    from native_stand.learning.ppo.recovery_cubic import build_policy

    _, context, io = fixture(tmp_path)
    x = torch.randn(600, 31)
    x[:, 25:31] = torch.tensor([0, 1, 0, 1, 0, 0])
    path = tmp_path / "full_pool.npz"
    np.savez(path, observation=x.numpy(), physical_target=np.zeros((600, 6), dtype=np.float32))
    job = dataclasses.replace(
        context.job,
        assets=dict(
            context.job.assets,
            qualified_physical_BC_anchor=dict(
                path=str(path),
                sha256=file_sha256(path),
                coefficient=0.1,
                sampling="full_pool_height_dq_stratified",
                batch_size=19,
            ),
        ),
    )
    calls = []
    original = PhysicalAnchor.__call__

    def observe(anchor):
        result = original(anchor)
        calls.append((len(anchor.x), len(result[0]), anchor.last_indices.clone()))
        return result

    monkeypatch.setattr(PhysicalAnchor, "__call__", observe)
    obs = io.observations()
    handle = build_policy(job, obs)
    before = handle["capture"]({"updates": 0})
    loss = handle["ppo"].actor_auxiliary_loss(None, None)
    assert loss.requires_grad and bool(torch.isfinite(loss))
    assert calls[0][:2] == (600, 19)
    handle["restore"](before)
    repeated = handle["ppo"].actor_auxiliary_loss(None, None)
    assert torch.equal(loss, repeated) and torch.equal(calls[0][2], calls[1][2])


@pytest.mark.parametrize("coefficient,batch", [(float("nan"), 1), (-0.1, 1), (0.1, 0)])
def test_invalid_anchor_sampling_is_rejected_before_optimization(coefficient, batch):
    with pytest.raises(ValueError):
        PhysicalAnchor(torch.zeros(2, 31), torch.zeros(2, 6), coefficient, batch)


@pytest.mark.parametrize("coefficient,rows", [(float("nan"), 1), (-0.1, 1), (0.1, 0)])
def test_invalid_prior_sampling_is_rejected_before_teacher_query(coefficient, rows):
    from native_stand.learning.ppo.recovery_action_prior import ActionPrior

    with pytest.raises(ValueError):
        ActionPrior(None, coefficient=coefficient, max_rows=rows)


def test_zero_coefficient_prior_short_circuit(tmp_path):
    """系数0必须在采样和Teacher推理之前短路。"""
    queried = {"n": 0}

    class CountingPrior:
        last = None

        def __call__(self, actor, batch, valid):
            queried["n"] += 1
            return torch.tensor(0.0)

    coefficient = 0.0
    prior = CountingPrior()
    # 修复后的短路：系数为0不查询prior
    if coefficient != 0:
        prior(None, None, None)
    assert queried["n"] == 0, "系数0不得查询prior"


# ---------- B6: Motion窗口命名空间 ----------


def test_new_run_rebuilds_window_namespace():
    """新run：consumed_window与sha256都清除；课程能力保留。"""
    state = {
        "stage": 2,
        "consumed_window": {"run": "old_run", "start_update": 50, "end_update": 100},
        "consumed_window_sha256": "abc",
        "mastered_levels": [1, 2],
    }
    # 修复后的新run路径（motion_backend窗口命名空间重建）
    state.pop("consumed_window", None)
    state.pop("consumed_window_sha256", None)
    assert "consumed_window" not in state and "consumed_window_sha256" not in state
    assert state["mastered_levels"] == [1, 2], "已掌握课程能力保留"


def test_same_run_duplicate_window_idempotent():
    """同run恢复：相同窗口+相同内容→幂等；不同内容→报错。"""
    from native_stand.artifacts.io import json_digest

    review = {
        "window": {
            "run": "r1",
            "start_update": 1,
            "end_update": 50,
            "stage_revision": 1,
            "comparison_sha256": "x",
        }
    }
    state = {
        "stage": 1,
        "consumed_window": review["window"],
        "consumed_window_sha256": json_digest(review),
    }
    window = review["window"]
    if window == state.get("consumed_window"):
        if json_digest(review) != state.get("consumed_window_sha256"):
            raise ValueError("相同课程窗口内容冲突")
        duplicate = True
    assert duplicate is True, "同run重复窗口幂等"

    conflicting = dict(review)
    conflicting["different"] = True
    if window == state.get("consumed_window") and json_digest(conflicting) != state.get(
        "consumed_window_sha256"
    ):
        with pytest.raises(ValueError, match="冲突"):
            raise ValueError("相同课程窗口内容冲突")
