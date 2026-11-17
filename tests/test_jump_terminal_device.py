"""Actual step consumer, first-terminal-tick state and selected ABI transfers."""

import ctypes as C
import json
from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_jump_skill_consumer import scripted_env
from test_jump_skill_course import jump_packet, scorer

from native_stand.simulation.jump_cuda_control import CudaControl
from native_stand.simulation.jump_shared_c import Frame, Input, State
from native_stand.tasks.jump.device_reward import DeviceReward

FROZEN_TEST_SCOPE = "PORTABLE"


def device_boundary(env):
    """Explicit CPU tensor fixture of device boundaries, not a physics backend."""

    def field(name):
        return torch.tensor([getattr(s, name) for s in env.execution.c.states])

    env.execution.gpu = SimpleNamespace(field=field)
    env.execution.terminal_actor = lambda: env.observations()["student_actor"]

    def pack(_env, _actor, *, ids):
        critic = env.observations()["student_critic"].clone()
        critic[:, 0] = env.device_reward.state["elapsed_s"]
        return critic[ids]

    env.batch_critic = SimpleNamespace(pack=pack)
    env.scene.measured = lambda: {k: torch.from_numpy(v) for k, v in env.host().items()}
    return env


@pytest.mark.parametrize("fault", [False, True])
def test_device_terminal_consumer_matches_scalar_midstep_reset_and_validity(fault):
    old, new = scripted_env(fault=fault), device_boundary(scripted_env(fault=fault))
    a, b = old.step(torch.zeros(2, 6)), new.step(torch.zeros(2, 6))
    for key in ("observations", "terminal_observations"):
        for name, value in a[key].items():
            assert torch.equal(value, b[key][name]), (key, name)
    for key in ("rewards", "dones", "terminated", "truncated"):
        assert torch.equal(a[key], b[key]), key
    assert a["extras"]["episode_physics_steps"] == b["extras"]["episode_physics_steps"]
    assert torch.equal(a["extras"]["transition_valid"], b["extras"]["transition_valid"])
    assert old.completed == new.completed
    json.dumps(new.completed, allow_nan=False)
    assert old.reset_ids == new.reset_ids == [0]


def test_different_terminal_ticks_stay_frozen_until_the_single_metadata_boundary():
    old, new = scripted_env(), scripted_env()
    for env in (old, new):
        env.rewards[1] = scorer(0)
        for tick in range(34):
            env.rewards[1].step(jump_packet(tick))
        env.execution.c.states[1].phase = 3
        env.device_reward = DeviceReward(env.rewards, "cpu")

        def packet_values():
            p = jump_packet(39)
            return {f.name: torch.as_tensor(np.array([getattr(p, f.name)] * 2)) for f in fields(p)}

        env.device_packet = packet_values
    device_boundary(new)
    a, b = old.step(torch.zeros(2, 6)), new.step(torch.zeros(2, 6))
    assert a["extras"]["episode_physics_steps"] == b["extras"]["episode_physics_steps"] == [1, 6]
    assert old.completed == new.completed
    assert torch.equal(
        a["terminal_observations"]["student_critic"], b["terminal_observations"]["student_critic"]
    )
    assert new.reset_ids == [0, 1]


def test_selected_control_snapshot_and_reset_preserve_all_other_ABI_rows():
    g = CudaControl.__new__(CudaControl)
    g.device, g.n = "cpu", 3
    g.host = SimpleNamespace(states=(State * 3)(), inputs=(Input * 3)(), frames=(Frame * 3)())
    for i in range(3):
        g.host.states[i].phase = 1 + i
        g.host.inputs[i].now = 100 + i
    g.states, g.inputs, g.frames = (
        g.words(x) for x in (g.host.states, g.host.inputs, g.host.frames)
    )
    g.source_inputs = g.inputs.clone()
    before = g.states.clone(), g.inputs.clone()
    g.host.states[1].phase = 9
    g.host.inputs[1].now = 200
    g.reset_host_rows([1])
    assert torch.equal(g.states[[0, 2]], before[0][[0, 2]])
    assert torch.equal(g.inputs[[0, 2]], before[1][[0, 2]])
    g.host.states[1].phase = 8
    g.sync_to_host([2, 0])
    assert g.host.states[1].phase == 8
    assert g.host.states[0].phase == 1 and g.host.states[2].phase == 3
    assert g.states[1, State.phase.offset // C.sizeof(C.c_uint32)].item() == 9
