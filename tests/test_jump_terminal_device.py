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
from test_jump_unified import binding, feedback  # noqa: F401

from native_stand.learning.ppo.performance import Measurement
from native_stand.simulation import jump_cuda_build
from native_stand.simulation.jump_cuda_control import CudaControl
from native_stand.simulation.jump_isaac import IsaacJump
from native_stand.simulation.jump_shared_c import Frame, Input, State
from native_stand.simulation.jump_unified import UnifiedJump
from native_stand.tasks.jump.device_reward import DeviceReward
from native_stand.tasks.jump.geometry import CHANNELS

FROZEN_TEST_SCOPE = "PORTABLE"


@pytest.mark.parametrize(
    ("capability", "arch"),
    [((8, 0), "sm_80"), ((8, 9), "sm_89"), ((9, 0), "sm_90"), ((12, 0), "sm_120")],
)
def test_firmware_uses_the_visible_gpu_sm_and_requires_nvcc_support(monkeypatch, capability, arch):
    def identify(device):
        assert device == "cuda:0"
        return dict(compute_capability=capability)

    def list_targets(command, *, text, timeout):
        assert command == ["nvcc", "--list-gpu-code"] and text and timeout > 0
        return "sm_86\n" + arch + "\n"

    monkeypatch.setattr(jump_cuda_build, "_device_identity", identify)
    monkeypatch.setattr(jump_cuda_build.subprocess, "check_output", list_targets)
    assert jump_cuda_build._compile_target("cuda:0", "nvcc") == (arch, identify("cuda:0"))
    monkeypatch.setattr(jump_cuda_build.subprocess, "check_output", lambda *a, **k: "sm_86\n")
    with pytest.raises(RuntimeError, match=arch):
        jump_cuda_build._compile_target("cuda:0", "nvcc")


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


@pytest.mark.parametrize("tick", [105, 106, 2**32 + 104])
def test_compact_reset_and_same_tick_prepare_match_the_real_C_and_preserve_other_rows(
    binding,  # noqa: F811
    tick,
):
    g = CudaControl.__new__(CudaControl)
    c = UnifiedJump(binding["path"], 4, library_sha=binding["sha256"])
    g.host, g.device, g.n = c, "cpu", c.n
    c.config.enabled = c.config.model_available = 1
    c.config.model_id = 1
    c.config.model_input_id = c.INPUT_CONTRACT
    c.config.model_output_id = c.OUTPUT_CONTRACT
    now = tick & 0xFFFFFFFF
    for j in range(c.n):
        c.states[j].adopted_sequence = 3 + j
        c.inputs[j] = feedback(20 + j)
    g.states, g.inputs, g.frames = (g.words(x) for x in (c.states, c.inputs, c.frames))
    g.config, g.snapshot = g.words(c.config), g.states.clone()
    g.actor, g.mask, g.rc = (
        torch.zeros(4, 37),
        torch.zeros(4, dtype=torch.int32),
        torch.zeros(4, dtype=torch.int32),
    )
    g.source_inputs = g.inputs.clone().fill_(7)
    selected = torch.tensor([3, 1])
    adopted = torch.tensor([[0.3, -0.2, 0, 0.1, -0.4, 0], [-0.2, -0.1, 0, 0.4, 0.1, 0]])
    calls = []

    def launch(op, tensors, count, at):
        calls.append((op, count, at))
        states, inputs, cfg, *_rest, rc = tensors
        for row in range(count):
            s = State.from_address(states[row].data_ptr())
            if op == 0:
                c.lib.RLJumpInit(C.byref(s), at & 0xFFFFFFFF)
            else:
                i = Input.from_address(inputs[row].data_ptr())
                rc[row] = c.lib.RLJumpStep(C.byref(s), C.byref(i), cfg.data_ptr())

    g._launch = launch
    g.restart_rows(selected, adopted, tick)
    for row, ix in enumerate(selected.tolist()):
        s = c.states[ix]
        c.lib.RLJumpInit(C.byref(s), now)
        s.adopted_valid = s.adopted_sequence = s.first_hold = 1
        s.adopted_tick = s.phase_tick = now
        s.adopted[:] = adopted[row].tolist()
    assert torch.equal(g.states, g.words(c.states))
    assert torch.equal(g.source_inputs[selected], g.inputs[selected])
    assert torch.all(g.source_inputs[[0, 2]] == 7)
    for ix in selected.tolist():
        c.inputs[ix] = feedback(now)
    g.source_inputs[selected] = g.words(c.inputs)[selected]
    g.prepare_rows(selected, tick)
    if tick % 5 == 0:
        for ix in selected.tolist():
            c.lib.RLJumpStep(C.byref(c.states[ix]), C.byref(c.inputs[ix]), C.byref(c.config))
    assert torch.equal(g.inputs, g.words(c.inputs))
    assert torch.equal(g.states, g.words(c.states))
    assert calls == [(0, 2, tick)] + ([(1, 2, tick)] if tick % 5 == 0 else [])
    assert torch.equal(g.frames, g.words(c.frames)) and torch.all(g.snapshot[:, 0] == c.ABI_VERSION)


def test_compact_birth_packets_match_full_readback_and_still_check_unselected_rows():
    env = IsaacJump.__new__(IsaacJump)
    env.num_envs, env.device = 4, "cpu"
    env.measurement = Measurement(True, "cpu")
    env.mechanics = {"joint_names": list(CHANNELS)}
    c = SimpleNamespace(states=(State * env.num_envs)())
    gpu = CudaControl.__new__(CudaControl)
    gpu.device = "cpu"
    for j, state in enumerate(c.states):
        state.phase, state.owner = 9, 1
        state.adopted[:] = [0.25 * j, -0.125 * j, 0, 0, 0, 0]
    gpu.states = gpu.words(c.states)
    env.execution = SimpleNamespace(c=c, gpu=gpu, tick=105)
    env.motor, env.NET, env.passive = (torch.zeros(4, 6) for _ in range(3))
    m = dict(
        root=torch.zeros(4, 13),
        COM=torch.arange(12).reshape(4, 3).float() / 25,
        COMv=torch.arange(12).reshape(4, 3).float() / 21,
        tilt=torch.zeros(4, 2),
        omega=torch.zeros(4, 3),
        length=torch.full((4, 2), 0.28),
        swing=torch.zeros(4, 2),
        spring=torch.full((4, 2), 0.18),
        contact=torch.tensor([[True, False], [True, True], [False, False], [False, True]]),
        clearance=torch.zeros(4, 2),
        closure=torch.full((4, 4), 0.0002),
        normal=torch.full((4, 2), 20.2),
        slip=torch.full((4, 2), 0.2),
        joint=torch.arange(72).reshape(4, 3, 6).float() / 50,
        restricted=torch.tensor([False, False, True, False]),
    )
    m["root"][:, 2] = 0.34
    env.scene = SimpleNamespace(measured=lambda: m)
    host = {key: value.numpy() for key, value in dict(m, motor=env.motor).items()}
    ids = torch.tensor([3, 2])
    assert env._reset_packets(ids) == [env.packet(i, host, 0.0) for i in ids.tolist()]
    measured_bytes = env.measurement.counters["jump_reset_packet_transfer_bytes"]
    assert measured_bytes == 16 + len(ids) * 49 * 4
    m["closure"][0, 0] = 0.003

    def failure_readback():
        raise RuntimeError("full rejected-row evidence")

    env.host = failure_readback
    with pytest.raises(RuntimeError, match="full rejected-row evidence"):
        env._reset_packets(ids)
