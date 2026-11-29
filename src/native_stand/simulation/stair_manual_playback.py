"""The pinned two-step operator's adapter to MotionPlayer and its existing V4 queues."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from native_stand.artifacts.checkpoint import load_actor_source
from native_stand.artifacts.io import file_sha256, json_digest, read_json
from native_stand.artifacts.runtime_paths import RuntimePaths, resolve_runs_root
from native_stand.learning.inference import InferenceSpec, from_source
from native_stand.tasks.motion.encoding import FRAME_DIM
from native_stand.tasks.stair import atomic
from native_stand.tasks.stair.manual_playback import (
    ADOPTION_MS,
    BASE_HEIGHT,
    BLEND_MS,
    REAR_WINDOW_M,
    RISE_MS,
    ManualHandoff,
    ReturnGate,
)
from native_stand.tasks.stair.spec import MOTION_RECEIVE_EARLY_REWARD

from .motion_vm1_plant import load_contract
from .stair_scene import TWO_STEP, TwoStepReadback, load_scene

PINNED_RUNS = {
    "stair": ("stair_atomic025_early_handoff_v10_20261127", 4200),
    "motion": ("motion050_unified_v3_remaining8940_20261127", 2900),
}
MODEL_LABELS = {"Motion": "Motion v3 u2900", "Stair": "Stair v10 u4200"}
VM1_FILE = "motion_multiteacher050_20261116/vm1_mujoco_plant_v1/contract.json"
VM1_SHA = "9ae012adbeb675aa3c44930f830aa12ef05279486a00be013cfe95f1c173c6c0"
SOLVER = "closure_contact_tight_v1"
SAMPLE_MS = 20


def _pinned_inputs(pin_file):
    pin = read_json(pin_file)
    if not isinstance(pin, dict) or not isinstance(pin.get("models"), list):
        raise ValueError("Stair 手动播放需要 pin.json 内的两份模型")
    rows = {r["role"]: r for r in pin["models"]}
    if len(pin["models"]) != 2 or set(rows) != set(PINNED_RUNS):
        raise ValueError("Stair pin 必须同时绑定 Stair 与 Motion")
    records = {}
    for role, r in rows.items():
        if (r["run_id"], r["update"]) != PINNED_RUNS[role]:
            raise ValueError(f"Stair 手动播放的 {role} 固定模型身份不同")
        checkpoint = Path(r["checkpoint"]).resolve()
        if checkpoint.stat().st_size != r["bytes"] or file_sha256(checkpoint) != r["sha256"]:
            raise ValueError(f"Stair pin {role} checkpoint SHA/大小不同")
        run = Path(r["run_spec"]).resolve()
        if run.name != "run.json" or file_sha256(run) != r["run_spec_sha256"]:
            raise ValueError(f"Stair pin {role} run.json SHA不同")
        record = records[role] = read_json(run)
        cfg = record["config"]
        release = r["source_release"]
        if (
            record["run_id"] != r["run_id"]
            or cfg["task"] != role
            or cfg["model"] != r["model_contract"]
            or cfg["action"] != r["action_contract"]
            or record["source"]["release"] != release
            or file_sha256(release["path"]) != release["sha256"]
            or json_digest(read_json(release["path"])) != release["content_sha256"]
            or tuple(
                cfg["observation"][k]
                for k in ("actor_dim", "leg_input_scale_rad", "wheel_input_scale_rad_s")
            )
            != (31, 1.5, 100.0)
        ):
            raise ValueError(f"Stair pin {role} 所属运行或模型合同不同")
    return rows, records


def prepare(pin_file, *, path_mapping=None, solver_profile=None):
    from .playback import plan

    if solver_profile not in (None, SOLVER):
        raise ValueError("Stair 手动播放沿用 vM1 的 closure_contact_tight_v1")
    pin_file = Path(pin_file).resolve()
    rows, records = _pinned_inputs(pin_file)
    motion, stair = (records[role]["config"] for role in ("motion", "stair"))
    base = plan(
        Path(rows["motion"]["run_spec"]).parent,
        rows["motion"]["checkpoint"],
        path_mapping=path_mapping,
        checkpoint_sha256=rows["motion"]["sha256"],
        solver_profile=SOLVER,
    )
    if (
        {k: v for k, v in motion["control"].items() if k != "height_command_m"}
        != {k: v for k, v in stair["control"].items() if k != "height_command_m"}
        or stair["control"]["height_command_m"] != 0.25
        or stair["assets"]["delayed_execution"] != base.timing
        or tuple(
            base.timing[k]
            for k in ("actor_packet_nominal_ms", "actor_leg_packet_nominal_ms", "target_nominal_ms")
        )
        != (20, 20, 5)
        or base.output_contract["action_version"]
        != "motion_multiheight020_support_center_050_80_v1"
        or base.output_contract["support_offset_table"]
        != motion["assets"]["center"]["support_offset_table"]
    ):
        raise ValueError("两份模型的 V4 时序、动作或限矩合同不一致")
    spec = InferenceSpec.from_record(stair["assets"]["stair_atomic_policy"])
    if spec.kind != atomic.KIND or spec.hidden_dims != tuple(stair["model"]["actor_hidden_dims"]):
        raise ValueError("Stair Actor 显式 0.25 m 三次解码合同不同")
    reward = stair["reward"]
    stage = stair["curriculum"]["stages"][-1]
    if reward["version"] != MOTION_RECEIVE_EARLY_REWARD:
        raise ValueError("Stair pin 未绑定 v10 提前交回门")
    gate = ReturnGate(
        **{
            k: stage[k] if k in ("max_forward_mps", "max_angular_rad_s") else reward["fields"][k]
            for k in ReturnGate.__dataclass_fields__
        }
    )
    if (gate.dwell_ms, gate.max_forward_mps, gate.max_angular_rad_s) != (50, 0.25, 1.8):
        raise ValueError("Stair v10 最高档 50 ms 承重门不同")
    paths = RuntimePaths.from_assets(base.job.assets)
    data_root = resolve_runs_root()
    vm1 = paths.view(dict(path=str(data_root / VM1_FILE), sha256=VM1_SHA))
    load_contract(vm1)
    scene = paths.view(stair["assets"]["stair_scene"])
    load_scene(scene, two_step=True)
    # The training Teacher remains provenance; fixed playback never constructs it.
    job = replace(
        base.job, assets={k: v for k, v in base.job.assets.items() if not k.startswith("prefix_")}
    )
    manual = dict(
        pin=str(pin_file),
        pin_sha256=file_sha256(pin_file),
        models=rows,
        logical_runs={k: r["logical_run_id"] for k, r in records.items()},
        stair_spec=spec.record(),
        return_gate=gate.__dict__,
        scene=TWO_STEP,
        rise_m=[0.20, 0.20],
        first_tread_m=0.50,
        first_adoption_ms=list(ADOPTION_MS),
        blend_ms=BLEND_MS,
        lift_ms=RISE_MS,
        rear_margin_window_m=list(REAR_WINDOW_M),
        first_motion_command=[0.0, 0.0, 0.25],
        initial_paused=True,
        initial_stick=[0.0, 0.0],
        telemetry_sample_ms=SAMPLE_MS,
    )
    return replace(
        base,
        job=job,
        assets=dict(base.assets, motion_vm1_contract=vm1, stair_scene=scene, stair_manual=manual),
    )


def build_controller(prepared, motion_source):
    cfg = prepared.assets["stair_manual"]
    stair = cfg["models"]["stair"]
    if file_sha256(stair["checkpoint"]) != stair["sha256"]:
        raise ValueError("Stair checkpoint 在计划后变化")
    source = load_actor_source(stair["checkpoint"])
    for role, loaded in (("stair", source), ("motion", motion_source)):
        pinned = cfg["models"][role]
        payload = loaded.payload
        if (
            loaded.sha256 != pinned["sha256"]
            or payload.get("logical_run_id") != cfg["logical_runs"][role]
            or payload.get("update") != pinned["update"]
            or payload.get("action_version") != pinned["action_contract"]["version"]
            or payload.get("interface_version") != pinned["model_contract"]["interface"]
        ):
            raise ValueError(f"实际 {role} checkpoint 语义或身份不同")
    if motion_source.payload["output_contract"] != prepared.output_contract:
        raise ValueError("实际 Motion 高度中心表或输出合同不同")
    return Controller(
        from_source(source, InferenceSpec.from_record(cfg["stair_spec"])),
        ReturnGate(**cfg["return_gate"]),
    )


@dataclass(eq=False)
class Packet:
    seq: int
    role: str
    tick: int
    command: tuple
    blend_anchor: np.ndarray | None
    blend_fraction: float
    rejected: bool = False
    route_revision: int = 0


class Controller:
    def __init__(self, stair_model, gate):
        self.stair = stair_model.actor
        self.gate = gate
        self.wheel_scale_rad_s = stair_model.spec.output_contract["wheel_scale_rad_s"]
        self.stair_task = atomic.task_vector(torch.empty(0)).numpy()
        self.journal = None
        self.readback = None

    def reset(self, player):
        if self.readback is None:
            self.readback = TwoStepReadback(player)
        self.readback.reset()
        self.reset_id = player.reset_count
        self.state = ManualHandoff(self.gate, player.execution.timing["target_nominal_ms"])
        self.state.observe(self.readback.sample(player))
        self.packet = self.blend = None
        self.seq = 0
        self.state.event("reset", 0)
        self.flush_events()

    def update_pilot(self, player, controls):
        if controls.model_selection is not None:
            if self.state.select_model(controls.model_selection, player.execution.tick):
                self.blend = None
            controls.model_selection = None
        self.state.update_pilot(
            player.execution.tick, controls.vx, controls.yaw, controls.raise_requested
        )
        controls.raise_requested = False

    def command(self, tick, height):
        return self.state.command(self.state.role(tick), tick, height)

    @torch.inference_mode()
    def select(self, player, observation, command):
        e = player.execution
        role = self.state.role(e.tick)
        if role == "Stair":
            observation = observation.copy()
            observation[FRAME_DIM:] = self.stair_task
            physical, logits = self.stair.mean_and_logits(torch.from_numpy(observation[None]))
            raw, target = logits[0].tanh().numpy(), physical[0].numpy()
        else:
            raw = player.actor.mean(torch.from_numpy(observation[None]))[0].numpy()
            target = e.core.decode(raw, float(command[2]))
        new_owner = role != self.state.owner
        automatic = self.state.selection == "Auto"
        anchor = e.core.adopted.copy() if new_owner and automatic else None
        start = e.tick if anchor is not None else None
        if not new_owner and automatic and self.blend is not None:
            anchor, start = self.blend
        fraction = 1.0 if start is None else min(1.0, (e.tick - start + 10) / BLEND_MS)
        request = target if fraction == 1.0 else anchor + fraction * (target - anchor)
        self.seq += 1
        packet = Packet(
            self.seq,
            role,
            e.tick,
            tuple(float(x) for x in command),
            anchor if new_owner else None,
            fraction,
            route_revision=self.state.route_revision,
        )
        if new_owner:
            self.state.event(
                "first_packet",
                e.tick,
                seq=packet.seq,
                actor=role,
                mode=self.state.selection,
                command=packet.command,
                blend_fraction=fraction,
                previous=e.core.adopted.tolist(),
                requested=request.tolist(),
            )
        return role, observation, raw, request, packet

    def admit(self, packet, tick):
        if packet is None:
            return True
        if packet.route_revision != self.state.route_revision:
            return False
        if self.state.selection != "Auto":
            return packet.role == self.state.selection
        if packet.role != "Motion" or self.state.owner != "Stair":
            return True
        if packet.rejected:
            return False
        if self.state.dwell < self.gate.dwell_ms:
            packet.rejected = True
            self.state.event("return_cancelled", tick, seq=packet.seq, reason="support_gate_broke")
            return False
        return True

    def adoption(self, player, controls):
        e = player.execution
        packet = e.adopted_tag
        if packet is None or packet is self.packet:
            return
        self.packet = packet
        if packet.role == self.state.owner:
            return
        self.blend = None if packet.blend_anchor is None else (packet.blend_anchor, packet.tick)
        clear = self.state.adopted(packet.role, e.tick - 1)
        self.state.events[-1].update(
            seq=packet.seq,
            model=self.active_model,
            packet_tick=packet.tick,
            command=packet.command,
            adopted_target=e.core.adopted.tolist(),
            blend_fraction=packet.blend_fraction,
        )
        if clear:
            controls.clear_motion(height=BASE_HEIGHT)

    def observe(self, player):
        self.state.observe(self.readback.sample(player))
        self.flush_events()
        if self.journal is not None and player.execution.tick % SAMPLE_MS == 0:
            self.save_sample(player)

    def save_sample(self, player):
        q = player.data.qpos
        try:
            height = float(q[2] - player.terrain.height(q[None, :2])[0])
        except ValueError:
            height = None
        self.journal.sample(
            dict(
                tick=player.execution.tick,
                reset=self.reset_id,
                height_m=height,
                **self.telemetry(),
                adopted_target=player.execution.core.adopted.tolist(),
            )
        )

    def telemetry(self):
        s, mode = self.state.sample, self.state
        t = s.tick
        return dict(
            owner=mode.owner,
            active_model=self.active_model,
            model_selection=mode.selection,
            passed_steps=mode.completed,
            adopted_command=None if self.packet is None else self.packet.command,
            adopted_packet_seq=None if self.packet is None else self.packet.seq,
            pilot_command=mode.pilot,
            step_forward_m_s=s.vx,
            heading_deg=s.heading_deg,
            rear_margin_m=float(s.wheel_rear.min() - s.edges[0]),
            wheel_rear_from_edge_m=s.wheel_rear[::-1].tolist(),
            wheel_top_N=s.top_N[:, ::-1].tolist(),
            wall_force_N=s.wall_N.tolist(),
            root_position_m=[s.x, s.y, s.z],
            pitch_rad=s.pitch,
            roll_rad=s.roll,
            return_dwell_ms=mode.dwell,
            second_wall_clear=bool(s.clear_of_second),
            raise_block=mode.lift_block(*mode.pilot),
            second_armed=mode.armed_second,
            rise_remaining_ms=None if mode.rise_at is None else max(0, mode.rise_at + RISE_MS - t),
        )

    @property
    def active_model(self):
        return None if self.packet is None else MODEL_LABELS[self.packet.role]

    def flush_events(self):
        if self.journal is not None:
            for event in self.state.events:
                self.journal.event(dict(reset=self.reset_id, **event))
        self.state.events.clear()

    def attach_journal(self, player, journal):
        self.journal = journal
        self.state.event("reset", self.state.sample.tick)
        self.flush_events()
        self.save_sample(player)
        self.journal.flush()

    def close(self):
        if self.journal is not None:
            self.flush_events()
            self.journal.close()
