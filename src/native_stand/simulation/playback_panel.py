"""Web input adapter for the existing player loop and existing HTTP service."""

import math
import time
from pathlib import Path
from threading import RLock

from native_stand.students.motion_panel import Plan, ThreadingHTTPServer, handler_for

from .playback import Controls

KEYBOARD_ACCEL_M_S2 = 4.0
KEYBOARD_YAW_ACCEL_RAD_S2 = 4.0


def _ramp_value(start, target, travel):
    delta = target - start
    return target if abs(delta) <= travel else start + math.copysign(travel, delta)


class PlaybackCommands(Plan):
    def __init__(self, plant):
        super().__init__(
            max_speed=4.0,
            max_yaw_speed=4.0,
            backend="Isaac"
            if getattr(plant.plan, "assets", {}).get("engine") == "isaac"
            else "MuJoCo",
        )
        self._lock = RLock()  # Snapshot both the common Plan and the playback gates atomically.
        self.pause_supported = True
        self._paused = True
        self._default_height = self._height = plant.plan.job.control.height_command_m
        self.bounds = plant.plan.output_contract.get(
            "height_command_range_m", [self._height, self._height]
        )
        self.motion_height_bounds = getattr(plant, "motion_height_bounds", None)
        if self.motion_height_bounds is not None:
            self.bounds = self.motion_height_bounds
        self.spawns = list(plant.terrain.spawns) if plant.terrain else ["flat"]
        self._scene_request = None
        self._keyboard_drive = False
        self._quit = False
        self._jump_key = False
        self._jump_pending = False
        self._jump_ready = False
        assets = getattr(plant.plan, "assets", {})
        self.jump_supported = bool(assets.get("relay_inputs"))
        self.stair_manual = bool(assets.get("stair_manual"))
        self.relay_manual = bool(assets.get("relay_manual_models"))
        self.stair_c = assets.get("relay_stair_c")
        if self.stair_c:
            self.bounds = assets["relay_live_motion"]["inference_spec"]["output_contract"][
                "height_command_range_m"
            ]
        if self.stair_manual:
            from native_stand.tasks.stair.manual_playback import MODEL_SELECTIONS

            self.model_selections = MODEL_SELECTIONS
        elif self.relay_manual:
            self.model_selections = (
                "Motion",
                *(role.capitalize() for role in assets["relay_manual_models"]),
                *(("Auto",) if self.stair_c else ()),
            )
        else:
            self.model_selections = ()
        self._drive_epoch = 0
        self._raise_pending = False
        self._default_model = "Auto" if self.stair_c or not self.relay_manual else "Motion"
        self._model_selection = self._default_model
        self._model_selection_pending = self._default_model if self.stair_c else None
        self._model_switch_ready = True
        self._available_models = self.model_selections
        self.recording = plant.recording or (
            self.stair_manual and plant.playback_controller.journal is not None
        )
        self.error = None

    def _zero_motion(self):
        self._target = [0.0, 0.0]
        self._keyboard_drive = False

    def _height_block(self):
        if self._pending["reset"] or self._model_selection_pending is not None:
            return "等待重生或切模完成"
        if self.stair_manual and (
            self._model_selection == "Stair"
            or self._telemetry.get("owner") == "Stair"
            or self._model_selection == "Auto"
            and self._telemetry.get("passed_steps", 0)
        ):
            return "当前台阶阶段使用固定高度"
        if self.jump_supported:
            if not self._model_switch_ready:
                return "接管或回切期间不能修改高度"
            if self._model_selection == "Auto" and self.stair_c:
                return None
            if (
                self.motion_height_bounds is None
                or self.relay_manual
                and self._model_selection != "Motion"
            ):
                return "当前模型使用固定高度"
        if self.bounds[0] == self.bounds[1]:
            return "当前模型使用固定高度"
        return None

    def apply(self, payload):
        allowed = {
            "vx",
            "yaw",
            "keyboard_drive",
            "height",
            "height_step_cm",
            "paused",
            "toggle_pause",
            "stop",
            "reset",
            "scene",
            "quit",
            "jump_key",
            "jump",
            "raise_height",
            "drive_epoch",
            "model_selection",
        }
        if not isinstance(payload, dict) or set(payload) - allowed:
            raise ValueError("播放器收到不支持的命令")
        keyboard = payload.get("keyboard_drive")
        if "keyboard_drive" in payload and (
            not isinstance(keyboard, dict)
            or set(keyboard) != {"vx", "yaw"}
            or "vx" in payload
            or "yaw" in payload
        ):
            raise ValueError("keyboard_drive 需要独立的 vx/yaw 目标")
        values = {k: payload[k] for k in ("vx", "yaw", "height") if k in payload}
        if keyboard is not None:
            values.update(keyboard)
        for k, value in values.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, float | int)
                or not math.isfinite(value)
            ):
                raise ValueError(k + "必须为有限数值")
        if "height" in payload and not self.bounds[0] <= payload["height"] <= self.bounds[1]:
            raise ValueError("height超出模型合同")
        if "height_step_cm" in payload and (
            type(payload["height_step_cm"]) is not int
            or payload["height_step_cm"] not in (-1, 1)
            or "height" in payload
        ):
            raise ValueError("height_step_cm 必须为 -1 或 1，不能同时发送绝对高度")
        height_requested = "height" in payload or "height_step_cm" in payload
        for k in (
            "paused",
            "toggle_pause",
            "stop",
            "reset",
            "quit",
            "jump_key",
            "jump",
            "raise_height",
        ):
            if k in payload and type(payload[k]) is not bool:
                raise ValueError(k + "必须是bool")
        if "toggle_pause" in payload and "paused" in payload:
            raise ValueError("toggle_pause 不能与 paused 同时发送")
        if (payload.get("jump") or payload.get("jump_key")) and not self.jump_supported:
            raise ValueError("当前模型不支持接力跳跃")
        if payload.get("raise_height") and not self.stair_manual:
            raise ValueError("仅 Stair 手动会话支持这一抬升动作")
        if "model_selection" in payload and payload["model_selection"] not in self.model_selections:
            raise ValueError("选模请求未绑定到当前播放器")
        if "scene" in payload and payload["scene"] not in self.spawns:
            raise ValueError("未知地形")
        applied = dict(payload)
        with self._lock:
            selection = payload.get("model_selection", self._model_selection)
            reset = bool(payload.get("reset") or "scene" in payload)
            if height_requested:
                if reset or "model_selection" in payload:
                    raise ValueError("请在重生或切模后单独调整高度")
                if block := self._height_block():
                    raise ValueError(block)
            if "model_selection" in payload:
                motion_override = (
                    self.stair_c and selection == "Motion" and self._available_models == ("Motion",)
                )
                if not self._model_switch_ready and not motion_override:
                    if self.stair_c and self._model_selection == "Auto":
                        raise ValueError("Stair C 正在接管或回切，可直接切回 Motion")
                    raise ValueError("Jump 接管或回切尚未完成")
                if selection not in self._available_models:
                    raise ValueError("先切回 Motion 再启用 Stair C 自动")
            if (
                self.stair_c
                and selection == "Auto"
                and not self._model_switch_ready
                and (values.get("vx") or values.get("yaw"))
            ):
                raise ValueError("Stair C 接管中；交回后重新输入")
            if (
                values.get("vx")
                or values.get("yaw")
                or height_requested
                or payload.get("jump")
                or payload.get("raise_height")
            ) and (
                self._pending["reset"]
                or (
                    (
                        "drive_epoch" in payload
                        or (self.stair_manual or self.stair_c)
                        and (values.get("vx") or values.get("yaw") or height_requested)
                    )
                    and (
                        type(payload.get("drive_epoch")) is not int
                        or payload["drive_epoch"] != self._drive_epoch
                    )
                )
            ):
                raise ValueError("操控已清杆，请松杆后重新输入")
            paused = (
                not self._paused
                if payload.get("toggle_pause")
                else payload.get("paused", self._paused)
            )
            if payload.get("raise_height"):
                if self._paused or paused or reset:
                    raise ValueError("先继续仿真再抬升")
                self._raise_pending = True
            if "model_selection" in payload:
                self._model_selection = self._model_selection_pending = payload["model_selection"]
            for i, k in enumerate(("vx", "yaw")):
                if k in payload:
                    self._keyboard_drive = False
                    self._target[i] = float(payload[k])
            if "height" in payload:
                self._height = float(payload["height"])
            if "height_step_cm" in payload:
                goal = round(self._height + payload["height_step_cm"] * 0.01, 10)
                self._height = min(self.bounds[1], max(self.bounds[0], goal))
                applied["height"] = self._height
            self._paused = paused
            if payload.get("toggle_pause"):
                applied["paused"] = paused
            if "scene" in payload:
                self._scene_request = payload["scene"]
            if reset:
                self._pending["reset"] = True
                self._height = self._default_height
                self._raise_pending = False
                self._model_selection = self._default_model
                self._model_selection_pending = self._default_model if self.stair_c else None
                self._jump_ready = False
            elif (
                self.relay_manual
                and "model_selection" in payload
                and selection not in ("Motion", "Auto")
            ):
                self._height = self._default_height
            if payload.get("quit"):
                self._quit = True
            if (
                reset
                or payload.get("paused") is True
                or payload.get("toggle_pause")
                or payload.get("stop")
                or "model_selection" in payload
                or self._quit
            ):
                self._zero_motion()
                self._jump_pending = False
                self._drive_epoch += 1
            elif (
                self._paused
                or self._pending["reset"]
                or self.relay_manual
                and self._model_selection not in ("Motion", "Auto")
            ):
                if self._keyboard_drive:
                    self._zero_motion()
            elif keyboard is not None:
                self._target = [float(keyboard["vx"]), float(keyboard["yaw"])]
                self._keyboard_drive = True
            key = payload.get("jump_key", self._jump_key)
            requested = payload.get("jump") or (key and not self._jump_key)
            self._jump_key = key
            if self._paused or self._pending["reset"] or self._quit:
                self._jump_pending = False
            if requested:
                accepted = (
                    self._jump_ready
                    and not self._paused
                    and not self._pending["reset"]
                    and not self._quit
                    and not self._jump_pending
                    and not payload.get("stop")
                    and "model_selection" not in payload
                    and (not self.relay_manual or self._model_selection == "Motion")
                )
                self._jump_pending |= accepted
                applied["jump_accepted"] = accepted
            self.requests += 1
        return applied

    def set_relay_gates(self, jump_ready, switch_ready, available=None):
        # The player thread publishes changes to the trigger gate separately
        # from throttled telemetry. HTTP threads never read the physics state.
        models = self.model_selections if available is None else available
        if (jump_ready, switch_ready, models) != (
            self._jump_ready,
            self._model_switch_ready,
            self._available_models,
        ):
            with self._lock:
                self._jump_ready = jump_ready
                self._model_switch_ready = switch_ready
                self._available_models = models
                if not jump_ready:
                    self._jump_pending = False

    def snapshot(self):
        with self._lock:
            result = super().snapshot()
            result.update(
                scenes=self.spawns,
                jump_supported=self.jump_supported,
                jump_ready=self._jump_ready
                and not self._jump_pending
                and not self._pending["reset"],
                disconnect_behavior="保持最后命令；请先停止或暂停再关闭网页",
                height_bounds=self.bounds,
                height_block=self._height_block(),
                drive_epoch=self._drive_epoch,
                recording=self.recording,
                error=self.error,
                stair_manual=self.stair_manual,
                keyboard_ramp=dict(
                    vx_accel_m_s2=KEYBOARD_ACCEL_M_S2, yaw_accel_rad_s2=KEYBOARD_YAW_ACCEL_RAD_S2
                ),
            )
            if self.stair_manual or self.relay_manual:
                result["requested_model_selection"] = self._model_selection
            if self.relay_manual:
                result["model_selections"] = self.model_selections
                if self.stair_c:
                    result["stair_c_variant"] = self.stair_c["variant"]
                    result["available_models"] = self._available_models
        return result

    def clear_motion(self, *, height=None, selected_model=None):
        with self._lock:
            if self._pending["reset"]:
                return
            self._zero_motion()
            if height is not None:
                self._height = height
            if selected_model is not None:
                self._model_selection = selected_model
                self._model_selection_pending = None
                self._jump_pending = False
            self._drive_epoch += 1

    def consume(self):
        with self._lock:
            row = dict(
                vx=self._target[0],
                yaw=self._target[1],
                keyboard_drive=self._keyboard_drive,
                height=self._height,
                paused=self._paused,
                reset=self._pending["reset"],
                scene=self._scene_request,
                quit=self._quit,
                jump=self._jump_pending,
                raise_height=self._raise_pending,
                model_selection=self._model_selection_pending,
            )
            self._pending["reset"] = False
            self._scene_request = None
            self._jump_pending = False
            self._raise_pending = False
            self._model_selection_pending = None
        return row


class WebControls(Controls):
    external_input = True

    def __init__(self, plant):
        super().__init__()
        plant.web_owner = True
        self.plan = PlaybackCommands(plant)
        self.next_read = 0.0
        self.next_publish = 0.0
        self._keyboard_ramp = None
        self._rate_anchor = None
        self._rate = None

    def key(self, keycode):
        # GLFW keyboard never competes with the web command owner.
        pass

    def clear_motion(self, *, height=None, selected_model=None):
        self._keyboard_ramp = None
        super().clear_motion(height=height, selected_model=selected_model)
        self.plan.clear_motion(height=height, selected_model=selected_model)
        self.next_publish = 0.0

    def fault(self, error):
        self.paused = True
        self._keyboard_ramp = None
        self.jump_requested = self.raise_requested = False
        super().clear_motion()
        with self.plan._lock:
            self.plan._paused = True
            self.plan._zero_motion()
            self.plan._drive_epoch += 1
            self.plan._jump_pending = self.plan._raise_pending = False
            self.plan.error = error

    def sync(self, plant):
        if self.plan.jump_supported:
            self.plan.set_relay_gates(
                plant.jump_block() is None,
                not (self.plan.relay_manual or self.plan.motion_height_bounds is not None)
                or plant.model_switch_block() is None,
                plant.selectable_models() if self.plan.stair_c else None,
            )
        now = time.monotonic()
        if self._keyboard_ramp is not None:
            tick, start, goal = self._keyboard_ramp
            elapsed = (plant.execution.tick - tick) * plant.physics_dt
            self.vx = _ramp_value(start[0], goal[0], KEYBOARD_ACCEL_M_S2 * elapsed)
            self.yaw = _ramp_value(start[1], goal[1], KEYBOARD_YAW_ACCEL_RAD_S2 * elapsed)
        if now >= self.next_read:
            row = self.plan.consume()
            target = (row["vx"], row["yaw"])
            if row["keyboard_drive"]:
                if self._keyboard_ramp is None or target != self._keyboard_ramp[2]:
                    self._keyboard_ramp = (plant.execution.tick, (self.vx, self.yaw), target)
            else:
                self._keyboard_ramp = None
                self.vx, self.yaw = target
            self.height = row["height"]
            self.paused, self.quit_requested = row["paused"], row["quit"]
            self.jump_requested = (self.jump_requested or row["jump"]) and not (
                row["paused"] or row["reset"]
            )
            self.raise_requested |= row["raise_height"]
            if row["model_selection"] is not None:
                self.model_selection = row["model_selection"]
            if row["scene"] is not None:
                plant.spawn = row["scene"]
            self.reset_requested |= row["reset"]
            if row["reset"]:
                self.raise_requested = False
                self.model_selection = row["model_selection"]
                with self.plan._lock:
                    self.plan.error = None
                self.next_publish = 0.0
            self.next_read = now + 0.02
        if self.paused or self.reset_requested:
            self._rate_anchor = self._rate = None
        if now >= self.next_publish:
            telemetry = plant.telemetry()
            if self._keyboard_ramp is not None:
                telemetry = dict(telemetry, keyboard_command=[self.vx, self.yaw])
            simulated = telemetry.get("simulation_time_s")
            if simulated is None:
                self._rate_anchor = self._rate = None
            elif not (self.paused or self.reset_requested):
                anchor = self._rate_anchor
                if anchor is None or simulated < anchor[1]:
                    self._rate_anchor = (now, simulated)
                    self._rate = None
                elif now - anchor[0] >= 0.5:
                    self._rate = (simulated - anchor[1]) / (now - anchor[0])
                    self._rate_anchor = (now, simulated)
            self.plan.publish(dict(telemetry, real_time_factor=self._rate))
            self.next_publish = now + 0.1


def start(plan, port, *, host="127.0.0.1"):
    import threading

    html = Path(__file__).with_name("playback_panel.html").read_text()
    script = Path(__file__).with_name("playback_panel.js").read_text()
    html = html.replace("/*PLAYBACK_SCRIPT*/", script)
    server = ThreadingHTTPServer((host, port), handler_for(plan, html))
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True, name="playback-panel")
    thread.start()
    return server, thread
