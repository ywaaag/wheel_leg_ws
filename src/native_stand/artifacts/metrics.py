"""精简标量曲线：metrics.jsonl与TensorBoard使用同一批记录。

预算计数以运行状态为准，这里只写展示用的稀疏标量。
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .io import append_jsonl

SCALAR_KEYS = (
    "update",
    "actual_updates",
    "samples",
    "reward_mean",
    "episode_completed",
    "nonzero_rewards",
    "value_loss",
    "surrogate",
    "entropy",
    "kl",
    "clip_fraction",
    "actor_gradient_norm",
    "critic_gradient_norm",
    "critic_warmup",
    "actor_optimizer_steps",
    "critic_optimizer_steps",
    "accepted_KL_peak",
    "actor_backtracks",
    "seconds_per_update",
    "rollout_seconds",
    "returns_seconds",
    "diagnostics_seconds",
    "learning_seconds",
    "peak_memory_allocated_bytes",
    "peak_memory_reserved_bytes",
    "actor_lr",
    "actor_next_lr",
    "exploration_leg_rad",
    "exploration_wheel_rad_s",
    "critic_lr",
    "stair_owned_samples",
    "non_stair_samples",
    "frozen_motion_catchup_steps",
    "valid_actor_samples",
    "motion_controller_rows",
    "motion_controller_dense_baseline_rows",
    "joined_observation_checks",
)


# Small, opt-in reporting summaries; TensorBoard still consumes scalars only.
PERFORMANCE_KEYS = (
    "performance_seconds",
    "performance_counters",
    "performance_parents",
    "performance_clocks",
    "initialization_measurement",
    "saved_this_update",
    "whole_update_wall_seconds_before_metrics",
    "previous_metrics_write_seconds",
    "stage_mean_wall_seconds",
    "jump_episode_window",
    "jump_phase_seconds",
    "jump_relay",
    "jump_relay_course",
    "stair_ended_episodes",
    "stair_training_window",
    "stair_settled_telemetry",
    "stair_startup_gate",
    "stair_frozen_approach_episodes",
    "stair_paired_rollout",
    "stair_phase2a",
)

RELAY_FORM_SCALARS = (
    "max_leg_length_diff_m",
    "max_swing_diff_rad",
    "max_hip_mirror_error_rad",
    "max_active_mirror_error_rad",
    "max_jump_roll_rad",
    "max_jump_pitch_rad",
    "jump_roll_rms_rad",
    "jump_pitch_rms_rad",
)

RELAY_BOARD_FIELDS = {
    "rates": (
        "takeoff_rate",
        "catch_rate",
        "catch_given_takeoff_rate",
        "plant_fault_rate",
        "entry_near_command_rate",
        "symmetric_takeoff_rate",
        "level_takeoff_rate",
        "quality_catch_rate",
        "tuck_given_takeoff_rate",
        "caught_tuck_rate",
        "quality_virtual_clear_rate",
        "high_actual_entry_rate",
        "high_jump_short_missed_rate",
        "short_shadow_false_positive_rate",
        "moving_command_fraction",
    ),
    "means": (
        "COM_rise_m",
        "wheel_clearance_m",
        "whole_clearance_m",
        "caught_whole_clearance_m",
        "caught_COM_rise_m",
        "supported_launch_lead_reward",
        "entry_speed_abs_error_m_s",
        "failed_return",
        "catch_form_quality",
        "tuck_score",
        "ascent_min_main_to_guide_gap_m",
        "ascent_min_longer_leg_m",
        "caught_ascent_main_to_guide_gap_m",
        "caught_clearance_span_m",
        "tuck_window_min_main_to_guide_gap_m",
        "tuck_window_min_longer_leg_m",
        "caught_tuck_window_main_to_guide_gap_m",
        "aligned_clearance_m",
        "caught_aligned_clearance_m",
        "high_speed_actual_entry_m_s",
        "high_speed_entry_in_1p8_to_2p0",
        "motion_stable_onset_ms",
        "takeoff_up_m_s",
        "speed_2mps_spring_compression_m",
        "speed_2mps_supported_positive_work_J",
        "speed_2mps_fresh_extension_work_J",
        "speed_2mps_first_touchdown_ms",
        *RELAY_FORM_SCALARS,
    ),
    "maxima": (
        "COM_rise_m",
        "wheel_clearance_m",
        "whole_clearance_m",
        "caught_whole_clearance_m",
        "failed_return",
        "process_cost",
        "aligned_clearance_m",
        "high_speed_entry_shortfall_m_s",
        *RELAY_FORM_SCALARS,
    ),
    "counts": (
        "failed_positive_return",
        "high_jump_full_caught",
        "high_jump_short_missed",
        "short_shadow_caught",
        "short_shadow_false_positive",
        "short_shadow_paired",
        "height_anchor_caught_dual_height",
    ),
    "percentiles": ("impact_peak_p50_BW", "impact_peak_p90_BW"),
}


def _relay_scalars(record):
    relay = record.get("jump_relay")
    if isinstance(relay, Mapping):
        for group, fields in RELAY_BOARD_FIELDS.items():
            group_values = relay.get(group, {})
            for key in fields:
                yield f"jump_relay/{group}/{key}", group_values.get(key)
        for key in (
            "stage_used",
            "approach_ms",
            "catch_executed_ms",
            "height_target_m",
            "whole_clearance_target_m",
        ):
            yield f"jump_relay/{key}", relay.get(key)
        robust = relay.get("field_robustness")
        if isinstance(robust, Mapping):
            scope = robust["overall"]
            for key in (
                "charge_missing_ms",
                "charge_recontact_speed_m_s",
                "heading_peak_deg",
                "landing_down_m_s",
                "landing_bounce_m_s",
                "failure_discounted_return",
                "process_debit",
                "jump_side_speed_peak_m_s",
                "landing_side_speed_m_s",
                "landing_roll_deg",
                "final_approach_to_ground_roll_peak_deg",
                "handoff_side_speed_m_s",
                "handoff_roll_deg",
                "first_touch_ms",
            ):
                item = scope.get(key) or {}
                for statistic in ("mean", "max"):
                    yield f"jump_relay/field/{statistic}/{key}", item.get(statistic)
            for key in ("impact_peak_p50_BW", "impact_peak_p90_BW"):
                yield f"jump_relay/field/{key}", scope.get(key)
            for key in ("by_speed", "by_age"):
                axis = "command_m_s" if key == "by_speed" else "actor_age_ms"
                for row in robust[key]:
                    if row["attempted"]:
                        yield (
                            f"jump_relay/field/{key}/{row[axis]}/catch_rate",
                            (row["caught"] / row["attempted"]),
                        )
            for kind, row in robust.get("exact_2mps_by_entry_conditions", {}).items():
                if row["attempted"]:
                    for metric in ("entry_ready", "return_lateral_le_0p15", "touch_after_850ms"):
                        yield (
                            f"jump_relay/field/exact_2mps/{kind}/{metric}_rate",
                            row[metric] / row["attempted"],
                        )
    course = record.get("jump_relay_course")
    if isinstance(course, Mapping):
        yield "jump_relay/course_level", course.get("level")


class MetricsWriter:
    """按配置间隔写入一条精简记录，并复用同一行驱动TensorBoard。"""

    def __init__(
        self,
        path: str | Path,
        *,
        every_updates: int = 10,
        tensorboard: bool = True,
        stage: str | None = None,
    ):
        if every_updates < 1:
            raise ValueError("metrics_every_updates必须至少为1")
        self.path = Path(path)
        self.stage = stage
        self.every_updates = every_updates
        self.rows_written = 0
        self._last_update = 0
        self._board = None
        if tensorboard:
            logdir = self.path.parent / "tensorboard"
            logdir.mkdir(parents=True, exist_ok=True)
            from torch.utils.tensorboard import SummaryWriter

            self._board = SummaryWriter(str(logdir), flush_secs=30)

    def due(self, update: int) -> bool:
        return update % self.every_updates == 0

    def write(self, row: Mapping[str, Any], *, force: bool = False) -> bool:
        """写一条记录；未到期且非force时返回False。"""
        update = int(row.get("update", 0))
        if not force and not self.due(update):
            return False
        record = {key: row[key] for key in (*SCALAR_KEYS, *PERFORMANCE_KEYS) if key in row}
        record["update"] = update
        if self.stage is not None:
            record["stage"] = self.stage
        append_jsonl(self.path, [record])
        self.rows_written += 1
        self._last_update = update
        if self._board is not None:
            for key, value in (*record.items(), *_relay_scalars(record)):
                if key != "update" and isinstance(value, int | float):
                    self._board.add_scalar(key, float(value), update)
        return True

    def close(self) -> None:
        if self._board is not None:
            self._board.flush()
            self._board.close()
            self._board = None
