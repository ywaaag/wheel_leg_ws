"""Motion posture safety with a bounded task-specific support exemption."""

import torch

VERSION = "motion31_quality_termination_v1"
CAUSES = (
    "pitch",
    "roll",
    "leg_length_difference",
    "wheel_offset",
    "joint_mirror",
    "height",
    "lost_support",
)


def configuration():
    return {
        "version": VERSION,
        "dt_s": 0.01,
        "controlled_grace_s": 0.5,
        "consecutive_violation_s": 0.25,
        "pitch_soft_zero_rad": 0.35,
        "pitch_soft_motion_rad": 0.45,
        "pitch_hard_rad": 0.70,
        "roll_soft_rad": 0.25,
        "roll_hard_rad": 0.50,
        "leg_difference_soft_m": 0.05,
        "leg_difference_hard_m": 0.10,
        "wheel_offset_soft_m": 0.06,
        "wheel_offset_hard_m": 0.12,
        "mirror_soft_rad": 0.30,
        "mirror_hard_rad": 0.60,
        "height_soft_band_m": [0.26, 0.42],
        "height_hard_band_m": [0.20, 0.50],
        "contact_threshold_n": 2.0,
        "both_wheels_lost_consecutive_s": 0.20,
        "termination": "consecutive soft violations after grace; hard violations immediately during controlled valid policy steps",
        "scope": "native posture and measured hip-wheel geometry; no action or physical override",
        "failure_event_reward": -1.0,
        "failure_reward_dt_scaled": False,
        "failed_transition_actor_valid": "preserve pre-action mask",
        "bootstrap": "task terminated has no bootstrap; normal timeout only bootstraps",
        "terminal_priority": "runtime/physical/task termination overrides simultaneous normal timeout",
    }


class QualityTermination:
    def __init__(self, n, device, config):
        if config != configuration():
            raise ValueError("Motion quality termination declaration differs")
        self.config = config
        self.ticks = torch.zeros(n, len(CAUSES), device=device, dtype=torch.long)
        self.age = torch.zeros(n, device=device, dtype=torch.long)
        self.sent = torch.zeros(n, device=device, dtype=torch.bool)

    def reset(self, ids):
        self.ticks[ids] = 0
        self.age[ids] = 0
        self.sent[ids] = False

    def observe(
        self,
        *,
        posture,
        height,
        wheel_offset,
        contacts,
        target,
        controlled,
        valid,
        support_grace=None,
    ):
        c = self.config
        n = len(self.age)
        if (
            posture.shape != (n, 10)
            or height.shape != (n,)
            or wheel_offset.shape != (n,)
            or contacts.shape != (n, 2)
            or target.shape != (n, 2)
        ):
            raise ValueError("quality observation shape differs")
        if (
            controlled.shape != (n,)
            or valid.shape != (n,)
            or controlled.dtype != torch.bool
            or valid.dtype != torch.bool
        ):
            raise ValueError("quality control masks differ")
        active = controlled & valid & ~self.sent
        self.age += active
        pitch = posture[:, 0].abs()
        roll = posture[:, 1].abs()
        leg = (posture[:, 2] - posture[:, 3]).abs()
        wheel = wheel_offset.abs()
        mirror = posture[:, 4:6].abs().amax(-1)
        pitch_limit = torch.where(
            (target != 0).any(-1),
            pitch.new_tensor(c["pitch_soft_motion_rad"]),
            pitch.new_tensor(c["pitch_soft_zero_rad"]),
        )
        soft = torch.stack(
            (
                pitch > pitch_limit,
                roll > c["roll_soft_rad"],
                leg > c["leg_difference_soft_m"],
                wheel > c["wheel_offset_soft_m"],
                mirror > c["mirror_soft_rad"],
                (height < c["height_soft_band_m"][0]) | (height > c["height_soft_band_m"][1]),
                (contacts <= c["contact_threshold_n"]).all(-1),
            ),
            -1,
        )
        if support_grace is not None:
            soft[:, -1] &= ~support_grace
        hard = torch.stack(
            (
                pitch > c["pitch_hard_rad"],
                roll > c["roll_hard_rad"],
                leg > c["leg_difference_hard_m"],
                wheel > c["wheel_offset_hard_m"],
                mirror > c["mirror_hard_rad"],
                (height < c["height_hard_band_m"][0]) | (height > c["height_hard_band_m"][1]),
                torch.zeros_like(active),
            ),
            -1,
        )
        eligible = active & (self.age * c["dt_s"] > c["controlled_grace_s"])
        # Keep the persistent normal buffer across inference rollouts and eager resets.
        self.ticks.copy_(torch.where(soft & eligible[:, None], self.ticks + 1, 0))
        limits = self.ticks.new_tensor(
            [round(c["consecutive_violation_s"] / c["dt_s"])] * 6
            + [round(c["both_wheels_lost_consecutive_s"] / c["dt_s"])]
        )
        causes = (hard | ((self.ticks >= limits) & eligible[:, None])) & active[:, None]
        failed = causes.any(-1)
        self.sent |= failed
        return {
            "terminated": failed,
            "causes": causes,
            "consecutive_s": self.ticks * c["dt_s"],
            "controlled_age_s": self.age * c["dt_s"],
        }
