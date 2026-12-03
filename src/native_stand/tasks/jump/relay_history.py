"""Deployment-visible history of the 22D Motion sensor and adopted-target frame."""

import torch

from native_stand.tasks.motion.encoding import FRAME_DIM, encode_task

FRAMES = 5
ACTOR_DIM = FRAMES * FRAME_DIM + 3 + 2
INTERFACE = "jump_motion22_history5_time115_v1"
ACTION = "jump_relay_history5_centered_150_80_v1"
TICK_MS = 10
MCU_HIDDEN_DIMS = ((160, 128, 64), (192, 96, 64), (256, 128, 64))


class History:
    """Sample once per policy tick, including the Motion ticks before a trigger."""

    def __init__(self, reference):
        self.frames = reference.new_empty((len(reference), FRAMES, FRAME_DIM))
        self.cursor = 0
        self.last_tick = None

    def clear(self):
        self.cursor = 0
        self.last_tick = None

    def push(self, frame, tick):
        if tick == self.last_tick:
            return
        if self.last_tick is None:
            self.frames.copy_(frame[:, None])
        elif tick != self.last_tick + TICK_MS:
            raise ValueError("Jump Actor history skipped a 10 ms policy observation")
        self.frames[:, self.cursor].copy_(frame)
        self.last_tick = tick
        self.cursor = (self.cursor + 1) % FRAMES

    def snapshot(self):
        return self.frames.clone(), self.cursor, self.last_tick

    def restore(self, snapshot):
        frames, self.cursor, self.last_tick = snapshot
        self.frames.copy_(frames)

    def observation(self, normalized_command, elapsed_ms, jump_ms):
        history = torch.cat((self.frames[:, self.cursor :], self.frames[:, : self.cursor]), 1)
        age = normalized_command.new_full((len(history), 1), elapsed_ms * 0.001)
        return torch.cat((history.flatten(1), normalized_command, age, age * (1000 / jump_ms)), -1)


def time33(history_actor_input, command, elapsed_ms, jump_ms):
    """Extract the legacy teacher's exact view from the latest sensed frame."""
    latest = history_actor_input[:, (FRAMES - 1) * FRAME_DIM : FRAMES * FRAME_DIM]
    t = latest.new_full((len(latest), 1), elapsed_ms * 0.001)
    return torch.cat((latest, encode_task(command), t, t * (1000 / jump_ms)), -1)
