"""Fixed downhill lane rows integrated with Motion's V4 reset and policy clock."""

from __future__ import annotations

import torch

from native_stand.tasks.motion import downhill as d


class DownhillRuntime:
    def __init__(self, env):
        self.env = env
        self.ids = env.motion_downhill_risers.nonzero(as_tuple=True)[0]
        self.local = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.local[self.ids] = torch.arange(len(self.ids), device=env.device)
        self.progress = d.Progress(env.motion_downhill_risers[self.ids])
        self.origin_y = env.scene.env_origins[self.ids, 1]
        self.horizon_steps = 350 + (self.progress.risers - 1) * 30
        self.contacts = None
        self.wheel_ids = torch.as_tensor(env.wheel_body_ids, device=env.device, dtype=torch.long)

    def open_contacts(self):
        if self.contacts is None:
            from .motion_downhill_contacts import ContactPairs

            self.contacts = ContactPairs(self.env, self.ids)
        return self.contacts

    def close(self):
        if self.contacts is not None:
            self.contacts.close()
            self.contacts = None

    def expand(self, value):
        shape = (self.env.num_envs, *value.shape[1:])
        result = value.new_zeros(shape)
        result[self.ids] = value
        return result

    def sample(self, tick, weight):
        if tick == 0:
            return
        loads, body, guide, invalid = self.open_contacts().read()
        data = self.env.robot.data
        self.progress.native(
            tick,
            loads=loads,
            body=body,
            guide=guide,
            invalid=invalid,
            base_y=data.root_pos_w.torch[self.ids, 1] - self.origin_y,
            wheel_y=data.body_pos_w.torch[self.ids[:, None], self.wheel_ids, 1]
            - self.origin_y[:, None],
            vz=data.root_lin_vel_w.torch[self.ids, 2],
            weight=weight[self.ids],
        )

    def observe(self, tick, valid, weight):
        env = self.env
        ids = self.ids
        data = env.robot.data
        v = data.root_lin_vel_w.torch[ids]
        self.progress.observe(
            tick,
            position=data.root_pos_w.torch[ids, 1],
            speed=v[:, 1],
            lateral=v[:, 0],
            height=env.recovery_snapshot[ids, 6],
            posture=env.standing_snapshot[ids],
            valid=valid[ids],
            weight=weight[ids],
        )

    def outcomes(self, ids, step, terminated):
        local = self.local[ids]
        full = (step[ids] >= self.horizon_steps[local]) & ~terminated
        passed, stats = self.progress.summary(local, terminated=terminated)
        return full, full & passed, stats
