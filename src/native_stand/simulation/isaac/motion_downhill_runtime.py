"""Fixed downhill lane rows integrated with Motion's V4 reset and policy clock."""

from __future__ import annotations

import torch

from native_stand.tasks.motion import downhill as d
from native_stand.tasks.motion import unified_level as u


class DownhillRuntime:
    def __init__(self, env):
        self.env = env
        self.ids = env.motion_downhill_risers.nonzero(as_tuple=True)[0]
        self.local = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.local[self.ids] = torch.arange(len(self.ids), device=env.device)
        stage = env.stage_spec
        self.progressive = stage["command_program_version"] in u.PROGRESSIVE_PROGRAMS
        self.outcome = stage["command_program_version"] == u.OUTCOME_PROGRAM
        risers = env.motion_downhill_risers[self.ids]
        if self.progressive:
            slots = torch.as_tensor(stage["sampling_slots"], device=env.device)[self.ids]
            speed = torch.as_tensor(stage["commands"], device=env.device)[slots, 0]
            first = torch.as_tensor(stage["downhill_start_treads"], device=env.device)[slots]
            self.progress = d.Progress(risers, speed=speed, start_tread=first, outcome=self.outcome)
            distance = torch.where(first > 0, d.TRANSITION_SPAWN_M[1], d.SPAWN_DISTANCE_M[1])
            distance += (risers - first - 1) * d.TREAD_M
            # Budget for the commanded traversal plus fall, rolling recovery
            # and approach transients. Short-start cohorts have their own cap.
            extra = 300 if self.outcome else 200
            self.horizon_steps = (extra + 100 * distance / speed.abs()).ceil().long()
        else:
            self.progress = d.Progress(risers)
            self.horizon_steps = 350 + (risers - 1) * 30
        self.origin_y = env.scene.env_origins[self.ids, 1]
        self.origin_z = env.scene.env_origins[self.ids, 2]
        self.contacts = None
        self.wheel_ids = torch.as_tensor(env.wheel_body_ids, device=env.device, dtype=torch.long)

    def due(self, step):
        p = self.progress
        expired = step[self.ids] >= self.horizon_steps
        if not self.outcome:
            return expired
        # Once the whole robot has crossed into the runout, the actual
        # arrival starts its own clock instead of inheriting a reset deadline.
        now = self.env.motion_timing.tick
        return (p.final_tick >= 0) | torch.where(
            p.runout_reached, now - p.runout_tick >= d.RUNOUT_DEADLINE_MS, expired
        )

    def open_contacts(self):
        if self.contacts is None:
            from .motion_downhill_contacts import ContactPairs

            self.contacts = ContactPairs(self.env, self.ids, track_runout=self.outcome)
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
        contacts = self.open_contacts()
        loads, body, guide, invalid = contacts.read()
        data = self.env.robot.data
        root = data.root_pos_w.torch[self.ids]
        self.progress.native(
            tick,
            loads=loads,
            body=body,
            guide=guide,
            invalid=invalid,
            base_y=root[:, 1] - self.origin_y,
            wheel_y=data.body_pos_w.torch[self.ids[:, None], self.wheel_ids, 1]
            - self.origin_y[:, None],
            vz=data.root_lin_vel_w.torch[self.ids, 2],
            weight=weight[self.ids],
            base_z=root[:, 2] - self.origin_z if self.progressive else None,
            runout_load=contacts.runout_load,
        )

    def observe(self, tick, valid, weight):
        env = self.env
        ids = self.ids
        data = env.robot.data
        v = data.root_lin_vel_w.torch[ids]
        self.progress.observe(
            tick,
            position=data.root_pos_w.torch[ids, 1],
            speed=env.recovery_snapshot[ids, 7] if self.outcome else v[:, 1],
            lateral=v[:, 0],
            height=env.recovery_snapshot[ids, 6],
            posture=env.standing_snapshot[ids],
            valid=valid[ids],
            weight=weight[ids],
            lane_speed=v[:, 1] if self.outcome else None,
        )

    def outcomes(self, ids, step, terminated):
        local = self.local[ids]
        full = self.due(step)[local] & ~terminated
        passed, stats = self.progress.summary(local, terminated=terminated)
        return full, full & passed, stats
