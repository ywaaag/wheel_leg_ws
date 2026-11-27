"""Contact-independent user-key timing for the existing timed relay contract."""

from . import relay, relay_history


class Handover:
    def __init__(self, reference, jump_ms=700):
        self.history = relay_history.History(reference)
        self.jump_ms = jump_ms
        self.reset()

    def reset(self):
        self.history.clear()
        self.count = 0
        self.last_key = False
        self.owner = "motion"
        self.phase_tick = 0
        self.anchor = None
        self.events = []

    def observe(self, frame, tick, key, adopted):
        before = self.history.last_tick
        self.history.push(frame, tick)
        self.count = min(5, self.count + int(before != tick))
        rising = key and not self.last_key
        self.last_key = key
        switch = None
        if self.owner == "jump" and tick - self.phase_tick >= self.jump_ms:
            switch = "motion"
        elif self.owner == "motion" and rising and self.count == 5:
            switch = "jump"
        if switch:
            self.owner, self.phase_tick = switch, tick
            self.anchor = adopted.clone()
            self.events.append(dict(tick=tick, owner=switch))
        return switch

    def target(self, requested, tick):
        if self.anchor is None:
            return requested
        return relay.blend_target(self.anchor, requested, tick - self.phase_tick)

    def jump_observation(self, command, tick):
        if self.count < 5:
            raise ValueError("Five real 10ms sensor frames are required before Jump")
        return self.history.observation(
            command / command.new_tensor([4.0, 4.0, 0.5]), tick - self.phase_tick, self.jump_ms
        )
