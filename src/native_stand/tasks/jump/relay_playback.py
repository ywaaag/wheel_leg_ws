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

    def switch_block(self, tick):
        if self.owner == "jump":
            return "jump"
        if self.anchor is not None and tick - self.phase_tick < relay.BLEND_MS:
            return "return_blend"
        return None

    def trigger_block(self, tick):
        if block := self.switch_block(tick):
            return block
        if self.owner != "motion":
            return "select_motion"
        if self.count < relay_history.FRAMES:
            return "history"
        return None

    def select_manual(self, owner, tick):
        if self.switch_block(tick) or self.owner == owner:
            return
        self.owner, self.phase_tick, self.anchor = owner, tick, None
        # Keep the real sensor ring; wait for five current Motion frames on re-entry.
        self.count = 0

    def key_edge(self, key):
        rising = key and not self.last_key
        self.last_key = key
        return rising

    def observe(self, frame, tick, key, adopted, *, requested=False):
        before = self.history.last_tick
        self.history.push(frame, tick)
        if self.owner in ("motion", "jump"):
            self.count = min(relay_history.FRAMES, self.count + int(before != tick))
        rising = self.key_edge(key)
        switch = None
        if self.owner == "jump" and tick - self.phase_tick >= self.jump_ms:
            switch = "motion"
        elif (rising or requested) and self.trigger_block(tick) is None:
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
        if self.count < relay_history.FRAMES:
            raise ValueError("Five real 10ms sensor frames are required before Jump")
        return self.history.observation(
            command / command.new_tensor([4.0, 4.0, 0.5]), tick - self.phase_tick, self.jump_ms
        )
