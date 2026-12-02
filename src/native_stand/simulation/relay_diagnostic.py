"""Relay playback evidence and bounded first fault readback."""

import math
from collections import deque

import numpy as np
import torch

READBACK = "jump_relay_flat_readback_v1"
FLAT_CONTACT_SOLVER = "relay_flat_contact_halfmm_v1"
FLAT_RECONTACT_SOLVER = "relay_flat_recontact_damped_2mm_v1"
FLAT_RELAY_SOLVERS = (FLAT_CONTACT_SOLVER, FLAT_RECONTACT_SOLVER)

FRAME_WIDTHS = dict(
    jump_owner=0,
    root=13,
    COM=3,
    COMv=3,
    normal=2,
    clearance=2,
    guide_clearance=1,
    guide_contact=1,
    restricted=1,
    spring=2,
    closure=4,
    tilt=2,
    length=2,
    swing=2,
    omega=3,
    q=6,
    dq=6,
    command=3,
    requested=6,
    adopted=6,
    motor=6,
    NET=6,
    spring_difference=6,
)

DRIVE_SIGNALS = dict(
    requested="requested", adopted="adopted", motor="native", NET="NET", spring_difference="extra"
)


class PhysicalFault(ValueError):
    """A measured physical limit, independent of task capability."""


def check_wheel_clearance(clearance):
    from .jump_isaac_scene import PHYSICAL_CONTRACT

    if clearance.min() < -PHYSICAL_CONTRACT["maximum_wheel_penetration_m"]:
        raise PhysicalFault("main_wheel_penetration_over_1mm")


class RelayNonfiniteFault(RuntimeError):
    """The existing relay nonfinite guard tripped; detail is diagnostic only."""

    def __init__(self, detail):
        self.detail = detail
        first = detail["first"]
        where = (
            f"{first['field']} at physics tick {first['physics_tick']}, "
            f"row {first['examples'][0]['row']}"
            if first is not None
            else "source not captured"
        )
        super().__init__(f"Jump relay nonfinite state in {detail['phase']}: {where}")


class RelayNonfiniteTrace:
    """Hold only immutable device packets from the current 10 ms interval."""

    def __init__(self):
        self.samples = deque(maxlen=32)

    def remember(self, physics_tick, control_tick, fields):
        self.samples.append((physics_tick, control_tick, fields))

    def clear(self):
        self.samples.clear()

    def error(self, fault_mask, **scope):
        # Keep the same device gate on the healthy path. Only inspect and copy
        # affected rows after the caller has observed that the guard tripped.
        rows = fault_mask.nonzero(as_tuple=True)[0]
        detail = dict(
            version="jump_relay_nonfinite_v1", flagged_rows=len(rows), first=None, **scope
        )
        for physics_tick, control_tick, fields in self.samples:
            for field, packet in fields.items():
                bad = ~torch.isfinite(packet.index_select(0, rows))
                hit = bad.any(dim=-1).nonzero(as_tuple=True)[0]
                if not len(hit):
                    continue
                selected = rows[hit[:8]]
                values = packet.index_select(0, selected).detach().cpu().tolist()
                detail["first"] = dict(
                    field=field,
                    physics_tick=physics_tick,
                    control_tick=control_tick,
                    rows_at_source=len(hit),
                    examples=[
                        dict(
                            row=row,
                            nonfinite_columns=[
                                i for i, x in enumerate(packet) if not math.isfinite(x)
                            ],
                            values=[x if math.isfinite(x) else str(x) for x in packet],
                        )
                        for row, packet in zip(selected.cpu().tolist(), values, strict=True)
                    ],
                )
                return RelayNonfiniteFault(detail)
        return RelayNonfiniteFault(detail)


class RelayTrace:
    """Capture one solved interval per row, including an initial reset row."""

    def __init__(self, player):
        self.env = player.env
        self.drive = player.execution
        self.scene = self.env.scene
        self.clock = self.scene.actual_ticks
        self.control_clock = self.drive.tick
        self.rows = []
        self.policies = []
        self.pose_reader = player.pose_packet if getattr(player, "capture_enabled", False) else None
        self.poses = []
        self.record()

    def policy(self, observation, raw):
        self.policies.append(
            (
                self.drive.tick - self.control_clock,
                bool(self.drive.jump_owned),
                observation[0].detach().cpu().numpy().copy(),
                raw[0].detach().cpu().numpy().copy(),
            )
        )

    def record(self):
        e, v = self.env, self.drive
        q, dq = e._binding_packet()
        names = tuple(FRAME_WIDTHS)[1:]
        packet = {
            **e.sample,
            "q": q,
            "dq": dq,
            "command": e.command,
            **{key: getattr(v, attr) for key, attr in DRIVE_SIGNALS.items()},
        }
        fields = [packet[k][0].reshape(-1) for k in names]
        width = sum(field.numel() for field in fields)
        if width != sum(FRAME_WIDTHS.values()):
            raise ValueError("Relay physical readback width differs")
        optional = tuple(k for k in ("knee_rad", "support_force_N") if k in packet)
        extras = [packet[k][0].reshape(-1) for k in optional]
        extra_width = sum(field.numel() for field in extras)
        pos, quat = self.pose_reader() if self.pose_reader is not None else (None, None)
        if pos is not None:
            extras.extend((pos.reshape(-1), quat.reshape(-1)))
        packed = torch.cat((*fields, *extras)).detach().cpu().numpy()
        chunks = np.split(packed[:width], np.cumsum([FRAME_WIDTHS[k] for k in names])[:-1])
        row = dict(zip(names, chunks, strict=True))
        tick = self.scene.actual_ticks - self.clock
        row.update(tick=tick, jump_owner=bool(v.jump_owned))
        if optional:
            rest = np.split(
                packed[width : width + extra_width],
                np.cumsum([a.numel() for a in extras[: len(optional)]])[:-1],
            )
            row.update(zip(optional, rest, strict=True))
        if pos is not None:
            i = width + extra_width
            self.poses.append(
                (
                    tick,
                    packed[i : i + pos.numel()].reshape(pos.shape),
                    packed[i + pos.numel() :].reshape(quat.shape),
                )
            )
        self.rows.append(row)
        return row

    def check(self, row):
        from .jump_isaac_scene import PHYSICAL_CONTRACT

        if not all(np.isfinite(value).all() for value in row.values()):
            raise PhysicalFault("nonfinite_physics_readback")
        if row["closure"].max() > PHYSICAL_CONTRACT["maximum_closure_residual_m"]:
            raise PhysicalFault("closure_residual_over_2mm")
        check_wheel_clearance(row["clearance"])
        if row["spring"].min() < 0.15499 or row["spring"].max() > 0.21501:
            raise PhysicalFault("spring_stroke_outside_155_215mm")
        if row["restricted"][0]:
            raise PhysicalFault("restricted_ground_contact")

    def arrays(self):
        result = {k: np.asarray([r[k] for r in self.rows]) for k in self.rows[0]}
        last = result["tick"][-1]
        for owner, width in (("motion", 31), ("jump", 115)):
            rows = [r for r in self.policies if r[1] == (owner == "jump") and r[0] < last]
            result[f"{owner}_policy_tick"] = np.asarray([r[0] for r in rows], dtype=np.int64)
            result[f"{owner}_observation"] = np.asarray([r[2] for r in rows]).reshape(-1, width)
            result[f"{owner}_mean"] = np.asarray([r[3] for r in rows]).reshape(-1, 6)
        return result
