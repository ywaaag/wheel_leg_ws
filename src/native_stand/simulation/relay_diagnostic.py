"""Flat relay evidence from the common player's actual engine and policy clocks."""

import numpy as np
import torch

READBACK = "jump_relay_flat_readback_v1"
FLAT_CONTACT_SOLVER = "relay_flat_contact_halfmm_v1"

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
        packed = torch.cat(tuple(packet[k][0].reshape(-1) for k in names)).detach().cpu().numpy()
        if packed.size != sum(FRAME_WIDTHS.values()):
            raise ValueError("Relay physical readback width differs")
        chunks = np.split(packed, np.cumsum([FRAME_WIDTHS[k] for k in names])[:-1])
        row = dict(zip(names, chunks, strict=True))
        row.update(tick=self.scene.actual_ticks - self.clock, jump_owner=bool(v.jump_owned))
        if "knee_rad" in packet:
            row["knee_rad"] = packet["knee_rad"][0].detach().cpu().numpy().copy()
        self.rows.append(row)
        return row

    def check(self, row):
        from .jump_isaac_scene import PHYSICAL_CONTRACT

        if not all(np.isfinite(value).all() for value in row.values()):
            raise PhysicalFault("nonfinite_physics_readback")
        if row["closure"].max() > PHYSICAL_CONTRACT["maximum_closure_residual_m"]:
            raise PhysicalFault("closure_residual_over_2mm")
        if row["clearance"].min() < -PHYSICAL_CONTRACT["maximum_wheel_penetration_m"]:
            raise PhysicalFault("main_wheel_penetration_over_1mm")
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
