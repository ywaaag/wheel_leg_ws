"""Contact and geometry readback on the 1 ms V4 playback clock."""

from types import SimpleNamespace

import numpy as np

from .stair_scene import primitive_extent


class StairProbeReadback:
    def __init__(self, player):
        self.mj, self.model = player.mj, player.model
        m = self.model
        self.weight = float(m.body_mass.sum() * -m.opt.gravity[2])
        self.ids = np.flatnonzero(
            (m.geom_bodyid != 0) & ((m.geom_contype | m.geom_conaffinity) != 0)
        )
        # Telemetry is geometric L/R; actor and host arrays stay in their own order.
        self.bodies = [m.body(f"{side}_wheel").id for side in ("right", "left")]
        self.wheel_columns = [
            np.flatnonzero(m.geom_bodyid[self.ids] == b).item() for b in self.bodies
        ]
        self.wheel_geoms = self.ids[self.wheel_columns]
        self.wheels = {int(g): j for j, g in enumerate(self.wheel_geoms)}
        self.hips = [player.refs[f"{side}_hip_pitch"] for side in ("right", "left")]
        self.static = m.geom_bodyid == 0
        self.flat = player.terrain is None
        if self.flat:
            ground = m.geom("ground").id
            if m.geom_type[ground] != self.mj.mjtGeom.mjGEOM_PLANE or self.static.sum() != 1:
                raise ValueError("Stair negative control requires a plane as its only static geom")
            self.ground_ids = [ground]
            self.edges = self.tops = np.zeros(1)
            self.faces = {ground: 0}
        else:
            self.ground_ids = player.terrain.ground_ids
            self.edges, self.tops = [
                m.geom_pos[self.ground_ids[1:], axis]
                + sign * m.geom_size[self.ground_ids[1:], axis]
                for axis, sign in ((1, -1), (2, 1))
            ]
            self.faces = {g: i for i, g in enumerate(self.ground_ids[1:])}
        self.size, self.kind = m.geom_size[self.ids], m.geom_type[self.ids]
        self.force = np.empty(6)
        self.wheel_self_body_contacts = 0
        self.base_geoms = set(self.ids[m.geom_bodyid[self.ids] == player.robot_body])
        self.empty = dict(
            up=0.0,
            chassis_up=0.0,
            chassis_normal=0.0,
            top_N=np.zeros((len(self.tops), 2)),
            riser_N=np.zeros((len(self.tops), 2)),
            wall_N=np.zeros(len(self.tops)),
            near_face=np.zeros(len(self.tops), bool),
            closed=[],
        )
        self.integrated = self.empty

    def geometry_names(self):
        return [
            dict(
                id=i,
                geom=self.mj.mj_id2name(self.model, self.mj.mjtObj.mjOBJ_GEOM, i),
                body=self.model.body(self.model.geom_bodyid[i]).name,
                chassis=i in self.base_geoms,
                main_wheel=self.wheels.get(i),
            )
            for i in range(self.model.ngeom)
        ]

    def forces(self, data, *, details=False):
        m = self.model
        tread = np.zeros_like(self.empty["top_N"])
        riser = np.zeros_like(tread)
        wall = np.zeros(len(self.tops))
        near = np.zeros(len(self.tops), bool)
        contacts = []
        up_sum = chassis_up = chassis_normal = 0.0
        for i, c in enumerate(data.contact):
            a, b = map(int, c.geom)
            if min(a, b) < 0:
                continue
            if self.static[a] == self.static[b]:
                if details and not self.static[a] and (a in self.wheels or b in self.wheels):
                    self.mj.mj_contactForce(m, data, i, self.force)
                    self.wheel_self_body_contacts += self.force[0] > 0.05
                continue
            surface, robot = (a, b) if self.static[a] else (b, a)
            sign = 1 if self.static[a] else -1
            ny, nz = sign * c.frame[1], sign * c.frame[2]
            self.mj.mj_contactForce(m, data, i, self.force)
            normal = max(0.0, float(self.force[0]))
            up = max(0.0, nz * normal)
            up_sum += up
            if robot in self.base_geoms:
                chassis_up += up
                chassis_normal += normal
            step = self.faces.get(surface)
            wheel = self.wheels.get(robot)
            face = (
                not self.flat
                and step is not None
                and ny < -0.7
                and abs(c.pos[1] - self.edges[step]) <= 0.016
                and c.pos[2] < self.tops[step] + 0.005
            )
            on_top = step is not None and nz > 0.7 and abs(c.pos[2] - self.tops[step]) <= 0.022
            if face:
                wall[step] += -ny * normal
                near[step] |= c.dist <= 0.002
                if wheel is not None:
                    riser[step, wheel] += -ny * normal
            if on_top and wheel is not None:
                tread[step, wheel] += up
            # Keep named forceful non-wheel contacts, and wheel contacts on the stairs.
            if details and normal >= 0.05 and (wheel is None or step is not None):
                contact = (
                    surface,
                    robot,
                    1 if face else 2 if on_top else 3 if step is not None else 0,
                    normal,
                    up,
                    float(c.dist),
                    *map(float, c.pos),
                    float(ny),
                    float(nz),
                    *map(float, data.geom_xpos[robot]),
                )
                contacts.append(contact)
        return dict(
            top_N=tread,
            riser_N=riser,
            wall_N=wall,
            near_face=near,
            up=up_sum,
            chassis_up=chassis_up,
            chassis_normal=chassis_normal,
            closed=contacts,
        )

    def solved(self, data):
        # mj_step leaves contacts at the configuration used for this integration.
        self.integrated = self.forces(data, details=True)

    def effective_wheel_contacts(self, data):
        """Read the combined, active pair parameters rather than assuming a mix."""
        pairs = {}
        for c in data.contact:
            for a, b in ((int(c.geom[0]), int(c.geom[1])), (int(c.geom[1]), int(c.geom[0]))):
                if a in self.wheels and b >= 0 and self.static[b]:
                    pairs[f"{a}:{b}"] = dict(
                        solref=c.solref.tolist(),
                        solimp=c.solimp.tolist(),
                        inclusion_margin_m=float(c.includemargin),
                        dim=int(c.dim),
                    )
        return pairs

    def sample(self, player):
        d, mj = player.data, self.mj
        r = d.xmat[player.robot_body].reshape(3, 3)
        forward = -r[:2, 2]
        gravity = -r[2]
        root = d.qpos[:3]
        rotations = d.geom_xmat[self.ids].reshape(-1, 3, 3)
        y_extent = primitive_extent(mj, self.kind, self.size, rotations, 1)
        z_extent = primitive_extent(mj, self.kind, self.size, rotations, 2)
        positions = d.geom_xpos[self.ids]
        rear = positions[:, 1] - y_extent
        center = float(d.subtree_com[player.robot_body, 2])
        return SimpleNamespace(
            tick=player.execution.tick,
            x=float(root[0]),
            y=float(root[1]),
            z=float(root[2]),
            com_z=center,
            vz=float(d.qvel[2]),
            vx=float(d.qvel[1]),
            vy=float(d.qvel[0]),
            omega=float(np.linalg.norm(d.qvel[3:6])),
            pitch=float(np.arctan2(gravity[2], -gravity[1])),
            roll=float(np.arctan2(gravity[0], -gravity[1])),
            heading=float(np.degrees(np.arctan2(forward[0], forward[1]))),
            front=float((positions[:, 1] + y_extent).max()),
            rear=float(rear.min()),
            wheel_rear=rear[self.wheel_columns],
            wheel_bottom=(positions[:, 2] - z_extent)[self.wheel_columns],
            fore=(d.xpos[self.bodies, :2] - root[:2])
            @ (forward / max(float(np.linalg.norm(forward)), 1e-9)),
            length=np.linalg.norm(d.xpos[self.bodies] - d.xanchor[self.hips], axis=-1),
            **self.integrated,
        )


CONTACT_FIELDS = (
    "tick",
    "surface_id",
    "robot_geom_id",
    "surface_class",
    "normal_N",
    "up_N",
    "signed_distance_m",
    "x_m",
    "y_m",
    "z_m",
    "normal_forward",
    "normal_up",
    "robot_geom_x_m",
    "robot_geom_y_m",
    "robot_geom_z_m",
)
