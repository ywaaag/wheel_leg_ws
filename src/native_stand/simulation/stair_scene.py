"""SHA-bound horizontal box stairs for the shared player; no control or stepping."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np

from native_stand.artifacts.io import file_sha256, read_json

VERSION = "motion_single_stair020_scene_v1"
TWO_STEP = "two_stairs020_first_tread050_v1"
TWO_STEP_080 = "two_stairs020_first_tread080_v1"
STEP_NAMES = ("motion_stair020", "motion_stair020_second")


def load_scene(config, *, two_step=False, overlay=None):
    if (
        config.get("version") != VERSION
        or config.get("selected_steps") != [1]
        or config.get("asset_x_to_world") != "+Y"
        or config.get("approach_length_m") != 6.0
        or config.get("friction") != [0.5, 0.0, 0.0]
    ):
        raise ValueError("Explicit single 20cm horizontal box scene required")
    for key in ("metadata", "mjcf", "usd"):
        ref = config[key]
        if file_sha256(ref["path"]) != ref["sha256"]:
            raise ValueError("Stair source SHA differs: " + key)
    metadata = read_json(config["metadata"]["path"])
    if (
        metadata.get("units") != "metres"
        or metadata.get("up_axis") != "Z"
        or metadata.get("ascent_direction") != "+X"
        or metadata.get("rise_m") != 0.2
        or metadata.get("tread_length_m") != 5
        or metadata.get("tread_width_m") != 5
        or metadata.get("count") != 3
        or metadata.get("ground_included") is not False
    ):
        raise ValueError("Stair metadata differs from the declared asset")
    xml = ET.parse(config["mjcf"]["path"]).getroot()
    geoms = xml.findall("worldbody/geom")
    if len(geoms) != 3 or len(list(xml.find("worldbody"))) != 3:
        raise ValueError("Three source boxes required; select first without rewriting source")
    for i, geom in enumerate(geoms):
        size = np.fromstring(geom.get("size", ""), sep=" ")
        pos = np.fromstring(geom.get("pos", ""), sep=" ")
        if (
            geom.get("type") != "box"
            or any(
                key in geom.attrib
                for key in ("quat", "euler", "axisangle", "xyaxes", "zaxis", "fromto")
            )
            or size.shape != (3,)
            or pos.shape != (3,)
            or not np.allclose(size, [2.5, 2.5, (i + 1) * 0.1], atol=1e-12, rtol=0)
            or not np.allclose(pos, [2.5 + i * 5, 0, (i + 1) * 0.1], atol=1e-12, rtol=0)
        ):
            raise ValueError("Source MJCF is not the declared horizontal box geometry")
    if overlay not in (None, TWO_STEP, TWO_STEP_080):
        raise ValueError("Unknown Stair overlay identity")
    if two_step or overlay is not None:
        return TwoStepStair(config, overlay=overlay or TWO_STEP)
    return SingleStair(config)


class SingleStair:
    """Asset +X maps to world +Y, matching Motion's nominal forward direction."""

    step_names = STEP_NAMES[:1]
    max_y = 5.0

    def __init__(self, config):
        self.config = config
        self.spawns = {"flat": [0.0, -1.0]}
        self.model = self.data = None

    def author(self, xml, world, scene):
        if world.find("geom[@name='ground']") is None:
            raise ValueError("Stair approach requires the reference plant's Z=0 ground")
        ET.SubElement(
            world,
            "geom",
            name="motion_stair020",
            type="box",
            pos="0 2.5 .1",
            size="2.5 2.5 .1",
            friction=".5 0 0",
            rgba=".35 .5 .62 1",
            contype=world.find("geom[@name='ground']").get("contype", "1"),
            conaffinity=world.find("geom[@name='ground']").get("conaffinity", "1"),
            margin=".002",
        )

    def install(self, model):
        import mujoco

        self.model = model
        # Ray queries exclude the robot, and include only actual static geometry.
        model.geom_group[model.geom_bodyid != 0] = 1
        self.data = mujoco.MjData(model)
        mujoco.mj_forward(model, self.data)
        self.ground_ids = [model.geom(name).id for name in ("ground", *self.step_names)]

    def check_bounds(self, xy):
        xy = np.asarray(xy)
        if (
            xy.shape[-1:] != (2,)
            or not np.isfinite(xy).all()
            or (np.abs(xy[..., 0]) > 2.5).any()
            or (xy[..., 1] < -6).any()
            or (xy[..., 1] > self.max_y).any()
        ):
            raise ValueError("Outside finite stair/approach region; reset required")

    def height(self, xy):
        import mujoco

        xy = np.asarray(xy)
        self.check_bounds(xy)
        if self.model is None:
            raise ValueError("Stair height requires an installed collision model")
        group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        values = []
        for point in xy.reshape(-1, 2):
            geom = np.array([-1], dtype=np.int32)
            distance = mujoco.mj_ray(
                self.model,
                self.data,
                np.r_[point, 2.0],
                np.array([0.0, 0.0, -1.0]),
                group,
                True,
                -1,
                geom,
            )
            if distance < 0 or int(geom[0]) not in self.ground_ids:
                raise ValueError("Actual stair collision height unavailable")
            values.append(2.0 - distance)
        return np.asarray(values).reshape(xy.shape[:-1])

    def region(self, xy):
        try:
            self.check_bounds(xy)
        except ValueError:
            return "outside_collision_map"
        return "stair020_upper" if xy[1] >= 0 else "stair020_approach"


class TwoStepStair(SingleStair):
    """Versioned 20 cm × 2 overlay, leaving the vM1 reference plant intact."""

    step_names = STEP_NAMES
    max_y = 5.5

    def __init__(self, config, *, overlay=TWO_STEP):
        super().__init__(config)
        self.overlay = overlay
        self.first_tread_m = {TWO_STEP: 0.50, TWO_STEP_080: 0.80}[overlay]
        self.max_y = 5.0 + self.first_tread_m
        self.spawns = {"flat": [0.0, -3.4]}

    def author(self, xml, world, scene):
        super().author(xml, world, scene)
        attrs = dict(world.find("geom[@name='motion_stair020']").attrib)
        attrs.update(
            name=STEP_NAMES[1],
            pos=f"0 {2.5 + self.first_tread_m:g} .30",
            size="2.5 2.5 .10",
            rgba=".27 .43 .55 1",
        )
        ET.SubElement(world, "geom", attrib=attrs)

    def install(self, model):
        super().install(model)
        ids = self.ground_ids[1:]
        self.edges = model.geom_pos[ids, 1] - model.geom_size[ids, 1]
        self.tops = model.geom_pos[ids, 2] + model.geom_size[ids, 2]
        if not np.allclose(
            [self.edges, self.tops],
            [[0.0, self.first_tread_m], [0.2, 0.4]],
            rtol=0,
            atol=1e-12,
        ):
            raise ValueError("Two-step collision geometry differs")

    def region(self, xy):
        try:
            self.check_bounds(xy)
        except ValueError:
            return "outside_collision_map"
        return ("stair_approach", "stair_first_tread", "stair_second_tread")[
            int(np.searchsorted(self.edges, xy[1], side="right"))
        ]


def primitive_extent(mj, kind, size, rotation, axis):
    """Exact world-axis support radius for the bound collision primitives."""
    direction = rotation[:, axis, :]
    axial = abs(direction[:, 2])
    sphere = size[:, 0]
    box = (abs(direction) * size).sum(-1)
    cylinder = sphere * np.sqrt(np.maximum(0.0, 1 - axial**2)) + size[:, 1] * axial
    capsule = sphere + size[:, 1] * axial
    return np.where(
        kind == mj.mjtGeom.mjGEOM_BOX,
        box,
        np.where(
            kind == mj.mjtGeom.mjGEOM_CYLINDER,
            cylinder,
            np.where(kind == mj.mjtGeom.mjGEOM_CAPSULE, capsule, sphere),
        ),
    )


class TwoStepReadback:
    """Solved 1 ms contact contributions and post-integration collision geometry."""

    def __init__(self, player):
        self.mj, self.model = mj, m = player.mj, player.model
        self.weight = float(m.body_mass.sum() * -m.opt.gravity[2])
        self.ids = np.flatnonzero(
            (m.geom_bodyid != 0) & ((m.geom_contype | m.geom_conaffinity) != 0)
        )
        self.bodies = [m.body(f"{side}_wheel").id for side in ("left", "right")]
        self.hips = [player.refs[f"{side}_hip_pitch"] for side in ("left", "right")]
        self.wheel_indices = [
            np.flatnonzero(m.geom_bodyid[self.ids] == b).item() for b in self.bodies
        ]
        self.wheels = {int(self.ids[i]): j for j, i in enumerate(self.wheel_indices)}
        self.static = m.geom_bodyid == 0
        self.edges, self.tops = player.terrain.edges, player.terrain.tops
        self.faces = dict(zip(player.terrain.ground_ids[1:], (0, 1), strict=True))
        self.size, self.kind = m.geom_size[self.ids], m.geom_type[self.ids]
        if not np.isin(
            self.kind,
            (
                mj.mjtGeom.mjGEOM_SPHERE,
                mj.mjtGeom.mjGEOM_BOX,
                mj.mjtGeom.mjGEOM_CYLINDER,
                mj.mjtGeom.mjGEOM_CAPSULE,
            ),
        ).all():
            raise ValueError("Stair readback requires physical collision primitives")
        self.force = np.empty(6)
        self.reset()

    def reset(self):
        self.top = np.zeros((2, 2))
        self.riser = np.zeros_like(self.top)
        self.wall = np.zeros(2)
        self.loaded_closed = np.zeros(2, bool)
        self.near_face = np.zeros(2, bool)
        self.up = 0.0

    def solved(self, d):
        self.reset()
        for i, c in enumerate(d.contact):
            a, b = map(int, c.geom)
            if a < 0 or b < 0 or self.static[a] == self.static[b]:
                continue
            surface, body = (a, b) if self.static[a] else (b, a)
            sign = 1 if self.static[a] else -1
            ny, nz = sign * c.frame[1], sign * c.frame[2]
            self.mj.mj_contactForce(self.model, d, i, self.force)
            normal = max(0.0, float(self.force[0]))
            up = max(0.0, nz * normal)
            self.up += up
            step = self.faces.get(surface)
            if step is None:
                continue
            wheel = self.wheels.get(body)
            if (
                ny < -0.7
                and abs(c.pos[1] - self.edges[step]) <= 0.016
                and c.pos[2] < self.tops[step] + 0.005
            ):
                self.near_face[step] |= c.dist <= 0.002
                self.wall[step] += -ny * normal
                self.loaded_closed[step] |= c.dist <= 0 and normal > 0
                if wheel is not None:
                    self.riser[step, wheel] += -ny * normal
            if wheel is not None and nz > 0.7 and abs(c.pos[2] - self.tops[step]) <= 0.022:
                self.top[step, wheel] += up

    def sample(self, player):
        d, mj = player.data, self.mj
        r = d.xmat[player.robot_body].reshape(3, 3)
        forward = -r[:2, 2]
        gravity = -r[2]
        root = d.qpos[:3]
        rotations = d.geom_xmat[self.ids].reshape(-1, 3, 3)
        over_y = primitive_extent(mj, self.kind, self.size, rotations, 1)
        over_z = primitive_extent(mj, self.kind, self.size, rotations, 2)
        positions = d.geom_xpos[self.ids]
        rear = (positions[:, 1] - over_y)[self.wheel_indices]
        front = float((positions[:, 1] + over_y).max())
        return SimpleNamespace(
            tick=player.execution.tick,
            edges=self.edges,
            tops=self.tops,
            weight_N=self.weight,
            top_N=self.top,
            riser_N=self.riser,
            wall_N=self.wall,
            wall_loaded_closed=self.loaded_closed,
            up_N=self.up,
            clear_of_second=not self.near_face[1] and front <= self.edges[1] - 0.003,
            wheel_rear=rear,
            wheel_bottom=(positions[:, 2] - over_z)[self.wheel_indices],
            fore=(d.xpos[self.bodies, :2] - root[:2])
            @ (forward / max(float(np.linalg.norm(forward)), 1e-9)),
            length=np.linalg.norm(d.xpos[self.bodies] - d.xanchor[self.hips], axis=-1),
            x=float(root[0]),
            y=float(root[1]),
            z=float(root[2]),
            vx=float(d.qvel[1]),
            vy=float(d.qvel[0]),
            omega=float(np.linalg.norm(d.qvel[3:6])),
            pitch=float(np.arctan2(gravity[2], -gravity[1])),
            roll=float(np.arctan2(gravity[0], -gravity[1])),
            heading_deg=float(np.degrees(np.arctan2(forward[0], forward[1]))),
            front=front,
        )


def physical_snapshot(player):
    """True geometry and solver forces; never fed to the Actor or decoder."""
    mj, model, data = player.mj, player.model, player.data
    cache = getattr(player, "_stair_geometry_cache", None)
    if cache is None:
        ids = np.flatnonzero(
            (model.geom_bodyid != 0) & ((model.geom_contype | model.geom_conaffinity) != 0)
        )
        names = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, int(b)) for b in model.geom_bodyid]
        wheel_ids = [
            np.array([g for g in ids if names[g] == name]) for name in ("left_wheel", "right_wheel")
        ]
        if any(len(group) != 1 for group in wheel_ids):
            raise ValueError("Stair probe requires one physical cylinder per main wheel")
        if not np.isin(
            model.geom_type[ids],
            [
                mj.mjtGeom.mjGEOM_SPHERE,
                mj.mjtGeom.mjGEOM_BOX,
                mj.mjtGeom.mjGEOM_CYLINDER,
                mj.mjtGeom.mjGEOM_CAPSULE,
            ],
        ).all():
            raise ValueError("Stair whole-body clearance lacks a primitive support implementation")
        player._stair_geometry_cache = cache = ids, names, np.concatenate(wheel_ids)
    ids, names, wheels = cache
    size = model.geom_size[ids]
    kind = model.geom_type[ids]
    rotations = data.geom_xmat[ids].reshape(-1, 3, 3)

    rear = data.geom_xpos[ids, 1] - primitive_extent(mj, kind, size, rotations, 1)
    bottom = data.geom_xpos[ids, 2] - primitive_extent(mj, kind, size, rotations, 2)
    wheel_columns = [int(np.flatnonzero(ids == wheel)[0]) for wheel in wheels]
    upper = np.zeros(2)
    main_riser = 0.0
    riser = guide = forbidden = chassis = self_penetration = terrain_penetration = 0.0
    for index, contact in enumerate(data.contact):
        a, b = map(int, contact.geom)
        if model.geom_bodyid[a] and model.geom_bodyid[b]:
            self_penetration = max(self_penetration, -float(contact.dist))
            continue
        robot, ground = (a, b) if model.geom_bodyid[a] else (b, a)
        if not model.geom_bodyid[robot]:
            continue
        force = np.zeros(6)
        mj.mj_contactForce(model, data, index, force)
        load = max(0.0, float(force[0]))
        terrain_penetration = max(terrain_penetration, -float(contact.dist))
        normal = abs(np.asarray(contact.frame).reshape(3, 3)[0])
        ground_name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, ground)
        if ground_name == "motion_stair020" and normal[1] > 0.7:
            riser += load
            if robot in wheels:
                main_riser += load
        if robot in wheels:
            if ground_name == "motion_stair020" and normal[2] > 0.7 and contact.pos[2] > 0.18:
                upper[int(np.flatnonzero(wheels == robot)[0])] += load
        elif names[robot].startswith("guide_wheel_"):
            guide += load
        elif mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, robot) == "base_collision":
            chassis += load
        else:
            forbidden += load
    return dict(
        wheel_rear_forward_m=rear[wheel_columns],
        wheel_bottom_z_m=bottom[wheel_columns],
        whole_robot_rear_forward_m=float(rear.min()),
        upper_support_N=upper,
        riser_contact_N=riser,
        main_wheel_riser_contact_N=main_riser,
        guide_contact_N=guide,
        chassis_contact_N=chassis,
        forbidden_contact_N=forbidden,
        self_penetration_m=max(0.0, self_penetration),
        terrain_penetration_m=max(0.0, terrain_penetration),
    )
