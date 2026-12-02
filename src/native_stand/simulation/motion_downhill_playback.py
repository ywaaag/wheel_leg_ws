"""Finite downhill play scene using the same triangles as Motion's freeze."""

import xml.etree.ElementTree as ET

import numpy as np

from native_stand.tasks.motion import downhill

from .motion_downhill_geometry import mesh_geometry

SCENE = "downhill10"
_MESH = "motion_downhill_terrain"
_FLEX = "motion_downhill_collision"


def scene_binding(configuration):
    if configuration not in (
        downhill.geometry_configuration(),
        downhill.geometry_configuration(extended_runout=True),
    ):
        raise ValueError("十级下阶播放需要冻结的 Motion 20 cm × 30 cm 场景合同")
    return dict(
        scene=SCENE,
        geometry=configuration,
        risers=downhill.MAX_RISERS,
        total_drop_m=downhill.MAX_RISERS * downhill.RISE_M,
        spawn=dict(name="downhill_top", xy_m=[0.0, -1.1], downhill_axis="+Y"),
    )


class DownhillLane:
    def __init__(self, binding):
        self.binding = binding
        self.points, self.faces = mesh_geometry(
            binding["risers"], runout_m=binding["geometry"]["runout_m"]
        )
        self.low, self.high = np.min(self.points, axis=0), np.max(self.points, axis=0)
        self.default_spawn = binding["spawn"]["name"]
        self.spawns = {self.default_spawn: binding["spawn"]["xy_m"]}

    def author(self, xml, world, scene, *, flat_approaches=False):
        # The vM1 factory removes its infinite plane before authoring the finite lane.
        if world.find("geom[@name='ground']") is not None:
            raise ValueError("十级碰撞场地不能叠加原平面")
        asset = xml.find("asset")
        if asset is None:
            asset = ET.SubElement(xml, "asset")
        vertices = " ".join(str(x) for point in self.points for x in point)
        indices = " ".join(map(str, self.faces))
        ET.SubElement(asset, "mesh", name=_MESH, vertex=vertices, face=indices)
        ET.SubElement(
            world,
            "geom",
            name="ground",
            type="mesh",
            mesh=_MESH,
            contype="0",
            conaffinity="0",
            rgba=".31 .52 .65 1",
        )
        deformable = xml.find("deformable")
        if deformable is None:
            deformable = ET.SubElement(xml, "deformable")
        flex = ET.SubElement(
            deformable,
            "flex",
            name=_FLEX,
            group="5",
            body="world",
            dim="2",
            radius="0",
            vertex=vertices,
            element=indices,
        )
        # Preserve the vM1 approach plane's collision membership; contact tuning
        # is copied from the effective vM1 profile after it has been applied.
        ET.SubElement(flex, "contact", contype="2", conaffinity="1")

    def install(self, model):
        import mujoco

        self.model, self.mj = model, mujoco
        self.flex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, _FLEX)
        ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        if min(self.flex_id, ground) < 0:
            raise ValueError("十级地图缺少实体三角碰撞或显示几何")
        self.ground_ids = [ground]
        self.data = mujoco.MjData(model)
        mujoco.mj_forward(model, self.data)

    def apply_contact_profile(self):
        m, f, g = self.model, self.flex_id, self.ground_ids[0]
        options = ("margin", "condim", "friction", "solref", "solimp")
        for opt in options:
            getattr(m, "flex_" + opt)[f] = getattr(m, "geom_" + opt)[g]
        return {opt: getattr(m, "flex_" + opt)[f].tolist() for opt in options}

    def check_bounds(self, xy):
        xy = np.asarray(xy)
        if (
            xy.shape[-1:] != (2,)
            or not np.isfinite(xy).all()
            or (xy < self.low[:2]).any()
            or (xy > self.high[:2]).any()
        ):
            raise ValueError("已离开十级下阶场地；请重置")

    def height(self, xy):
        xy = np.asarray(xy)
        self.check_bounds(xy)
        origin = np.array([0.0, 0.0, self.high[2] + 1])
        direction = np.array([0.0, 0.0, -1.0])
        heights = []
        for point in xy.reshape(-1, 2):
            origin[:2] = point
            distance = self.mj.mj_rayFlex(
                self.model,
                self.data,
                0,
                False,
                False,
                True,
                False,
                self.flex_id,
                origin,
                direction,
            )
            if distance < 0:
                raise ValueError("十级碰撞场地在此处没有表面")
            heights.append(origin[2] - distance)
        return np.asarray(heights).reshape(xy.shape[:-1])

    def region(self, xy):
        if not np.isfinite(xy).all() or (xy < self.low[:2]).any() or (xy > self.high[:2]).any():
            return "场地外"
        y = xy[1]
        if y < 0:
            return "下阶 · 顶部平台"
        depth = int(y / self.binding["geometry"]["tread_m"]) + 1
        if depth >= self.binding["risers"]:
            return "下阶 · 底部平台"
        return f"下阶 · 第 {depth} 级"

    def robot_geom(self, contact):
        for side in (0, 1):
            if contact.flex[side] == self.flex_id and contact.geom[1 - side] >= 0:
                return int(contact.geom[1 - side])
        return None
