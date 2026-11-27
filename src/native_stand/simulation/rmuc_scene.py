"""Read-only RM arena overlay for the shared player, preserving triangle flex."""

import copy
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from native_stand.artifacts.io import file_sha256, read_json


def scene_config(directory=None):
    config = read_json(Path(__file__).with_suffix(".json"))
    folder = (
        Path(directory)
        if directory
        else Path(
            os.environ.get("WHEEL_LEG_DATA_ROOT", str(Path.home() / "wheel_leg_training_data"))
        )
        / config["relative_directory"]
    )
    result = dict(config, directory=str(folder.resolve()))
    for name, sha in config["files"].items():
        if file_sha256(folder / name) != sha:
            raise ValueError("RM地图资产SHA不同: " + name)
    return result


class Arena:
    def __init__(self, config):
        self.config = config
        self.folder = Path(config["directory"])
        for name, sha in config["files"].items():
            if file_sha256(self.folder / name) != sha:
                raise ValueError("RM地图资产在计划后发生变化: " + name)
        self.tree = ET.parse(self.folder / "rmuc_2027.mjcf.xml").getroot()
        flex = self.tree.find("deformable/flex")
        if flex is None or flex.get("radius") != "0" or flex.get("body") != "world":
            raise ValueError("RM地图需要原始world固定三角flex")
        vertices = np.fromstring(flex.get("vertex"), sep=" ").reshape(-1, 3)
        self.low, self.high = vertices.min(axis=0), vertices.max(axis=0)
        self.spawns = {"flat": config["spawn_xy"]}
        self.model = None

    def author(self, xml, world, scene, *, flat_approaches=False):
        # Import only geometry: retain robot timestep, gravity and controller.
        asset = xml.find("asset")
        if asset is None:
            asset = ET.SubElement(xml, "asset")
        for node in self.tree.find("asset"):
            node = copy.deepcopy(node)
            if node.get("file"):
                node.set("file", str(self.folder / node.get("file")))
            asset.append(node)
        for node in self.tree.find("worldbody"):
            node = copy.deepcopy(node)
            node.set("group", "0")  # ray-only visual triangles; collision stays flex
            world.append(node)
        xml.append(copy.deepcopy(self.tree.find("deformable")))
        ET.SubElement(world, "light", pos="2 2 8", dir="0 0 -1", directional="true")

    def install(self, model):
        import mujoco

        self.model = model
        model.geom_group[model.geom_bodyid != 0] = 1
        self.data = mujoco.MjData(model)
        mujoco.mj_forward(model, self.data)
        self.ground_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "arena_visual")]
        self.flex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, "arena_collision")
        if min(*self.ground_ids, self.flex_id) < 0:
            raise ValueError("RM地图缺少实际碰撞或同源射线几何")

    def height(self, xy):
        import mujoco

        xy = np.asarray(xy)
        self.check_bounds(xy)
        if self.model is None:
            raise ValueError("RM地图尚未安装碰撞模型")
        top = float(self.high[2] + 1)
        values = []
        for point in xy.reshape(-1, 2):
            geom = np.array([-1], dtype=np.int32)
            distance = mujoco.mj_ray(
                self.model,
                self.data,
                np.r_[point, top],
                np.array([0.0, 0.0, -1.0]),
                np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),
                True,
                -1,
                geom,
            )
            if distance < 0 or geom[0] not in self.ground_ids:
                raise ValueError("RM地图此处无碰撞表面；不外推平面")
            values.append(top - distance)
        return np.asarray(values).reshape(xy.shape[:-1])

    def check_bounds(self, xy):
        xy = np.asarray(xy)
        if not np.isfinite(xy).all() or (xy < self.low[:2]).any() or (xy > self.high[:2]).any():
            raise ValueError("离开有限RM地图；请重置")

    def region(self, xy):
        return self.config["version"]

    def robot_geom(self, contact):
        for side in (0, 1):
            if contact.flex[side] == self.flex_id and contact.geom[1 - side] >= 0:
                return int(contact.geom[1 - side])
        return None
