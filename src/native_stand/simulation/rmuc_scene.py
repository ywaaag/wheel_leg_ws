"""Read-only RM arena overlay for the shared player, preserving triangle flex."""

import copy
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from native_stand.artifacts.io import file_sha256, read_json

COLLISION_MODES = ("original", "static-cache")
STATIC_CACHE_RUNTIMES = ("3.8.0+wheelleg.rm1", "3.8.0+wheelleg.rm2", "3.8.0+wheelleg.rm3")
_CACHE_MARKER = "wheel_leg_rm_static_flex_v1"
_PLAYBACK_BORDER = dict(width_m=3.0, surface_z_m=0.110)
_BORDER_NAMES = ("rm_border_west", "rm_border_east", "rm_border_south", "rm_border_north")


def scene_config(directory=None, *, collision="original", relay=False, playback_border=False):
    if collision not in COLLISION_MODES:
        raise ValueError("未知RM碰撞模式")
    config = read_json(Path(__file__).with_suffix(".json"))
    folder = (
        Path(directory)
        if directory
        else Path(
            os.environ.get("WHEEL_LEG_DATA_ROOT", str(Path.home() / "wheel_leg_training_data"))
        )
        / config["relative_directory"]
    )
    mjcf = "rmuc_2027.mjcf.xml"
    mjcf_sha = file_sha256(folder / mjcf)
    if directory and mjcf_sha != config["files"][mjcf]:
        # The explicit directory can choose another known scene by content.
        # Both versions share the same XY coordinates and reset points.
        original = read_json(Path(__file__).with_name("rmuc_scene_verified_triangle_v2.json"))
        if mjcf_sha != original["files"][mjcf]:
            raise ValueError("RM地图MJCF SHA未登记；支持 flat_base_v4 和 verified_triangle_v2")
        config = {**config, **original}
    result = dict(
        config,
        directory=str(folder.resolve()),
        collision=collision,
        default_spawn=config["relay_default_spawn"] if relay else "flat",
    )
    for name, sha in config["files"].items():
        if (mjcf_sha if name == mjcf else file_sha256(folder / name)) != sha:
            raise ValueError("RM地图资产SHA不同: " + name)
    if playback_border:
        result["border"] = dict(_PLAYBACK_BORDER)
    return result


class Arena:
    def __init__(self, config):
        self.config = config
        self.collision_mode = config.get("collision", "original")
        if self.collision_mode == "static-cache":
            import mujoco

            version = mujoco.mj_versionString()
            if version not in STATIC_CACHE_RUNTIMES:
                raise ValueError(
                    f"RM static-cache需要{' 或 '.join(STATIC_CACHE_RUNTIMES)}，当前为{version}；"
                    "请在启动命令上设置专用LD_LIBRARY_PATH，或使用--rm-collision original"
                )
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
        self.original_low, self.original_high = self.low[:2].copy(), self.high[:2].copy()
        self.border = config.get("border")
        self.border_ids = frozenset()
        if self.border:
            self.low[:2] -= self.border["width_m"]
            self.high[:2] += self.border["width_m"]
        self.ray_top = float(self.high[2] + 1)
        self.ray_down = np.array([0.0, 0.0, -1.0])
        self.ray_groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        self.default_spawn = config["default_spawn"]
        self.spawns = {self.default_spawn: config["spawns"][self.default_spawn], **config["spawns"]}
        self.model = None
        self._ray_mesh = None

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
        deformable = copy.deepcopy(self.tree.find("deformable"))
        deformable.find("flex").set(
            "group", "5"
        )  # Hide duplicate surface, including initial frame.
        xml.append(deformable)
        if self.border:
            self._author_border(asset, world)
        ET.SubElement(world, "light", pos="2 2 8", dir="0 0 -1", directional="true")
        if self.collision_mode == "static-cache":
            custom = xml.find("custom")
            if custom is None:
                custom = ET.SubElement(xml, "custom")
            ET.SubElement(custom, "numeric", name=_CACHE_MARKER, data="1")

    def _author_border(self, asset, world):
        x0, y0 = self.original_low
        x1, y1 = self.original_high
        xl, yl = self.low[:2]
        xh, yh = self.high[:2]
        z = self.border["surface_z_m"]
        # Flat finite heightfields provide a one-sided driving surface. Long
        # boxes can emit an opposing cylinder contact from MuJoCo's multi-CCD.
        strips = ((xl, x0, yl, yh), (x1, xh, yl, yh), (x0, x1, yl, y0), (x0, x1, y1, yh))
        for name, (xa, xb, ya, yb) in zip(_BORDER_NAMES, strips, strict=True):
            ET.SubElement(
                asset,
                "hfield",
                name=name,
                nrow="2",
                ncol="2",
                size=f"{(xb-xa)/2} {(yb-ya)/2} .1 .2",
            )
            ET.SubElement(
                world,
                "geom",
                name=name,
                type="hfield",
                hfield=name,
                group="0",
                contype="2",
                conaffinity="0",
                pos=f"{(xa+xb)/2} {(ya+yb)/2} {z}",
                friction=".5 .005 .0001",
                rgba=".36 .38 .39 1",
            )

    def install(self, model):
        import mujoco

        self.ground_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "arena_visual")]
        if self.border:
            ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in _BORDER_NAMES]
            self.ground_ids.extend(ids)
            self.border_ids = frozenset(ids)
        self.flex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, "arena_collision")
        if min(*self.ground_ids, self.flex_id) < 0:
            raise ValueError("RM地图缺少实际碰撞或同源射线几何")
        if self.collision_mode == "static-cache":
            _require_static_cache(mujoco, model, self.flex_id)
            # Active-node coloring is a debug overlay. Leaving it on clears and
            # writes to the full scene-sized BVH bitmap every collision step.
            model.vis.global_.bvactive = False
        self.model = model
        model.geom_group[model.geom_bodyid != 0] = 1
        ground = self.ground_ids[0]
        material = model.geom_matid[ground]
        alpha = model.geom_rgba[ground, 3] if material < 0 else model.mat_rgba[material, 3]
        self._ray_mesh = None
        if (
            self.collision_mode == "static-cache"
            and model.geom_bodyid[ground] == 0
            and model.geom_type[ground] == mujoco.mjtGeom.mjGEOM_MESH
            and alpha != 0
            and np.flatnonzero(model.geom_group == 0).tolist() == sorted(self.ground_ids)
        ):
            # Same triangle traversal as mj_ray, without scanning the other geoms.
            self._ray_mesh = ground
        self.data = mujoco.MjData(model)
        mujoco.mj_forward(model, self.data)
        self.collision_record = dict(
            mode=self.collision_mode,
            runtime=mujoco.mj_versionString(),
            triangles=int(model.flex_elemnum[self.flex_id]),
            scene_sha256=self.config["files"]["rmuc_2027.mjcf.xml"],
        )
        if self.border:
            self.collision_record.update(
                border=self.border, xy_bounds_m=[self.low[:2].tolist(), self.high[:2].tolist()]
            )

    def height(self, xy):
        import mujoco

        xy = np.asarray(xy)
        self.check_bounds(xy)
        if self.model is None:
            raise ValueError("RM地图尚未安装碰撞模型")
        origin = np.array([0.0, 0.0, self.ray_top])
        points = xy.reshape(-1, 2)
        mesh_only = self._ray_mesh is not None
        if mesh_only and self.border:
            mesh_only = ((self.original_low < points) & (points < self.original_high)).all()
        geom = None if mesh_only else np.empty(1, dtype=np.int32)
        values = np.empty(len(points))
        for i, point in enumerate(points):
            origin[:2] = point
            if not mesh_only:
                distance = mujoco.mj_ray(
                    self.model, self.data, origin, self.ray_down, self.ray_groups, True, -1, geom
                )
                found_ground = geom[0] in self.ground_ids
            else:
                distance = mujoco.mj_rayMesh(
                    self.model, self.data, self._ray_mesh, origin, self.ray_down
                )
                found_ground = True
            if not (distance >= 0 and found_ground):
                raise ValueError("RM地图此处无碰撞表面；不外推平面")
            values[i] = self.ray_top - distance
        return values.reshape(xy.shape[:-1])

    def check_bounds(self, xy):
        xy = np.asarray(xy)
        if not np.isfinite(xy).all() or (xy < self.low[:2]).any() or (xy > self.high[:2]).any():
            raise ValueError("离开有限RM地图；请按 R 重生")

    def region(self, xy):
        if self.border and ((xy < self.original_low) | (xy > self.original_high)).any():
            return self.config["version"] + " · 外围"
        return self.config["version"]

    def robot_geom(self, contact):
        a, b = contact.geom
        fa, fb = contact.flex
        geom = self.contact_geom(a, b, fa, fb)
        return geom if geom >= 0 else None

    def contact_geom(self, a, b, fa, fb):
        if fa == self.flex_id or a in self.border_ids:
            return b
        if fb == self.flex_id or b in self.border_ids:
            return a
        return -1


def _require_static_cache(mj, model, flex):
    marker = mj.mj_name2id(model, mj.mjtObj.mjOBJ_NUMERIC, _CACHE_MARKER)
    # Match the native cache's fixed-world eligibility before going live.
    if (
        model.nflex != 1
        or model.flex_dim[flex] != 2
        or not model.flex_rigid[flex]
        or model.flex_interp[flex]
        or model.flex_edgeequality[flex]
        or model.flex_radius[flex] != 0
        or model.nJfe
        or model.nJfv
        or model.flex_vertnum[flex] < 4
        or model.flex_vertbodyid[model.flex_vertadr[flex]] != 0
        or model.flex_bvhadr[flex] < model.nbvhstatic
        or model.opt.disableflags & mj.mjtDisableBit.mjDSBL_MIDPHASE
        or marker < 0
        or model.numeric_size[marker] != 1
        or model.numeric_data[model.numeric_adr[marker]] != 1
    ):
        raise ValueError("RM地图不满足原生静态碰撞缓存条件")
