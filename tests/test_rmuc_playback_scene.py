"""Static scene consumer contracts without physics steps or workstation assets."""

import sys
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest

from native_stand.artifacts.io import file_sha256
from native_stand.cli import main
from native_stand.simulation import rmuc_scene

FROZEN_TEST_SCOPE = "PORTABLE"


def fixture_scene(tmp_path):
    (tmp_path / "rmuc_2027.obj").write_text("fixture mesh, never compiled")
    (tmp_path / "rmuc_2027.usdc").write_bytes(b"USD identity fixture")
    (tmp_path / "rmuc_2027.mjcf.xml").write_text(
        '<mujoco><option timestep=".002"/><asset><mesh name="arena_visual" '
        'file="rmuc_2027.obj"/></asset><worldbody><geom name="arena_visual" type="mesh" '
        'mesh="arena_visual" contype="0" conaffinity="0"/></worldbody>'
        '<deformable><flex name="arena_collision" body="world" dim="2" radius="0" '
        'vertex="0 0 .11 4 0 .11 0 4 .11" element="0 1 2"/></deformable></mujoco>'
    )
    return dict(
        version="fixture",
        directory=str(tmp_path),
        spawns={"flat": [2.0, 2.0], "platform_drop": [1.0, 2.5]},
        default_spawn="flat",
        relay_default_spawn="platform_drop",
        files={p.name: file_sha256(p) for p in tmp_path.iterdir()},
    )


def test_rm_relay_defaults_to_platform_and_keeps_original_flat_spawn(tmp_path, monkeypatch):
    config = fixture_scene(tmp_path)
    monkeypatch.setattr(rmuc_scene, "read_json", lambda _: config)
    standard = rmuc_scene.Arena(rmuc_scene.scene_config(tmp_path))
    relay = rmuc_scene.Arena(rmuc_scene.scene_config(tmp_path, relay=True))
    assert standard.default_spawn == "flat"
    assert relay.default_spawn == "platform_drop"
    assert relay.spawns["flat"] == standard.spawns["flat"] == [2.0, 2.0]
    assert list(relay.spawns)[0] == "platform_drop"


def test_rm_explicit_directory_accepts_verified_triangles_but_rejects_mixed_assets(
    tmp_path, monkeypatch
):
    flat_dir, source_dir = tmp_path / "flat_base_v4", tmp_path / "verified_triangle_v2"
    flat_dir.mkdir()
    source_dir.mkdir()
    flat = {**fixture_scene(flat_dir), "relative_directory": flat_dir.name}
    fixture_scene(source_dir)
    xml = source_dir / "rmuc_2027.mjcf.xml"
    xml.write_text(xml.read_text().replace(".11", ".09"))
    obj = source_dir / "rmuc_2027.obj"
    obj.write_text("original triangles fixture")
    source = dict(
        version="rmuc_2027_verified_triangle_v2",
        relative_directory=source_dir.name,
        files={p.name: file_sha256(p) for p in source_dir.iterdir()},
    )
    manifests = {"rmuc_scene.json": flat, "rmuc_scene_verified_triangle_v2.json": source}
    monkeypatch.setattr(rmuc_scene, "read_json", lambda path: manifests[path.name])
    monkeypatch.setenv("WHEEL_LEG_DATA_ROOT", str(tmp_path))
    assert rmuc_scene.scene_config()["version"] == flat["version"]
    result = rmuc_scene.scene_config(source_dir, collision="static-cache", relay=True)
    assert (result["version"], result["collision"], result["default_spawn"]) == (
        source["version"],
        "static-cache",
        "platform_drop",
    )
    assert result["files"] == source["files"]
    obj.write_text((flat_dir / obj.name).read_text())
    with pytest.raises(ValueError, match=r"资产SHA不同: rmuc_2027\.obj"):
        rmuc_scene.scene_config(source_dir)
    xml.write_text("unknown geometry")
    with pytest.raises(ValueError, match="MJCF SHA未登记"):
        rmuc_scene.scene_config(source_dir)


def test_arena_geometry_import_preserves_clock_and_has_no_plane(tmp_path):
    config = fixture_scene(tmp_path)
    terrain = rmuc_scene.Arena(config)
    tree = ET.fromstring('<mujoco><option timestep=".001"/><worldbody/></mujoco>')
    terrain.author(tree, tree.find("worldbody"), None)
    assert tree.find("option").get("timestep") == ".001"
    assert not tree.findall('.//geom[@type="plane"]')
    assert tree.find("deformable/flex").get("element") == "0 1 2"
    assert tree.find("asset/mesh").get("file") == str(tmp_path / "rmuc_2027.obj")
    with pytest.raises(ValueError, match="尚未安装"):
        terrain.height([[2.0, 2.0]])
    with pytest.raises(ValueError, match="有限RM"):
        terrain.check_bounds(np.array([[-1.0, 0.0]]))


def test_playback_border_uses_same_surface_for_contact_and_rays(tmp_path, monkeypatch):
    import mujoco

    config = fixture_scene(tmp_path)
    mesh = tmp_path / "rmuc_2027.obj"
    mesh.write_text(
        "v 0 0 .11\nv 4 0 .11\nv 0 4 .11\nv 0 0 -.10\n" "f 1 2 3\nf 1 4 2\nf 2 4 3\nf 3 4 1\n"
    )
    config["files"][mesh.name] = file_sha256(mesh)
    monkeypatch.setattr(rmuc_scene, "read_json", lambda _: config)
    terrain = rmuc_scene.Arena(rmuc_scene.scene_config(tmp_path, playback_border=True))
    tree = ET.fromstring(
        '<mujoco><compiler fusestatic="false"/><worldbody><body name="wheel">'
        '<freejoint/><geom name="tire" type="cylinder" size=".06 .02" '
        'quat=".70710678 .70710678 0 0" contype="1" conaffinity="2"/>'
        "</body></worldbody></mujoco>"
    )
    terrain.author(tree, tree.find("worldbody"), None)
    assert tree.find("deformable/flex").get("element") == "0 1 2"
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    terrain.install(model)
    data = mujoco.MjData(model)
    strips = [(-2.99, 2), (6.99, 2), (2, -2.99), (2, 6.99), (6.99, -2.99)]
    assert terrain.height([[1, 1], *strips]).tolist() == pytest.approx([0.11] * 6)
    assert terrain.collision_record["xy_bounds_m"] == [[-3, -3], [7, 7]]
    assert len(terrain.border_ids) == 4 and model.nflex == 1
    for x, y in strips:
        data.qpos[:3] = (x, y, 0.169)
        mujoco.mj_forward(model, data)
        found = [
            (i, c)
            for i, c in enumerate(data.contact)
            if terrain.robot_geom(c) == model.geom("tire").id and c.efc_address >= 0
        ]
        assert found
        i, c = found[0]
        assert any(g in terrain.border_ids for g in c.geom)
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, force)
        assert force[0] > 0
    with pytest.raises(ValueError, match="无碰撞表面"):
        terrain.height([[3.5, 3.5]])  # The border does not cover an interior hole.
    with pytest.raises(ValueError, match="R 重生"):
        terrain.height([[7.001, 2]])


def test_arena_rejects_changed_assets_and_identifies_flex_contact(tmp_path):
    config = fixture_scene(tmp_path)
    terrain = rmuc_scene.Arena(config)
    terrain.flex_id = 3
    contact = type("Contact", (), {"flex": [3, -1], "geom": [-1, 7]})()
    assert terrain.robot_geom(contact) == 7
    contact.flex = [-1, -1]
    assert terrain.robot_geom(contact) is None
    (tmp_path / "rmuc_2027.obj").write_text("changed")
    with pytest.raises(ValueError, match="计划后"):
        rmuc_scene.Arena(config)


@pytest.mark.parametrize("runtime_version", rmuc_scene.STATIC_CACHE_RUNTIMES)
def test_cache_marks_same_geometry_and_retains_custom_numerics(
    tmp_path, monkeypatch, runtime_version
):
    config = fixture_scene(tmp_path)
    runtime = SimpleNamespace(mj_versionString=lambda: runtime_version)
    monkeypatch.setitem(sys.modules, "mujoco", runtime)
    trees = {}
    for mode in rmuc_scene.COLLISION_MODES:
        tree = ET.fromstring(
            '<mujoco><worldbody/><custom><numeric name="existing" data="9"/></custom></mujoco>'
        )
        terrain = rmuc_scene.Arena(dict(config, collision=mode))
        terrain.author(tree, tree.find("worldbody"), None)
        trees[mode] = tree
    original, cached = (trees[mode] for mode in rmuc_scene.COLLISION_MODES)
    for tag in ("deformable", "asset", "worldbody"):
        assert ET.tostring(original.find(tag)) == ET.tostring(cached.find(tag))
    assert original.find('custom/numeric[@name="wheel_leg_rm_static_flex_v1"]') is None
    assert cached.find('custom/numeric[@name="wheel_leg_rm_static_flex_v1"]').get("data") == "1"
    assert cached.find('custom/numeric[@name="existing"]').get("data") == "9"
    runtime.mj_versionString = lambda: "3.8.0"
    with pytest.raises(ValueError, match="LD_LIBRARY_PATH"):
        rmuc_scene.Arena(dict(config, collision="static-cache"))


@pytest.mark.parametrize(
    "options", [("--scene", "source"), ("--terrain-map",), ("--engine", "isaac")]
)
def test_cache_rejected_outside_mujoco_rm(options, capsys):
    assert (
        main(
            [
                "play",
                "--checkpoint",
                "missing.pt",
                "--dry-run",
                "--rm-collision",
                "static-cache",
                *options,
            ]
        )
        != 0
    )
    assert "static-cache仅可用于MuJoCo" in capsys.readouterr().err


@pytest.mark.parametrize("options", [("--headless",), ("--engine", "isaac"), ()])
def test_viewer_fps_rejects_non_gui_or_out_of_range_before_loading(options, capsys):
    fps = "30" if options else "121"
    assert main(["play", "--checkpoint", "missing.pt", "--viewer-fps", fps, *options]) != 0
    assert "--viewer-fps 仅用于 MuJoCo GUI，范围为 1–120" in capsys.readouterr().err
