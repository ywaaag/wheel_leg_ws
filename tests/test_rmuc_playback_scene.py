"""Scene consumer contracts without MuJoCo integration or workstation assets."""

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
        'file="rmuc_2027.obj"/></asset><worldbody><geom name="arena_visual" '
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


def test_cache_marks_same_geometry_and_retains_custom_numerics(tmp_path, monkeypatch):
    config = fixture_scene(tmp_path)
    runtime = SimpleNamespace(mj_versionString=lambda: rmuc_scene.STATIC_CACHE_RUNTIME)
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
