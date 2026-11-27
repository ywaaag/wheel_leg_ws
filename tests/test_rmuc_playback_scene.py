"""Scene consumer contracts without MuJoCo integration or workstation assets."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from native_stand.artifacts.io import file_sha256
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
        spawn_xy=[2.0, 2.0],
        files={p.name: file_sha256(p) for p in tmp_path.iterdir()},
    )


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
