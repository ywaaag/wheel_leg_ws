"""Render geometry must not become a collision or inertial source."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from native_stand.artifacts.io import file_sha256
from native_stand.simulation import mujoco_visual

FROZEN_TEST_SCOPE = "PORTABLE"


def test_visual_authoring_reuses_rigid_frames_and_has_no_collision_or_mass(tmp_path, monkeypatch):
    usd = tmp_path / "visual.usdc"
    usd.write_bytes(b"identity fixture")
    ref = dict(path=str(usd), sha256=file_sha256(usd))
    xml = ET.fromstring(
        '<mujoco><worldbody><body name="robot"><inertial mass="7"/><geom name="shape_0" type="box"/></body></worldbody></mujoco>'
    )
    body = xml.find("worldbody/body")
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    vertices = points[[0, 1, 2, 0, 1, 3]]
    monkeypatch.setattr(
        mujoco_visual,
        "mesh_data",
        lambda *_: iter([(0, vertices, np.ones_like(vertices), np.ones_like(vertices) * 0.4)]),
    )
    mujoco_visual.author_visuals(xml, {"robot": body}, ref)
    visual = body.find("geom[@name='robot_visual_0']")
    assert visual.get("contype") == visual.get("conaffinity") == "0"
    assert visual.get("density") == "0" and visual.get("group") == "2"
    assert body.find("inertial").get("mass") == "7"
    assert body.find("geom[@name='shape_0']").get("group") == "3"
    mesh = xml.find("asset/mesh")
    assert len(mesh.get("vertex").split()) == 12
    assert len(mesh.get("face").split()) == 6
    usd.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA"):
        mujoco_visual.author_visuals(xml, {"robot": body}, ref)


def test_relay_contact_profile_excludes_wheel_and_guide_visuals():
    import mujoco

    from native_stand.simulation.mujoco_relay import _contact_geoms
    from native_stand.students.mujoco_solver import apply

    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <option timestep=".001"/>
          <worldbody>
            <geom name="ground" type="plane" size="1 1 .1"/>
            <body name="wheel">
              <geom name="wheel_contact" type="cylinder" size=".1 .02"/>
              <geom name="wheel_cad" type="sphere" size=".5"
                    contype="0" conaffinity="0" density="0"/>
            </body>
            <body name="guide">
              <geom name="guide_contact" type="cylinder" size=".05 .02"
                    contype="0" conaffinity="1"/>
              <geom name="guide_cad" type="sphere" size=".5"
                    contype="0" conaffinity="0" density="0"/>
            </body>
          </worldbody>
        </mujoco>
        """
    )
    wheel = _contact_geoms(model, [model.body("wheel").id])
    guide = _contact_geoms(model, [model.body("guide").id])
    assert wheel.tolist() == [model.geom("wheel_contact").id]
    assert guide.tolist() == [model.geom("guide_contact").id]
    visual = model.geom("wheel_cad").id
    untouched = model.geom_solref[visual].copy()
    ground = model.geom("ground").id
    solver = apply(model, dict(ground=ground, wheel_geoms=wheel))
    assert solver["effective"]["surface_geom_ids"] == [ground, wheel[0]]
    np.testing.assert_array_equal(model.geom_solref[visual], untouched)
