"""Exercise v2 physical acceptance and the headless Stair overlay consumer."""

import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest

from native_stand.simulation.stair_scene import STEP_NAMES, TWO_STEP_080, TwoStepStair
from native_stand.tasks.stair import capability_v2 as v2

FROZEN_TEST_SCOPE = "PORTABLE"


@pytest.mark.parametrize(("overlay", "depth"), [(None, 0.50), (TWO_STEP_080, 0.80)])
def test_scene_keeps_physical_20cm_risers(overlay, depth):
    world = ET.fromstring(
        '<worldbody><geom name="ground" contype="1" conaffinity="1"/></worldbody>'
    )
    stair = TwoStepStair({}) if overlay is None else TwoStepStair({}, overlay=overlay)
    stair.author(None, world, None)
    boxes = [world.find(f"geom[@name='{n}']") for n in STEP_NAMES]
    from_box = [np.fromstring(g.attrib["pos"], sep=" ") for g in boxes]
    sizes = [np.fromstring(g.attrib["size"], sep=" ") for g in boxes]
    np.testing.assert_allclose(
        [p[1] - sz[1] for p, sz in zip(from_box, sizes, strict=True)], [0, depth]
    )
    np.testing.assert_allclose(
        [p[2] + sz[2] for p, sz in zip(from_box, sizes, strict=True)], [0.20, 0.40]
    )
    assert stair.max_y == 5.0 + depth


def test_return_needs_current_50ms_and_margin_without_old_posture_gate():
    window = v2.LoadWindow()
    for tick in range(1, 51):
        clear, load = v2.clear_and_supported(
            np.array([0.05, 0.09]),
            np.array([0.204, 0.204]),
            0,
            0.20,
            np.array([60, 67]),
            174,
            200,
        )
        assert clear and load
        window.observe(tick, load)
    assert window.eligible(0.05)
    assert window.violations(0.04999) == ["rear_margin_below_5cm_at_adoption"]
    window.observe(51, False)
    assert not window.eligible(0.08)
    assert window.violations(0.08) == ["no_true_support_at_adoption"]
    window.observe(52, True)
    assert window.first50 == 50 and not window.eligible(0.08)


def test_offline_witness_does_not_bridge_large_long_or_cross_stage_loss():
    raw = np.array([1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0], bool)
    gaps = np.zeros((len(raw), 2))
    gaps[1:3] = 0.5
    gaps[4] = [0.1, 0.51]
    step = np.ones_like(raw, int)
    step[11:] = 2
    filtered = v2.reject_solver_flashes(raw, gaps, step)
    expected = raw.copy()
    expected[1:3] = True
    np.testing.assert_array_equal(filtered, expected)
    assert not raw[1]


def test_low_terminal_is_real_settled_state_not_height_command():
    window = v2.StandWindow()
    s = SimpleNamespace(x=0.0, y=0.0, z=0.65, vx=0.0, vy=0.0, roll=0.0, pitch=0.0, omega=0.0)
    for _ in range(499):
        assert not window.observe(s, top=0.40, supported=True)
    s.y = 0.021
    assert not window.observe(s, top=0.40, supported=True)
    for _ in range(498):
        assert not window.observe(s, top=0.40, supported=True)
    assert window.observe(s, top=0.40, supported=True)
    assert not window.observe(s, top=0.40, supported=False)
