"""Pinned electrical checkout: actual C through raw feedback and packet adoption."""

import math
import os
from pathlib import Path

import numpy as np
import pytest

from native_stand.simulation import stair_firmware as fw

FROZEN_TEST_SCOPE = "PROJECT_DATA"
REPO = Path(
    os.environ.get(
        "WHEEL_LEG_STAIR_FIRMWARE_REPO", "/home/kellen/combat-dm-balance-motion050-stair-hil"
    )
)
ZERO = (0.0,) * 6
MEAN = (0.1,) * 6
STAIR_TARGET = (0.3, -0.2, -10.0, -0.3, -0.25, -12.0)


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    if not (REPO / ".git").exists():
        pytest.skip("Pinned Stair electrical checkout unavailable")
    return fw.build(REPO, tmp_path_factory.mktemp("stair-firmware") / "host")


def leg_pose(height, *, pitch=0.0, swing=0.0):
    """Synthetic linkage-compatible encoder pose; no world height enters C."""
    length = (height - 0.06) / math.cos(swing)
    a = math.acos((length**2 + 0.210**2 - 0.250**2) / (2 * length * 0.210))
    axis = math.pi / 2 - swing + pitch
    hip = math.radians(90.0 - 47.1033888) - (axis - a)
    active = axis + a - math.radians(90.0 + 47.1080837)
    return hip, active, -hip, active


def feedback(
    tick,
    *,
    height=0.40,
    pitch=0.0,
    pitch_rate=0.0,
    swing=0.002,
    accel_up=0.0,
    speed=1.32,
    bilateral=True,
    command=(2.0, 0.0, 0.40),
):
    return fw.Feedback(
        tick=tick,
        sequence=tick // 5 + 2,
        imu_tick=tick,
        imu_sequence=tick // 5 + 2,
        feedback_ticks=(tick,) * 6,
        feedback_mask=63,
        link_fresh=1,
        feedback_ready=1,
        driving=1,
        motion_ready=1,
        torque_source=fw.V4_MOTOR_PROXY,
        pitch=pitch,
        gyro=(0.0, pitch_rate, 0.0),
        quaternion=(math.cos(pitch / 2), math.sin(pitch / 2), 0.0, 0.0),
        specific_force=(
            0.0,
            (9.81 + accel_up) * math.sin(pitch),
            (9.81 + accel_up) * math.cos(pitch),
        ),
        q=leg_pose(height, pitch=pitch, swing=swing),
        dq=(0.0, 0.0, -speed / 0.06, 0.0, 0.0, -speed / 0.06),
        torque_nm=(-10.0, -10.0, 0.0, 10.0 if bilateral else 0.0, -10.0 if bilateral else 0.0, 0.0),
        command=command,
    )


def publish(controller, i, tick):
    obs = controller.observation(i)
    controller.publish(
        i,
        obs,
        output_tick=tick,
        mean=MEAN if obs.actor == fw.STAIR_ACTOR else ZERO,
        stair_physical=STAIR_TARGET if obs.actor == fw.STAIR_ACTOR else None,
    )
    return obs


def test_real_feedback_causal_packets_and_both_switches(library):
    c = fw.Controller(library, 2)
    for i in range(2):
        c.reset(i, tick=100, sequence=1, height=0.40, adopted=ZERO)
    for t in range(100, 160, 5):
        r1 = c.pd(1, feedback(t, speed=0.30, command=(0.0, 0.0, 0.40)))
        r = c.pd(0, feedback(t))
        assert r.anchored == 1 and r.owner == fw.MOTION_OWNER and r.phase == 0
        publish(c, 0, t)
        publish(c, 1, t)
    assert r.vx_estimate == pytest.approx(1.32, abs=0.001)
    assert r1.vx_estimate == pytest.approx(0.30, abs=0.001)
    for t in range(160, 185, 5):
        r = c.pd(0, feedback(t, pitch=0.15, pitch_rate=0.4, swing=0.30))
        if t < 180:
            assert r.phase == 0
            old_motion = publish(c, 0, t)
    assert r.impact_tick == 180 and r.request == fw.STAIR_ACTOR and r.owner == fw.MOTION_OWNER
    assert not r.adopted_now and r.expedited
    adopted_at_request = np.array(r.target)
    c.publish(0, old_motion, output_tick=180, mean=ZERO)
    r = c.pd(0, feedback(185, pitch=0.15, pitch_rate=0.4, swing=0.30))
    assert r.owner == fw.MOTION_OWNER and r.phase == 1 and not r.adopted_now
    np.testing.assert_array_equal(r.target, adopted_at_request)
    obs = publish(c, 0, 185)
    assert list(obs.observation[22:]) == [0.0, 0.0, 0.5, 0, 1, 0, 1, 0, 0]
    expected_previous = adopted_at_request[[0, 1, 3, 4, 2, 5]] / [1.5, 1.5, 1.5, 1.5, 100, 100]
    np.testing.assert_allclose(obs.observation[16:22], expected_previous, atol=2e-7, rtol=0)

    for j, t in enumerate((190, 195, 200), 1):
        r = c.pd(0, feedback(t, pitch=0.15, pitch_rate=0.4, swing=0.30))
        assert r.owner == fw.STAIR_OWNER and r.stair_tick == 190 and r.adopted_now
        np.testing.assert_allclose(
            r.target, adopted_at_request + j / 3 * (STAIR_TARGET - adopted_at_request), atol=1e-6
        )
        publish(c, 0, t)

    # Reproduce the C estimator's +0.051m residual dislocation using only IMU,
    # then hold a lower, loaded linkage. The first span with one loaded wheel
    # must never open the return gate.
    for j, t in enumerate(range(205, 525, 5)):
        r = c.pd(0, feedback(t, accel_up=2.0 if j < 32 else -2.0, speed=0.0))
        publish(c, 0, t)
    for t in range(525, 1050, 5):
        r = c.pd(0, feedback(t, height=0.25, speed=0.0, bilateral=False))
        assert r.request == fw.STAIR_ACTOR and not r.loaded_ms
        publish(c, 0, t)
    assert all(0.12 < v < 0.28 for v in r.tread_estimate)
    for t in range(1050, 1525, 5):
        r = c.pd(0, feedback(t, height=0.25, speed=0.0))
        assert r.request == fw.STAIR_ACTOR and not r.ready_tick
        publish(c, 0, t)
    r = c.pd(0, feedback(1525, height=0.25, speed=0.0))
    assert r.owner == fw.STAIR_OWNER and r.request == fw.MOTION_ACTOR
    assert r.loaded_ms == 475 and r.ready_tick == 1525 and not r.return_tick
    first_return = publish(c, 0, 1525)
    assert first_return.observation[24] == 0.5
    wrong_previous = fw.Input.from_buffer_copy(first_return)
    wrong_previous.previous_sequence -= 1
    c.publish(0, wrong_previous, output_tick=1525, mean=ZERO)
    r = c.pd(0, feedback(1530, height=0.25, speed=0.0))
    assert r.owner == fw.STAIR_OWNER and not r.adopted_now and r.request == fw.MOTION_ACTOR
    publish(c, 0, 1530)
    r = c.pd(0, feedback(1535, height=0.25, speed=0.0))
    assert r.owner == fw.MOTION_OWNER and r.return_tick == 1535 and r.adopted_now
    assert r.adopted_height_m == 0.25 and r.blend_remaining == 2


def test_reset_isolates_kf_and_invalidates_packets_for_only_the_reset_row(library):
    c = fw.Controller(library, 2)
    for i, speed in enumerate((0.25, 1.0)):
        c.reset(i, tick=100, sequence=1, height=0.40, adopted=ZERO)
        c.pd(i, feedback(100, speed=speed))
    old = c.observation(0)
    untouched = publish(c, 1, 100)
    c.reset(0, tick=100, sequence=1, height=0.40, adopted=(0.01,) * 6)
    c.publish(0, old, output_tick=100, mean=ZERO)
    r = c.pd(0, feedback(105, speed=1.2))
    v = c.pd(1, feedback(105, speed=1.0))
    assert not r.adopted_now and r.epoch != old.epoch
    assert r.vx_estimate == pytest.approx(1.2, abs=0.001)
    assert v.vx_estimate == pytest.approx(1.0, abs=0.001)
    assert v.adopted_now and v.epoch == untouched.epoch and v.adopted_sequence == untouched.sequence
    aged = feedback(100, height=0.35, speed=0.3)
    replayed = c.observation(0, aged=aged)
    np.testing.assert_allclose(replayed.observation[6:10], np.array(aged.q) / 1.5, atol=2e-7)
    np.testing.assert_allclose(replayed.observation[16:20], np.array([0.01] * 4) / 1.5, atol=2e-7)
