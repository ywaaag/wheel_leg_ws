"""Regression for a ten-step downhill surface and its ordered real-load evidence."""

import math
from collections import Counter

import pytest
import torch

from native_stand.simulation.isaac.motion_downhill_scene import Surface, mesh_geometry
from native_stand.tasks.motion.downhill import Progress, report

FROZEN_TEST_SCOPE = "PORTABLE"


@pytest.mark.parametrize("risers", [1, 3, 6, 10])
def test_closed_collision_mesh_agrees_with_queries_and_preserves_the_other_plane(risers):
    points, indices = mesh_geometry(risers)
    triangles = [indices[i : i + 3] for i in range(0, len(indices), 3)]
    assert all(len(set(t)) == 3 for t in triangles)
    directed = Counter((a, b) for t in triangles for a, b in zip(t, t[1:] + t[:1], strict=True))
    assert all(n == 1 and directed[(b, a)] == 1 for (a, b), n in directed.items())
    surface = Surface(
        torch.tensor([[30.0, 40.0, 0.0], [10.0, 20.0, 1.0]]),
        torch.tensor([[0.0, 0.0, 1.0], [0.0, -0.1, 1.0]]),
        torch.tensor([risers, 0]),
    )
    query_y = [-0.5, *(0.3 * step + 0.15 for step in range(risers))]
    for i, y in enumerate(query_y):
        xy = torch.tensor([[30.0, 40.0 + y], [10.0, 22.0]])
        z, gradient = surface.sample(xy)
        roof = []
        for tri in triangles:
            verts = [points[v] for v in tri]
            rows = [p[1] for p in verts]
            heights = {p[2] for p in verts}
            if len(heights) == 1 and min(rows) <= y <= max(rows):
                roof.extend(heights)
        assert z[0] == pytest.approx(max(roof))
        assert z[0] == pytest.approx(-0.20 * i)
        assert z[1] == pytest.approx(1.20)
        assert gradient[1].tolist() == pytest.approx([0, 0.10])
        assert gradient[0].tolist() == [0, 0]
    assert not surface.contains(torch.tensor([[31.3, 40], [1e3, 2e3]]))[0]
    assert surface.contains(torch.tensor([[31.3, 40], [1e3, 2e3]]))[1]


def test_ten_treads_require_ordered_same_tread_dual_support_and_final_speed():
    p = Progress(torch.full((4,), 10, dtype=torch.long))
    weight = torch.full((4,), 100.0)
    row = torch.arange(4)
    tick = 500
    p.reset(row, tick, torch.full((4,), -1.0))
    none = torch.zeros(4)
    invalid = torch.zeros(4, dtype=torch.bool)

    def sample(loads, body=none):
        nonlocal tick
        tick += 1
        p.native(
            tick,
            loads=loads,
            body=body,
            guide=none,
            invalid=invalid,
            base_y=torch.full((4,), 0.01),
            wheel_y=torch.full((4, 2), 0.01),
            weight=weight,
        )

    posture = torch.zeros(4, 10)
    for tread in range(1, 11):
        loads = torch.zeros(4, 2, 11)
        loads[0, :, tread] = 55.0
        loads[1, :, min(tread + 1, 10)] = 55.0  # missed tread 1
        loads[2, 0, tread] = 55.0
        loads[2, 1, tread - 1] = 55.0  # two forces on distinct treads
        loads[3, :, tread] = 55.0
        for _ in range(19):
            sample(loads, body=torch.tensor([0.0, 0.0, 0.0, 20.0]))
        assert int(p.confirmed[0]) == tread - 1
        sample(loads)
        assert p.confirmed.tolist() == [tread, 0, 0, 0]
    density, bonus = p.reward_terms(
        vz=none,
        angular=torch.zeros(4, 2),
        leg_length=torch.full((4,), 0.22),
        weight=weight,
    )
    assert torch.isfinite(density).all()
    assert bonus.tolist() == [2.5, 0, 0, 0]
    for _ in range(50):
        for _ in range(10):
            sample(loads)
        p.observe(
            tick,
            position=torch.full((4,), 3.0),
            speed=torch.full((4,), 0.7),
            lateral=none,
            height=torch.full((4,), 0.34),
            posture=posture,
            valid=~invalid,
            weight=weight,
        )
    assert p.final_tick.tolist() == [-1] * 4
    for _ in range(50):
        for _ in range(10):
            sample(loads)
        p.observe(
            tick,
            position=torch.full((4,), 3.5),
            speed=torch.full((4,), 1.0),
            lateral=none,
            height=torch.full((4,), 0.34),
            posture=posture,
            valid=~invalid,
            weight=weight,
        )
    passed, packed = p.summary(row, terminated=invalid)
    # Final 500 ms standard is met, but it started too late after actual contact.
    assert int(p.final_tick[0]) >= 0
    assert not passed.any()
    r = report(4, packed.sum(0).tolist(), 10)
    assert r["supported_episodes_per_tread"] == [1] * 10
    assert r["body_contact_episodes"] == 1
    assert r["skipped_tread_episodes"] == 1
    assert r["final_settled_speed_mps"] == pytest.approx(1.0)
    assert r["final_settle_time_s"] > 1.0
    p.reset(row[1:2], tick, none[1:2])
    assert p.confirmed.tolist() == [10, 0, 0, 0]
    assert not p.skipped[1] and p.body_hit[3]


def test_single_tread_real_support_then_level_rolling_finish_passes():
    p = Progress(torch.tensor([1]))
    p.reset(torch.tensor([0]), 0, torch.tensor([-1.0]))
    loads = torch.zeros(1, 2, 11)
    loads[:, :, 1] = 50.0
    speed = torch.ones(1)
    weight = torch.tensor([100.0])
    invalid = torch.zeros(1, dtype=torch.bool)
    zero = torch.zeros(1)
    for tick in range(1, 781):
        p.native(
            tick,
            loads=loads * (tick != 275),
            body=zero,
            guide=zero,
            invalid=invalid,
            base_y=speed * 0.2,
            wheel_y=speed.expand(1, 2) * 0.2,
            weight=weight,
        )
        if tick % 10 == 0:
            p.observe(
                tick,
                position=speed * tick * 0.001,
                speed=speed,
                lateral=zero,
                height=speed * 0.34,
                posture=torch.zeros(1, 10),
                valid=~invalid,
                weight=weight,
            )
        if tick == 520:
            assert p.final_tick.item() == -1  # 1 ms unloading between Actor frames
    passed, stats = p.summary(torch.tensor([0]), terminated=invalid)
    assert passed.item()
    assert report(1, stats[0].tolist(), 1)["final_settle_time_s"] == pytest.approx(0.779)
    assert p.reward_terms(
        vz=zero, angular=torch.zeros(1, 2), leg_length=speed * 0.25, weight=weight
    )[1].item() == pytest.approx(0.25 + 0.75 * math.exp(-(((0.779 - 0.50) / 0.35) ** 2)))
    assert not p.reward_terms(
        vz=zero, angular=torch.zeros(1, 2), leg_length=speed * 0.25, weight=weight
    )[1].any()


def test_intended_drop_airtime_is_bounded_and_does_not_override_body_contact():
    p = Progress(torch.tensor([1, 1]))
    empty = torch.zeros(2, 2, 11)
    no_body = torch.zeros(2)
    invalid = torch.zeros(2, dtype=torch.bool)

    def check(tick):
        p.native(
            tick,
            loads=empty,
            body=torch.tensor([0.0, 4.0]),
            guide=no_body,
            invalid=invalid,
            base_y=torch.tensor([0.06, 0.06]),
            wheel_y=torch.zeros(2, 2),
            weight=torch.full((2,), 100.0),
        )

    for tick in range(1, 211):
        check(tick)
    assert p.air[0] and not p.failed()[0]
    assert p.failed()[1]
    for tick in range(211, 302):
        check(tick)
    assert not p.air[0] and p.failed()[0]


def test_step_support_grace_does_not_modify_flat_or_attitude_safety():
    from native_stand.students.motion_quality import QualityTermination, configuration

    monitor = QualityTermination(3, "cpu", configuration())
    monitor.age.fill_(60)
    monitor.ticks[:, -1] = 19
    pose = torch.zeros(3, 10)
    pose[2, 0] = 0.80
    mask = torch.ones(3, dtype=torch.bool)
    out = monitor.observe(
        posture=pose,
        height=torch.full((3,), 0.34),
        wheel_offset=torch.zeros(3),
        contacts=torch.zeros(3, 2),
        target=torch.ones(3, 2),
        controlled=mask,
        valid=mask,
        support_grace=torch.tensor([True, False, True]),
    )
    assert out["terminated"].tolist() == [False, True, True]
    assert out["causes"][:, -1].tolist() == [False, True, False]
    assert out["causes"][:, 0].tolist() == [False, False, True]
