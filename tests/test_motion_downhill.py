"""Regression for a ten-step downhill surface and its ordered real-load evidence."""

import xml.etree.ElementTree as ET
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from native_stand.simulation.isaac.motion_downhill_scene import Surface, mesh_geometry
from native_stand.simulation.motion_downhill_playback import DownhillLane, scene_binding
from native_stand.tasks.motion.downhill import Progress, geometry_configuration, report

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


def test_mujoco_lane_has_ten_colliding_risers_and_queries_the_same_surface():
    import mujoco

    lane = DownhillLane(scene_binding(geometry_configuration(extended_runout=True)))
    tree = ET.fromstring(
        '<mujoco><worldbody><body pos="0 0 1"><freejoint/>'
        '<geom name="probe" type="sphere" size=".03" contype="1" conaffinity="2"/>'
        "</body></worldbody></mujoco>"
    )
    lane.author(tree, tree.find("worldbody"), None)
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    lane.install(model)
    assert not (model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE).any()
    assert model.geom_contype[lane.ground_ids[0]] == model.geom_conaffinity[lane.ground_ids[0]] == 0
    ys = [-1.1, *(0.30 * i + 0.15 for i in range(10)), 10.9]
    assert lane.height(np.column_stack((np.zeros(len(ys)), ys))) == pytest.approx(
        [*(-0.20 * i for i in range(11)), -2.0], abs=1e-9
    )
    with pytest.raises(ValueError, match="离开"):
        lane.height([[1.21, -1.1]])

    # Check the actual vertical collision faces without integrating any dynamics.
    data = mujoco.MjData(model)
    probe = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "probe")
    for riser in range(10):
        data.qpos[:3] = [0.23, 0.30 * riser + 0.015, -0.20 * riser - 0.10]
        mujoco.mj_forward(model, data)
        assert any(
            lane.robot_geom(contact) == probe and abs(contact.frame[1]) > 0.99 and contact.dist < 0
            for contact in data.contact
        )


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
            vz=none,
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


def test_downhill_composes_with_real_h1_query_without_masking_the_road_boundary():
    from native_stand.simulation.terrain_surface import TriangleRoads

    origins = torch.zeros(3, 3)
    normals = torch.tensor([[0.0, 0.0, 1.0]] * 3)
    roads = TriangleRoads(
        torch.tensor([[[0.0, 0.0], [0.0, 0.0]], [[0.1, 0.2], [0.1, 0.2]]]),
        origins,
        normals,
        torch.tensor([0, 1, 0]),
        cell=1,
        length=1,
        width=1,
        repetitions=1,
        spawn_x=0,
    )
    surface = Surface(origins, normals, torch.tensor([3, 0, 0]), base=roads)
    assert surface.family_ids.tolist() == [6, 1, 0]
    xy = torch.tensor([[0.0, 0.55], [0.0, 0.5], [0.0, 0.5]])
    h, derivative = surface.sample(xy)
    assert h.tolist() == pytest.approx([-0.4, 0.15, 0])
    assert derivative[1].tolist() == pytest.approx([0, 0.1])
    xy[1, 0] = 2
    assert surface.contains(xy).tolist() == [True, False, True]


def test_single_tread_real_support_then_level_rolling_finish_passes():
    from native_stand.tasks.motion import downhill as d

    assert d.EXTENDED_RUNOUT_M == 8.0
    assert d.geometry_configuration(extended_runout=True)["runout_m"] == 8.0
    p = Progress(torch.tensor([1]))
    p.reset(torch.tensor([0]), 0, torch.tensor([-1.0]))
    loads = torch.zeros(1, 2, 11)
    loads[:, :, 1] = 50.0
    speed = torch.ones(1)
    weight = torch.tensor([100.0])
    invalid = torch.zeros(1, dtype=torch.bool)
    zero = torch.zeros(1)
    for tick in range(1, 511):
        # Single 1 ms unloading chatter must not reset the 500 ms landing window.
        p.native(
            tick,
            loads=loads * (tick != 275),
            body=zero,
            guide=zero,
            invalid=invalid,
            base_y=speed * 0.2,
            wheel_y=speed.expand(1, 2) * 0.2,
            vz=zero,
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
    assert p.final_tick.item() == 510
    passed, stats = p.summary(torch.tensor([0]), terminated=invalid)
    assert passed.item()
    assert report(1, stats[0].tolist(), 1)["final_settle_time_s"] == pytest.approx(0.509)

    # A sustained >15 ms unloading gap must still reset the landing support window.
    p2 = Progress(torch.tensor([1]))
    p2.reset(torch.tensor([0]), 0, torch.tensor([-1.0]))
    for tick in range(1, 517):
        p2.native(
            tick,
            loads=loads * (not (260 <= tick <= 275)),
            body=zero,
            guide=zero,
            invalid=invalid,
            base_y=speed * 0.2,
            wheel_y=speed.expand(1, 2) * 0.2,
            vz=zero,
            weight=weight,
        )
        if tick % 10 == 0:
            p2.observe(
                tick,
                position=speed * tick * 0.001,
                speed=speed,
                lateral=zero,
                height=speed * 0.34,
                posture=torch.zeros(1, 10),
                valid=~invalid,
                weight=weight,
            )
    assert p2.final_tick.item() == -1
    assert p2.reward_terms(
        vz=zero, angular=torch.zeros(1, 2), leg_length=speed * 0.25, weight=weight
    )[1].item() == pytest.approx(0.25)


def test_intended_drop_airtime_is_bounded_and_does_not_override_body_contact():
    p = Progress(torch.tensor([1, 1, 1, 1]))
    empty = torch.zeros(4, 2, 11)
    no_body = torch.zeros(4)
    invalid = torch.zeros(4, dtype=torch.bool)
    upper = empty.clone()
    upper[:, :, 0] = 50.0
    p.native(
        1,
        loads=upper,
        body=no_body,
        guide=no_body,
        invalid=invalid,
        base_y=torch.full((4,), -0.01),
        wheel_y=torch.full((4, 2), -0.01),
        vz=no_body,
        weight=torch.full((4,), 100.0),
    )

    def check(tick):
        p.native(
            tick,
            loads=empty,
            body=torch.tensor([0.0, 4.0, 0.0, 0.0]),
            guide=no_body,
            invalid=invalid,
            base_y=torch.full((4,), 0.06),
            wheel_y=torch.tensor([[0.0, 0.0], [0.01, 0.01], [-0.02, 0.01], [0.01, 0.01]]),
            vz=torch.tensor([-0.3, -0.3, -0.3, 0.3]),
            weight=torch.full((4,), 100.0),
        )

    for tick in range(2, 211):
        check(tick)
    assert p.air[0] and not p.failed()[0]
    assert p.failed()[1]
    assert p.air.tolist() == [True, False, False, False]
    for tick in range(211, 303):
        check(tick)
    assert not p.air[0] and p.failed()[0]


def test_step_support_grace_does_not_modify_flat_or_attitude_safety():
    from native_stand.tasks.motion.quality_termination import QualityTermination, configuration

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


def test_still_supported_by_upper_lip_after_root_and_wheel_centers_cross():
    p = Progress(torch.ones(3, dtype=torch.long))
    xy = torch.tensor([0.015, 0.015, 0.18])
    loads = torch.zeros(3, 2, 11)
    loads[0, 0, 0] = 86.0
    loads[1, :, 1] = 100.0
    loads[2, 0, 0] = 86.0
    p.native(
        1,
        loads=loads,
        body=torch.zeros(3),
        guide=torch.zeros(3),
        invalid=torch.zeros(3, dtype=torch.bool),
        base_y=xy,
        wheel_y=xy[:, None].expand(-1, 2),
        vz=torch.full((3,), -0.02),
        weight=torch.full((3,), 190.0),
    )
    assert p.height_transition.tolist() == [True, False, False]
    assert not p.air.any()


def test_v5_physics_gate_rejects_partial_or_pre_reset_last_tread_evidence(tmp_path):
    from native_stand.artifacts.io import file_sha256, write_json
    from native_stand.simulation.isaac.motion_unified_assets import (
        physical_identity,
        require_downhill_evidence,
    )
    from native_stand.tasks.motion import downhill as d
    from native_stand.tasks.motion import unified_level as u

    assets = {
        "output_contract_sha256": "a" * 64,
        "runtime_template_sha256": "b" * 64,
        "delayed_execution": {},
        "motor_limits": [40, 40, 4.8, 40, 40, 4.8],
        "center_definition_canonical_json_sha256": "c" * 64,
        d.SCENE_KEY: d.geometry_configuration(),
        u.ASSET_KEY: {"solver": "source_motion_tgs", "receive": {}, "drop": {}},
    }
    job = SimpleNamespace(
        curriculum=SimpleNamespace(version=u.MIXED_COURSE),
        initialization=SimpleNamespace(sha256="d" * 64),
        assets=assets,
        as_run_record=lambda: dict(
            control={},
            action={},
            observation={},
            assets=assets,
            reward={"version": u.MIXED_REWARD, "fields": {"downhill": d.reward_configuration()}},
        ),
    )
    evidence = dict(
        version="motion_downhill_native_physics_v1",
        status="PASSED",
        ppo_updates=0,
        plant_sha256=physical_identity(job),
        source_sha256=job.initialization.sha256,
        solver_request=assets[u.ASSET_KEY]["solver"],
        geometry=d.geometry_configuration(),
        spawn_and_surface_verified=True,
        contact_pairs_verified=True,
        last_tread_collision_verified=True,
        no_runtime_fault=True,
        max_closure_m=0.001,
        max_wheel_penetration_m=0.0005,
        ten_riser_coverage=dict(
            first_episode_capture_ticks=3500,
            last_verified_tread=10,
            post_last_contact_ticks=500,
            physx_pair_data_clock_ms=1,
        ),
    )
    for ticks, recovery in [(3500, 500), (5000, 499), (5000, 500)]:
        evidence["ten_riser_coverage"].update(
            first_episode_capture_ticks=ticks, post_last_contact_ticks=recovery
        )
        p = write_json(tmp_path / "gate.json", evidence)
        assets[d.EVIDENCE_KEY] = dict(path=str(p), sha256=file_sha256(p))
        if ticks < 4720 or recovery < 500:
            with pytest.raises(ValueError, match="through final recovery"):
                require_downhill_evidence(job)
        else:
            assert require_downhill_evidence(job)["status"] == "PASSED"


def test_v6_transition_starts_count_only_new_treads_and_penalize_native_rebound():
    from native_stand.tasks.motion import downhill as d

    p = Progress(torch.tensor([3]), start_tread=torch.tensor([1]), speed=torch.tensor([0.5]))
    row = torch.tensor([0])
    zero = torch.zeros(1)
    invalid = torch.zeros(1, dtype=torch.bool)
    weight = torch.tensor([100.0])
    p.reset(row, 0, torch.tensor([0.2]))

    def tick(n, tread, y, vz=0, height=0.34):
        loads = torch.zeros(1, 2, 11)
        if tread is not None:
            loads[:, :, tread] = 50
        p.native(
            n,
            loads=loads,
            body=zero,
            guide=zero,
            invalid=invalid,
            base_y=torch.tensor([y]),
            wheel_y=torch.full((1, 2), y),
            vz=torch.tensor([vz]),
            weight=weight,
            base_z=torch.tensor([height - (tread or 1) * d.RISE_M]),
        )

    for n in range(1, 26):
        tick(n, 1, 0.27)
    assert p.confirmed.item() == 0 and p.touch_tick.item() == -1
    tick(26, None, 0.301, -1.0)  # a genuine exit from the measured old tread
    assert p.air.item() and p.lip_leaving.item()
    for n in range(27, 47):
        tick(n, 2, 0.45, 0.7 if n == 27 else 0.0, height=0.38)
    assert p.confirmed.item() == 1
    assert p.rebound_speed.item() == pytest.approx(0.7)
    assert p.rebound_height.item() == pytest.approx(0.04)
    assert p.lip_to_contact.item() == 1
    args = dict(
        vz=zero,
        angular=torch.zeros(1, 2),
        leg_length=torch.tensor([0.22]),
        weight=weight,
        vx=torch.tensor([0.5]),
    )
    impact, bonus = p.reward_terms(**args)
    calm, duplicate = p.reward_terms(**args)
    assert impact.item() < calm.item() and bonus.item() == 0.25 and duplicate.item() == 0
    _, packed = p.summary(row, terminated=invalid)
    result = report(1, packed[0].tolist(), 3, speed=0.5, start_tread=1)
    assert result["all_treads_supported_episodes"] == 0
    assert result["supported_episodes_per_tread"] == [0, 1, 0]


def test_v6_contact_material_request_excludes_only_downhill_rows():
    from native_stand.simulation.isaac.contact_materials import ContactMaterials

    dr = SimpleNamespace(
        env=SimpleNamespace(motion_downhill_rigid_rows=torch.tensor([True, False, False])),
        profiles=torch.tensor([0, 0, -1]),
        amplitude=torch.full((3, 1), 0.5),
        episodes=torch.ones(3, dtype=torch.long),
    )
    materials = SimpleNamespace(
        dr=dr,
        config={
            "version": "motion_wheel_contact_reset_DR_v1",
            "compliant_probability": 0.5,
            "stiffness_n_m": (1e5, 1e6),
            "damping_ns_m": (500.0, 3000.0),
            "profiles": [0],
            "sampling": "reset_only",
        },
        actual=torch.zeros(3, 4),
        noise=lambda episodes, ids, count, tag: torch.full((len(ids), count), -0.9),
    )
    desired = ContactMaterials.request(materials, torch.tensor([2, 1, 0]))
    assert not desired[[0, 2]].any()
    assert desired[1, :2].min() > 0


def test_v6_engine_gate_accepts_isolated_tail_contacts_but_rejects_bad_rigid_penetration(tmp_path):
    from native_stand.artifacts.io import file_sha256, write_json
    from native_stand.artifacts.source_identity import module_digests, modules_digest
    from native_stand.simulation.isaac.motion_unified_assets import (
        DESCENT_PROBE_TREADS,
        PROGRESSIVE_EVIDENCE_VERSION,
        physical_identity,
        require_downhill_evidence,
    )
    from native_stand.tasks.motion import downhill as d
    from native_stand.tasks.motion import unified_level as u

    module = tmp_path / "source" / "native_stand"
    module.mkdir(parents=True)
    (module / "__init__.py").write_text("")
    assets = {
        "output_contract_sha256": "a" * 64,
        "runtime_template_sha256": "b" * 64,
        "delayed_execution": {},
        "motor_limits": [40, 40, 4.8, 40, 40, 4.8],
        "center_definition_canonical_json_sha256": "c" * 64,
        d.SCENE_KEY: d.geometry_configuration(),
        u.ASSET_KEY: {"solver": "source_motion_tgs", "receive": {}, "drop": {}},
    }
    job = SimpleNamespace(
        source_root=module.parent,
        curriculum=SimpleNamespace(version=u.PROGRESSIVE_COURSE),
        initialization=SimpleNamespace(sha256="d" * 64),
        assets=assets,
        as_run_record=lambda: dict(
            control={},
            action={},
            observation={},
            assets=assets,
            reward={
                "version": u.PROGRESSIVE_REWARD,
                "fields": {"downhill": d.reward_configuration(progressive=True)},
            },
        ),
    )
    records = {}
    for name in (*DESCENT_PROBE_TREADS, "drop_high", "mixed"):
        q = write_json(tmp_path / f"{name}.json", {"case": name})
        records[name] = dict(path=str(q), sha256=file_sha256(q))
    values = dict(
        version=PROGRESSIVE_EVIDENCE_VERSION,
        status="PASSED",
        ppo_updates=0,
        qualification_scope="engine_geometry_and_execution_only",
        plant_sha256=physical_identity(job),
        source_sha256=job.initialization.sha256,
        modules_sha256=modules_digest(module_digests(module.parent)),
        solver_request="source_motion_tgs",
        geometry=d.geometry_configuration(),
        watertight_risers=list(d.RISERS),
        descent={
            name: dict(
                verified_treads=list(treads),
                contact_clock_ms=1,
                isolated_pairs=True,
                rigid_main_wheel_readback=True,
                no_runtime_fault=True,
                finite=True,
                max_closure_m=0.0005,
                max_rigid_wheel_penetration_m=0.0003,
                max_contact_force_by_weight=5.0,
            )
            for name, treads in DESCENT_PROBE_TREADS.items()
        },
        drop_high_passed=True,
        H1_loaded_nonflat=sorted(u.ROUGH_FAMILIES.values()),
        dynamic_waveforms_verified=["burst", "ramp", "step"],
        raw_receipts=records,
    )
    gate = write_json(tmp_path / "gate.json", values)
    assets[d.EVIDENCE_KEY] = dict(path=str(gate), sha256=file_sha256(gate))
    assert (
        require_downhill_evidence(job)["qualification_scope"]
        == "engine_geometry_and_execution_only"
    )
    values["descent"]["ten_tail"]["max_rigid_wheel_penetration_m"] = 0.0011
    write_json(gate, values)
    assets[d.EVIDENCE_KEY]["sha256"] = file_sha256(gate)
    with pytest.raises(ValueError, match="engine/geometry"):
        require_downhill_evidence(job)
