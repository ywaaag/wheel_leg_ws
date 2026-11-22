"""Real primitive support math; no physics engine or GPU execution."""

from types import SimpleNamespace as NS

import pytest
import torch

from native_stand.simulation.terrain_geometry import vertical_support_points
from native_stand.students.motion_runtime_reduction import GeometryGaps

FROZEN_TEST_SCOPE = "PORTABLE"


def rotate(q, value):
    # SDK3 XYZW convention; injected math does not replace the support algorithm.
    v = q[..., :3]
    twice = 2 * torch.cross(v, value, dim=-1)
    return value + q[..., 3:] * twice + torch.cross(v, twice, dim=-1)


def inverse(q, value):
    return rotate(torch.cat((-q[..., :3], q[..., 3:]), -1), value)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_saved_stair_lower_leg_has_positive_separating_axis(dtype):
    from native_stand.simulation.terrain_geometry import primitive_box_gaps

    # CPU USD FK of the u38 failure pose, translated to the step edge. Original
    # four-axis proxy: -5.927042mm. Closest segment/box separation: +38.889968mm.
    matrix = torch.eye(4, dtype=dtype)
    matrix[:3, :3] = torch.tensor(
        [
            [0.9936917295808874, 0.04385646098253727, 0.1032151025414015],
            [-0.07905796202340332, 0.9267136335793829, 0.3673577003123845],
            [-0.07953983406602606, -0.37320028425523044, 0.9243348758045239],
        ],
        dtype=dtype,
    )
    helper = GeometryGaps(
        [(dict(body="robot", type="Capsule", radius=0.022, height=0.251283, axis="Z"), 0, matrix)],
        {},
        "cpu",
        dtype,
    )
    center = torch.tensor(
        [[[0.5056930184554, -0.01614223883625, 0.18424926348639525]]], dtype=dtype
    )
    q = center.new_tensor([[[0, 0, 0, 1]]])
    lower, upper = center.new_tensor([[-2.5, 0, 0]]), center.new_tensor([[2.5, 5, 0.06]])
    gap = primitive_box_gaps(helper, center, q, lower, upper, inverse, rotate)
    assert gap.item() == pytest.approx(0.03888996778716054, abs=2e-7)


def test_authored_chassis_box_can_clear_riser_top_edge_with_world_bounds_overlapping():
    from native_stand.simulation.terrain_geometry import primitive_box_gaps

    # Authored chassis dimensions: 0.32 * 0.14 * 0.14 m. On row 0 the old
    # four-axis proxy was -18.06 mm while the OBB is above and behind the edge.
    # Row 1 has 7 mm of actual overlap through the riser face.
    positions = torch.tensor(
        [[[0.0055423786, -0.0578272045, 0.2913242954]], [[0.0, -0.063, 0.14]]],
        dtype=torch.float64,
    )
    orientations = positions.new_tensor(
        [[[-0.2267491799, -0.2011663173, 0.0478098988, 0.9517516145]], [[0, 0, 0, 1]]]
    )
    matrix = torch.diag(positions.new_tensor([0.32, 0.14, 0.14, 1.0]))
    helper = GeometryGaps(
        [(dict(body="robot", type="Cube", size=1.0), 0, matrix)], {}, "cpu", positions.dtype
    )
    low = positions.new_tensor([[-2.5, 0, 0]]).expand(2, -1)
    high = positions.new_tensor([[2.5, 5, 0.20]]).expand(2, -1)
    gaps = primitive_box_gaps(helper, positions, orientations, low, high, inverse, rotate)
    assert gaps[0, 0] == pytest.approx(0.0227568713, abs=1e-7)
    assert gaps[1, 0] == pytest.approx(-0.007, abs=1e-10)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_finite_main_wheel_edge_clearance_keeps_true_penetration_guard(dtype):
    from native_stand.simulation.terrain_geometry import primitive_box_gaps

    # Production u162 fault snapshot, translated to the riser. The old axes
    # reported -5.295 mm while n=(0,-.94608,.32394) separates by +0.0168 mm.
    # The second row uses a known 7 mm overlap through a solid riser face.
    positions = torch.tensor(
        [[[0.114408493041992, -0.034629821777344, 0.23931749165058136]], [[0, -0.053, 0.1]]],
        dtype=dtype,
    )
    q = positions.new_tensor(
        [[[-0.702304720879, 0.460611969233, -0.284012466669, 0.462538123131]], [[0, 0, 0, 1]]]
    )
    q = q / q.norm(dim=-1, keepdim=True)
    matrix = torch.eye(4, dtype=dtype)
    matrix[:3, :3] = positions.new_tensor(
        [
            [6.4012113643e-7, 0, 0.9999999999997953],
            [0, 1, 0],
            [-0.9999999999997953, 0, 6.4012113643e-7],
        ]
    )
    shape = dict(body="robot", type="Cylinder", radius=0.06, height=0.033, axis="Z")
    helper = GeometryGaps([(shape, 0, matrix)], {}, "cpu", dtype)
    lo = positions.new_tensor([[-2.5, 0, 0]]).expand(2, -1)
    hi = positions.new_tensor([[2.5, 5, 0.2]]).expand(2, -1)
    gaps = primitive_box_gaps(helper, positions, q, lo, hi, inverse, rotate)
    assert gaps[0, 0] == pytest.approx(0.000016822883, abs=2e-7)
    assert gaps[1, 0] == pytest.approx(-0.007, abs=2e-8)


@pytest.mark.parametrize(
    "start,end,distance",
    [
        ((0, -0.1, 0.2), (0, 0.1, 0.6), 0.2 / 5**0.5),
        ((0, 0.1, 0.6), (0, -0.1, 0.2), 0.2 / 5**0.5),
        ((0, -0.1, 0.2), (0, -0.1, 0.2), 0.1),
        ((0, 0.1, 0.1), (0, 0.1, 0.1), 0.0),
        ((-2, -0.1, 0.1), (2, -0.1, 0.1), 0.1),
        ((0, -0.1, 0.1), (0, 0.1, 0.1), 0.0),
        ((0, -0.1, 0.3), (0, -0.2, 0.4), 0.02**0.5),
    ],
)
def test_segment_box_closest_features_include_endpoints_parallel_and_interior(start, end, distance):
    from native_stand.simulation.terrain_geometry import _closest_segment_box_point

    a, b = (torch.tensor([[v]], dtype=torch.float64) for v in (start, end))
    lower, upper = a.new_tensor([[[-2.5, 0, 0]]]), a.new_tensor([[[2.5, 5, 0.2]]])
    point = _closest_segment_box_point(a, b, lower, upper)
    gap = (point - point.clamp(lower, upper)).norm(dim=-1)
    assert gap.item() == pytest.approx(distance, abs=1e-12)


@pytest.mark.parametrize("height", [0.1, 0.4])
def test_capsule_real_box_penetration_still_fails_same_five_mm_guard(height):
    from native_stand.simulation.terrain_geometry import primitive_box_gaps

    helper = GeometryGaps(
        [
            (
                dict(body="robot", type="Capsule", radius=0.022, height=height, axis="Z"),
                0,
                torch.eye(4, dtype=torch.float64),
            )
        ],
        {},
        "cpu",
        torch.float64,
    )
    center = torch.tensor([[[0.0, 0.1, 0.1]]], dtype=torch.float64)
    gap = primitive_box_gaps(
        helper,
        center,
        center.new_tensor([[[0, 0, 0, 1]]]),
        center.new_tensor([[-2.5, 0, 0]]),
        center.new_tensor([[2.5, 5, 0.2]]),
        inverse,
        rotate,
    )
    assert gap.item() < -0.005


def test_all_primitive_support_z_matches_existing_plane_guard_with_transforms():
    rng = torch.Generator().manual_seed(441)
    geometry = []
    for i, kind in enumerate(("Cube", "Sphere", "Capsule", "Cylinder")):
        q = torch.randn(4, generator=rng, dtype=torch.float64)
        q /= q.norm()
        r = rotate(q.expand(3, 4), torch.eye(3, dtype=torch.float64)).T
        matrix = torch.eye(4, dtype=torch.float64)
        matrix[:3, :3] = r
        matrix[:3, 3] = torch.randn(3, generator=rng, dtype=torch.float64)
        geometry.append(
            (
                dict(body="robot", type=kind, size=0.6, radius=0.12, height=0.42, axis="Y"),
                i,
                matrix,
            )
        )
    helper = GeometryGaps(geometry, {}, "cpu", torch.float64)
    positions = torch.randn(5, 4, 3, generator=rng, dtype=torch.float64)
    q = torch.randn(5, 4, 4, generator=rng, dtype=torch.float64)
    q /= q.norm(dim=-1, keepdim=True)
    points = vertical_support_points(helper, positions, q, inverse, rotate)
    gaps, _ = helper.measure(positions, q, inverse, 0.0)
    torch.testing.assert_close(points[..., 2], gaps, rtol=1e-12, atol=1e-12)


def test_translated_capsule_queries_terrain_at_support_xy_not_body_origin():
    from native_stand.simulation.terrain_surface import TriangleRoads

    helper = GeometryGaps(
        [
            (
                dict(body="robot", type="Capsule", radius=0.02, height=0.42, axis="Y"),
                0,
                torch.tensor(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.1],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    dtype=torch.float64,
                ),
            )
        ],
        {},
        "cpu",
        torch.float64,
    )
    angle = torch.tensor(0.4, dtype=torch.float64)
    q = torch.tensor([[[torch.sin(angle / 2), 0.0, 0.0, torch.cos(angle / 2)]]])
    p = torch.tensor([[[0.0, 0.0, 0.1]]], dtype=torch.float64)
    point = vertical_support_points(helper, p, q, inverse, rotate)
    # Mesh height = 0.08 + 0.5*worldY; worldY = assetX-spawnX.
    x = torch.arange(31, dtype=torch.float64) * 0.1
    h = (0.08 + 0.5 * (x - 1.0)).expand(31, 31)
    surface = TriangleRoads(
        torch.stack((h * 0, h)),
        torch.zeros(1, 3, dtype=torch.float64),
        torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64),
        torch.tensor([1]),
        cell=0.1,
        length=3.0,
        width=3.0,
        repetitions=1,
        spawn_x=1.0,
    )
    wrong_ground, _ = surface.sample(p[..., :2])
    correct_ground, _ = surface.sample(point[..., :2])
    old_gap = point[..., 2] - wrong_ground
    correct_gap = point[..., 2] - correct_ground
    assert old_gap.item() < -0.005 and correct_gap.item() > 0.005
    assert point[..., 1].item() != pytest.approx(p[..., 1].item())


def test_runtime_failure_report_keeps_infinite_limits_as_explicit_evidence(tmp_path):
    from native_stand.artifacts.io import read_json
    from native_stand.simulation.isaac.motion_backend import MotionProductionAdapter

    adapter = MotionProductionAdapter()
    snapshot = torch.zeros(1, 32)
    snapshot[0, 4] = 1
    adapter.context = NS(run_dir=tmp_path, updates_used=3)
    adapter.env = NS(
        recovery_snapshot=snapshot,
        motion_timing=NS(tick=2210),
        student_fault_joint_data={"limits": torch.tensor([[[-torch.inf, torch.inf]]])},
        cfg=NS(closure_fault_m=0.005),
        recovery_config={"initialization": {"severe_penetration_m": 0.005}},
    )
    adapter.record_runtime_fault()
    saved = read_json(tmp_path / "runtime_fault_detail.json")
    assert saved["pre_reset_joints"]["limits"] == [[["-inf", "inf"]]]
    assert saved["severe_penetration_m"] == 0.005
