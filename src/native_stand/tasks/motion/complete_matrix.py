"""Motion v5 target cohorts used by the full Motion job."""

from .drop_receive import COURSE as M09_COURSE

COURSE = "motion050_full_matrix_branch_v8"
PROGRAM = "motion050_full_matrix_schedule_v8"
REWARD = "motion050_full_matrix_reward_v8"
ZERO_COURSE = "motion050_full_matrix_branch_v9"
ZERO_PROGRAM = "motion050_full_matrix_schedule_v9"
ZERO_REWARD = "motion050_full_matrix_reward_v9"
MANEUVER_COURSE = "motion050_core_maneuver_branch_v10"
MANEUVER_PROGRAM = "motion050_core_maneuver_schedule_v10"
MANEUVER_REWARD = "motion050_core_maneuver_reward_v10"
DESCENT_COURSES = (COURSE, ZERO_COURSE)
DESCENT_PROGRAMS = (PROGRAM, ZERO_PROGRAM)
MANEUVER_COURSES = (MANEUVER_COURSE, M09_COURSE)
COURSES = (*DESCENT_COURSES, *MANEUVER_COURSES)
PROGRAMS = (*DESCENT_PROGRAMS, MANEUVER_PROGRAM)
ZERO_SPEED_COURSES = (ZERO_COURSE, *MANEUVER_COURSES)
ZERO_SPEED_PROGRAMS = (ZERO_PROGRAM, MANEUVER_PROGRAM)
SCENE = "motion_full_matrix_scene"
EVIDENCE = "motion_full_matrix_physical_evidence"
SLOPE, CURB = "slope_ramp", "curb_step005"
VERIFIED_WHEEL_MATERIAL = "native_verified_wheel_material_grid_v1"
SINGLE_SIDE_WITNESS = "single_side_cylinder_top_clearance_v1"
CURB_WITNESS = "curb_cylinder_solid_clearance_v1"
GRADE_IMPACT_ITERATIONS = (128, 8)
GRADE_IMPACT_ITERATIONS_FAST = (64, 8)
SPIN = ("high_spin_negative", "high_spin_positive")
FAMILIES = ("grade", "single_side", "threshold005", "step005")
GRADES = (8, 12, 16, 20)
MANEUVER_GRADES = (5, 8, 10)
SLOPE_SPEEDS = (1.0, 1.5, 1.8, 2.0)
CURB_SPEEDS = (1.0, 1.5, 2.0)
CURB_RISES = (0.02, 0.035, 0.05)
SPIN_SPEEDS = (2.0, 4.0, 6.0, 9.0, 12.0, 15.0)
HEIGHTS = (0.20, 0.25, 0.30, 0.34, 0.38, 0.40)
HEIGHT_SPEEDS = (0.80, 1.35, 1.8, 2.0)
DISTURBANCE = "stand_disturbance"
FOCUS_HEIGHTS = ((0.25, 0.45), (0.40, 0.32), (0.34, 0.23))
OTHER_HEIGHTS = (0.20, 0.30, 0.38)
DR_STAND_PEAK_MPS = 0.45
DR_STAND_PEAK_STEPS = 10  # 100 ms at the fixed 10 ms policy clock
MANEUVER_PUSH_STEP = 650  # .25 m height ramp ends at 5.5 s; allow another 1 s
CURB_STEPS = 600
CURB_RISE = 0.05
CURB_WIDTH = 0.05
CURB_RUNOUT_Y = 0.80
ROAD_HALF = 36.0
CURB_ENTRY = -0.90
SINGLE_ENTRY = 3.0
SOLVER_POSITION, SOLVER_VELOCITY = 64, 8
SINGLE_SIDE_MAX_CELL_M = 0.7


def curb_rise_for_level(level: int) -> float:
    """Progressive curb height curriculum: 2.0 cm -> 3.5 cm -> 5.0 cm."""
    if 0 <= level < len(CURB_RISES):
        return CURB_RISES[level]
    return CURB_RISE


def targets(base, *, include_curb=True):
    result = {
        **base,
        "level_turn": [*base["level_turn"], [3.6, 0.8, 0.34]],
        "multi_height": [[v, 0.5, 0.25] for v in HEIGHT_SPEEDS],
        SLOPE: [[v, 0, 0.34] for v in SLOPE_SPEEDS],
        **{
            key: [[0, sign * w, 0.34] for w in SPIN_SPEEDS]
            for key, sign in zip(SPIN, (-1, 1), strict=True)
        },
    }
    if include_curb:
        result[CURB] = [[v, 0, 0.34] for v in CURB_SPEEDS]
    return result


WEIGHTS = dict(
    relay_brake025=0.120,
    relay_brake_rise_launch=0.110,
    drop_catch=0.080,
    level_turn=0.065,
    straight_micro_yaw=0.060,
    downhill020=0.120,
    dynamic_speed=0.060,
    rough_h1=0.070,
    multi_height=0.190,
    slope_ramp=0.055,
    curb_step005=0.045,
    high_spin_negative=0.0125,
    high_spin_positive=0.0125,
)

# When curb_step005 is deferred, redistribute its 4.5% focus weight to
# high_spin (-/+), slope_ramp, and rough_h1 so every sub-cohort keeps >=20 ended episodes/100 updates.
WEIGHTS_NO_CURB = dict(
    relay_brake025=0.120,
    relay_brake_rise_launch=0.110,
    drop_catch=0.080,
    level_turn=0.065,
    straight_micro_yaw=0.060,
    downhill020=0.120,
    dynamic_speed=0.060,
    rough_h1=0.080,
    multi_height=0.190,
    slope_ramp=0.070,
    high_spin_negative=0.0225,
    high_spin_positive=0.0225,
)


MANEUVER_WEIGHTS = dict(
    relay_brake025=0.06,
    relay_brake_rise_launch=0.06,
    drop_catch=0.07,
    level_turn=0.19,
    straight_micro_yaw=0.04,
    dynamic_speed=0.18,
    rough_h1=0.04,
    multi_height=0.19,
    slope_ramp=0.055,
    high_spin_negative=0.0175,
    high_spin_positive=0.0175,
    stand_disturbance=0.08,
)


def maneuver_targets(base):
    return {
        **{
            key: value
            for key, value in targets(base, include_curb=False).items()
            if key != "downhill020"
        },
        "multi_height": [[vx, 0.5, 0.25] for vx in (0.8, 1.35, 2.0, 3.0)],
        SLOPE: [[vx, 0, 0.34] for vx in (1.0, 1.5, 2.0)],
        DISTURBANCE: [[0, 0, 0.34]],
    }


def _height_speed(speed, height):
    return min(speed, 1.0) if height == 0.20 else speed


def maneuver_variants(axis, target):
    speed, yaw, height = target
    if axis == "level_turn":
        return [
            (f"turn{round(100 * h)}_{s}_{t}", (s * speed, t * yaw, h), weight / 4)
            for h, weight in FOCUS_HEIGHTS
            for s in (-1, 1)
            for t in (-1, 1)
        ]
    if axis == "dynamic_speed":
        heights = ((0.25, 0.33), (0.40, 0.24), (0.34, 0.199))
        return [
            (f"h{round(100 * h)}_{kind}_{s}", (s * speed, 0, h), weight * part / 2)
            for h, weight in heights
            for kind, part in (("step", 0.60), ("ramp", 0.40))
            for s in (-1, 1)
        ] + [
            (f"h{round(100 * h)}_step_{s}", (s * _height_speed(speed, h), 0, h), 0.0385)
            for h in OTHER_HEIGHTS
            for s in (-1, 1)
        ]
    if axis == "multi_height":
        heights = ((0.25, 0.36), (0.40, 0.27), (0.34, 0.13))
        return [
            (f"height{round(100 * h)}_{s}", (s * _height_speed(speed, h), 0, h), weight / 3)
            for h, weight in (*heights, *((h, 0.08) for h in OTHER_HEIGHTS))
            for s in (-1, 0, 1)
        ]
    if axis == SLOPE:
        return [(f"grade_{sign}_ramp", (sign * speed, 0, height), 0.5) for sign in (-1, 1)]
    return variants(axis, target)


def is_push_purpose(purpose):
    return purpose == "recovery_initial_push" or (
        purpose.startswith("focus_stand_disturbance_") and "_push_" in purpose
    )


def variants(axis, target):
    speed, yaw, height = target
    if axis == SLOPE:
        items = [(f, sign * speed, 0, height) for f in FAMILIES[:2] for sign in (-1, 1)]
    elif axis == CURB:
        speeds = (speed, 0.5) if speed == CURB_SPEEDS[-1] else (speed,)
        items = [(f, sign * v, 0, height) for f in FAMILIES[2:] for sign in (-1, 1) for v in speeds]
    elif axis == "multi_height":
        items = [
            (f"height{round(100 * h):03d}", sign * min(speed, 1.0 if h == 0.2 else speed), 0, h)
            for h in HEIGHTS
            for sign in (0, -1, 1)
        ]
        items += [
            (f"turn{round(100 * h):03d}", s * min(1.2, speed), s * yaw, h)
            for h in (0.25, 0.40)
            for s in (-1, 1)
        ]
    else:
        return None
    return [(f"{tag}_{vx:+g}_{w:+g}", (vx, w, h), 1 / len(items)) for tag, vx, w, h in items]


def configuration(
    *,
    grade_contact_repair=False,
    single_side_repair=False,
    curb_repair=False,
    grade_impact_iterations=GRADE_IMPACT_ITERATIONS,
):
    if single_side_repair and not grade_contact_repair:
        raise ValueError("Single-side protection inherits the verified grade and material scope")
    if curb_repair and not single_side_repair:
        raise ValueError("Curb clearance inherits the verified single-side scene")
    result = {
        "version": (
            "motion050_slope_curb_spin_v4"
            if curb_repair
            else "motion050_slope_curb_spin_v3"
            if single_side_repair
            else "motion050_slope_curb_spin_v2"
            if grade_contact_repair
            else "motion050_slope_curb_spin_v1"
        ),
        "grades_deg": list(GRADES),
        "curb_rise_m": CURB_RISE,
        "threshold_depth_m": CURB_WIDTH,
        "curb_runout_y_m": CURB_RUNOUT_Y,
        "wheel_radius_m": 0.06,
        "spin_caps_radps": [-15.0, 15.0],
        "preflight_closure_m": 0.002,
        "preflight_rigid_penetration_m": 0.001,
        "solver_position_iterations": SOLVER_POSITION,
        "solver_velocity_iterations": SOLVER_VELOCITY,
        "solver_scope": "slope_and_curb_articulations_only",
        "single_side_max_cell_m": SINGLE_SIDE_MAX_CELL_M,
        "push_recovery_deadline_s": 5.0,
    }
    if grade_contact_repair:
        result["wheel_material_write"] = VERIFIED_WHEEL_MATERIAL
        result["grade_contact"] = {
            "main_wheel_contact_offset_m": 0.030,
            "rest_offset_m": 0.0,
            "penetration_geometry": "exact_cylinder_against_regular_grade_top_v1",
        }
    if single_side_repair:
        result["single_side_witness"] = {
            "version": SINGLE_SIDE_WITNESS,
            "projection_margin_m": 0.0001,
            "same_episode_adjacent_ticks": True,
        }
    if curb_repair:
        result["curb_witness"] = {
            "version": CURB_WITNESS,
            "projection_margin_m": 0.0001,
            "same_episode_adjacent_ticks": True,
        }
        result["grade_impact_iterations"] = list(grade_impact_iterations)
    return result


def maneuver_scene(*, compact_grid=False, grade_impact_repair=False, shared_grade_plane=False):
    if (grade_impact_repair or shared_grade_plane) and not compact_grid:
        raise ValueError("Motion grade impact repair requires the compact grid")
    if grade_impact_repair and shared_grade_plane:
        raise ValueError("Motion grade collision choices are mutually exclusive")
    result = configuration(grade_contact_repair=True)
    for key in ("curb_rise_m", "threshold_depth_m", "curb_runout_y_m", "single_side_max_cell_m"):
        del result[key]
    result.update(
        version="motion050_regular_grade_v10",
        grades_deg=list(MANEUVER_GRADES),
        families=["grade"],
        solver_scope="regular_grade_articulations_only",
    )
    if compact_grid:
        result.update(
            version="motion050_regular_grade_compact_grid_v1",
            origin_grid={"spacing_m": 1.50, "max_envs": 4096},
        )
    if grade_impact_repair:
        result.update(
            version="motion050_regular_grade_compact_native_box_v1",
            grade_impact_iterations=list(GRADE_IMPACT_ITERATIONS),
            regular_grade_collider="native_box_v1",
        )
    if shared_grade_plane:
        result.update(
            version="motion050_regular_grade_compact_shared_plane_v1",
            grade_impact_iterations=list(GRADE_IMPACT_ITERATIONS),
            regular_grade_collider="shared_plane_v1",
        )
    return result


def scene_configurations():
    return (
        configuration(),
        configuration(grade_contact_repair=True),
        configuration(grade_contact_repair=True, single_side_repair=True),
        configuration(grade_contact_repair=True, single_side_repair=True, curb_repair=True),
        configuration(
            grade_contact_repair=True,
            single_side_repair=True,
            curb_repair=True,
            grade_impact_iterations=GRADE_IMPACT_ITERATIONS_FAST,
        ),
    )
