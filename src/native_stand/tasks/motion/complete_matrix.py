"""Motion v5 target cohorts used by the full Motion job."""

COURSE = "motion050_full_matrix_branch_v8"
PROGRAM = "motion050_full_matrix_schedule_v8"
REWARD = "motion050_full_matrix_reward_v8"
ZERO_COURSE = "motion050_full_matrix_branch_v9"
ZERO_PROGRAM = "motion050_full_matrix_schedule_v9"
ZERO_REWARD = "motion050_full_matrix_reward_v9"
COURSES = (COURSE, ZERO_COURSE)
PROGRAMS = (PROGRAM, ZERO_PROGRAM)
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
SLOPE_SPEEDS = (1.0, 1.5, 1.8, 2.0)
CURB_SPEEDS = (1.0, 1.5, 2.0)
CURB_RISES = (0.02, 0.035, 0.05)
SPIN_SPEEDS = (2.0, 4.0, 6.0, 9.0, 12.0, 15.0)
HEIGHTS = (0.20, 0.25, 0.30, 0.34, 0.38, 0.40)
HEIGHT_SPEEDS = (0.80, 1.35, 1.8, 2.0)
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
