"""Credit shortening and forward wheel placement, not lift caused by pitching."""

SHORTEN_M = 0.09
PITCH_RAD = 0.45
TIP_RAD_S = 3.5
BOTTOM_START_M, BOTTOM_RANGE_M = -0.04, 0.03
REAR_START_M, REAR_RANGE_M = -0.125, 0.120
NONMAIN_LOAD_SHARE = 0.15
NONMAIN_LOAD_SCALE = 0.35
NONMAIN_IMPULSE_COEFFICIENT = 0.10
EXTENSION_TOLERANCE_M = 0.006
EXTENSION_SCALE_M = 0.012
EARLY_FORWARD_COST_FRACTION = 0.20
SUPPORT_FORWARD_COST_FRACTION = 0.40
PARTIAL_SUPPORT_CREDIT = 0.18
SUPPORT_TIMING_FLOOR = 0.80
SUPPORT_TIMING_MS = 500
UNCLEARED_MISS_MULTIPLIER = 3.5


def productive_lift(rise, hit_length, length, pitch, forward_tip_rate):
    shorten = ((hit_length - length).amin(-1) / SHORTEN_M).clamp(0, 1)
    upright = (1 + (pitch / PITCH_RAD).square()).reciprocal()
    quiet = (1 + (forward_tip_rate / TIP_RAD_S).square()).reciprocal()
    return rise.amin(-1).clamp(0, 1) * (0.15 + 0.85 * shorten) * (0.25 + 0.75 * upright * quiet)


def forward_placement(rear, wheel_bottom):
    # Dense credit begins when the worse wheel is near the crest. The full
    # load milestones and crossing boolean still use the strict physical gates.
    height = ((wheel_bottom.amin(-1) - BOTTOM_START_M) / BOTTOM_RANGE_M).clamp(0, 1)
    along = ((rear - REAR_START_M) / REAR_RANGE_M).clamp(0, 1)
    return height * along


def nonmain_load_cost(up_total, main_load, weight):
    # Score who supports the robot. A 1 ms impact spike is not 1 ms of
    # equivalent sustained body-weight squared. Keep an unbounded linear
    # tail for impacts while the original chassis protection stays strict.
    other = (up_total - main_load).clamp_min(0)
    share = other / up_total.maximum(0.60 * weight)
    support = ((share - NONMAIN_LOAD_SHARE).clamp_min(0) / NONMAIN_LOAD_SCALE).square()
    impulse = (other / weight - 1.0).clamp_min(0)
    return support + NONMAIN_IMPULSE_COEFFICIENT * impulse


def executed_extension_cost(goal_increase, actual_increase):
    # A single short exploration packet lowers the commanded reference. That
    # alone cannot turn the next several hundred ms of actual tucking into an
    # extension. Require both command and executed length to have increased.
    increase = goal_increase.minimum(actual_increase)
    x = (increase - EXTENSION_TOLERANCE_M).clamp_min(0) / EXTENSION_SCALE_M
    return 2 * ((1 + x.square()).sqrt() - 1)


def forward_cost_fraction(load_peak):
    # Penalize post-clear surge immediately; reach the full settle penalty
    # as real dual-wheel support grows and retain it through any later loss.
    return EARLY_FORWARD_COST_FRACTION + (1 - EARLY_FORWARD_COST_FRACTION) * (load_peak / 50).clamp(
        0, 1
    )


def support_credit(min_load, main_load, main_share, weight, *, over, supported):
    """Partial support stays useful without making a below-gate stance profitable."""
    balance = (min_load / (0.30 * weight)).clamp(0, 1)
    total = (main_load / (0.60 * weight)).clamp(0, 1)
    share = (main_share / 0.70).clamp(0, 1)
    evidence = balance.minimum(total).minimum(share)
    partial = PARTIAL_SUPPORT_CREDIT * evidence.pow(3)
    qualified = 0.65 + 0.35 * evidence
    return over * (partial + supported * (qualified - partial))


def support_milestone_timing(clear_age_ms):
    """Keep most of the support credit; time is a preference within one tier."""
    return (
        SUPPORT_TIMING_FLOOR
        + (1 - SUPPORT_TIMING_FLOOR) * (-clear_age_ms.clamp_min(0) / SUPPORT_TIMING_MS).exp()
    )
