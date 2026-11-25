/* Host reference adapter. The linked firmware owns detection and adoption.
 * Simulation supplies IMU, encoder and driver feedback; no terrain input. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "leg_const.hpp"
#include "rl_control.h"
#include "rl_stair.h"

void getPhi(float, float, float, float, float, float, float,
            float *, float *, float *, float *);
void stair_leg_speed(float, float, float, float, float, float, float, float, float,
                     float *, float *, float *, float *);

/* The compiler adapter makes only the three function-local KF variables
 * per-row. The state update and all thresholds come from the pinned C. */
#include "stair_speed_state.h"
float stair_world_x_speed(StairSpeedState *, float, const float[3], const float[3], float, float *);

typedef struct {
    uint32_t tick, sequence, imu_tick, imu_sequence, feedback_ticks[6], feedback_mask;
    uint32_t link_fresh, feedback_ready, driving, motion_ready, torque_source;
    float pitch, roll, yaw, gyro[3], quaternion[4], specific_force[3];
    float q[4], dq[6], torque_nm[6], command[3];
} Feedback;

enum { DRIVER_FEEDBACK, V4_MOTOR_PROXY };

typedef struct {
    uint32_t sequence, tick, epoch, actor, previous_source, previous_sequence;
    float observation[31];
} Input;

typedef struct {
    uint32_t phase, fault, owner, request, epoch, adopted_sequence, adopted_now;
    uint32_t impact_tick, stair_tick, ready_tick, return_tick, loaded_ms, support_suspended;
    uint32_t can_enter, anchored, control_fault, expedited, blend_remaining;
    float target[6], pd_limited_nm[6], load_estimate[2], tread_estimate[2], adopted_height_m;
    float wheel_to_root_m[2], vx_estimate, accel_up, accel_forward;
} Readback;

typedef struct {
    RLStairHandoff stair;
    RLControlState control;
    RLShadowSnapshot feedback;
    RLShadowCommand pending;
    StairSpeedState speed;
} Row;

size_t stair_bridge_size(unsigned kind)
{
    switch (kind) {
    case 0: return sizeof(Row);
    case 1: return sizeof(Feedback);
    case 2: return sizeof(Input);
    case 3: return sizeof(Readback);
    default: return 0;
    }
}

/* Replay starts at a real upstream Motion adoption, after the LQR startup. */
void stair_bridge_reset(void *rows, unsigned i, uint32_t tick, uint32_t sequence,
                        float height, const float adopted[6])
{
    Row *r = (Row *)rows + i;
    const uint32_t previous_epoch = r->control.epoch;
    memset(r, 0, sizeof(*r));
    RLStairReset(&r->stair);
    r->control.epoch = previous_epoch;
    RLControlReset(&r->control);
    r->control.active = r->control.ready = r->control.timing = r->control.ramp_completed = 1u;
    r->control.adopted_tick_ms = tick;
    r->control.adopted_sequence = sequence;
    r->control.adopted_height_m = height;
    memcpy(r->control.adopted_target, adopted, sizeof(r->control.adopted_target));
    (void)RLControlSetCommandHeight(&r->control, height);
}

static void proprio(RLMotion31Snapshot *o, const Feedback *f)
{
    RLMotion31MapLqrAttitude(o, f->roll, f->pitch, f->gyro[0], f->gyro[1], f->gyro[2]);
    memcpy(o->joint_position_rad, f->q, sizeof(f->q));
    memcpy(o->joint_velocity_rad_s, f->dq, sizeof(f->dq));
}

static int feedback(Row *r, const Feedback *f, RLStairSample *s)
{
    RLShadowSnapshot *o = &r->feedback;
    RLControlState *c = &r->control;
    o->tick_ms = f->tick;
    o->sequence = f->sequence;
    o->imu_update_tick_ms = f->imu_tick;
    o->imu_update_sequence = f->imu_sequence;
    memcpy(o->feedback_receive_tick_ms, f->feedback_ticks, sizeof(f->feedback_ticks));
    o->feedback_valid_mask = f->feedback_mask;
    proprio(&o->motion, f);
    o->motion.command_vx_m_s = f->command[0];
    o->motion.command_yaw_rad_s = f->command[1];
    o->motion.command_height_m = RLStairEngaged(&r->stair) ? RL_STAIR_GOAL_M : f->command[2];
    if (RLControlSetCommandHeight(c, o->motion.command_height_m) != 0) return -1;
    RLControlFillPrevious(c, o);

    /* No struct ABI change: bit 0 is the original driving flag. Bit 1
       marks a manual operator capture; the second byte carries raw changeL. */
    int driving = (f->driving & 1u) != 0u;
#ifdef RL_STAIR_CAN_ENABLE
    if (f->driving & 2u)
        driving = driving && RLStairModeEnabled((int)((f->driving >> 8) & 255u));
#endif
    /* Same axis/sign and estimator calls as CurrentRLSnapshot. The driver
     * report is an input, not collector truth and not a second plant force. */
    *s = (RLStairSample){
        .tick_ms = f->tick, .imu_sequence = f->imu_sequence, .link_fresh = f->link_fresh != 0,
        .feedback_fresh = f->feedback_ready && RLControlFeedbackFresh(o, f->tick) &&
                         RLMotion31ValidateSnapshot(&o->motion) == 0,
        .can_enter = f->link_fresh && driving && r->stair.phase == RL_STAIR_IDLE &&
                     RLControlOwner(c) == RL_OWNER_RL &&
                     fabsf(c->adopted_height_m - RL_STAIR_APPROACH_M) <= RL_STAIR_APPROACH_TOL_M &&
                     isfinite(f->command[0]) && f->command[0] > RL_STAIR_APPROACH_MIN_VX_MPS &&
                     fabsf(f->command[1]) <= RL_STAIR_APPROACH_MAX_YAW_RAD_S,
        .vx_cmd = f->command[0], .pitch = f->pitch, .roll = f->roll,
        .pitch_rate = f->gyro[1], .roll_rate = f->gyro[0],
        .omega_squared = f->gyro[0]*f->gyro[0] + f->gyro[1]*f->gyro[1] + f->gyro[2]*f->gyro[2],
        .wheel_up_estimate_n = {NAN, NAN},
        .wheel_forward_mps = {-f->dq[5]*R_W, -f->dq[2]*R_W},
    };
    RLStairProjectAcceleration(f->quaternion, f->specific_force, &s->accel_up, &s->accel_forward);
    const float q[6] = {f->q[0], f->q[1], 0, f->q[2], f->q[3], 0};
    float angle[4], unused[2];
    if (RLMotion31MapPolicyTargets(q, angle, unused) != 0) return -1;
    const float v[4] = {f->dq[4], f->dq[3], f->dq[1], -f->dq[0]};
    float phi2[2], phi3[2], leg_rate[2];
    for (unsigned k = 0; k < 2; ++k) {
        const float a = angle[2*k], b = angle[2*k+1];
        float theta;
        getPhi(a, b, L_1, L_2, L_3, L_4, L_5, phi2+k, phi3+k, o->leg_length_m+k, &theta);
        o->leg_spread_rad[k] = a-b;
        s->swing[k] = PI/2.0f-theta + f->pitch;
        s->wheel_to_root_m[k] = o->leg_length_m[k]*cosf(s->swing[k])*cosf(f->roll) +
                               (k == 0 ? -R_L : R_L)*sinf(f->roll) + R_W;
        const float va = fabsf(v[2*k]) < .022f ? 0.0f : v[2*k];
        const float vb = fabsf(v[2*k+1]) < .022f ? 0.0f : v[2*k+1];
        float unused_speed[3] = {0};
        leg_rate[k] = 0;
        stair_leg_speed(va, vb, L_1, L_2, L_3, L_4, L_5, a, b,
                        unused_speed, leg_rate+k, unused_speed+1, unused_speed+2);
    }
    /* getStateData: encoder velocities plus the deployed five-link swing term.
     * Retain its original degrees conversion and IMU axes, including on impact. */
    const float speed_observed = R_W * (-f->dq[5]/DEG_2_RAD + leg_rate[0]
                                      -f->dq[2]/DEG_2_RAD + leg_rate[1]) * .5f * DEG_2_RAD;
    const float acc[3] = {-f->specific_force[1], -f->specific_force[0], f->specific_force[2]};
    const float eul[3] = {f->roll*RAD_2_DEG, f->pitch*RAD_2_DEG, f->yaw*RAD_2_DEG};
    s->vx_estimate = stair_world_x_speed(&r->speed, .005f, acc, eul, speed_observed, NULL);

    const float zero[4] = {0};
    float spring[4], reported[4], motor[4];
    const float *tau = f->torque_nm;
    if (f->torque_source == V4_MOTOR_PROXY) {
        /* Driver feedback proxy only. Never inject this spring term into V4. */
        if (RLMotion31MapPolicyLegTorqueToMotorOrder(f->torque_nm, motor) != 0 ||
            RLControlCompensateSpring(motor, o->leg_length_m, o->leg_spread_rad, reported) != 0)
            return -1;
        tau = reported;
    } else if (f->torque_source != DRIVER_FEEDBACK) {
        return -1;
    }
    if (RLControlCompensateSpring(zero, o->leg_length_m, o->leg_spread_rad, spring) == 0) {
        s->wheel_up_estimate_n[0] = RLStairWheelLoad(angle[0], angle[1], phi2[0], phi3[0],
            spring[0]-tau[0], spring[1]-tau[1], f->pitch, f->roll);
        s->wheel_up_estimate_n[1] = RLStairWheelLoad(angle[2], angle[3], phi2[1], phi3[1],
            tau[2]-spring[2], tau[3]-spring[3], f->pitch, f->roll);
    }
    return 0;
}

int stair_bridge_pd(void *rows, unsigned i, const Feedback *f, Readback *out)
{
    Row *r = (Row *)rows + i;
    RLStairSample s;
    RLControlState *c = &r->control;
    if (feedback(r, f, &s) != 0) return -1;
    RLStairUpdate(&r->stair, &s);
    const int expedited = RLControlSelectActor(c, r->stair.phase == RL_STAIR_ACTIVE ? RL_ACTOR_STAIR : RL_ACTOR_MOTION);
    if (RLStairEngaged(&r->stair)) {
        r->feedback.motion.command_height_m = RL_STAIR_GOAL_M;
        (void)RLControlSetCommandHeight(c, RL_STAIR_GOAL_M);
    }
    RLControlFrame frame = {0};
    const uint32_t previous_seq = c->adopted_sequence;
    int adopted = 0;
    if (r->stair.phase != RL_STAIR_STOPPED) {
        const int motion_ready = f->motion_ready && fabsf(s.swing[0]) <= RL_CONTROL_MOTION_SWING_LIMIT_RAD &&
                                 fabsf(s.swing[1]) <= RL_CONTROL_MOTION_SWING_LIMIT_RAD;
        const int rc = RLControlExecute(c, f->tick, RLStairEngaged(&r->stair) || motion_ready,
                                       &r->feedback, &r->pending, &frame);
        if (rc != 0 && RLStairEngaged(&r->stair)) {
            RLStairStop(&r->stair, RL_STAIR_POLICY);
        } else if (rc == 0 && c->adopted_sequence != previous_seq) {
            adopted = 1;
            RLStairOnAdopt(&r->stair, c->actor, f->tick);
        }
    }
    *out = (Readback){
        .phase = r->stair.phase, .fault = r->stair.fault,
        .owner = r->stair.phase == RL_STAIR_STOPPED ? RL_OWNER_INHIBITED : RLControlOwner(c),
        .request = c->requested_actor, .epoch = c->epoch, .adopted_sequence = c->adopted_sequence,
        .adopted_now = (unsigned)adopted, .impact_tick = r->stair.impact_tick,
        .stair_tick = r->stair.stair_adopted_tick, .ready_tick = r->stair.supported_tick,
        .return_tick = r->stair.motion_adopted_tick, .loaded_ms = r->stair.support.loaded_ms,
        .support_suspended = r->stair.support_suspended,
        .can_enter = (unsigned)s.can_enter, .anchored = r->stair.have_anchor,
        .control_fault = c->fault, .expedited = (unsigned)expedited, .blend_remaining = c->blend_remaining,
        .load_estimate = {s.wheel_up_estimate_n[0], s.wheel_up_estimate_n[1]},
        .tread_estimate = {r->stair.tread_estimate_m[0], r->stair.tread_estimate_m[1]},
        .adopted_height_m = c->adopted_height_m,
        .wheel_to_root_m = {s.wheel_to_root_m[0], s.wheel_to_root_m[1]},
        .vx_estimate = s.vx_estimate, .accel_up = s.accel_up, .accel_forward = s.accel_forward,
    };
    memcpy(out->target, c->adopted_target, sizeof(out->target));
    memcpy(out->pd_limited_nm, frame.tau_limited_nm, sizeof(out->pd_limited_nm));
    return 0;
}

int stair_bridge_observation(void *rows, unsigned i, const Feedback *aged, Input *out)
{
    Row *r = (Row *)rows + i;
    if (r->stair.phase == RL_STAIR_STOPPED || r->feedback.sequence == 0u) return -1;
    RLShadowSnapshot o = r->feedback;
    if (aged) proprio(&o.motion, aged);
    RLControlFillPrevious(&r->control, &o);
    *out = (Input){.sequence = o.sequence, .tick = o.tick_ms, .epoch = o.control_epoch,
                   .actor = o.requested_actor, .previous_source = o.previous_source,
                   .previous_sequence = o.adopted_sequence};
    return out->actor == RL_ACTOR_STAIR ? RLStairBuildObservation(&o.motion, out->observation)
                                      : RLMotion31BuildObservation(&o.motion, out->observation);
}

int stair_bridge_publish(void *rows, unsigned i, const Input *obs, uint32_t output_tick,
                         const float mean[6], const float stair_physical[6])
{
    Row *r = (Row *)rows + i;
    RLShadowCommand p = {
        .snapshot_sequence = obs->sequence, .snapshot_tick_ms = obs->tick,
        .output_tick_ms = output_tick, .valid = 1,
        .previous_source = (uint8_t)obs->previous_source, .actor = (uint8_t)obs->actor,
        .control_epoch = obs->epoch, .previous_sequence = obs->previous_sequence,
    };
    memcpy(p.action, mean, sizeof(p.action));
    memcpy(p.preview.observation, obs->observation, sizeof(p.preview.observation));
    if (p.actor == RL_ACTOR_STAIR) {
        if (!stair_physical) return -1;
        memcpy(p.preview.target, stair_physical, sizeof(p.preview.target));
    } else if (RLMotion31DecodeOutput(p.action, obs->observation[24]*0.5f, p.preview.target) != 0) {
        return -1;
    }
    r->pending = p; /* Queued output. Only RLControlExecute can adopt it. */
    return 0;
}
