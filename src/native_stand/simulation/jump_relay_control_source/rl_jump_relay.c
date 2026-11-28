#include "rl_jump_relay.h"
#include <math.h>
#include <string.h>

#define HEIGHT_M 0.34f
#define JUMP_LEG_SCALE 1.5f
#define WHEEL_CAP 80.0f

int RLJumpRelayInit(RLJumpRelayState *s, uint32_t jump_ms)
{
    if (!s || jump_ms < 550u || jump_ms > 850u || jump_ms % RL_JUMP_RELAY_POLICY_MS) return -1;
    memset(s, 0, sizeof(*s));
    s->abi = RL_JUMP_RELAY_HOST_ABI;
    s->jump_ms = jump_ms;
    return 0;
}

int RLJumpRelayObserve(RLJumpRelayState *s, uint32_t tick, uint32_t key,
                      const RLJumpRelaySample *sample, RLJumpRelaySlot *slot)
{
    float motion[31];
    if (!s || s->abi != RL_JUMP_RELAY_HOST_ABI || !sample || !slot || key > 1u ||
        sample->adopted_valid != 1u || fabsf(sample->command[2] - HEIGHT_M) > 1e-6f ||
        (s->count && tick - s->last_tick != RL_JUMP_RELAY_POLICY_MS) ||
        RLPolicyEncode(sample->gyro, sample->gravity, sample->q, sample->dq,
                       sample->adopted, sample->command, 0, 0, motion)) return -1;

    const uint32_t rising = s->count && key && !s->last_key;
    s->last_key = key;
    s->last_tick = tick;
    memcpy(s->history[s->next], motion, sizeof(s->history[0]));
    s->next = (s->next + 1u) % RL_JUMP_RELAY_FRAMES;
    if (s->count < RL_JUMP_RELAY_FRAMES) ++s->count;

    if (s->phase == RL_JUMP_RELAY_RETURN && tick - s->phase_tick >= RL_JUMP_RELAY_BLEND_MS)
        s->phase = RL_JUMP_RELAY_CRUISE;
    if (s->phase == RL_JUMP_RELAY_ACTIVE) {
        if (tick - s->phase_tick == s->jump_ms) {
            s->phase = RL_JUMP_RELAY_RETURN;
            s->phase_tick = tick;
            memcpy(s->anchor, sample->adopted, sizeof(s->anchor));
        }
    } else if (s->phase == RL_JUMP_RELAY_CRUISE && rising && s->count == RL_JUMP_RELAY_FRAMES) {
        s->phase = RL_JUMP_RELAY_ACTIVE;
        s->phase_tick = tick;
        memcpy(s->anchor, sample->adopted, sizeof(s->anchor));
    }

    memset(slot, 0, sizeof(*slot));
    slot->tick_ms = tick;
    slot->owner = s->phase == RL_JUMP_RELAY_ACTIVE ? RL_JUMP_RELAY_JUMP : RL_JUMP_RELAY_MOTION;
    slot->forward_command = sample->command[0];
    memcpy(slot->motion_observation, motion, sizeof(motion));
    const uint32_t elapsed = tick - s->phase_tick;
    slot->blend_numerator_ms = s->phase != RL_JUMP_RELAY_CRUISE && elapsed < RL_JUMP_RELAY_BLEND_MS
        ? elapsed + RL_JUMP_RELAY_POLICY_MS : RL_JUMP_RELAY_BLEND_MS;
    if (slot->owner == RL_JUMP_RELAY_JUMP) {
        float *o = slot->jump_observation;
        slot->jump_elapsed_ms = elapsed;
        for (uint32_t i = 0; i < RL_JUMP_RELAY_FRAMES; ++i)
            memcpy(o + i * RL_JUMP_RELAY_FRAME_DIM, s->history[(s->next + i) % RL_JUMP_RELAY_FRAMES],
                   sizeof(s->history[0]));
        memcpy(o + 110, motion + 22, 3u * sizeof(float));
        o[113] = (float)elapsed * 0.001f;
        o[114] = o[113] * (float)(1000.0 / (double)s->jump_ms);
    }
    return 0;
}

int RLJumpRelayResolve(const RLJumpRelayState *s, const RLJumpRelaySlot *slot,
                      const RLPolicyDecodeConfig *motion, const float mean[6], float requested[6])
{
    if (!s || !slot || !motion || !mean || !requested || s->abi != RL_JUMP_RELAY_HOST_ABI ||
        !s->count || s->last_tick != slot->tick_ms ||
        slot->owner != (s->phase == RL_JUMP_RELAY_ACTIVE ? RL_JUMP_RELAY_JUMP : RL_JUMP_RELAY_MOTION) ||
        motion->center_kind != RL_POLICY_CENTER_TABLE_WIDE || motion->leg_scale != 0.5f ||
        motion->wheel_scale != WHEEL_CAP || !isfinite(slot->forward_command)) return -1;

    float target[6];
    for (unsigned i = 0; i < 6; ++i)
        if (!isfinite(mean[i])) return -1;
    if (slot->owner == RL_JUMP_RELAY_JUMP) {
        const float zero[6] = {0};
        if (RLPolicyDecode(motion, zero, HEIGHT_M, target)) return -1;
        for (unsigned i = 0; i < 6; ++i) {
            const float output = fminf(1.0f, fmaxf(-1.0f, mean[i]));
            if (i == 2 || i == 5) {
                const float feedforward = slot->forward_command * (float)(-1.0 / 0.06);
                target[i] = fminf(WHEEL_CAP, fmaxf(-WHEEL_CAP, feedforward + WHEEL_CAP * output));
            } else {
                target[i] += JUMP_LEG_SCALE * output;
            }
        }
    } else if (RLPolicyDecode(motion, mean, HEIGHT_M, target)) return -1;

    const uint32_t elapsed = slot->tick_ms - s->phase_tick;
    if (s->phase != RL_JUMP_RELAY_CRUISE && elapsed + RL_JUMP_RELAY_POLICY_MS < RL_JUMP_RELAY_BLEND_MS) {
        const float w = (float)(elapsed + RL_JUMP_RELAY_POLICY_MS) / (float)RL_JUMP_RELAY_BLEND_MS;
        for (unsigned i = 0; i < 6; ++i) {
            const float delta = target[i] - s->anchor[i];
            target[i] = w < .5f ? s->anchor[i] + w * delta : target[i] - (1.f - w) * delta;
        }
    }
    for (unsigned i = 0; i < 6; ++i)
        if (!isfinite(target[i])) return -1;
    memcpy(requested, target, sizeof(target));
    return 0;
}
