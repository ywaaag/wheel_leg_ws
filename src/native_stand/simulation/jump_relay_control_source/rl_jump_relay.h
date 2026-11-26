#ifndef RL_JUMP_RELAY_H
#define RL_JUMP_RELAY_H

#include "rl_policy_core.h"

#define RL_JUMP_RELAY_HOST_ABI 1u
#define RL_JUMP_RELAY_POLICY_MS 10u
#define RL_JUMP_RELAY_BLEND_MS 30u
#define RL_JUMP_RELAY_FRAMES 5u
#define RL_JUMP_RELAY_FRAME_DIM 22u
#define RL_JUMP_RELAY_OBS 115u

enum { RL_JUMP_RELAY_MOTION = 0, RL_JUMP_RELAY_JUMP = 1 };
enum { RL_JUMP_RELAY_CRUISE = 0, RL_JUMP_RELAY_ACTIVE = 1, RL_JUMP_RELAY_RETURN = 2 };

typedef struct {
    float gyro[3], gravity[3], q[4], dq[6]; /* calibrated model axes; q contains only legs */
    float adopted[6], command[3]; /* model RH, RA, RW, LH, LA, LW; vx/yaw/height */
    uint32_t adopted_valid; /* caller supplies actual local adoption with each fresh sample */
} RLJumpRelaySample;

typedef struct {
    uint32_t abi, jump_ms, last_tick, phase_tick, next, count, last_key, phase;
    float history[RL_JUMP_RELAY_FRAMES][RL_JUMP_RELAY_FRAME_DIM];
    float anchor[6];
} RLJumpRelayState;

typedef struct {
    uint32_t tick_ms, owner, jump_elapsed_ms, blend_numerator_ms;
    float forward_command;
    float motion_observation[31];
    float jump_observation[RL_JUMP_RELAY_OBS]; /* valid only when owner is Jump */
} RLJumpRelaySlot;

/* Only at initialization or an execution reset, never at either handoff. */
int RLJumpRelayInit(RLJumpRelayState *s, uint32_t jump_ms);
/* One fresh packet each 10 ms. Invalid/duplicate/skipped ticks leave state unchanged.
 * After a clock discontinuity the caller must inhibit requests and reinitialize.
 * Boot-held keys and edges before five actual frames or during a handoff are not queued.
 * No contact, world speed, target adoption, torque or transport is implemented here. */
int RLJumpRelayObserve(RLJumpRelayState *s, uint32_t tick_ms, uint32_t key_down,
                      const RLJumpRelaySample *sample, RLJumpRelaySlot *slot);
/* Takes the selected Actor's Tanh mean. Returns only a request for the current slot.
 * Calling this in shadow never changes previous or the history. */
int RLJumpRelayResolve(const RLJumpRelayState *s, const RLJumpRelaySlot *slot,
                      const RLPolicyDecodeConfig *motion, const float mean[6], float requested[6]);

#endif
