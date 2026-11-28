/* Launch the same firmware bridge on a simulator stream. One C state per row.
 * Bridge C and its pinned dependencies receive only CUDA function qualifiers. */
#include <cuda_runtime.h>

#include "rl_motion31.c"
#include "rl_control.c"
#include "rl_policy_core.c"
#include "rl_stair.c"
#include "legalgorithm.c"
#include "stair_leg_speed.c"
#include "stair_speed_state.c"
#include "bridge.c"

enum { RESET, PD, OBSERVE, PUBLISH };

__global__ void run(unsigned op, Row *rows, const void *a, const void *b, void *out,
                    const uint8_t *enabled, int *status, unsigned n, uint32_t tick)
{
    const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    if (op == RESET) {
        const unsigned i = a ? ((const uint32_t *)a)[k] : k;
        const float *initial = (const float *)b + k * 7;
        stair_bridge_reset(rows, i, tick, tick / 5u + 1u, initial[0], initial + 1);
        return;
    }
    if (enabled && !enabled[k]) {
        status[k] = 1;
        return;
    }
    if (op == PD) {
        status[k] = stair_bridge_pd(rows, k, (const Feedback *)a + k, (Readback *)out + k);
    } else if (op == OBSERVE) {
        status[k] = stair_bridge_observation(rows, k, a ? (const Feedback *)a + k : NULL,
                                             (Input *)out + k);
    } else if (op == PUBLISH) {
        /* One 31D snapshot, plus original mean and the physical Stair target. */
        const float *packet = (const float *)b + k * 12;
        status[k] = stair_bridge_publish(rows, k, (const Input *)a + k, tick, packet, packet + 6);
    }
}

extern "C" size_t stair_device_size(unsigned kind) { return stair_bridge_size(kind); }

extern "C" int stair_device_launch(unsigned op, void *rows, const void *a, const void *b,
                                   void *out, const uint8_t *enabled, int *status,
                                   unsigned n, uint32_t tick, void *stream)
{
    if (n == 0) return (int)cudaSuccess;
    run<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>(op, (Row *)rows, a, b, out,
                                                        enabled, status, n, tick);
    return (int)cudaGetLastError();
}
