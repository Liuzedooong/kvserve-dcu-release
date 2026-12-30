#pragma once
// Host-facing ABI for the packaged HIP shared objects. All pointers passed to
// kernels (including Step5Batch itself) are device addresses. See ABI.md.
#include <hip/hip_runtime_api.h>
#include <stdint.h>
#include <stddef.h>

typedef struct Step5Row {
    int64_t k, v, sk, sv, group, first, count, levels;
} Step5Row;

typedef struct Step5Job {
    const Step5Row *send, *recv;
    uint8_t *main_frame;
    const uint64_t *index_src, *index_dst;
    uint8_t *side_frame;
    uint32_t *error;
    uint32_t n, groups, pages, owner, main_bytes, side_bytes;
} Step5Job;

typedef struct Step5Tail {
    uint64_t src, dst, frame, bytes;
} Step5Tail;

typedef struct Step5Batch {
    Step5Job job[4];
    Step5Tail tail[4];
} Step5Batch;

#ifdef __cplusplus
static_assert(sizeof(void*) == 8 && sizeof(Step5Row) == 64, "64-bit target required");
static_assert(sizeof(Step5Job) == 80 && offsetof(Step5Job, n) == 56, "job ABI");
static_assert(offsetof(Step5Batch, tail) == 320 && sizeof(Step5Batch) == 448, "batch ABI");
extern "C" {
#endif
// libmxzd4c1.so. Use full=1. rx=0 encode, rx=1 restore.
int mix(const Step5Batch *pp0, const Step5Batch *pp1, int full, int rx, hipStream_t stream);
int independent_completion_check(void);  // after stream sync following decode only
// libpd360.so and libpdchunk.so. Only job[0] and tail[0] are used.
int pd360(const Step5Batch *batch, int pp, int rx, hipStream_t stream);
int pdchunk(const Step5Batch *batch, int pp, int rx, int late, int window, hipStream_t stream);
// Optional post-pass on the history packet. The arena is NOT a 4K main frame.
int squeeze(uint8_t *arena, int pp, int mode, int rx, uint32_t wm, uint32_t wi,
            uint32_t *status, hipStream_t stream);
int squeeze88(uint8_t *arena, int pp, int mode, int rx, uint32_t wm, uint32_t wi,
              uint32_t *status, hipStream_t stream);
#ifdef __cplusplus
}
#endif
