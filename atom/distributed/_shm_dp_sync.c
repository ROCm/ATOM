// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
// Lock-free cache-line-aligned single-node /dev/shm DP CPU collectives.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <errno.h>
#include <limits.h>
#include <sched.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
static inline void cpu_pause(void) { _mm_pause(); }
#elif defined(__aarch64__)
static inline void cpu_pause(void) { __asm__ __volatile__("yield" ::: "memory"); }
#else
static inline void cpu_pause(void) {}
#endif

enum {
    RING_DEPTH = 8,
    MAX_RANKS = 32,
    CTRL_BYTES = 64,
    SLOT_BYTES = 1024,
    OP_AG_I32 = 1,
    OP_RED_MAX_I64 = 2,
    OP_RED_SUM_I64 = 3,
};

typedef struct __attribute__((aligned(64))) {
    uint64_t abort_seq;
    uint8_t pad[CTRL_BYTES - 8];
} ShmCtrl;

typedef union {
    uint8_t u8[SLOT_BYTES - 16];
    int32_t i32[(SLOT_BYTES - 16) / 4];
    int64_t i64[(SLOT_BYTES - 16) / 8];
} SlotPay;

typedef struct __attribute__((aligned(64))) {
    uint64_t seq;
    uint32_t n_elems, op_tag;
    SlotPay payload;
} ShmSlot;

_Static_assert(sizeof(ShmCtrl) == CTRL_BYTES && sizeof(ShmSlot) == SLOT_BYTES, "shm layout");

typedef struct {
    void* shm_base;
    uintptr_t py_exc[3];
    int64_t timeout_ns;
    int32_t my_rank;
    int32_t dp_size;
} ShmChannelCtx;

size_t dp_sync_ctx_sizeof(void) { return sizeof(ShmChannelCtx); }

static inline void mark_abort_min(uint64_t* ab, uint64_t seq) {
    if (!ab || seq == 0) return;
    uint64_t cur = __atomic_load_n(ab, __ATOMIC_RELAXED);
    while (cur == 0 || seq < cur)
        if (__atomic_compare_exchange_n(ab, &cur, seq, 1, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) break;
}

void dp_sync_mark_abort_seq(void* base, uint64_t seq) {
    if (base) mark_abort_min(&((ShmCtrl*)base)->abort_seq, seq);
}

static inline int is_aborted(const uint64_t* ab, uint64_t seq) {
    uint64_t a = __atomic_load_n(ab, __ATOMIC_ACQUIRE);
    return a != 0 && seq >= a;
}

static inline int fail_abort(uint64_t* ab, uint64_t seq, int rc) {
    mark_abort_min(ab, seq);
    return rc;
}

static inline int64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static inline int64_t safe_deadline(int64_t s, int64_t t) {
    return (t <= 0) ? s : ((t > INT64_MAX - s) ? INT64_MAX : (s + t));
}

static int check_py_signals(ShmChannelCtx* ctx) {
    PyGILState_STATE st = PyGILState_Ensure();
    int rc = PyErr_CheckSignals();
    if (rc != 0) {
        PyObject *tp = NULL, *val = NULL, *tb = NULL;
        PyErr_Fetch(&tp, &val, &tb);
        if (!ctx->py_exc[0]) {
            ctx->py_exc[0] = (uintptr_t)tp;
            ctx->py_exc[1] = (uintptr_t)val;
            ctx->py_exc[2] = (uintptr_t)tb;
        } else {
            Py_XDECREF(tp);
            Py_XDECREF(val);
            Py_XDECREF(tb);
        }
    }
    PyGILState_Release(st);
    return rc;
}

// 3-tier backoff tuned for per-step DP CPU collectives:
// 1) Hot pause spin (65536 iters, ~0.3-1 ms): absorbs normal step skew without syscalls.
// 2) sched_yield() (< 2 ms): yields during brief OS preemption while keeping wakeup low-us.
// 3) 50 us nanosleep + PyErr_CheckSignals() every 64 sleeps (~3.2 ms): avoids idle CPU burn
//    and delivers SIGINT/SIGTERM promptly without touching the GIL on hot paths.
static int wait_seq_u64(ShmChannelCtx* ctx, const uint64_t* ptr, uint64_t seq, uint64_t* ab) {
    int64_t start = 0, deadline = 0;
    uint64_t sleeps = 0;
    const struct timespec sleep_ts = {0, 50000};
    for (uint64_t iter = 1;; ++iter) {
        if (__atomic_load_n(ptr, __ATOMIC_ACQUIRE) == seq) return 0;
        if ((iter & 63) != 0) { cpu_pause(); continue; }
        if (is_aborted(ab, seq)) return -1;
        if (iter <= 65536) { cpu_pause(); continue; }
        int64_t now = mono_ns();
        if (!start) deadline = safe_deadline(start = now, ctx->timeout_ns);
        if (now >= deadline) return fail_abort(ab, seq, -1);
        if (now - start < 2000000LL) sched_yield();
        else if ((nanosleep(&sleep_ts, NULL) < 0 && errno == EINTR) || ((sleeps++ & 63) == 0)) {
            if (check_py_signals(ctx) != 0) return fail_abort(ab, seq, -4);
            if (is_aborted(ab, seq)) return -1;
        }
    }
}

static int gather_ring(ShmChannelCtx* ctx, ShmSlot* ring, ShmCtrl* ctrl, uint64_t seq,
                       uint32_t n_elems, uint32_t tag, const void* local_in, size_t bytes) {
    int me = ctx->my_rank, count = ctx->dp_size;
    memcpy(ring[me].payload.u8, local_in, bytes);
    ring[me].n_elems = n_elems;
    ring[me].op_tag = tag;
    __atomic_store_n(&ring[me].seq, seq, __ATOMIC_RELEASE);
    for (int r = 0; r < count; ++r) {
        if (r == me) continue;
        int rc = wait_seq_u64(ctx, &ring[r].seq, seq, &ctrl->abort_seq);
        if (rc != 0) return rc;
        if (ring[r].n_elems != n_elems || ring[r].op_tag != tag)
            return fail_abort(&ctrl->abort_seq, seq, -3);
    }
    return 0;
}

static int enter_ring(const ShmChannelCtx* ctx, uint64_t seq, ShmCtrl** ctrl, ShmSlot** ring) {
    if (!ctx || !ctx->shm_base || seq == 0 || ctx->dp_size <= 0 || ctx->dp_size > MAX_RANKS ||
        ctx->my_rank < 0 || ctx->my_rank >= ctx->dp_size)
        return -2;
    *ctrl = (ShmCtrl*)ctx->shm_base;
    if (is_aborted(&(*ctrl)->abort_seq, seq)) return -1;
    uint8_t* mem = (uint8_t*)ctx->shm_base + CTRL_BYTES;
    uint64_t r_idx = seq & (RING_DEPTH - 1);
    *ring = (ShmSlot*)(void*)(mem + r_idx * MAX_RANKS * SLOT_BYTES);
    return 0;
}

int dp_sync_all_gather_i32(ShmChannelCtx* ctx, uint64_t seq, const int32_t* local_in,
                           int32_t* out_colmajor, int n_fields) {
    ShmCtrl* ctrl;
    ShmSlot* ring;
    int rc = enter_ring(ctx, seq, &ctrl, &ring);
    if (rc != 0) return rc;
    if (!local_in || !out_colmajor || n_fields <= 0) return -2;
    size_t rb = (size_t)n_fields * sizeof(int32_t);
    if (rb > (SLOT_BYTES - 16)) return -2;
    if ((rc = gather_ring(ctx, ring, ctrl, seq, (uint32_t)n_fields, OP_AG_I32, local_in, rb)) != 0)
        return rc;
    for (int r = 0; r < ctx->dp_size; ++r)
        for (int f = 0; f < n_fields; ++f)
            out_colmajor[f * ctx->dp_size + r] = ring[r].payload.i32[f];
    return is_aborted(&ctrl->abort_seq, seq) ? -1 : 0;
}

static inline void reduce_vec_i64(int64_t* dst, const int64_t* src, int n, int op) {
    if (op == 0) {
        for (int i = 0; i < n; ++i)
            if (src[i] > dst[i]) dst[i] = src[i];
    } else {
        for (int i = 0; i < n; ++i)
            dst[i] = (int64_t)((uint64_t)dst[i] + (uint64_t)src[i]);
    }
}

int dp_sync_all_reduce_i64(ShmChannelCtx* ctx, uint64_t seq, int op, const int64_t* local_in,
                           int64_t* out_buf, int n_elems) {
    ShmCtrl* ctrl;
    ShmSlot* ring;
    int rc = enter_ring(ctx, seq, &ctrl, &ring);
    if (rc != 0) return rc;
    if ((op != 0 && op != 1) || !local_in || !out_buf || n_elems <= 0) return -2;
    size_t pb = (size_t)n_elems * sizeof(int64_t);
    if (pb > (SLOT_BYTES - 16)) return -2;
    uint32_t tag = (op == 0) ? OP_RED_MAX_I64 : OP_RED_SUM_I64;
    if ((rc = gather_ring(ctx, ring, ctrl, seq, (uint32_t)n_elems, tag, local_in, pb)) != 0)
        return rc;
    if (out_buf != local_in) memcpy(out_buf, local_in, pb);
    for (int r = 0; r < ctx->dp_size; ++r)
        if (r != ctx->my_rank) reduce_vec_i64(out_buf, ring[r].payload.i64, n_elems, op);
    return is_aborted(&ctrl->abort_seq, seq) ? -1 : 0;
}
