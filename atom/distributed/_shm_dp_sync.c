// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
// Lock-free cache-line-aligned /dev/shm & 2-level hierarchical DP collectives.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
static inline void cpu_pause(void) { _mm_pause(); }
#elif defined(__aarch64__)
static inline void cpu_pause(void) { __asm__ __volatile__("yield" ::: "memory"); }
#else
static inline void cpu_pause(void) {}
#endif
enum { RING_DEPTH = 8, MAX_RANKS = 32, MAX_NODES = 16, CTRL_BYTES = 64, SLOT_BYTES = 1024, BCAST_BYTES = 32832, MAX_NODE_AG_BYTES = 16384, OP_AG_I32 = 1, OP_RED_MAX_I64 = 2, OP_RED_SUM_I64 = 3 };
typedef struct __attribute__((aligned(64))) { uint64_t abort_seq; uint8_t pad[CTRL_BYTES - 8]; } ShmCtrl;
typedef union { uint8_t u8[SLOT_BYTES - 16]; int32_t i32[(SLOT_BYTES - 16) / 4]; int64_t i64[(SLOT_BYTES - 16) / 8]; } SlotPay;
typedef union { uint8_t u8[BCAST_BYTES - 64]; int32_t i32[(BCAST_BYTES - 64) / 4]; int64_t i64[(BCAST_BYTES - 64) / 8]; } BcastPay;
typedef struct __attribute__((aligned(64))) { uint64_t seq; uint32_t n_elems, op_tag; SlotPay payload; } ShmSlot;
typedef struct __attribute__((aligned(64))) { uint64_t seq; uint32_t n_elems, op_tag; uint8_t pad[48]; BcastPay payload; } BcastSlot;
typedef struct {
    int32_t ag_node[MAX_NODE_AG_BYTES / 4], ag_all[MAX_NODES * (MAX_NODE_AG_BYTES / 4)];
    int64_t ar_node[SLOT_BYTES / 8], ar_all[MAX_NODES * (SLOT_BYTES / 8)];
    uint8_t send_pkt[8 + MAX_NODE_AG_BYTES], recv_pkts[MAX_NODES * (8 + MAX_NODE_AG_BYTES)];
} ShmLeaderScratch;
_Static_assert(sizeof(ShmCtrl) == CTRL_BYTES && sizeof(ShmSlot) == SLOT_BYTES && sizeof(BcastSlot) == BCAST_BYTES, "shm layout");
typedef struct { void* shm_base; void* leader_scratch; uintptr_t py_exc[3]; int64_t timeout_ns; int32_t my_rank, dp_size, hierarchical, local_rank, local_size, my_node, num_nodes, pad, global_rank_map[MAX_RANKS], send_fds[MAX_NODES], recv_fds[MAX_NODES]; } ShmChannelCtx;
size_t dp_sync_ctx_sizeof(void) { return sizeof(ShmChannelCtx); }
size_t dp_sync_scratch_sizeof(void) { return sizeof(ShmLeaderScratch); }
static inline void mark_abort_min(uint64_t* ab, uint64_t seq) {
    if (!ab || seq == 0) return;
    uint64_t cur = __atomic_load_n(ab, __ATOMIC_RELAXED);
    while (cur == 0 || seq < cur)
        if (__atomic_compare_exchange_n(ab, &cur, seq, 1, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) break;
}
void dp_sync_mark_abort_seq(void* base, uint64_t seq) { if (base) mark_abort_min(&((ShmCtrl*)base)->abort_seq, seq); }
static inline int is_aborted(const uint64_t* ab, uint64_t seq) {
    uint64_t a = __atomic_load_n(ab, __ATOMIC_ACQUIRE);
    return a != 0 && seq >= a;
}
static inline int fail_abort(uint64_t* ab, int rc) { mark_abort_min(ab, 1ULL); return rc; }
static inline int64_t mono_ns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec; }
static inline int64_t safe_deadline(int64_t s, int64_t t) { return (t <= 0) ? s : ((t > INT64_MAX - s) ? INT64_MAX : (s + t)); }
static inline void load_sym(void* dst, const char* name) { void* s = dlsym(RTLD_DEFAULT, name); memcpy(dst, &s, sizeof(s)); }
static int (*g_py_ensure)(void); static int (*g_py_check)(void);
static void (*g_py_fetch)(void**, void**, void**); static void (*g_py_release)(int);
static pthread_once_t g_py_syms_once = PTHREAD_ONCE_INIT;
static void init_py_syms(void) {
    load_sym(&g_py_ensure, "PyGILState_Ensure"); load_sym(&g_py_check, "PyErr_CheckSignals");
    load_sym(&g_py_fetch, "PyErr_Fetch"); load_sym(&g_py_release, "PyGILState_Release");
}
static int check_py_signals(ShmChannelCtx* ctx) {
    pthread_once(&g_py_syms_once, init_py_syms);
    if (!g_py_ensure || !g_py_check || !g_py_fetch || !g_py_release) return 0;
    int st = g_py_ensure(), rc = g_py_check();
    if (rc != 0) {
        void *tp = NULL, *val = NULL, *tb = NULL;
        g_py_fetch(&tp, &val, &tb);
        if (!ctx->py_exc[0]) { ctx->py_exc[0] = (uintptr_t)tp; ctx->py_exc[1] = (uintptr_t)val; ctx->py_exc[2] = (uintptr_t)tb; }
    }
    g_py_release(st);
    return rc;
}
// Backoff: hot pause spin (65536 iters, sub-ms peer skew) -> sched_yield (<2 ms)
// -> 50 us sleep + signal poll every 64 sleeps (~3.2 ms) to avoid CPU burn on idle waits.
static int wait_seq_u64(ShmChannelCtx* ctx, const uint64_t* ptr, uint64_t seq, uint64_t* ab) {
    int64_t start = 0, deadline = 0; uint64_t sleeps = 0;
    for (uint64_t iter = 1;; ++iter) {
        if (__atomic_load_n(ptr, __ATOMIC_ACQUIRE) == seq) return 0;
        if ((iter & 63) != 0) { cpu_pause(); continue; }
        if (is_aborted(ab, seq)) return -1;
        if (iter <= 65536) { cpu_pause(); continue; }
        int64_t now = mono_ns();
        if (!start) deadline = safe_deadline(start = now, ctx->timeout_ns);
        if (now >= deadline) return fail_abort(ab, -1);
        if (now - start < 2000000LL) sched_yield();
        else if ((usleep(50) < 0 && errno == EINTR) || ((sleeps++ & 63) == 0)) {
            if (check_py_signals(ctx) != 0) return fail_abort(ab, -4);
            if (is_aborted(ab, seq)) return -1;
        }
    }
}
static int gather_local_ring(ShmChannelCtx* ctx, ShmSlot* ring, ShmCtrl* ctrl, uint64_t seq,
                             uint32_t n_elems, uint32_t tag, const void* local_in, size_t bytes) {
    int me = ctx->hierarchical ? ctx->local_rank : ctx->my_rank;
    int count = ctx->hierarchical ? ctx->local_size : ctx->dp_size;
    memcpy(ring[me].payload.u8, local_in, bytes);
    ring[me].n_elems = n_elems; ring[me].op_tag = tag;
    __atomic_store_n(&ring[me].seq, seq, __ATOMIC_RELEASE);
    if (ctx->hierarchical && me != 0) return 0;
    for (int r = 0; r < count; ++r) if (r != me) {
        int rc = wait_seq_u64(ctx, &ring[r].seq, seq, &ctrl->abort_seq);
        if (rc != 0) return rc;
        if (ring[r].n_elems != n_elems || ring[r].op_tag != tag) return fail_abort(&ctrl->abort_seq, -3);
    }
    return 0;
}
static int leader_mesh_exchange(ShmChannelCtx* ctx, uint64_t seq, uint32_t tag, uint32_t elems,
                                const void* local_in, void* peer_out, size_t pb, uint64_t* ab) {
    ShmLeaderScratch* sc = (ShmLeaderScratch*)ctx->leader_scratch;
    size_t wire = 8 + pb, sent[MAX_NODES] = {0}, recvd[MAX_NODES] = {0};
    uint8_t *send_pkt = sc->send_pkt, *recv_pkts = sc->recv_pkts;
    uint32_t hdr[2] = {tag, elems};
    memcpy(send_pkt, hdr, 8); memcpy(send_pkt + 8, local_in, pb);
    memcpy(recv_pkts + (size_t)ctx->my_node * wire, send_pkt, wire);
    sent[ctx->my_node] = recvd[ctx->my_node] = wire;
    int pending = (ctx->num_nodes - 1) * 2, cold = 0;
    int64_t start = mono_ns(), deadline = safe_deadline(start, ctx->timeout_ns);
    for (uint64_t spins = 0, sleeps = 0; pending > 0;) {
        int prog = 0;
        for (int n = 0; n < ctx->num_nodes; ++n) if (n != ctx->my_node) {
            if (sent[n] < wire) {
                ssize_t w = send(ctx->send_fds[n], send_pkt + sent[n], wire - sent[n], MSG_DONTWAIT | MSG_NOSIGNAL);
                if (w > 0) { if ((sent[n] += (size_t)w) == wire) pending--; prog = 1; }
                else if (w < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return fail_abort(ab, -1);
            }
            if (recvd[n] < wire) {
                ssize_t r = recv(ctx->recv_fds[n], recv_pkts + (size_t)n * wire + recvd[n], wire - recvd[n], MSG_DONTWAIT);
                if (r > 0) { if ((recvd[n] += (size_t)r) == wire) pending--; prog = 1; }
                else if (r == 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) return fail_abort(ab, -1);
            }
        }
        if (prog) continue;
        if (!cold && (++spins & 63) != 0) { cpu_pause(); continue; }
        if (is_aborted(ab, seq)) return -1;
        int64_t now = mono_ns();
        if (now >= deadline) return fail_abort(ab, -1);
        if (now - start >= 2000000LL) {
            cold = 1;
            if ((usleep(50) < 0 && errno == EINTR) || ((sleeps++ & 63) == 0)) {
                if (check_py_signals(ctx) != 0) return fail_abort(ab, -4);
                if (is_aborted(ab, seq)) return -1;
            }
        }
    }
    for (int n = 0; n < ctx->num_nodes; ++n) {
        uint32_t ph[2]; memcpy(ph, recv_pkts + (size_t)n * wire, 8);
        if (ph[0] != tag || ph[1] != elems) return fail_abort(ab, -3);
        memcpy((uint8_t*)peer_out + (size_t)n * pb, recv_pkts + (size_t)n * wire + 8, pb);
    }
    return 0;
}
static int enter_ring(const ShmChannelCtx* ctx, uint64_t seq, ShmCtrl** ctrl, ShmSlot** ring, BcastSlot** bcast) {
    if (!ctx || !ctx->shm_base || seq == 0 || ctx->dp_size <= 0 || ctx->dp_size > MAX_RANKS ||
        ctx->my_rank < 0 || ctx->my_rank >= ctx->dp_size) return -2;
    if (ctx->hierarchical &&
        (ctx->num_nodes <= 1 || ctx->num_nodes > MAX_NODES || ctx->local_size <= 0 || ctx->local_size > MAX_RANKS ||
         ctx->num_nodes * ctx->local_size != ctx->dp_size || ctx->local_rank < 0 || ctx->local_rank >= ctx->local_size ||
         ctx->my_node < 0 || ctx->my_node >= ctx->num_nodes || (ctx->local_rank == 0 && !ctx->leader_scratch))) return -2;
    *ctrl = (ShmCtrl*)ctx->shm_base;
    if (is_aborted(&(*ctrl)->abort_seq, seq)) return -1;
    uint8_t* mem = (uint8_t*)ctx->shm_base + CTRL_BYTES; uint64_t r_idx = seq & (RING_DEPTH - 1);
    *ring = (ShmSlot*)(mem + r_idx * MAX_RANKS * SLOT_BYTES);
    *bcast = ctx->hierarchical ? (BcastSlot*)(mem + RING_DEPTH * MAX_RANKS * SLOT_BYTES + r_idx * BCAST_BYTES) : NULL;
    return 0;
}
static inline int finish_bcast(ShmChannelCtx* ctx, BcastSlot* b, uint32_t n, uint32_t tag,
                               uint64_t seq, ShmCtrl* c, void* out, size_t bytes) {
    if (ctx->local_rank == 0) { b->n_elems = n; b->op_tag = tag; __atomic_store_n(&b->seq, seq, __ATOMIC_RELEASE); }
    else {
        int rc = wait_seq_u64(ctx, &b->seq, seq, &c->abort_seq);
        if (rc != 0) return rc;
        if (b->n_elems != n || b->op_tag != tag) return fail_abort(&c->abort_seq, -3);
    }
    memcpy(out, b->payload.u8, bytes);
    return is_aborted(&c->abort_seq, seq) ? -1 : 0;
}
int dp_sync_all_gather_i32(ShmChannelCtx* ctx, uint64_t seq, const int32_t* local_in, int32_t* out_colmajor, int n_fields) {
    ShmCtrl* ctrl; ShmSlot* ring; BcastSlot* bcast;
    int rc = enter_ring(ctx, seq, &ctrl, &ring, &bcast);
    if (rc != 0) return rc;
    size_t rb = (size_t)n_fields * sizeof(int32_t), tb = (size_t)ctx->dp_size * rb;
    if (!local_in || !out_colmajor || n_fields <= 0 || rb > (SLOT_BYTES - 16)) return -2;
    if (ctx->hierarchical && ((size_t)ctx->local_size * rb > MAX_NODE_AG_BYTES || tb > (BCAST_BYTES - 64))) return -2;
    if ((rc = gather_local_ring(ctx, ring, ctrl, seq, (uint32_t)n_fields, OP_AG_I32, local_in, rb)) != 0) return rc;
    if (!ctx->hierarchical) {
        for (int r = 0; r < ctx->dp_size; ++r)
            for (int f = 0; f < n_fields; ++f) out_colmajor[f * ctx->dp_size + r] = ring[r].payload.i32[f];
        return is_aborted(&ctrl->abort_seq, seq) ? -1 : 0;
    }
    if (ctx->local_rank == 0) {
        ShmLeaderScratch* sc = (ShmLeaderScratch*)ctx->leader_scratch;
        size_t nb = (size_t)ctx->local_size * rb;
        for (int lr = 0; lr < ctx->local_size; ++lr) memcpy(sc->ag_node + (size_t)lr * (size_t)n_fields, ring[lr].payload.i32, rb);
        if ((rc = leader_mesh_exchange(ctx, seq, OP_AG_I32, (uint32_t)n_fields, sc->ag_node, sc->ag_all, nb, &ctrl->abort_seq)) != 0) return rc;
        for (int n = 0; n < ctx->num_nodes; ++n) {
            const int32_t* n_src = sc->ag_all + (size_t)n * (size_t)ctx->local_size * (size_t)n_fields;
            for (int lr = 0; lr < ctx->local_size; ++lr) {
                int gr = ctx->global_rank_map[n * ctx->local_size + lr];
                if (gr < 0 || gr >= ctx->dp_size) return fail_abort(&ctrl->abort_seq, -2);
                for (int f = 0; f < n_fields; ++f) bcast->payload.i32[f * ctx->dp_size + gr] = n_src[lr * n_fields + f];
            }
        }
    }
    return finish_bcast(ctx, bcast, (uint32_t)n_fields, OP_AG_I32, seq, ctrl, out_colmajor, tb);
}
static inline void reduce_vec_i64(int64_t* dst, const int64_t* src, int n, int op) {
    if (op == 0) { for (int i = 0; i < n; ++i) if (src[i] > dst[i]) dst[i] = src[i]; }
    else { for (int i = 0; i < n; ++i) dst[i] = (int64_t)((uint64_t)dst[i] + (uint64_t)src[i]); }
}
int dp_sync_all_reduce_i64(ShmChannelCtx* ctx, uint64_t seq, int op, const int64_t* local_in, int64_t* out_buf, int n_elems) {
    ShmCtrl* ctrl; ShmSlot* ring; BcastSlot* bcast;
    int rc = enter_ring(ctx, seq, &ctrl, &ring, &bcast);
    if (rc != 0) return rc;
    size_t pb = (size_t)n_elems * sizeof(int64_t);
    if ((op != 0 && op != 1) || !local_in || !out_buf || n_elems <= 0 || pb > (SLOT_BYTES - 16)) return -2;
    uint32_t tag = (op == 0) ? OP_RED_MAX_I64 : OP_RED_SUM_I64;
    if ((rc = gather_local_ring(ctx, ring, ctrl, seq, (uint32_t)n_elems, tag, local_in, pb)) != 0) return rc;
    if (!ctx->hierarchical) {
        if (out_buf != local_in) memcpy(out_buf, local_in, pb);
        for (int r = 0; r < ctx->dp_size; ++r) if (r != ctx->my_rank) reduce_vec_i64(out_buf, ring[r].payload.i64, n_elems, op);
        return is_aborted(&ctrl->abort_seq, seq) ? -1 : 0;
    }
    if (ctx->local_rank == 0) {
        ShmLeaderScratch* sc = (ShmLeaderScratch*)ctx->leader_scratch;
        memcpy(sc->ar_node, local_in, pb);
        for (int lr = 1; lr < ctx->local_size; ++lr) reduce_vec_i64(sc->ar_node, ring[lr].payload.i64, n_elems, op);
        if ((rc = leader_mesh_exchange(ctx, seq, tag, (uint32_t)n_elems, sc->ar_node, sc->ar_all, pb, &ctrl->abort_seq)) != 0) return rc;
        memcpy(bcast->payload.i64, sc->ar_all, pb);
        for (int n = 1; n < ctx->num_nodes; ++n) reduce_vec_i64(bcast->payload.i64, sc->ar_all + (size_t)n * (size_t)n_elems, n_elems, op);
    }
    return finish_bcast(ctx, bcast, (uint32_t)n_elems, tag, seq, ctrl, out_buf, pb);
}
