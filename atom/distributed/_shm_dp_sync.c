// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
// Lock-Free Cache-Line-Aligned /dev/shm + 2-Level Hierarchical DP Consensus
#define _GNU_SOURCE
#include <errno.h>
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

#define RING_DEPTH 8
#define MAX_RANKS 32
#define SLOT_BYTES 512
#define BCAST_BYTES 8192

typedef struct __attribute__((aligned(64))) {
    uint64_t seq;
    uint32_t n_elems;
    uint32_t pad;
    uint8_t payload[SLOT_BYTES - 16];
} ShmSlot;

typedef struct __attribute__((aligned(64))) {
    uint64_t seq;
    uint8_t pad[56];
    uint8_t payload[BCAST_BYTES - 64];
} BcastSlot;

static inline int64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static inline int wait_seq_u64(const uint64_t* ptr, uint64_t target, int64_t timeout_ns) {
    // Fast user-space spin with PAUSE for sub-microsecond wakeup
    for (int i = 0; i < 65536; ++i) {
        if (__atomic_load_n(ptr, __ATOMIC_ACQUIRE) == target) {
            return 0;
        }
        cpu_pause();
    }
    int64_t start = mono_ns();
    int64_t deadline = start + timeout_ns;
    uint64_t iter = 0;
    while (1) {
        if (__atomic_load_n(ptr, __ATOMIC_ACQUIRE) == target) {
            return 0;
        }
        if ((++iter & 63) == 0) {
            int64_t now = mono_ns();
            if (now >= deadline) {
                return -1;
            }
            if (now - start < 2000000LL) {
                sched_yield();
            } else {
                usleep(50);
            }
        } else {
            cpu_pause();
        }
    }
}

int shm_all_gather_i32_colmajor(
    void* base,
    int my_rank,
    int dp_size,
    uint64_t seq,
    const int32_t* local_in,
    int32_t* out_colmajor,
    int n_fields,
    int64_t timeout_ns
) {
    if (dp_size <= 0 || dp_size > MAX_RANKS || n_fields <= 0 ||
        (size_t)n_fields * sizeof(int32_t) > (SLOT_BYTES - 16)) {
        return -2;
    }
    uint64_t r_idx = seq & (RING_DEPTH - 1);
    ShmSlot* ring_base = (ShmSlot*)((uint8_t*)base + r_idx * MAX_RANKS * SLOT_BYTES);
    ShmSlot* my_slot = &ring_base[my_rank];

    memcpy(my_slot->payload, local_in, (size_t)n_fields * sizeof(int32_t));
    my_slot->n_elems = (uint32_t)n_fields;
    __atomic_store_n(&my_slot->seq, seq, __ATOMIC_RELEASE);

    for (int r = 0; r < dp_size; ++r) {
        ShmSlot* peer = &ring_base[r];
        if (r != my_rank) {
            if (wait_seq_u64(&peer->seq, seq, timeout_ns) != 0) {
                return -1;
            }
        }
        const int32_t* src = (const int32_t*)peer->payload;
        for (int f = 0; f < n_fields; ++f) {
            out_colmajor[f * dp_size + r] = src[f];
        }
    }
    return 0;
}

int shm_all_reduce_max_i64(
    void* base,
    int my_rank,
    int dp_size,
    uint64_t seq,
    const int64_t* local_in,
    int64_t* out_max,
    int n_elems,
    int64_t timeout_ns
) {
    if (dp_size <= 0 || dp_size > MAX_RANKS || n_elems <= 0 ||
        (size_t)n_elems * sizeof(int64_t) > (SLOT_BYTES - 16)) {
        return -2;
    }
    uint64_t r_idx = seq & (RING_DEPTH - 1);
    ShmSlot* ring_base = (ShmSlot*)((uint8_t*)base + r_idx * MAX_RANKS * SLOT_BYTES);
    ShmSlot* my_slot = &ring_base[my_rank];

    memcpy(my_slot->payload, local_in, (size_t)n_elems * sizeof(int64_t));
    my_slot->n_elems = (uint32_t)n_elems;
    __atomic_store_n(&my_slot->seq, seq, __ATOMIC_RELEASE);

    for (int i = 0; i < n_elems; ++i) {
        out_max[i] = local_in[i];
    }
    for (int r = 0; r < dp_size; ++r) {
        if (r == my_rank) continue;
        ShmSlot* peer = &ring_base[r];
        if (wait_seq_u64(&peer->seq, seq, timeout_ns) != 0) {
            return -1;
        }
        const int64_t* src = (const int64_t*)peer->payload;
        for (int i = 0; i < n_elems; ++i) {
            if (src[i] > out_max[i]) out_max[i] = src[i];
        }
    }
    return 0;
}

int shm_all_reduce_sum_i64(
    void* base,
    int my_rank,
    int dp_size,
    uint64_t seq,
    const int64_t* local_in,
    int64_t* out_sum,
    int n_elems,
    int64_t timeout_ns
) {
    if (dp_size <= 0 || dp_size > MAX_RANKS || n_elems <= 0 ||
        (size_t)n_elems * sizeof(int64_t) > (SLOT_BYTES - 16)) {
        return -2;
    }
    uint64_t r_idx = seq & (RING_DEPTH - 1);
    ShmSlot* ring_base = (ShmSlot*)((uint8_t*)base + r_idx * MAX_RANKS * SLOT_BYTES);
    ShmSlot* my_slot = &ring_base[my_rank];

    memcpy(my_slot->payload, local_in, (size_t)n_elems * sizeof(int64_t));
    my_slot->n_elems = (uint32_t)n_elems;
    __atomic_store_n(&my_slot->seq, seq, __ATOMIC_RELEASE);

    for (int i = 0; i < n_elems; ++i) {
        out_sum[i] = 0;
    }
    for (int r = 0; r < dp_size; ++r) {
        ShmSlot* peer = &ring_base[r];
        if (r != my_rank) {
            if (wait_seq_u64(&peer->seq, seq, timeout_ns) != 0) {
                return -1;
            }
        }
        const int64_t* src = (const int64_t*)peer->payload;
        for (int i = 0; i < n_elems; ++i) {
            out_sum[i] += src[i];
        }
    }
    return 0;
}

// Non-blocking full-duplex exchange across node leaders (num_nodes <= 16)
static int leader_mesh_exchange(
    int my_node,
    int num_nodes,
    const int* send_fds,
    const int* recv_fds,
    const uint8_t* send_pkt,
    uint8_t* recv_pkts, // [num_nodes * pkt_bytes]
    size_t pkt_bytes,
    int64_t timeout_ns
) {
    size_t sent[16] = {0};
    size_t recvd[16] = {0};
    memcpy(recv_pkts + (size_t)my_node * pkt_bytes, send_pkt, pkt_bytes);
    sent[my_node] = pkt_bytes;
    recvd[my_node] = pkt_bytes;

    int pending = (num_nodes - 1) * 2;
    int64_t start = mono_ns();
    int64_t deadline = start + timeout_ns;
    uint64_t spins = 0;

    while (pending > 0) {
        int progress = 0;
        for (int n = 0; n < num_nodes; ++n) {
            if (n == my_node) continue;
            if (sent[n] < pkt_bytes) {
                ssize_t w = send(send_fds[n], send_pkt + sent[n], pkt_bytes - sent[n], MSG_DONTWAIT | MSG_NOSIGNAL);
                if (w > 0) {
                    sent[n] += (size_t)w;
                    progress = 1;
                    if (sent[n] == pkt_bytes) pending--;
                } else if (w < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                    return -1;
                }
            }
            if (recvd[n] < pkt_bytes) {
                uint8_t* dst = recv_pkts + (size_t)n * pkt_bytes + recvd[n];
                ssize_t r = recv(recv_fds[n], dst, pkt_bytes - recvd[n], MSG_DONTWAIT);
                if (r > 0) {
                    recvd[n] += (size_t)r;
                    progress = 1;
                    if (recvd[n] == pkt_bytes) pending--;
                } else if (r == 0) {
                    return -1;
                } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                    return -1;
                }
            }
        }
        if (!progress) {
            if ((++spins & 127) == 0) {
                int64_t now = mono_ns();
                if (now >= deadline) return -1;
                if (now - start > 2000000LL) usleep(20);
            } else {
                cpu_pause();
            }
        }
    }
    return 0;
}

// 2-Level Hierarchical AllGather i32 (intra-node /dev/shm -> node leader socket mesh -> /dev/shm bcast)
int hier_all_gather_i32_colmajor(
    void* shm_base,
    int local_rank,
    int local_size,
    int my_node,
    int num_nodes,
    const int* global_rank_map, // [num_nodes * local_size] -> global dp_rank
    const int* send_fds,
    const int* recv_fds,
    uint64_t seq,
    const int32_t* local_in,
    int32_t* out_colmajor,
    int n_fields,
    int64_t timeout_ns
) {
    int dp_size = num_nodes * local_size;
    size_t node_bytes = (size_t)local_size * (size_t)n_fields * sizeof(int32_t);
    size_t total_bytes = (size_t)dp_size * (size_t)n_fields * sizeof(int32_t);
    if (dp_size <= 0 || dp_size > MAX_RANKS || num_nodes <= 1 || num_nodes > 16 ||
        n_fields <= 0 || node_bytes > 2048 || total_bytes > (BCAST_BYTES - 64) ||
        (size_t)n_fields * sizeof(int32_t) > (SLOT_BYTES - 16)) {
        return -2;
    }

    uint64_t r_idx = seq & (RING_DEPTH - 1);
    ShmSlot* ring_base = (ShmSlot*)((uint8_t*)shm_base + r_idx * MAX_RANKS * SLOT_BYTES);
    BcastSlot* bcast = (BcastSlot*)((uint8_t*)shm_base + (RING_DEPTH * MAX_RANKS * SLOT_BYTES) + r_idx * BCAST_BYTES);

    // Phase 1: Every local rank publishes into node-local /dev/shm
    ShmSlot* my_slot = &ring_base[local_rank];
    memcpy(my_slot->payload, local_in, (size_t)n_fields * sizeof(int32_t));
    my_slot->n_elems = (uint32_t)n_fields;
    __atomic_store_n(&my_slot->seq, seq, __ATOMIC_RELEASE);

    if (local_rank == 0) {
        uint8_t local_pkt[2048];
        uint8_t all_pkts[16 * 2048];
        for (int lr = 0; lr < local_size; ++lr) {
            ShmSlot* peer = &ring_base[lr];
            if (lr != 0 && wait_seq_u64(&peer->seq, seq, timeout_ns) != 0) return -1;
            memcpy(local_pkt + (size_t)lr * (size_t)n_fields * sizeof(int32_t),
                   peer->payload, (size_t)n_fields * sizeof(int32_t));
        }
        // Phase 2: Node leaders exchange compacted node buffers
        if (leader_mesh_exchange(my_node, num_nodes, send_fds, recv_fds, local_pkt, all_pkts, node_bytes, timeout_ns) != 0) {
            return -1;
        }
        // Transpose into colmajor [n_fields, dp_size] inside bcast->payload
        int32_t* bcast_out = (int32_t*)bcast->payload;
        for (int n = 0; n < num_nodes; ++n) {
            const int32_t* n_src = (const int32_t*)(all_pkts + (size_t)n * node_bytes);
            for (int lr = 0; lr < local_size; ++lr) {
                int gr = global_rank_map[n * local_size + lr];
                const int32_t* r_src = n_src + lr * n_fields;
                for (int f = 0; f < n_fields; ++f) {
                    bcast_out[f * dp_size + gr] = r_src[f];
                }
            }
        }
        __atomic_store_n(&bcast->seq, seq, __ATOMIC_RELEASE);
    } else {
        // Followers wait on local /dev/shm broadcast line (zero network traffic!)
        if (wait_seq_u64(&bcast->seq, seq, timeout_ns) != 0) return -1;
    }
    memcpy(out_colmajor, bcast->payload, total_bytes);
    return 0;
}

// 2-Level Hierarchical AllReduce (op: 0=MAX, 1=SUM) for i64
int hier_all_reduce_i64(
    void* shm_base,
    int local_rank,
    int local_size,
    int my_node,
    int num_nodes,
    int op, // 0 = MAX, 1 = SUM
    const int* send_fds,
    const int* recv_fds,
    uint64_t seq,
    const int64_t* local_in,
    int64_t* out_buf,
    int n_elems,
    int64_t timeout_ns
) {
    size_t pkt_bytes = (size_t)n_elems * sizeof(int64_t);
    if (n_elems <= 0 || pkt_bytes > (SLOT_BYTES - 16) || num_nodes <= 1 || num_nodes > 16 ||
        local_size <= 0 || local_size > MAX_RANKS) {
        return -2;
    }

    uint64_t r_idx = seq & (RING_DEPTH - 1);
    ShmSlot* ring_base = (ShmSlot*)((uint8_t*)shm_base + r_idx * MAX_RANKS * SLOT_BYTES);
    BcastSlot* bcast = (BcastSlot*)((uint8_t*)shm_base + (RING_DEPTH * MAX_RANKS * SLOT_BYTES) + r_idx * BCAST_BYTES);

    ShmSlot* my_slot = &ring_base[local_rank];
    memcpy(my_slot->payload, local_in, pkt_bytes);
    my_slot->n_elems = (uint32_t)n_elems;
    __atomic_store_n(&my_slot->seq, seq, __ATOMIC_RELEASE);

    if (local_rank == 0) {
        int64_t node_red[64];
        int64_t all_nodes[16 * 64];
        for (int i = 0; i < n_elems; ++i) node_red[i] = local_in[i];
        for (int lr = 1; lr < local_size; ++lr) {
            ShmSlot* peer = &ring_base[lr];
            if (wait_seq_u64(&peer->seq, seq, timeout_ns) != 0) return -1;
            const int64_t* src = (const int64_t*)peer->payload;
            if (op == 0) {
                for (int i = 0; i < n_elems; ++i) if (src[i] > node_red[i]) node_red[i] = src[i];
            } else {
                for (int i = 0; i < n_elems; ++i) node_red[i] += src[i];
            }
        }
        if (leader_mesh_exchange(my_node, num_nodes, send_fds, recv_fds,
                                 (const uint8_t*)node_red, (uint8_t*)all_nodes, pkt_bytes, timeout_ns) != 0) {
            return -1;
        }
        int64_t* bcast_out = (int64_t*)bcast->payload;
        for (int i = 0; i < n_elems; ++i) bcast_out[i] = all_nodes[i];
        for (int n = 1; n < num_nodes; ++n) {
            const int64_t* src = &all_nodes[n * n_elems];
            if (op == 0) {
                for (int i = 0; i < n_elems; ++i) if (src[i] > bcast_out[i]) bcast_out[i] = src[i];
            } else {
                for (int i = 0; i < n_elems; ++i) bcast_out[i] += src[i];
            }
        }
        __atomic_store_n(&bcast->seq, seq, __ATOMIC_RELEASE);
    } else {
        if (wait_seq_u64(&bcast->seq, seq, timeout_ns) != 0) return -1;
    }
    memcpy(out_buf, bcast->payload, pkt_bytes);
    return 0;
}
