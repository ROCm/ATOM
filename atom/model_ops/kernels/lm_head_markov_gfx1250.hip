// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// The DSpark draft's LM head and its greedy Markov block of ONE request in one resident launch a rank:
//   logits[t, v] = bf16(x[t] . W[v]); id_t = argmax_v(f32(logits[t, v]) + W1[id_(t-1)] . W2[v]), id_(-1) = the anchor,
// over every TP rank's vocab shard, the lowest id among equal ones. A wave owns one 16-row vocab group: it streams the
// head rows (dspark_tail_gfx1250.hip's l_round, the served arithmetic), keeps the T logits rows in registers and its
// W2 rows too, then runs the T rounds.
//
// A round: wave -> CTA (LDS max) -> rank (every CTA stores its best in a word of its own, CTA 0 polls them) -> CTA 0
// pushes the rank's best to every rank (system-scope stores); every CTA polls the 4 words of the round. A word is
// f32 order bits << 32 | (2^18 - 1 - id) << 14 | call tag.
//
// Ordering, by the AMDGPU memory model (LLVM AMDGPUUsage, "Memory Model GFX12.5"): every hand-off is ONE aligned
// 64-bit word that carries its data and its call tag, written by a monotonic atomic store and awaited by monotonic
// atomic loads of the same word, so coherence of that one location is all that is needed: no word is a flag for other
// memory, hence no fence and no release / acquire. Visibility: agent scope is SCOPE_DEV ("can always be used to
// implement agent coherence, even in the presence of multiple non-coherent L2 caches"), system scope is SCOPE_SYS
// (the peers' words). Plain memory (x, w, w1, w2, the anchor) is only read, written by earlier launches; the ids are
// plain stores, read by later launches (the release at the kernel's end).
// Reuse: a CTA writes round t's word once a call, after it read round t - 1's result, and CTA 0 read round t's words
// before it pushed; a rank pushes round t only after all its CTAs read round t - 1, and round 0 of the next call only
// after it saw this call's last round: no word is overwritten while it is awaited (T >= 2, the same T every call).
// Every CTA waits on the others: the grid must be resident (one CTA a CU).
#include "dspark_tail_gfx1250.hip"

typedef unsigned long long u64;
#ifndef MK_R
#define MK_R 4  // copies of a slot, the CTAs spread over them
#endif
#define MK_RANK 256
#define MK_NS 4
#define MK_T 8
#define MK_SLOTS (MK_T * MK_R * MK_NS)

struct Mk {
  u64* slot[4];  // every rank's [MK_T][MK_R][4 ranks]
  int rank, ranks, vocab_start;
  unsigned poll_bound;
  const __bf16* w1;  // [V, 256]
  const __bf16* w2;  // this rank's rows [n, 256]
  const void* anchor;
  void* out;  // [T]
  int wide;   // ids are int64
  unsigned* ctl;  // [0] calls, [1] poll expiries, [32..) u64 [MK_T][ncta]: the CTAs' words
};

__device__ __forceinline__ u64 mk_key(float v, int id, unsigned tag) {
  unsigned b = __builtin_bit_cast(unsigned, v);
  if (b == 0x80000000u) b = 0;
  const unsigned o = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
  return ((u64)o << 32) | ((0x3ffffu - (unsigned)id) << 14) | tag;
}

struct AgentWord {
  __device__ __forceinline__ u64 load(const u64* p) const {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
};
struct SystemWord {
  __device__ __forceinline__ u64 load(const u64* p) const {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  }
};

__global__ __launch_bounds__(NTHREADS, 1) void lm_head_markov_kernel(const __bf16* __restrict__ x, int T, long ldx,
                                                                     const __bf16* __restrict__ w, int n, int k,
                                                                     Mk a) {
  extern __shared__ __attribute__((aligned(16))) char lds[];
  unsigned short* xl = (unsigned short*)lds;
  unsigned short* wl = (unsigned short*)(lds + X_LDS_BYTES);
  const int tid = threadIdx.x, lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int G = n >> 4;
  const int cg0 = (int)(((long)blockIdx.x * G) / gridDim.x);
  const int cg1 = (int)(((long)(blockIdx.x + 1) * G) / gridDim.x);
  const int cnt = cg1 - cg0;
  const int wg0 = cg0 + (wave * cnt) / NW, wg1 = cg0 + ((wave + 1) * cnt) / NW;
  const int nkb = k / KB, ng = wg1 - wg0, nq = ng > 0 ? nkb : 0;
  const int col = lane & 15, h = lane >> 4;
  unsigned short* ring = wl + wave * SLOTS * SLOT_ELEMS;
  const unsigned ring_lds = (unsigned)reinterpret_cast<__UINTPTR_TYPE__>(ring);
  auto issue = [&](int q) {
    WinW win = opus::make_tdm<WinW>(ring_lds, w + (size_t)wg0 * 16 * k, (opus::u32_t)k, (opus::u32_t)(ng * 16),
                                    (opus::u64_t)k, (opus::u32_t)(q * KB), 0u);
    win.set_tile_dim1((opus::u32_t)(ng * 16));
    win.async_load((opus::u32_t)((q % SLOTS) * SLOT_ELEMS));
  };
  for (int q = 0; q < SLOTS && q < nq; ++q) issue(q);
  const int per_row = k >> 3;
  for (int i = tid; i < T * per_row; i += NTHREADS) {
    const int t = i / per_row, c = i - t * per_row;
    *(u32x4*)(xl + t * X_PITCH + c * 8) = *(const u32x4*)(x + t * ldx + c * 8);
  }
  // round 0's previous id and its W1 row, this wave's W2 rows (the A operand of 8 chunks of 32 K)
  const unsigned call = __hip_atomic_load(a.ctl, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1;
  const unsigned tag = call & 0x3fffu;
  u32x4 w1r = {0, 0, 0, 0};
  if (wave == 0) {
    const long prev = a.wide ? *(const long*)a.anchor : (long)*(const int*)a.anchor;
    w1r = *(const u32x4*)(a.w1 + prev * MK_RANK + lane * 8);
  }
  bf16x16 w2r[8];
  {
    const __bf16* p = a.w2 + ((long)wg0 * 16 + col) * MK_RANK + 8 * h;
    u32x4 lo[8], hi[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      lo[j] = ng ? *(const u32x4*)(p + 32 * j) : u32x4{0, 0, 0, 0};
      hi[j] = ng ? *(const u32x4*)(p + 32 * j + 16) : u32x4{0, 0, 0, 0};
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) w2r[j] = make_op(lo[j], hi[j]);
  }
  __syncthreads();

  const bool xreal = col < T;
  const unsigned short* xrow = xl + (xreal ? col : 0) * X_PITCH + 8 * h;
  bf16x8 base = {};
  auto epi = [&](int g, u32x4 v) { base = __builtin_bit_cast(bf16x8, v); };
  static_assert(GW_MAX == 1 && ROUNDS == 1, "one group a wave");
  if (ng == 1) l_round<1>(ring, xrow, xreal, 0, wg0, nkb, nq, issue, epi);
  const f32x8 basef = __builtin_convertvector(base, f32x8);

  // the rounds' LDS, over x (every wave is past it after the barrier)
  __syncthreads();
  u32x4* w1l = (u32x4*)xl;             // W1[prev], 32 x 16 B
  u64* best = (u64*)(xl + 256);        // [T] the CTA's best a round
  if (tid < MK_T) best[tid] = 0;
  if (wave == 0) w1l[lane] = w1r;
  __syncthreads();

  const int rep = blockIdx.x % MK_R, nc = gridDim.x;
  // the word once its tag is this call's; the data came with the tag
  auto await = [&](const u64* p, auto scope) {
    unsigned it = 0;
    for (;;) {
      const u64 v = scope.load(p);
      if (((unsigned)v & 0x3fffu) == tag) return v;
      if (++it > a.poll_bound) {
        __hip_atomic_fetch_add(a.ctl + 1, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        return v;
      }
    }
  };
  for (int t = 0;; ++t) {
    if (ng == 1) {
      const bool real = col == t;
      f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
      const u32x4 z = {0, 0, 0, 0};
      u32x4 b0[8], b1[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        b0[j] = real ? w1l[4 * j + h] : z;
        b1[j] = real ? w1l[4 * j + 2 + h] : z;
      }
#pragma unroll
      for (int j = 0; j < 8; ++j)
        acc = __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, w2r[j], false, make_op(b0[j], b1[j]), (short)0, acc, false,
                                                      false);
      if (real) {
        u64 key = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const u64 q = mk_key(basef[i] + acc[i], a.vocab_start + wg0 * 16 + 8 * h + i, tag);
          if (q > key) key = q;
        }
        __hip_atomic_fetch_max(best + t, key, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
      }
    }
    __syncthreads();
    u64* words = (u64*)(a.ctl + 32) + t * nc;
    if (blockIdx.x != 0) {
      if (tid == 0) __hip_atomic_store(words + blockIdx.x, best[t], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      if (t == T - 1) return;
    } else {
      // a thread a CTA
      if (tid > 0 && tid < nc)
        __hip_atomic_fetch_max(best + t, await(words + tid, AgentWord{}), __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_WORKGROUP);
      __syncthreads();
      if (tid < a.ranks * MK_R)
        __hip_atomic_store(a.slot[tid / MK_R] + (t * MK_R + tid % MK_R) * MK_NS + a.rank, best[t], __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
      // every CTA's last word is in, so all of them read the count
      if (t == T - 1 && tid == 0) a.ctl[0] = call;
    }
    if (wave == 0) {
      // this round's words of every rank and group
      u64 v = 0;
      if (lane < a.ranks) v = await(a.slot[a.rank] + (t * MK_R + rep) * MK_NS + lane, SystemWord{});
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const u64 o = __shfl_xor(v, d);
        if (o > v) v = o;
      }
      const long id = 0x3ffffl - (long)(((unsigned)v >> 14) & 0x3ffffu);
      if (blockIdx.x == 0 && lane == 0) {
        if (a.wide)
          ((long*)a.out)[t] = id;
        else
          ((int*)a.out)[t] = (int)id;
      }
      if (t < T - 1) w1l[lane] = *(const u32x4*)(a.w1 + id * MK_RANK + lane * 8);
    }
    if (t == T - 1) return;
    __syncthreads();
  }
}

// x [T, k] (row stride ldx), w [n, k] and w2 [n, 256] this rank's vocab rows (contiguous) from global id vocab_start,
// w1 [V, 256]; anchor one id, out T ids (int64 with wide, else int32); slot0..3 every rank's MK_SLOTS u64
// (fine-grained, zeroed once), ctl ctl_words(ncta) u32 zeroed once.
extern "C" int lm_head_markov_ctl_words(int ncta) { return 32 + 2 * MK_T * ncta; }
extern "C" int lm_head_markov_slot_bytes() { return MK_SLOTS * 8; }
extern "C" int lm_head_markov_launch(const void* x, int T, long ldx, const void* w, int n, int k, int vocab_start,
                                     const void* w1, const void* w2, const void* anchor, void* out, int wide,
                                     int rank, int ranks, void* slot0, void* slot1, void* slot2, void* slot3,
                                     void* ctl, unsigned poll_bound, int ncta, void* stream) {
  if (int e = check(T, n, k, ncta)) return e;
  if (T < 2 || ranks < 1 || ranks > 4 || rank < 0 || rank >= ranks || ranks * MK_R > 32 ||
      (long)n * ranks > (1l << 18) || ncta > NTHREADS || ncta > n / 16)
    return -3;
  static int attr = set_attr((const void*)lm_head_markov_kernel);
  if (attr) return attr;
  Mk a{{(u64*)slot0, (u64*)slot1, (u64*)slot2, (u64*)slot3}, rank, ranks, vocab_start, poll_bound, (const __bf16*)w1,
       (const __bf16*)w2, anchor, out, wide, (unsigned*)ctl};
  hipLaunchKernelGGL(lm_head_markov_kernel, dim3(ncta), dim3(NTHREADS), LDS_BYTES, (hipStream_t)stream,
                     (const __bf16*)x, T, ldx, (const __bf16*)w, n, k, a);
  return hipGetLastError() == hipSuccess ? 0 : -5;
}
