// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// The LM head at decode rows with each row's greedy id over every TP rank's shard picked inside the launch:
// tail_l_kernel's streamed WMMA chain (dspark_tail_gfx1250.hip, l_round: the same arithmetic, bf16 logits), but a
// logit is only compared, never stored. Best of a wave -> its CTA (LDS) -> the rank (every CTA stores its bests in words
// of its own, CTA 0 polls them); CTA 0 pushes the rank's bests to every peer, waits for theirs and writes the ids.
//
// Ordering, by the AMDGPU memory model (LLVM AMDGPUUsage, "Memory Model GFX12.5"): every hand-off is ONE aligned
// 64-bit word that carries its data and its call tag, written by a monotonic atomic store and awaited by monotonic
// atomic loads of the same word: coherence of that one location is all it needs, no word is a flag for other memory,
// hence no fence and no release / acquire. Agent scope is SCOPE_DEV ("can always be used to implement agent
// coherence, even in the presence of multiple non-coherent L2 caches"), system scope SCOPE_SYS (the peers' words).
// The ids, the verify's outputs and the counts are plain stores of CTA 0, read by later launches only.
//
// Order: the largest bf16 logit, the lowest id among equal ones (-0 == +0), as lm_head_argmax_pack + _best_of_ranks.
// Word (u64): the logit's order-preserving bits << 48 | (2^18 - 1 - id) << 30 | the call's 30-bit tag; ids are this
// shard's in the CTAs' words, global in the ranks'. All 8 rows' words are written every call (a row past m: order 0), so
// a word awaited holds the last call's tag or this one's.
// Between ranks: inbox [2 copies][4 src][8 rows]; a peer is at most one call ahead, hence two copies by parity.
#include "dspark_tail_gfx1250.hip"

typedef unsigned long long u64;
struct Pick {
  u64* inbox[4];
  int rank, ranks, vocab_start;
  unsigned poll_bound;
  unsigned* ctl;  // [0] calls, [1] poll expiries, [32..) u64 [ncta][8]: the CTAs' words
  int* ids;
  // the verify of one request on the ids (verify_ids._verify_ids_kernel); null out: picks only
  const int* drafts;      // the step's input ids: draft p = drafts[p + 1]
  int* out;               // [m] accepted, then the correction or bonus id, then -1
  int* status;            // [3] accepted, rejected, anchor row
  const float* rates;     // forced acceptance: the positions' conditional rates, null = exact match
  long long* launches;    // the verify launch count (one more after this)
  u64 seed;
};

// triton.language.random.rand (philox 4x32-10, uint_to_uniform_float), offset < 2^32
__device__ __forceinline__ float tl_rand(u64 seed, unsigned off) {
  unsigned c0 = off, c1 = 0, c2 = 0, c3 = 0, k0 = (unsigned)seed, k1 = (unsigned)(seed >> 32);
  for (int i = 0; i < 10; ++i) {
    const u64 a = (u64)0xD2511F53u * c0, b = (u64)0xCD9E8D57u * c2;
    c0 = (unsigned)(b >> 32) ^ c1 ^ k0;
    c2 = (unsigned)(a >> 32) ^ c3 ^ k1;
    c1 = (unsigned)b;
    c3 = (unsigned)a;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  int x = (int)c0;
  x = x < 0 ? ~x : x;
  return (float)x * 4.6566127342e-10f;
}

__device__ __forceinline__ u64 pick_key(__bf16 v, int id, unsigned tag) {
  unsigned b = (unsigned)__builtin_bit_cast(unsigned short, v);
  if (b == 0x8000u) b = 0;
  const unsigned o = (b & 0x8000u) ? (~b & 0xffffu) : (b | 0x8000u);
  return ((u64)o << 48) | ((u64)(0x3ffffu - (unsigned)id) << 30) | tag;
}

__global__ __launch_bounds__(NTHREADS, 1) void lm_head_pick_kernel(const __bf16* __restrict__ x, int m, long ldx,
                                                                   const __bf16* __restrict__ w, int n, int k,
                                                                   Pick pk) {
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
  const int nkb = k / KB, ng = wg1 - wg0;
  const int nq = ng > 0 ? nkb : 0;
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
  for (int i = tid; i < m * per_row; i += NTHREADS) {
    const int t = i / per_row, c = i - t * per_row;
    *(u32x4*)(xl + t * X_PITCH + c * 8) = *(const u32x4*)(x + t * ldx + c * 8);
  }
  __syncthreads();

  const int col = lane & 15, h = lane >> 4;
  const bool xreal = col < m;
  const unsigned short* xrow = xl + (xreal ? col : 0) * X_PITCH + 8 * h;
  // the count CTA 0 of the last call left (read by all before CTA 0 has all their words, so before it changes)
  const unsigned call = __hip_atomic_load(pk.ctl, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1;
  const unsigned tag = call & 0x3fffffffu;
  u64 best = 0;
  auto epi = [&](int g, u32x4 v) {
    const bf16x8 b = __builtin_bit_cast(bf16x8, v);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const u64 key = pick_key(b[i], g * 16 + 8 * h + i, tag);
      if (key > best) best = key;
    }
  };
  static_assert(GW_MAX == 1 && ROUNDS == 1, "one group a wave");
  if (ng == 1) l_round<1>(ring, xrow, xreal, 0, wg0, nkb, nq, issue, epi);

  // the CTA's best a row: over the ring space nobody streams into any more
  __syncthreads();
  u64* cb = (u64*)wl;
  if (tid < MT) cb[tid] = tag;
  __syncthreads();
  if (xreal && ng == 1) __hip_atomic_fetch_max(cb + col, best, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
  __syncthreads();
  u64* words = (u64*)(pk.ctl + 32);
  if (blockIdx.x != 0) {
    if (tid < MT)
      __hip_atomic_store(words + blockIdx.x * MT + tid, cb[tid], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return;
  }
  auto expired = [&]() { __hip_atomic_fetch_add(pk.ctl + 1, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); };
  for (int i = tid; i < (int)gridDim.x * MT; i += NTHREADS) {
    if (i < MT) continue;  // its own
    unsigned it = 0;
    u64 v;
    while (((unsigned)(v = __hip_atomic_load(words + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) & 0x3fffffffu) != tag)
      if (++it > pk.poll_bound) {
        expired();
        break;
      }
    __hip_atomic_fetch_max(cb + (i & (MT - 1)), v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
  }
  __syncthreads();
  if (wave != 0) return;

  const unsigned copy = call & 1u;
  if (lane < MT) {
    // local id -> global: the id field counts down
    u64 best = cb[lane] - ((u64)(unsigned)pk.vocab_start << 30);
    if (lane >= m) best = tag;
    bool ok = true;
    for (int d = 0; d < pk.ranks; ++d)
      if (d != pk.rank)
        __hip_atomic_store(pk.inbox[d] + (copy * 4 + pk.rank) * MT + lane, best, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
    for (int s = 0; s < pk.ranks; ++s)
      if (s != pk.rank) {
        const u64* p = pk.inbox[pk.rank] + (copy * 4 + s) * MT + lane;
        unsigned it = 0;
        u64 v;
        while (((unsigned)(v = __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) & 0x3fffffffu) != tag)
          if (++it > pk.poll_bound) {
            expired();
            ok = false;
            break;
          }
        if (v > best) best = v;
      }
    if (lane < m) {
      const int id = ok ? (int)(0x3ffffu - ((unsigned)(best >> 30) & 0x3ffffu)) : -1;
      pk.ids[lane] = id;
      ((int*)cb)[lane] = id;
    }
  }
  if (pk.out != nullptr) {
    asm volatile("" ::: "memory");
    const int nd = m - 1;
    const long long tag = pk.rates != nullptr ? pk.launches[0] : 0;
    int draft = 0, target = 0;
    bool ok = true;
    if (lane < m) target = ((const int*)cb)[lane];
    if (lane < nd) {
      draft = pk.drafts[lane + 1];
      ok = pk.rates != nullptr ? tl_rand(pk.seed + (u64)tag, (unsigned)lane) < pk.rates[lane] : draft == target;
    }
    const unsigned miss = __builtin_amdgcn_ballot_w32(!ok);
    const int fr = miss ? __builtin_ctz(miss) : nd;
    if (lane < m) {
      const int kept = pk.rates != nullptr && lane < nd ? draft : target;
      pk.out[lane] = lane < fr ? kept : (lane == fr ? target : -1);
    }
    if (lane < 3) pk.status[lane] = lane == 1 ? nd - fr : fr;
    if (lane == 0) pk.launches[0] += 1;
  }
  if (lane == 0) pk.ctl[0] = call;
}

// x [m, k] (row stride ldx), w [n, k] this rank's shard (contiguous) from global id vocab_start; ids int32 [m];
// inbox0..3 every rank's inbox (512 B, zeroed once), ctl pick_ctl_words(ncta) u32 zeroed once.
extern "C" int lm_head_pick_ctl_words(int ncta) { return 32 + 2 * MT * ncta; }
extern "C" int lm_head_pick_launch(const void* x, int m, long ldx, const void* w, int n, int k, int vocab_start,
                                   int rank, int ranks, void* inbox0, void* inbox1, void* inbox2, void* inbox3,
                                   void* ctl, void* ids, const void* drafts, void* out, void* status,
                                   const void* rates, void* launches, unsigned long long seed, unsigned poll_bound,
                                   int ncta, void* stream) {
  if (int e = check(m, n, k, ncta)) return e;
  if (ranks < 1 || ranks > 4 || rank < 0 || rank >= ranks || (long)n * ranks > (1l << 18)) return -3;
  static int attr = set_attr((const void*)lm_head_pick_kernel);
  if (attr) return attr;
  Pick pk{{(u64*)inbox0, (u64*)inbox1, (u64*)inbox2, (u64*)inbox3}, rank, ranks, vocab_start,
          poll_bound, (unsigned*)ctl, (int*)ids, (const int*)drafts, (int*)out, (int*)status, (const float*)rates,
          (long long*)launches, seed};
  if (out != nullptr && (drafts == nullptr || status == nullptr || launches == nullptr || m < 2)) return -6;
  hipLaunchKernelGGL(lm_head_pick_kernel, dim3(ncta), dim3(NTHREADS), LDS_BYTES, (hipStream_t)stream,
                     (const __bf16*)x, m, ldx, (const __bf16*)w, n, k, pk);
  return hipGetLastError() == hipSuccess ? 0 : -5;
}
