// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// The LM head at verify / draft rows, out[M, N] = x[M, K] @ w[N, K]^T (bf16, 1 <= M <= 192), as a TDM-streamed WMMA
// chain with the arithmetic of the narrow head (lm_head_stream, M <= 8): per 16-row group of w and 16-token tile of
// x, one f32 accumulator chained over K in 32-wide chunks from 0 upwards (v_wmma_f32_16x16x32_bf16, w in src0, x in
// src1), then one RNE cast to bf16. No split-K: every logit is one sequential K reduction (the gluon a16w16 kernel's
// order: checked byte for byte on gfx1250 at M = 1..192).
//
// Layout: one CTA a CU, NW group waves plus one loader wave. CTA c owns 16-row groups [c * G / ncta, (c + 1) * G /
// ncta) of the G = N / 16 and deals them to its group waves in blocks of RG consecutive groups, round-robin (a pass
// over all of K per block, the CTA's waves in lockstep). x does not fit LDS at these rows, so the loader wave
// streams x's K slots (the M rows, KB columns) into a CTA-shared TDM ring, one CTA barrier a step; each group wave
// streams its block's RG x 16 rows of w through its own TDM ring. A step's x slot feeds the wave's RG groups x MT
// token tiles: each x fragment read from LDS serves RG groups, which keeps the LDS reads of x per CU at M x K x
// (groups / RG) bytes instead of M x K x groups.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "opus/opus.hpp"

typedef __bf16 bf16x16 __attribute__((ext_vector_type(16)));
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));

#define KB 128  // K elements a TDM slot
#define KMAX 6144
#define MMAX 192
#define PITCH (KB + 8)  // elements: a 16-B pad every row (TDM padding)
#define TH_W 1          // non-temporal w (the weight streams once)
#define SCOPE_VAL 2
static_assert(KB % 32 == 0, "KB is whole WMMA K chunks");

struct U32x8 {
  u32x4 lo, hi;
};
__device__ __forceinline__ bf16x16 make_op(u32x4 lo, u32x4 hi) {
  U32x8 t{lo, hi};
  return __builtin_bit_cast(bf16x16, t);
}

#define W_POL                                                                           \
  opus::tdm_traits::make_cache_policy((opus::tdm_traits::load_temporal_hint)(TH_W), \
                                      (opus::tdm_traits::scope)(SCOPE_VAL))
#define X_POL                                                                         \
  opus::tdm_traits::make_cache_policy((opus::tdm_traits::load_temporal_hint)(0), \
                                      (opus::tdm_traits::scope)(SCOPE_VAL))
template <int ROWS>
using WinW = opus::tdm<unsigned short, opus::seq<KB, ROWS>, opus::tdm_traits::padding<unsigned short, KB, 8>,
                       opus::tdm_traits::cache<W_POL>>;
template <int ROWS>
using WinX = opus::tdm<unsigned short, opus::seq<KB, ROWS>, opus::tdm_traits::padding<unsigned short, KB, 8>,
                       opus::tdm_traits::cache<X_POL>>;

// MT token tiles, RG groups a block, NW group waves (+ 1 loader), WS slots in a group wave's w ring, XS in the x
// ring, PD the LDS read-ahead in token tiles. Measured (MI455X, N = 200064, K = 6144): waves a SIMD, to hide the LDS
// reads, count most; the accumulators (RG x MT x 8 VGPRs) and the rings' LDS bound NW per tile count (a wave's VGPRs
// are capped at 1024 / its SIMD's waves, and a config that spills is several times slower).
template <int MT, int RG, int NW, int WS, int XS>
struct Cfg {
  static constexpr int X_SLOT = MT * 16 * PITCH;
  static constexpr int W_SLOT = RG * 16 * PITCH;
  static constexpr int LDS = (XS * X_SLOT + NW * WS * W_SLOT) * 2;
  static_assert(LDS <= 327680, "LDS");
};

template <int MT, int RG, int NW, int WS, int XS, int PD>
__global__ __launch_bounds__((NW + 1) * 32, 1) void lm_head_wide_kernel(const __bf16* __restrict__ x, int m, long ldx,
                                                                        const __bf16* __restrict__ w, int n, int k,
                                                                        __bf16* __restrict__ out, long ldo) {
  using C = Cfg<MT, RG, NW, WS, XS>;
  extern __shared__ __attribute__((aligned(16))) char lds[];
  unsigned short* xl = (unsigned short*)lds;
  unsigned short* wl = (unsigned short*)(lds + XS * C::X_SLOT * 2);
  const int tid = threadIdx.x, lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int G = n >> 4;
  const int cg0 = (int)(((long)blockIdx.x * G) / gridDim.x);
  const int cg1 = (int)(((long)(blockIdx.x + 1) * G) / gridDim.x);
  const int cnt = cg1 - cg0;
  // The CTA's groups in blocks of RG consecutive ones, dealt round-robin to the group waves: wave v's pass p is block
  // v + p * NW. Only the CTA's last block can be short, and a last pass's surplus waves sit idle (no WMMAs, so their
  // SIMDs serve the busy waves). Every wave walks all passes (lockstep).
  const bool loader = wave == NW;
  const int nblk = (cnt + RG - 1) / RG;
  const int passes = (nblk + NW - 1) / NW;
  const int nkb = k / KB;
  const int steps = passes * nkb;  // step s: block s / nkb, K slot s % nkb
  const unsigned xl_lds = (unsigned)reinterpret_cast<__UINTPTR_TYPE__>(xl);
  unsigned short* ring = wl + (loader ? 0 : wave) * WS * C::W_SLOT;
  const unsigned ring_lds = (unsigned)reinterpret_cast<__UINTPTR_TYPE__>(ring);

  auto block_g = [&](int p) { return cg0 + (wave + p * NW) * RG; };  // first group of this wave's block p
  auto block_n = [&](int p) {  // valid groups in this wave's block p
    const int b = cg1 - block_g(p);
    return b < 0 ? 0 : (b > RG ? RG : b);
  };
  // The loader's x slot s (all m rows, K columns [s % nkb * KB, +KB)), into ring slot s % XS.
  auto issue_x = [&](int s) {
    WinX<MT * 16> win = opus::make_tdm<WinX<MT * 16>>(xl_lds, x, (opus::u32_t)k, (opus::u32_t)m, (opus::u64_t)ldx,
                                                      (opus::u32_t)((s % nkb) * KB), 0u);
    win.set_tile_dim1((opus::u32_t)m);
    win.async_load((opus::u32_t)((s % XS) * C::X_SLOT));
  };
  // A group wave's w slot s: its block's nb groups (16 x nb contiguous rows), K columns [s % nkb * KB, +KB).
  auto issue_w = [&](int s) {
    const int p = s / nkb, nb = block_n(p);
    if (nb == 0) return;  // an idle pass loads nothing
    WinW<RG * 16> win = opus::make_tdm<WinW<RG * 16>>(ring_lds, w + (size_t)block_g(p) * 16 * k,
                                                      (opus::u32_t)k, (opus::u32_t)(nb * 16), (opus::u64_t)k,
                                                      (opus::u32_t)((s % nkb) * KB), 0u);
    win.set_tile_dim1((opus::u32_t)(nb * 16));
    win.async_load((opus::u32_t)((s % WS) * C::W_SLOT));
  };
  // A wave's TDM loads issued, at step s's wait, after slot s's (each ring filled in step order): the loader has
  // issued x through max(XS - 1, s + XS - 2) (the prologue, then one a barrier); a group wave w through s + WS - 1
  // (the prologue, then one a step), skipping empty blocks.
  auto issued_after = [&](int s) {
    if (loader) {
      int last = s + XS - 2 > XS - 1 ? s + XS - 2 : XS - 1;
      if (last > steps - 1) last = steps - 1;
      return last - s;
    }
    int c = 0;
    for (int t = s + 1; t < s + WS && t < steps; ++t) c += block_n(t / nkb) > 0;
    return c;
  };

  if (loader) {
    for (int s = 0; s < XS && s < steps; ++s) issue_x(s);
  } else {
    for (int s = 0; s < WS && s < steps; ++s) issue_w(s);
  }

  const int col = lane & 15, h = lane >> 4;
  f32x8 acc[RG][MT];
#pragma unroll
  for (int r = 0; r < RG; ++r)
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[r][t] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

  for (int s = 0; s < steps; ++s) {
    // this wave's slot s landed
    const int after = issued_after(s);
    if (after >= 2) {
      __builtin_amdgcn_s_wait_tensorcnt(2);
    } else if (after == 1) {
      __builtin_amdgcn_s_wait_tensorcnt(1);
    } else {
      __builtin_amdgcn_s_wait_tensorcnt(0);
    }
    // x slot s visible to every wave, and every wave is done with step s - 1
    __syncthreads();
    if (loader) {
      if (s >= 1 && s - 1 + XS < steps) issue_x(s - 1 + XS);  // the slot step s - 1 read
      continue;
    }
    const int p = s / nkb, q = s % nkb, nb = block_n(p);
    if (nb > 0) {
      const unsigned short* xs = xl + (s % XS) * C::X_SLOT + 8 * h;
      const unsigned short* ws = ring + (s % WS) * C::W_SLOT + col * PITCH + 8 * h;
      // Every fragment read is unconditional (token rows past m and a short block's groups past nb read stale LDS:
      // a WMMA's output column depends only on its own x row and its output row only on its own w row, and those
      // columns / rows are never stored).
      //
      // Software pipeline over the step's tiles tau = j * MT + t (chunk j, token tile t): tile tau + PD's x fragment
      // (with its chunk's w fragments at a chunk's first tile) is read while tile tau's RG WMMAs issue, and a
      // scheduling fence after each tile keeps every read PD tiles ahead of its use. w is double-buffered by chunk,
      // x rotates through PD + 1 fragments.
      constexpr int NT = KB / 32 * MT;
      static_assert(PD >= 1 && PD <= MT, "read-ahead within one chunk");
      bf16x16 wb[2][RG], xb[PD + 1];
      auto read_w = [&](int j) {
#pragma unroll
        for (int r = 0; r < RG; ++r)
          wb[j & 1][r] = make_op(*(const u32x4*)(ws + r * 16 * PITCH + 32 * j),
                                 *(const u32x4*)(ws + r * 16 * PITCH + 32 * j + 16));
      };
      auto read_x = [&](int tau) {
        const unsigned short* xr = xs + ((tau % MT) * 16 + col) * PITCH + 32 * (tau / MT);
        xb[tau % (PD + 1)] = make_op(*(const u32x4*)xr, *(const u32x4*)(xr + 16));
      };
      read_w(0);
#pragma unroll
      for (int tau = 0; tau < PD; ++tau) read_x(tau);
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int tau = 0; tau < NT; ++tau) {
        const int f = tau + PD;
        if (f < NT) {
          if (f % MT == 0) read_w(f / MT);
          read_x(f);
        }
#pragma unroll
        for (int r = 0; r < RG; ++r)
          acc[r][tau % MT] = __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, wb[(tau / MT) & 1][r], false,
                                                                    xb[tau % (PD + 1)], (short)0, acc[r][tau % MT],
                                                                    false, false);
        __builtin_amdgcn_sched_barrier(0);
      }
      // WAR on this wave's own ring: slot s read, then it takes load s + WS
      asm volatile("s_wait_dscnt 0x0" ::: "memory");
      if (q == nkb - 1) {
        // lane (col, h) holds rows 8h..8h+7 of the block's group r for token t * 16 + col
#pragma unroll
        for (int r = 0; r < RG; ++r) {
          const int g = block_g(p) + r;
#pragma unroll
          for (int t = 0; t < MT; ++t) {
            const int tok = t * 16 + col;
            if (r < nb && tok < m)
              *(u32x4*)(out + tok * ldo + (long)g * 16 + 8 * h) =
                  __builtin_bit_cast(u32x4, __builtin_convertvector(acc[r][t], bf16x8));
            acc[r][t] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
          }
        }
      }
    }
    if (s + WS < steps) issue_w(s + WS);
  }
}

// Wave groups: the S waves of a group share one block of RG groups (one w ring a group, wave h of the group streaming
// the block's groups [h * RG / S, (h + 1) * RG / S) into the shared slot) and split the token tiles, wave h taking
// tiles [h * MT / S, (h + 1) * MT / S). A wave then reads RG w and about MT / S x fragments a 32-wide chunk for
// RG x MT / S WMMAs: fewer LDS reads a WMMA at the same accumulators than one wave over all MT tiles. Every logit is
// still one f32 chain over K from 0 in 32-wide chunks and one RNE cast: the same bytes.
template <int MT, int RG, int NW, int WS, int XS, int S>
struct CfgGrp {
  static constexpr int X_SLOT = MT * 16 * PITCH;
  static constexpr int W_SLOT = RG * 16 * PITCH;  // a wave group's slot
  static constexpr int LDS = (XS * X_SLOT + (NW / S) * WS * W_SLOT) * 2;
  static constexpr int TA = (MT + S - 1) / S;  // the most token tiles a wave takes
  static constexpr int RA = (RG + S - 1) / S;  // the most groups a wave streams
  static_assert(S >= 2 && NW % S == 0 && RG >= S && MT >= S, "groups of S waves, each with w rows and token tiles");
  static_assert(LDS <= 327680, "LDS");
};

// One step of a group wave: its NTT token tiles (x rows from xs, tile 0 = the wave's first) x the block's RG groups
// (w rows from ws), the fenced read-ahead pipeline of lm_head_wide_kernel.
template <int NTT, int RG, int PD, int TA>
__device__ __forceinline__ void group_step(f32x8 (&acc)[RG][TA], const unsigned short* xs, const unsigned short* ws,
                                           int col) {
  constexpr int NT = KB / 32 * NTT;
  constexpr int PE = PD < NTT ? PD : NTT;
  bf16x16 wb[2][RG], xb[PE + 1];
  auto read_w = [&](int j) {
#pragma unroll
    for (int r = 0; r < RG; ++r)
      wb[j & 1][r] = make_op(*(const u32x4*)(ws + r * 16 * PITCH + 32 * j),
                             *(const u32x4*)(ws + r * 16 * PITCH + 32 * j + 16));
  };
  auto read_x = [&](int tau) {
    const unsigned short* xr = xs + ((tau % NTT) * 16 + col) * PITCH + 32 * (tau / NTT);
    xb[tau % (PE + 1)] = make_op(*(const u32x4*)xr, *(const u32x4*)(xr + 16));
  };
  read_w(0);
#pragma unroll
  for (int tau = 0; tau < PE; ++tau) read_x(tau);
  __builtin_amdgcn_sched_barrier(0);
#pragma unroll
  for (int tau = 0; tau < NT; ++tau) {
    const int f = tau + PE;
    if (f < NT) {
      if (f % NTT == 0) read_w(f / NTT);
      read_x(f);
    }
#pragma unroll
    for (int r = 0; r < RG; ++r)
      acc[r][tau % NTT] = __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, wb[(tau / NTT) & 1][r], false,
                                                                 xb[tau % (PE + 1)], (short)0, acc[r][tau % NTT],
                                                                 false, false);
    __builtin_amdgcn_sched_barrier(0);
  }
}

template <int MT, int RG, int NW, int WS, int XS, int PD, int S>
__global__ __launch_bounds__((NW + 1) * 32, 1) void lm_head_wide_group_kernel(const __bf16* __restrict__ x, int m,
                                                                              long ldx, const __bf16* __restrict__ w,
                                                                              int n, int k, __bf16* __restrict__ out,
                                                                              long ldo) {
  using C = CfgGrp<MT, RG, NW, WS, XS, S>;
  constexpr int NP = NW / S, TA = C::TA, TL = MT / S, RA = C::RA;
  extern __shared__ __attribute__((aligned(16))) char lds[];
  unsigned short* xl = (unsigned short*)lds;
  unsigned short* wl = (unsigned short*)(lds + XS * C::X_SLOT * 2);
  const int tid = threadIdx.x, lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int G = n >> 4;
  const int cg0 = (int)(((long)blockIdx.x * G) / gridDim.x);
  const int cg1 = (int)(((long)(blockIdx.x + 1) * G) / gridDim.x);
  const int cnt = cg1 - cg0;
  // The CTA's groups in blocks of RG consecutive ones, dealt round-robin to the wave groups: wave group v's pass p is
  // block v + p * NP, and its wave h streams the block's groups [r0, r1).
  const bool loader = wave == NW;
  const int grp = wave / S, mem = wave % S;
  const int r0 = mem * RG / S, r1 = (mem + 1) * RG / S;
  const int nblk = (cnt + RG - 1) / RG;
  const int passes = (nblk + NP - 1) / NP;
  const int nkb = k / KB;
  const int steps = passes * nkb;
  const unsigned xl_lds = (unsigned)reinterpret_cast<__UINTPTR_TYPE__>(xl);
  unsigned short* ring = wl + (loader ? 0 : grp) * WS * C::W_SLOT;
  const unsigned ring_lds = (unsigned)reinterpret_cast<__UINTPTR_TYPE__>(ring + r0 * 16 * PITCH);

  auto block_g = [&](int p) { return cg0 + (grp + p * NP) * RG; };
  auto block_n = [&](int p) {
    const int b = cg1 - block_g(p);
    return b < 0 ? 0 : (b > RG ? RG : b);
  };
  auto share_n = [&](int p) {  // valid groups of this wave's share of block p
    const int b = block_n(p) - r0;
    return b < 0 ? 0 : (b > r1 - r0 ? r1 - r0 : b);
  };
  auto issue_x = [&](int s) {
    WinX<MT * 16> win = opus::make_tdm<WinX<MT * 16>>(xl_lds, x, (opus::u32_t)k, (opus::u32_t)m, (opus::u64_t)ldx,
                                                      (opus::u32_t)((s % nkb) * KB), 0u);
    win.set_tile_dim1((opus::u32_t)m);
    win.async_load((opus::u32_t)((s % XS) * C::X_SLOT));
  };
  auto issue_w = [&](int s) {
    const int p = s / nkb, sn = share_n(p);
    if (sn == 0) return;
    WinW<RA * 16> win = opus::make_tdm<WinW<RA * 16>>(ring_lds, w + (size_t)(block_g(p) + r0) * 16 * k,
                                                      (opus::u32_t)k, (opus::u32_t)(sn * 16), (opus::u64_t)k,
                                                      (opus::u32_t)((s % nkb) * KB), 0u);
    win.set_tile_dim1((opus::u32_t)(sn * 16));
    win.async_load((opus::u32_t)((s % WS) * C::W_SLOT));
  };
  // A group's w slot is read by all its waves, so (as the loader with x) a wave refills the slot of step s - 1 only
  // after step s's barrier: at step s's wait it has issued w through max(WS - 1, s + WS - 2).
  auto issued_after = [&](int s) {
    if (loader) {
      int last = s + XS - 2 > XS - 1 ? s + XS - 2 : XS - 1;
      if (last > steps - 1) last = steps - 1;
      return last - s;
    }
    int last = s + WS - 2 > WS - 1 ? s + WS - 2 : WS - 1;
    if (last > steps - 1) last = steps - 1;
    int c = 0;
    for (int t = s + 1; t <= last; ++t) c += share_n(t / nkb) > 0;
    return c;
  };

  if (loader) {
    for (int s = 0; s < XS && s < steps; ++s) issue_x(s);
  } else {
    for (int s = 0; s < WS && s < steps; ++s) issue_w(s);
  }

  const int col = lane & 15, h = lane >> 4;
  const int t0 = mem * MT / S, ntt = (mem + 1) * MT / S - t0;  // this wave's token tiles
  f32x8 acc[RG][TA];
#pragma unroll
  for (int r = 0; r < RG; ++r)
#pragma unroll
    for (int t = 0; t < TA; ++t) acc[r][t] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

  for (int s = 0; s < steps; ++s) {
    const int after = issued_after(s);
    if (after >= 2) {
      __builtin_amdgcn_s_wait_tensorcnt(2);
    } else if (after == 1) {
      __builtin_amdgcn_s_wait_tensorcnt(1);
    } else {
      __builtin_amdgcn_s_wait_tensorcnt(0);
    }
    // x slot s and every share of the group's w slot s visible; every wave done with step s - 1
    __syncthreads();
    if (loader) {
      if (s >= 1 && s - 1 + XS < steps) issue_x(s - 1 + XS);
      continue;
    }
    if (s >= 1 && s - 1 + WS < steps) issue_w(s - 1 + WS);  // the slot the group finished at step s - 1
    const int p = s / nkb, q = s % nkb, nb = block_n(p);
    if (nb > 0) {
      const unsigned short* xs = xl + (s % XS) * C::X_SLOT + 8 * h + t0 * 16 * PITCH;
      const unsigned short* ws = ring + (s % WS) * C::W_SLOT + col * PITCH + 8 * h;
      // Stale LDS rows (tokens past m, groups past nb) only feed outputs that are never stored.
      if (ntt == TA) {
        group_step<TA, RG, PD, TA>(acc, xs, ws, col);
      } else {
        group_step<TL, RG, PD, TA>(acc, xs, ws, col);
      }
      asm volatile("s_wait_dscnt 0x0" ::: "memory");
      if (q == nkb - 1) {
#pragma unroll
        for (int r = 0; r < RG; ++r) {
          const int g = block_g(p) + r;
#pragma unroll
          for (int t = 0; t < TA; ++t) {
            const int tok = (t0 + t) * 16 + col;
            if (t < ntt && r < nb && tok < m)
              *(u32x4*)(out + tok * ldo + (long)g * 16 + 8 * h) =
                  __builtin_bit_cast(u32x4, __builtin_convertvector(acc[r][t], bf16x8));
            acc[r][t] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
          }
        }
      }
    }
  }
}

template <int MT, int RG, int NW, int WS, int XS, int PD, int S>
static int launch_group(const void* x, int m, long ldx, const void* w, int n, int k, void* out, long ldo, int ncta,
                        void* stream) {
  using C = CfgGrp<MT, RG, NW, WS, XS, S>;
  static int attr = hipFuncSetAttribute((const void*)lm_head_wide_group_kernel<MT, RG, NW, WS, XS, PD, S>,
                                        hipFuncAttributeMaxDynamicSharedMemorySize, C::LDS) == hipSuccess
                        ? 0
                        : -4;
  if (attr) return attr;
  hipLaunchKernelGGL((lm_head_wide_group_kernel<MT, RG, NW, WS, XS, PD, S>), dim3(ncta), dim3((NW + 1) * 32), C::LDS,
                     (hipStream_t)stream, (const __bf16*)x, m, ldx, (const __bf16*)w, n, k, (__bf16*)out, ldo);
  return hipGetLastError() == hipSuccess ? 0 : -5;
}

template <int MT, int RG, int NW, int WS, int XS, int PD>
static int launch(const void* x, int m, long ldx, const void* w, int n, int k, void* out, long ldo, int ncta,
                  void* stream) {
  using C = Cfg<MT, RG, NW, WS, XS>;
  static int attr = hipFuncSetAttribute((const void*)lm_head_wide_kernel<MT, RG, NW, WS, XS, PD>,
                                        hipFuncAttributeMaxDynamicSharedMemorySize, C::LDS) == hipSuccess
                        ? 0
                        : -4;
  if (attr) return attr;
  hipLaunchKernelGGL((lm_head_wide_kernel<MT, RG, NW, WS, XS, PD>), dim3(ncta), dim3((NW + 1) * 32), C::LDS,
                     (hipStream_t)stream, (const __bf16*)x, m, ldx, (const __bf16*)w, n, k, (__bf16*)out, ldo);
  return hipGetLastError() == hipSuccess ? 0 : -5;
}

// x [m, k] (row stride ldx, 16-B aligned rows), w [n, k] contiguous, out [m, n] (row stride ldo, 16-B aligned
// rows); n % 16 == 0, k % KB == 0, k <= KMAX, 1 <= m <= MMAX. Returns -1 when the shape is refused (nothing
// launched). Configurations per token-tile count from the 11-28 (1-8 tiles) and 12-03 (8-12) sweeps on MI455X (bytes
// checked at every one).
extern "C" int lm_head_wide_launch(const void* x, int m, long ldx, const void* w, int n, int k, void* out, long ldo,
                                   int ncta, void* stream) {
  if (m < 1 || m > MMAX || n % 16 || k % KB || k > KMAX || ncta < 1) return -1;
  switch ((m + 15) / 16) {
    // blocks of 2 groups; 1-5 token tiles over 15-16 waves (4 a SIMD), 6-7 over 11 (registers); 8 tiles over wave
    // pairs (the single-wave 1-group block was slower than tgemm.mm there)
    case 1: return launch<1, 2, 16, 2, 3, 1>(x, m, ldx, w, n, k, out, ldo, ncta, stream);
    case 2: return launch<2, 2, 16, 2, 3, 2>(x, m, ldx, w, n, k, out, ldo, ncta, stream);
    case 3: return launch<3, 2, 15, 2, 2, 3>(x, m, ldx, w, n, k, out, ldo, ncta, stream);
    case 4: return launch<4, 2, 15, 2, 2, 3>(x, m, ldx, w, n, k, out, ldo, ncta, stream);
    case 5: return launch<5, 2, 15, 2, 2, 3>(x, m, ldx, w, n, k, out, ldo, ncta, stream);
    case 6: return launch<6, 2, 11, 2, 2, 5>(x, m, ldx, w, n, k, out, ldo, ncta, stream);
    case 7: return launch<7, 2, 11, 2, 2, 5>(x, m, ldx, w, n, k, out, ldo, ncta, stream);
    // 8-12 tiles over wave groups (lm_head_wide_group_kernel), the 12-03 sweep's fastest that do not spill: 8 tiles
    // as pairs (4 + 4) of 2-group blocks over 14 waves, 9 as triples (3 + 3 + 3) of 3-group blocks over 15, 10 as
    // fives (2 tiles a wave) of 5-group blocks over 15, 11-12 as triples (4 + 4 + 4) of 3-group blocks over 15
    case 8: return launch_group<8, 2, 14, 2, 2, 3, 2>(x, m, ldx, w, n, k, out, ldo, ncta, stream);
    case 9: return launch_group<9, 3, 15, 2, 2, 2, 3>(x, m, ldx, w, n, k, out, ldo, ncta, stream);
    case 10: return launch_group<10, 5, 15, 2, 2, 1, 5>(x, m, ldx, w, n, k, out, ldo, ncta, stream);
    default: return launch_group<12, 3, 15, 2, 2, 1, 3>(x, m, ldx, w, n, k, out, ldo, ncta, stream);
  }
}
