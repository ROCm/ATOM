// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// The rest of the DSpark draft's context K/V write after its column-sharded fc (8 rows), one launch instead of four:
// the all-gather of the fc's columns (ctx_fc_gather_gfx1250.hip), the Gemma RMSNorm + MXFP8 quantize
// (gemma_rmsnorm_mxfp8), the K/V GEMM of every context layer (batched_gemm_a8w8_mx32_t32x32x512, no split-K) and each
// layer's k_norm + RoPE + fp8 cache write (LayersKvNormRopeCache).
//
// One CTA a 32-column tile of the K/V GEMM (4 a head of 128 columns, K and V of a layer are two heads). No CTA waits on
// a role of another: each one receives all 8 gathered rows itself, normalizes and quantizes them into its LDS (a wave a
// row) while its weight streams in by TDM, runs its chain, and hands its columns to the head's four CTAs, each of
// which finishes two rows.
//
// Arithmetic, statement for statement the replaced launches' (f32, no contraction, IEEE denormals):
//  * the norm's sum of squares keeps Triton's reduction order at 8 warps (read off its LLVM IR): a group of 32 columns
//    as the row's DPP tree (SR 8, 4, 2, 1, then the two halves), then the groups g = wv + 8 j over j as
//    (((0+2)+(4+6)) + ((8+10)+(12+14))) + ((16+18)+(20+22)) for the even j and the same for the odd ones, the two
//    added, then over wv by xor 4, 2, 1;
//  * the GEMM: one f32 accumulator chained over K in 128-wide v_wmma_scale_f32_16x16x128_f8, the weight in src0, one
//    round-to-nearest-even cast to bf16;
//  * k_norm: the same DPP tree a warp of 32 columns, then the 4 warps by xor 2, 1.
//
// Ordering, by the AMDGPU memory model (LLVM AMDGPUUsage, "Memory Model GFX12.5"): every hand-off is an aligned 64-bit
// word = three bf16 << 16 | the call's 16-bit tag, written by a monotonic atomic store and awaited by monotonic atomic
// loads of that word (system scope between ranks, agent scope between CTAs): its own coherence is all it needs, no word
// is a flag for other memory. Between ranks the inbox has two copies by the call's parity: a launch ends only after
// every peer's words of its call came, so a peer is at most one call ahead. Between CTAs one copy: launches of one
// stream do not overlap. The cache rows are plain stores, read by later launches.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "opus/opus.hpp"
#pragma clang fp contract(off)

typedef unsigned long long u64;
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));

constexpr int NT = 256, ROWS = 8, K = 6144, GROUPS = K / 32, HD = 128, TILE = 32, WPG = 11;  // WPG: words a group
constexpr int KS = K / 128, SLOT = 8192, NSLOT = K * 16 / SLOT;                              // K 512 x 16 rows a TDM
constexpr int XP = K + 16;                                                                   // LDS row pitch of x
constexpr int L_W = 0, L_X = 2 * K * 16, L_XS = L_X + ROWS * XP, L_WS = L_XS + ROWS * GROUPS, L_R = L_WS + K,
              LDS_BYTES = L_R + 8 * 4;
static_assert(LDS_BYTES <= 327680 && L_XS % 16 == 0 && L_WS % 16 == 0, "LDS");

struct Args {
  const unsigned short* y;  // [8, n] this rank's fc columns
  long ldy;
  u64* inbox[4];
  int rank, ranks, n;       // n = K / ranks
  const unsigned short* nw; // [K] hidden_norm's weight
  float eps, keps;
  const uint8_t *w, *ws;    // [N, K] shuffled (16, 16), [N, K / 32] shuffled (32, 4)
  const unsigned short* kw;  // [layers, 128]
  const void *cosc, *sinc;   // [positions, 32], bf16 or f32
  long cos_stride;
  int rope_f32;
  const long long *pos, *slots, *cache_off, *scale_off;
  uint8_t *kc, *vc;
  float *ks, *vs;
  long kc_block, kc_dx, kc_slot, kc_x, vc_block, vc_d, vc_x, ks_block, vs_block;
  u64* mail;                // [heads][8][48]
  unsigned* ctl;            // [0] poll expiries, [1 + CTA] that CTA's calls
  unsigned bound;
};

__device__ __forceinline__ float bf(unsigned v) { return __builtin_bit_cast(float, v << 16); }
__device__ __forceinline__ unsigned short to_bf(float v) { return __builtin_bit_cast(unsigned short, (__bf16)v); }
template <int CTRL>
__device__ __forceinline__ float dpp0(float v) {  // the shifted-in lanes read 0 (bound_ctrl)
  return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), CTRL, 15, 15, true));
}
__device__ __forceinline__ float other_row(float v) {  // lane 15 of the other half
  return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0u, __builtin_bit_cast(unsigned, v), ~0u, ~0u, true, false));
}
// Triton's warp reduction: the value ends in lane 31
template <typename Op>
__device__ __forceinline__ float warp_tree(float v, Op op) {
  v = op(v, dpp0<0x118>(v));
  v = op(v, dpp0<0x114>(v));
  v = op(v, dpp0<0x112>(v));
  v = op(v, dpp0<0x111>(v));
  v = op(v, other_row(v));
  return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(unsigned, v), 31));
}
__device__ __forceinline__ uint8_t to_fp8(float v) {
  const f32x8 s = {v, v, v, v, v, v, v, v};
  return (uint8_t)(__builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(s, 1.0f)[0] & 0xffu);
}

using WinW = opus::tdm<uint8_t, opus::seq<SLOT, 1>,
                       opus::tdm_traits::cache<opus::tdm_traits::make_cache_policy(
                           opus::tdm_traits::load_temporal_hint::non_temporal, opus::tdm_traits::scope::dev)>>;
using WinS = opus::tdm<uint8_t, opus::seq<K, 1>>;

__global__ __launch_bounds__(NT, 1) void ctx_kv_tail_kernel(const Args a) {
#ifdef __HIP_DEVICE_COMPILE__  // the host pass only needs the stub: opus has no host form of these types
  extern __shared__ __attribute__((aligned(16))) char lds[];
  const int tid = threadIdx.x, lane = tid & 31, cta = blockIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const unsigned call = a.ctl[1 + cta] + 1, tag = call & 0xffffu;
  const int head = cta >> 2, tile = cta & 3, layer = head >> 1, col0 = cta * TILE;
  const unsigned lbase = (unsigned)reinterpret_cast<__UINTPTR_TYPE__>(lds);

  // the tile's weight and its scales: all of K at once, landing while the rows are awaited
  if (wave < 2) {
#pragma unroll
    for (int q = 0; q < NSLOT; ++q)
      opus::make_tdm<WinW>(lbase + L_W + wave * K * 16, a.w + (size_t)(col0 / 16 + wave) * 16 * K, 16u * K, 1u,
                           (opus::u64_t)(16 * K), (opus::u32_t)(q * SLOT), 0u)
          .async_load((opus::u32_t)(q * SLOT));
  } else if (wave == 2) {
    opus::make_tdm<WinS>(lbase + L_WS, a.ws + (size_t)(col0 / 32) * K, (opus::u32_t)K, 1u, (opus::u64_t)K, 0u, 0u)
        .async_load(0u);
  }

  // send: a word a lane. A rank's message [rows][11 words][48 groups]
  const int rg = a.n / 32, words = ROWS * WPG * rg;
  const long copy = (long)(call & 1u) * a.ranks * words;
  if (const int t = cta * NT + tid; t < words) {
    const int r = t / (WPG * rg), wi = t % (WPG * rg) / rg, h = t % rg;
    const unsigned short* s = a.y + r * a.ldy + h * 32 + wi * 3;
    u64 v = tag | (u64)s[0] << 16 | (u64)s[1] << 32;
    if (wi < WPG - 1) v |= (u64)s[2] << 48;
#pragma unroll
    for (int q = 0; q < 4; ++q)
      if (q < a.ranks)
        __hip_atomic_store(a.inbox[q] + copy + (long)a.rank * words + t, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  }

  auto expired = [&]() { __hip_atomic_fetch_add(a.ctl, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); };
  // receive row `wave`, six groups a lane: g = wv + 8 j, wv = lane & 7; the lane's j by its quarter: {0, 2, 4, 6, 16, 18},
  // {8, 10, 12, 14, 20, 22}, {1, 3, 5, 7, 17, 19}, {9, 11, 13, 15, 21, 23}
  const int quarter = lane >> 3;
  float x[6][32], G[6];
  int gi[6];
#pragma unroll
  for (int s = 0; s < 6; ++s) {
    const int j = s < 4 ? (quarter >> 1) + (quarter & 1) * 8 + 2 * s : (quarter >> 1) + 16 + (quarter & 1) * 4 + 2 * (s - 4);
    const int g = (lane & 7) + 8 * j;
    gi[s] = g;
    const u64* p = a.inbox[a.rank] + copy + (long)(g / rg) * words + wave * WPG * rg + g % rg;
    u64 m[WPG];
    unsigned it = 0;
    for (;;) {
      unsigned bad = 0;
#pragma unroll
      for (int i = 0; i < WPG; ++i) {
        m[i] = __hip_atomic_load(p + i * rg, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        bad |= ((unsigned)m[i] ^ tag) & 0xffffu;
      }
      if (!bad) break;
      if (++it > a.bound) {
        expired();
        break;
      }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) x[s][i] = bf((unsigned)(m[i / 3] >> (16 * (i % 3 + 1))) & 0xffffu);
    float sq[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) sq[i] = x[s][i] * x[s][i];
    float half[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float* e = sq + 16 * h;
      float c8[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) c8[i] = e[8 + i] + e[i];
      const float b0 = c8[4] + c8[0], b1 = c8[5] + c8[1], b2 = c8[6] + c8[2], b3 = c8[7] + c8[3];
      half[h] = (b3 + b1) + (b2 + b0);
    }
    G[s] = half[1] + half[0];
  }
  float A = (G[0] + G[1]) + (G[2] + G[3]), C = G[4] + G[5];
  A = A + dpp0<0x168>(A);  // the quarter pair (lane xor 8)
  C = C + dpp0<0x168>(C);
  float F = A + C;
  // even j + odd j: lane xor 16
  F = F + __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0u, __builtin_bit_cast(unsigned, F), 0x76543210u,
                                                                 0xfedcba98u, true, false));
  F = F + dpp0<0x164>(F);
  F = F + dpp0<0x162>(F);
  F = F + dpp0<0x161>(F);
  const float rs = __builtin_amdgcn_rsqf(F / (float)K + a.eps);
#pragma unroll
  for (int s = 0; s < 6; ++s) {
    const u32x4* nw = (const u32x4*)(a.nw + gi[s] * 32);
    u32x4 wv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) wv[i] = nw[i];
    float yv[32], mx = 1e-10f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const float w1 = 1.0f + bf((wv[i >> 3][(i & 7) >> 1] >> (16 * (i & 1))) & 0xffffu);
      yv[i] = bf(to_bf(x[s][i] * rs * w1));
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) mx = __builtin_fmaxf(mx, __builtin_fabsf(yv[i]));
    const unsigned bits = __builtin_bit_cast(unsigned, mx * (float)(1.0 / 448.0));
    const unsigned code = (bits >> 23) + ((bits & 0x7fffffu) != 0);
    const int e = 254 - (int)code;
    const float inv = __builtin_bit_cast(float, (unsigned)(e > 0 ? e : 0) << 23);
    unsigned q8[8];
#pragma unroll
    for (int o = 0; o < 4; ++o) {
      f32x8 v;
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = __builtin_fminf(__builtin_fmaxf(yv[8 * o + i] * inv, -448.0f), 448.0f);
      const auto c = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(v, 1.0f);
      q8[2 * o] = c[0];
      q8[2 * o + 1] = c[1];
    }
    u32x4* d = (u32x4*)(lds + L_X + wave * XP + gi[s] * 32);
    d[0] = u32x4{q8[0], q8[1], q8[2], q8[3]};
    d[1] = u32x4{q8[4], q8[5], q8[6], q8[7]};
    lds[L_XS + wave * GROUPS + gi[s]] = (char)code;
  }
  __builtin_amdgcn_s_wait_tensorcnt(0);
  asm volatile("" ::: "memory");
  __syncthreads();

  // the chain: wave 0 / 1 the tile's columns 0..15 / 16..31, lane & 15 = the row (src1) and the weight's column (src0)
  u64* const mail = a.mail + head * ROWS * 48;
  if (wave < 2) {
    const int l16 = lane & 15, h = lane >> 4;
    const bool real = l16 < ROWS;
    const char* wl = lds + L_W + wave * K * 16 + h * 256 + l16 * 16;
    const char* xl = lds + L_X + (real ? l16 : 0) * XP + h * 16;
    const unsigned* xs = (const unsigned*)(lds + L_XS + (real ? l16 : 0) * GROUPS);
    const unsigned* ws = (const unsigned*)(lds + L_WS + (wave * 16 + l16) * 4);
    opus::wmma_scale_f32_16x16x128_fp8_fp8 mma;
    struct Op {
      u32x4 v[4];
    };
    using vb = opus::wmma_scale_f32_16x16x128_fp8_fp8::vtype_a;
    f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 4
    for (int ks = 0; ks < KS; ++ks) {
      Op wo, xo;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        wo.v[j] = *(const u32x4*)(wl + ks * 2048 + j * 512);
        xo.v[j] = *(const u32x4*)(xl + ks * 128 + j * 32);
      }
      const u32x4 z = {0, 0, 0, 0};
      if (!real) xo = Op{{z, z, z, z}};
      acc = __builtin_bit_cast(f32x8, mma(__builtin_bit_cast(vb, wo), __builtin_bit_cast(vb, xo),
                                          __builtin_bit_cast(opus::wmma_scale_f32_16x16x128_fp8_fp8::vtype_c, acc),
                                          (int)ws[ks * 32], real ? (int)xs[ks] : 0));
    }
    if (real) {
      const bf16x8 o = __builtin_convertvector(acc, bf16x8);
      const int blk = (tile * 2 + wave) * 2 + h;
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        u64 v = tag | (u64)__builtin_bit_cast(unsigned short, o[3 * i]) << 16 |
                (u64)__builtin_bit_cast(unsigned short, o[3 * i + 1]) << 32;
        if (i < 2) v |= (u64)__builtin_bit_cast(unsigned short, o[3 * i + 2]) << 48;
        __hip_atomic_store(mail + l16 * 48 + blk * 3 + i, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
  }

  // finish rows 2 * tile (waves 0..3) and 2 * tile + 1 (waves 4..7): a lane a column
  const int wv = wave & 3, row = 2 * tile + (wave >> 2), c = wv * 32 + lane;
  auto take = [&](int col) {
    const u64* p = mail + row * 48 + (col >> 3) * 3 + (col & 7) / 3;
    unsigned it = 0;
    u64 v;
    while (((unsigned)(v = __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) & 0xffffu) != tag)
      if (++it > a.bound) {
        expired();
        break;
      }
    return bf((unsigned)(v >> (16 * ((col & 7) % 3 + 1))) & 0xffffu);
  };
  float* red = (float*)(lds + L_R) + (wave & 4);
  auto add = [](float p, float q) { return p + q; };
  auto mx = [](float p, float q) { return __builtin_fmaxf(p, q); };
  const long long slot = a.slots[row], blk = slot >> 4, sib = slot & 15;
  float v = take(c);
  if ((head & 1) == 0) {
    const bool rot = c < 64;
    const float vg = rot ? take(c ^ 32) : 0.0f;
    const float part = warp_tree(v * v, add);
    __syncthreads();  // every lane is past the chain's LDS reads
    if (lane == 0) red[wv] = part;
    __syncthreads();
    const float var = ((red[0] + red[2]) + (red[1] + red[3])) * 0.0078125f;
    const float r = __builtin_amdgcn_rsqf(var + a.keps);
    const unsigned short* kw = a.kw + layer * HD;
    const float kn = r * v * (1.0f + bf(kw[c]));
    float cs = 1.0f, sn = 0.0f, kr = 0.0f;
    if (rot) {
      const long long at = a.pos[row] * a.cos_stride + (c & 31);
      cs = a.rope_f32 ? ((const float*)a.cosc)[at] : bf(((const unsigned short*)a.cosc)[at]);
      sn = a.rope_f32 ? ((const float*)a.sinc)[at] : bf(((const unsigned short*)a.sinc)[at]);
      kr = r * vg * (1.0f + bf(kw[c ^ 32]));
      if (c < 32) kr = -kr;
    }
    v = kn * cs + kr * sn;
  } else {
    __syncthreads();
    __syncthreads();
  }
  const float am = warp_tree(__builtin_fabsf(v), mx);
  __syncthreads();
  if (lane == 0) red[wv] = am;
  __syncthreads();
  float sc = __builtin_fmaxf(__builtin_fmaxf(red[0], red[2]), __builtin_fmaxf(red[1], red[3])) / 448.0f;
  if (sc == 0.0f) sc = 1.0f;
  if (slot >= 0) {
    const uint8_t q = to_fp8(v / sc);
    if ((head & 1) == 0) {
      if (c == 0) a.ks[a.scale_off[layer] + blk * a.ks_block + sib] = sc;
      a.kc[a.cache_off[layer] + blk * a.kc_block + (c >> 4) * a.kc_dx + sib * a.kc_slot + (c & 15) * a.kc_x] = q;
    } else {
      if (c == 0) a.vs[a.scale_off[layer] + blk * a.vs_block + sib] = sc;
      a.vc[a.cache_off[layer] + blk * a.vc_block + c * a.vc_d + sib * a.vc_x] = q;
    }
  }
  if (tid == 0) a.ctl[1 + cta] = call;
#endif
}

extern "C" int ctx_kv_tail_args_bytes() { return (int)sizeof(Args); }
extern "C" int ctx_kv_tail_inbox_words(int ranks) { return 2 * ROWS * WPG * GROUPS; }
// y [8, 6144 / ranks]; the inboxes: ctx_kv_tail_inbox_words u64 a rank, zeroed once; mail [heads * 8 * 48] u64 and
// ctl [1 + 4 heads] u32, zeroed once
extern "C" int ctx_kv_tail_launch(const Args* a, int heads, void* stream) {
  if (a->ranks < 2 || a->ranks > 4 || a->n * a->ranks != K || a->rank < 0 || a->rank >= a->ranks || heads < 2 ||
      (heads & 1) || heads * 4 * NT < ROWS * WPG * (a->n / 32) || a->ldy < a->n)
    return -1;
  hipLaunchKernelGGL(ctx_kv_tail_kernel, dim3(heads * 4), dim3(NT), LDS_BYTES, (hipStream_t)stream, *a);
  return hipGetLastError() == hipSuccess ? 0 : -5;
}
