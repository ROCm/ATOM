// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// K3.1-Pro prefill, the two FP8 projections around the sparse MLA kernel (gfx950, 96 heads).
//
// mla_q:   q_proj output [T, 96, 128 + 64] bf16 -> q_out [T, 96, 576] fp8 and the KV cache rows, in one pass:
//          K-up GEMM (128 -> 512, FP8 weights), RoPE of the 64 positional values, static FP8 quantization.
//          Replaces batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant followed by
//          fused_qk_rope_concat_and_cache_mla: their bf16 K-up result (1.6 GB at 16K rows) never reaches memory.
// mla_v:   attention output [T, 96, 512] bf16 -> [T, 96, 128] bf16 (V-up GEMM, FP8 weights). With PREQ: the output
//          fp8 + per-128 scales (sparse MLA's FP8 output) in, the DSA output gate in the epilogue: bits of the V-up
//          from that input followed by sigmoid_mul.
// BF16:    either kernel with BF16 weights and no weight scale (ATOM_MLA_ABSORB_BF16): bf16 MFMA on the unquantized
//          activations, read from memory straight into the operand registers; the 128 KB of a head's weights fill the LDS.
//          The K-up result is rounded to bf16 before the FP8 cast, as batched_gemm_bf16 then the rope / cache kernel do.
//          mla_v with GATE: the DSA output gate in the epilogue, as sigmoid_mul after the plain V-up.
//
// One workgroup = one head x U rows; the head's 64 KB of weights sit in LDS and every wave takes tiles of 16 rows.
// MFMA operands: tokens are src0, weights src1, so lane L of a result holds tokens 4 (L / 16) .. + 3 against weight row
// c = L % 16 of its fragment; fragment j holds the weight rows S c + j, so S fragments give a lane S consecutive columns.
// Every load and store covers whole 64-byte blocks with 4 consecutive lanes: a CU sends one request a block. (With one row
// a lane each store instruction became 64 requests of 16 bytes, and the L2 request rate, not HBM, set the time.)
// The arithmetic and its order are those of the kernels replaced: bit-identical.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef int i32x2 __attribute__((ext_vector_type(2)));
typedef int i32x4 __attribute__((ext_vector_type(4)));
typedef int i32x8 __attribute__((ext_vector_type(8)));
typedef float f32x2 __attribute__((ext_vector_type(2)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef unsigned short u16x2 __attribute__((ext_vector_type(2)));
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
typedef __attribute__((address_space(3))) i32x4 lds_i32x4;
typedef __attribute__((address_space(3))) i32x2 lds_i32x2;
#define D_ __device__ __forceinline__

#ifndef NW
#define NW 8  // waves a workgroup
#endif
#ifndef VGPR
#define VGPR 128  // 4 waves a SIMD
#endif
#ifndef BF16
#define BF16 0  // 1: bf16 weights [N, K], N K = 64 Ki values, no scale
#endif
#ifndef GATE
#define GATE 0  // mla_v with BF16 only, 1: the DSA output gate applied
#endif
constexpr int HEADS = 96, WEIGHT_BYTES = BF16 ? 131072 : 65536;
constexpr float INV448 = (float)(1.0 / 448.0);
#ifndef KGROUPS
#define KGROUPS 1  // 128-wide quantization groups of the K dimension: 1 for mla_q, 4 for mla_v
#endif
#ifndef PREQ
#define PREQ 0  // mla_v only, 1: x fp8 + group scales in, output gate applied (ATOM_K31_SMALL vg)
#endif
#ifndef IDENTITY
#define IDENTITY 0  // 1: no positional encoding (cos 1, sin 0, as K3.1-Pro has it): positions, cos and sin are not read
#endif
static __shared__ __attribute__((aligned(1024))) char lds[WEIGHT_BYTES + (BF16 ? 0 : NW * KGROUPS * 2048)];

D_ float lo(int v) { return __builtin_bit_cast(float, v << 16); }
D_ float hi(int v) { return __builtin_bit_cast(float, (int)(v & 0xffff0000)); }
D_ f32x2 unpack(int v) { return (f32x2){lo(v), hi(v)}; }
D_ int pack_bf16(f32x2 v) { return __builtin_bit_cast(int, (bf16x2){(__bf16)v.x, (__bf16)v.y}); }
D_ int pack_fp8(float a, float b, float c, float d) {
  int v = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
  return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, v, true);
}
D_ float sat(float x) { return __builtin_amdgcn_fmed3f(x, -448.0f, 448.0f); }
D_ int rfl(int v) { return __builtin_amdgcn_readfirstlane(v); }
D_ i32x4 get(const char* p) { return *(const i32x4*)p; }
D_ void fence() { __builtin_amdgcn_sched_barrier(0); }  // nothing is scheduled across: keeps registers local
template <int C> D_ unsigned dpp(unsigned v) { return __builtin_amdgcn_update_dpp(v, v, C, 0xf, 0xf, true); }

// 8 bf16 values a lane, a group of 128 over the 16 lanes of a DPP row -> 8 fp8 and the group's scale
D_ i32x2 quantize_group(i32x4 x, float& scale) {
  u16x2 m = __builtin_bit_cast(u16x2, x.x & 0x7fff7fff);
  m = __builtin_elementwise_max(m, __builtin_bit_cast(u16x2, x.y & 0x7fff7fff));
  m = __builtin_elementwise_max(m, __builtin_bit_cast(u16x2, x.z & 0x7fff7fff));
  m = __builtin_elementwise_max(m, __builtin_bit_cast(u16x2, x.w & 0x7fff7fff));
  unsigned a = __builtin_elementwise_max((unsigned)m.x, (unsigned)m.y);
  a = __builtin_elementwise_max(a, dpp<0x128>(a));  // row_ror 8, 4, 2, 1
  a = __builtin_elementwise_max(a, dpp<0x124>(a));
  a = __builtin_elementwise_max(a, dpp<0x122>(a));
  a = __builtin_elementwise_max(a, dpp<0x121>(a));
  a = __builtin_elementwise_max(a, 0x2edcu);  // 1e-10 as bf16
  scale = __builtin_bit_cast(float, a << 16) * INV448;
  const float r = 1.0f / scale;  // |x| r <= 448 (1 + 2^-23) rounds to 448: no clamp
  const f32x2 p = unpack(x.x) * r, q = unpack(x.y) * r, s = unpack(x.z) * r, t = unpack(x.w) * r;
  return (i32x2){pack_fp8(p.x, p.y, q.x, q.y), pack_fp8(s.x, s.y, t.x, t.y)};
}

// Operand layout in LDS, 2 KB a fragment: byte half * 1024 + (kg * 16 + row) * 16 holds K = 32 kg + 16 half .. + 15 of a row
// (conflict-free ds_read_b128 for lanes row + 16 kg).
D_ i32x8 operand(uint32_t base, int lane) {
  const i32x4 l = *(lds_i32x4*)(base + lane * 16), h = *(lds_i32x4*)(base + lane * 16 + 1024);
  return (i32x8){l.x, l.y, l.z, l.w, h.x, h.y, h.z, h.w};
}
// weights [N, K] fp8, N K = 64 KB: weight row n = S c + j + 16 S H is row c of fragment (K group, H, j)
template <int S> D_ void load_weights(const char* w, uint32_t base, int lane, int wave) {
  constexpr int N = WEIGHT_BYTES / 128 / KGROUPS, PER = 64 / NW;
  i32x4 v[PER];
#pragma unroll
  for (int i = 0; i < PER; i++) v[i] = get(w + (i * NW + wave) * 1024 + lane * 16);
#pragma unroll
  for (int i = 0; i < PER; i++) {
    const int b = (i * NW + wave) * 64 + lane, n = b / (8 * KGROUPS), k = b % (8 * KGROUPS);  // 16-byte block k of weight row n
    const int frag = (k >> 3) * (N / 16) + n / (16 * S) * S + n % S, c = n / S % 16;
    *(lds_i32x4*)(base + frag * 2048 + (k & 1) * 1024 + ((k >> 1 & 3) * 16 + c) * 16) = v[i];
  }
  __syncthreads();
}
// BF16: fragment f at f * 1024, lane l of it at l * 16 holds K = 32 ks + 8 (l / 16) .. + 7 of a row (ks: the fragment's
// K step); weight row n = S c + j + 16 S H with c = l % 16 is fragment ks (N / 16) + S H + j.
template <int S, int K> D_ void load_weights_bf16(const char* w, uint32_t base, int lane, int wave) {
  constexpr int N = 65536 / K, PER = 128 / NW, HALF = PER / 2;
#pragma unroll
  for (int h = 0; h < 2; h++) {
    i32x4 v[HALF];
#pragma unroll
    for (int i = 0; i < HALF; i++) v[i] = get(w + ((h * HALF + i) * NW + wave) * 1024 + lane * 16);
#pragma unroll
    for (int i = 0; i < HALF; i++) {
      const int b = ((h * HALF + i) * NW + wave) * 64 + lane, n = b / (K / 8), k = b % (K / 8);  // 16-byte block k of row n
      const int frag = (k >> 2) * (N / 16) + n / (16 * S) * S + n % S, c = n / S % 16;
      *(lds_i32x4*)(base + frag * 1024 + ((k & 3) * 16 + c) * 16) = v[i];
    }
  }
  __syncthreads();
}
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
D_ f32x4 mfma_bf16(i32x4 t, uint32_t w, int lane, f32x4 acc) {
  const i32x4 b = *(lds_i32x4*)(w + lane * 16);
  return __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(bf16x8, t), __builtin_bit_cast(bf16x8, b), acc, 0, 0, 0);
}
D_ f32x4 mfma(i32x8 t, i32x8 w) { return __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(t, w, (f32x4){0, 0, 0, 0}, 0, 0, 0, 127, 0, 127); }

// NeoX pairs (i, i + 32), i = 8 c .. + 7 with c = lane % 4: rotated, scaled, fp8.  The lanes of a pair (c, c ^ 1) then swap
// halves: an even lane returns bytes 8 c .. + 15 of the row's 64, an odd one 32 + 8 (c - 1) .. + 15.
D_ i32x4 rope(i32x4 xl, i32x4 xh, i32x4 c, i32x4 s, float inv, int lane) {
  i32x2 l, h;
#pragma unroll
  for (int k = 0; k < 2; k++) {
    float a[4], b[4];
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const int w = 2 * k + (e >> 1);
      const float x = e & 1 ? hi(xl[w]) : lo(xl[w]), y = e & 1 ? hi(xh[w]) : lo(xh[w]), cv = e & 1 ? hi(c[w]) : lo(c[w]), sv = e & 1 ? hi(s[w]) : lo(s[w]);
      a[e] = (IDENTITY ? x : __builtin_fmaf(x, cv, -(y * sv))) * inv;
      b[e] = (IDENTITY ? y : __builtin_fmaf(y, cv, x * sv)) * inv;
    }
    l[k] = pack_fp8(a[0], a[1], a[2], a[3]);
    h[k] = pack_fp8(b[0], b[1], b[2], b[3]);
  }
  const bool odd = lane & 1;
  const i32x2 give = odd ? l : h, got = {(int)dpp<0xB1>(give.x), (int)dpp<0xB1>(give.y)};  // quad_perm 1 0 3 2
  return odd ? (i32x4){got.x, got.y, h.x, h.y} : (i32x4){l.x, l.y, got.x, got.y};
}
D_ int rope_offset(int lane) { const int c = lane & 3; return c & 1 ? 32 + 8 * (c - 1) : 8 * c; }

// the workgroup's head and first row: the workgroups of a head share an XCD (ids 8 apart), hence its weights' L2 lines
D_ void place(int& head, int& block) {
  const int j = blockIdx.x >> 3;
  head = (j % (HEADS / 8)) * 8 + (blockIdx.x & 7);
  block = j / (HEADS / 8);
}

#if KGROUPS == 1
extern "C" __global__ void __launch_bounds__(NW * 64) __attribute__((amdgpu_num_vgpr(VGPR)))
mla_q(const char* __restrict__ q, long qs0, long qs1, const char* __restrict__ wk, const char* __restrict__ kc, long kcs,
      const char* __restrict__ kp, long kps, char* __restrict__ kv, char* __restrict__ out, long os0, const long* __restrict__ slot,
      const long* __restrict__ pos, const char* __restrict__ cs, const char* __restrict__ sn, long cs0, long max_pos,
      const float* __restrict__ w_scale, float q_scale, float k_scale, int T, int U) {
  const int lane = threadIdx.x & 63, wave = rfl(threadIdx.x >> 6), c = lane & 15, g = lane >> 4;
  const uint32_t weights = (uint32_t)(uintptr_t)lds, tile = weights + WEIGHT_BYTES + wave * 2048;
  int head, block;
  place(head, block);
  const float bs = BF16 ? 1.0f : *w_scale, iq = 1.0f / q_scale, ik = 1.0f / k_scale;
  const int end = min(T, (block + 1) * U), pc = (lane & 3) * 16;
  const char* qh = q + head * qs1;
  char* oh = out + head * 576;
  // Two tiles are in flight: a tile's rows and positions are read while the tile before it is computed, its cos / sin rows
  // when that one is done.  Rows past the end are second copies of the last row, stored to the same place.
  struct Rows { i32x4 x[4], pl, ph; long p; } in, next;
  struct Rot { i32x4 c, s; } rot = {}, rot_next = {};
  auto load_rows = [&](Rows& i, int m) {
    const char* pr = qh + (long)min(m + (lane >> 2), T - 1) * qs0 + 256 + pc;
    i.p = IDENTITY ? 0 : pos[min(m + (lane >> 2), T - 1)];
#pragma unroll
    for (int e = 0; e < 4; e++)  // BF16: x[e] = the operand of K step e, row m + c (else rows m + 4 g + e, quantized below)
      i.x[e] = BF16 ? get(qh + (long)min(m + c, T - 1) * qs0 + e * 64 + g * 16) : get(qh + (long)min(m + 4 * g + e, T - 1) * qs0 + c * 16);
    i.pl = get(pr);
    i.ph = get(pr + 64);
  };
  auto load_rot = [&](Rot& o, long p) {
    if (IDENTITY) return;
    p = p < 0 ? 0 : p >= max_pos ? max_pos - 1 : p;
    o.c = get(cs + p * cs0 + pc);
    o.s = get(sn + p * cs0 + pc);
  };
  const int first = block * U + wave * 16;
  if (first < end) load_rows(next, first);
#if BF16
  load_weights_bf16<16, 128>(wk + (long)head * WEIGHT_BYTES, weights, lane, wave);
#else
  load_weights<16>(wk + (long)head * WEIGHT_BYTES, weights, lane, wave);
#endif
  if (first >= end) return;
  load_rot(rot_next, next.p);
  for (int m0 = first; m0 < end; m0 += NW * 16) {
    in = next;
    rot = rot_next;
    const bool more = m0 + NW * 16 < end;
    if (more) load_rows(next, m0 + NW * 16);
    fence();
    const int row = min(m0 + (lane >> 2), T - 1);
#if !BF16
    float as[4];
#pragma unroll
    for (int e = 0; e < 4; e++)
      *(lds_i32x2*)(tile + (c >> 1 & 1) * 1024 + ((c >> 2) * 16 + 4 * g + e) * 16 + (c & 1) * 8) = quantize_group(in.x[e], as[e]);
    fence();
#endif
    const i32x4 roped = rope(in.pl, in.ph, rot.c, rot.s, iq, lane);
    fence();
#if !BF16
    const i32x8 t = operand(tile, lane);
#endif
#pragma unroll
    for (int H = 0; H < 2; H++) {
      i32x4 v[4];
#pragma unroll
      for (int j = 0; j < 16; j += 4) {
        f32x2 f[4][2];
#pragma unroll
        for (int i = 0; i < 4; i++) {
#if BF16
          f32x4 a = {0, 0, 0, 0};
#pragma unroll
          for (int ks = 0; ks < 4; ks++) a = mfma_bf16(in.x[ks], weights + (ks * 32 + H * 16 + j + i) * 1024, lane, a);
          f[i][0] = unpack(pack_bf16(a.xy)) * iq;
          f[i][1] = unpack(pack_bf16(a.zw)) * iq;
#else
          const f32x4 a = mfma(t, operand(weights + (H * 16 + j + i) * 2048, lane));
          f[i][0] = unpack(pack_bf16(a.xy * (f32x2){as[0], as[1]} * bs)) * iq;
          f[i][1] = unpack(pack_bf16(a.zw * (f32x2){as[2], as[3]} * bs)) * iq;
#endif
        }
#pragma unroll
        for (int e = 0; e < 4; e++) v[e][j >> 2] = pack_fp8(sat(f[0][e >> 1][e & 1]), sat(f[1][e >> 1][e & 1]), sat(f[2][e >> 1][e & 1]), sat(f[3][e >> 1][e & 1]));
        fence();
      }
#pragma unroll
      for (int e = 0; e < 4; e++) *(i32x4*)(oh + (long)min(m0 + 4 * g + e, T - 1) * os0 + 256 * H + c * 16) = v[e];
      fence();
    }
    *(i32x4*)(oh + row * os0 + 512 + rope_offset(lane)) = roped;
    if (more) load_rot(rot_next, next.p);
    if ((m0 >> 4) % HEADS == head) {  // these 16 rows' KV cache entries: one head writes them, a different one each tile
      const char* kr = kp + row * kps + pc;
      const i32x4 kl = get(kr), kh = get(kr + 64);
#pragma unroll
      for (int h = 0; h < 16; h += 8) {
        i32x4 y[8];
#pragma unroll
        for (int i = 0; i < 8; i++) y[i] = get(kc + (long)min(m0 + h + i, T - 1) * kcs + lane * 16);
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const long sl = slot[min(m0 + h + i, T - 1)];
          const f32x2 a = unpack(y[i].x) * ik, b = unpack(y[i].y) * ik, d = unpack(y[i].z) * ik, e = unpack(y[i].w) * ik;
          const i32x2 o = {pack_fp8(sat(a.x), sat(a.y), sat(b.x), sat(b.y)), pack_fp8(sat(d.x), sat(d.y), sat(e.x), sat(e.y))};
          if (sl >= 0) *(i32x2*)(kv + sl * 576 + lane * 8) = o;
        }
      }
      const long sl = slot[row];
      const i32x4 o = rope(kl, kh, rot.c, rot.s, ik, lane);
      if (sl >= 0) *(i32x4*)(kv + sl * 576 + 512 + rope_offset(lane)) = o;
    }
  }
}
#else
extern "C" __global__ void __launch_bounds__(NW * 64) __attribute__((amdgpu_num_vgpr(VGPR)))
mla_v(const char* __restrict__ x, long xs0, long xs1, const char* __restrict__ wv, char* __restrict__ out, long os0, long os1,
      const float* __restrict__ w_scale, int T, int U
#if PREQ
      , const float* __restrict__ xsc, long ss0, const char* __restrict__ gate, long gs0, long gs1
#elif GATE
      , const char* __restrict__ gate, long gs0, long gs1
#endif
      ) {
  const int lane = threadIdx.x & 63, wave = rfl(threadIdx.x >> 6), c = lane & 15, g = lane >> 4;
  const uint32_t weights = (uint32_t)(uintptr_t)lds, tile = weights + WEIGHT_BYTES + wave * KGROUPS * 2048;
  int head, block;
  place(head, block);
#if BF16
  const int end = min(T, (block + 1) * U);
  // A operands straight from x, K step ks: row m + c, K 32 ks + 8 g .. + 7; the next tile's are read while one is computed
  const char* xh = x + head * xs1;
  i32x4 nx[16];
  auto load_x = [&](int m) {
#pragma unroll
    for (int ks = 0; ks < 16; ks++) nx[ks] = get(xh + (long)min(m + c, T - 1) * xs0 + ks * 64 + g * 16);
  };
  if (block * U + wave * 16 < end) load_x(block * U + wave * 16);
  load_weights_bf16<8, 512>(wv + (long)head * WEIGHT_BYTES, weights, lane, wave);
  for (int m0 = block * U + wave * 16; m0 < end; m0 += NW * 16) {
    i32x4 cx[16];
#pragma unroll
    for (int ks = 0; ks < 16; ks++) cx[ks] = nx[ks];
    if (m0 + NW * 16 < end) load_x(m0 + NW * 16);
#if GATE
    i32x4 gv[4];
#pragma unroll
    for (int e = 0; e < 4; e++) gv[e] = get(gate + (long)min(m0 + 4 * g + e, T - 1) * gs0 + head * gs1 + c * 16);
#endif
    fence();
    f32x4 a[8];
#pragma unroll
    for (int f = 0; f < 8; f++) a[f] = (f32x4){0, 0, 0, 0};
#pragma unroll
    for (int ks = 0; ks < 16; ks++) {
#pragma unroll
      for (int f = 0; f < 8; f++) a[f] = mfma_bf16(cx[ks], weights + (ks * 8 + f) * 1024, lane, a[f]);
      if (ks & 1) fence();
    }
    i32x4 v[4];
#pragma unroll
    for (int f = 0; f < 8; f += 2)
#pragma unroll
      for (int e = 0; e < 4; e++) v[e][f >> 1] = pack_bf16((f32x2){a[f][e], a[f + 1][e]});
#if GATE  // as PREQ's below
#pragma unroll
    for (int e = 0; e < 4; e++) {
#pragma unroll
      for (int w = 0; w < 4; w++) {
        const f32x2 yv = unpack(v[e][w]), gf = unpack(gv[e][w]);
        f32x2 r;
        r.x = yv.x * (1.0f / (1.0f + __builtin_exp2f(-(gf.x * 1.44269504089f))));
        r.y = yv.y * (1.0f / (1.0f + __builtin_exp2f(-(gf.y * 1.44269504089f))));
        v[e][w] = pack_bf16(r);
      }
    }
#endif
#pragma unroll
    for (int e = 0; e < 4; e++) *(i32x4*)(out + (long)min(m0 + 4 * g + e, T - 1) * os0 + head * os1 + c * 16) = v[e];
    fence();
  }
#else
  const float bs = *w_scale;
  load_weights<8>(wv + (long)head * WEIGHT_BYTES, weights, lane, wave);
  const int end = min(T, (block + 1) * U);
#if PREQ
  // x is fp8 already, with its per-128 group scales (sparse MLA's FP8 output): the bytes and scales quantize_group would give.
  // Two tiles in flight: the next tile's x, scales and gate are read while this one is computed.
  struct Tile { i32x2 y[4][4]; float s[4][4]; i32x4 gv[4]; } next;
  auto load_tile = [&](Tile& n, int m) {
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const long r = min(m + 4 * g + e, T - 1);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        n.y[k][e] = *(const i32x2*)(x + head * xs1 + r * xs0 + k * 128 + c * 8);
        n.s[k][e] = xsc[r * ss0 + head * 4 + k];
      }
      n.gv[e] = get(gate + r * gs0 + head * gs1 + c * 16);
    }
  };
  if (block * U + wave * 16 < end) load_tile(next, block * U + wave * 16);
#endif
  for (int m0 = block * U + wave * 16; m0 < end; m0 += NW * 16) {
    const char* xh = x + head * xs1;
    float as[4][4];
#if PREQ
    const Tile cur = next;
    if (m0 + NW * 16 < end) load_tile(next, m0 + NW * 16);
    fence();
#pragma unroll
    for (int k = 0; k < 4; k++)
#pragma unroll
      for (int e = 0; e < 4; e++) as[k][e] = cur.s[k][e];
    const auto& y = cur.y;
#pragma unroll
    for (int k = 0; k < 4; k++) {
#pragma unroll
      for (int e = 0; e < 4; e++)
        *(lds_i32x2*)(tile + k * 2048 + (c >> 1 & 1) * 1024 + ((c >> 2) * 16 + 4 * g + e) * 16 + (c & 1) * 8) = y[k][e];
      fence();
    }
#else
    i32x4 y[4][4];
#pragma unroll
    for (int e = 0; e < 4; e++)
#pragma unroll
      for (int k = 0; k < 4; k++) y[k][e] = get(xh + (long)min(m0 + 4 * g + e, T - 1) * xs0 + k * 256 + c * 16);
#pragma unroll
    for (int k = 0; k < 4; k++) {
#pragma unroll
      for (int e = 0; e < 4; e++)
        *(lds_i32x2*)(tile + k * 2048 + (c >> 1 & 1) * 1024 + ((c >> 2) * 16 + 4 * g + e) * 16 + (c & 1) * 8) = quantize_group(y[k][e], as[k][e]);
      fence();
    }
#endif
    f32x4 a[8];
#pragma unroll
    for (int f = 0; f < 8; f++) a[f] = (f32x4){0, 0, 0, 0};
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const i32x8 t = operand(tile + k * 2048, lane);
      const f32x4 s = {as[k][0], as[k][1], as[k][2], as[k][3]};
#pragma unroll
      for (int f = 0; f < 8; f++) {
        const f32x4 d = mfma(t, operand(weights + (k * 8 + f) * 2048, lane));
        a[f].xy = __builtin_elementwise_fma(d.xy, s.xy, a[f].xy);
        a[f].zw = __builtin_elementwise_fma(d.zw, s.zw, a[f].zw);
        if (f & 1) fence();
      }
    }
    i32x4 v[4];
#pragma unroll
    for (int f = 0; f < 8; f += 2)
#pragma unroll
      for (int e = 0; e < 4; e++) v[e][f >> 1] = pack_bf16((f32x2){a[f][e], a[f + 1][e]} * bs);
#if PREQ  // the DSA output gate: bf16(bf16 V-up * sigmoid(gate)), the arithmetic of aiter's fused_sigmoid_mul
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const i32x4 gv = cur.gv[e];
#pragma unroll
      for (int w = 0; w < 4; w++) {
        const f32x2 yv = unpack(v[e][w]), gf = unpack(gv[w]);
        f32x2 r;
        r.x = yv.x * (1.0f / (1.0f + __builtin_exp2f(-(gf.x * 1.44269504089f))));
        r.y = yv.y * (1.0f / (1.0f + __builtin_exp2f(-(gf.y * 1.44269504089f))));
        v[e][w] = pack_bf16(r);
      }
    }
#endif
#pragma unroll
    for (int e = 0; e < 4; e++) *(i32x4*)(out + (long)min(m0 + 4 * g + e, T - 1) * os0 + head * os1 + c * 16) = v[e];
    fence();
  }
#endif
}
#endif
