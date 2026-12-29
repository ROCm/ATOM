// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// Kimi-K3 attention residual for decode rows (and prefill rows with ATOM_KIMI_K3_ATTN_RES_HIP_PREFILL) on gfx950: the BF16, unquantized case of model_ops/kimi_k3/attention_residual.py.
//   v_i = bank[t, i] (i < banks), v_banks = prefix + add1 + add2;  s_i = <v_i, sw> / sqrt(mean(v_i^2) + eps);  y = sum_i softmax(s)_i v_i
//   y[t] <- BF16(y / sqrt(mean(y^2) + out_eps) * ow),  and the summed prefix to `pref` (the running prefix, or the bank slot of a closed block)
//
// One workgroup (a CU) a row; a lane owns 8 columns of each KB its wave loads.  What matters is the shape of a load: the 64 lanes of one instruction read one contiguous KB
// (16 bytes a lane).  A lane that owns 64 or more neighbouring bytes, as in the Triton kernel, spreads an instruction over 4 KB and the L1 then serves
// about a quarter of its rate: 0.75 us a bank.  Every load is issued before the first use; the 2 (banks + 1) sums are reduced once and the row is combined
// once from registers.  The layout of the sums is fixed: a row's result does not depend on how many rows there are.
#include <hip/hip_runtime.h>

#include <utility>
#define D_ __device__ __forceinline__
typedef float v2f __attribute__((ext_vector_type(2)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef __bf16 v2b __attribute__((ext_vector_type(2)));
#ifndef WAVES
#define WAVES 7
#endif
constexpr int CHUNKS = H / 512;  // of 512 columns = 1 KB = one load of a wave; chunk (wave * Q + q)
constexpr int Q = (CHUNKS + WAVES - 1) / WAVES, P = Q * 4;  // 16-byte loads and column pairs a lane
static_assert(H % 512 == 0 && CHUNKS <= WAVES * Q && CHUNKS > (WAVES - 1) * Q && NB >= 1 && NB <= 8, "shape");
constexpr int LAST = CHUNKS - (WAVES - 1) * Q;  // chunks of the last wave: its loads past them repeat chunk 0 and count for nothing
static __shared__ float sums[WAVES][2 * (NB + 1) + 2] __attribute__((aligned(16)));

template <int I, int E, class F> D_ void sfor(F&& f) {
  if constexpr (I < E) { f(std::integral_constant<int, I>{}); sfor<I + 1, E>(f); }
}
struct Row { v4i q[Q]; };  // COLS BF16 values
D_ v2f pair(const Row& r, int p) {  // columns 2p and 2p + 1 as fp32: a BF16 is the upper half of its fp32
  int d = r.q[p / 4][p % 4]; v2f v; v.x = __builtin_bit_cast(float, d << 16); v.y = __builtin_bit_cast(float, d & (int)0xffff0000); return v;
}
D_ float dpp(float x, std::integral_constant<int, 0xB1>) { return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x), 0xB1, 15, 15, true)); }
D_ float dpp(float x, std::integral_constant<int, 0x4E>) { return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x), 0x4E, 15, 15, true)); }
D_ float dpp(float x, std::integral_constant<int, 0x141>) { return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x), 0x141, 15, 15, true)); }
D_ float dpp(float x, std::integral_constant<int, 0x140>) { return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x), 0x140, 15, 15, true)); }
D_ float lane_of(float x, int l) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), l)); }
D_ float first(float x) { return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, x))); }
D_ float wave_sum(float x) {  // over the 64 lanes (all live)
  x += dpp(x, std::integral_constant<int, 0xB1>{}); x += dpp(x, std::integral_constant<int, 0x4E>{});    // pairs, quads
  x += dpp(x, std::integral_constant<int, 0x141>{}); x += dpp(x, std::integral_constant<int, 0x140>{});  // half rows, rows of 16
  return (lane_of(x, 0) + lane_of(x, 16)) + (lane_of(x, 32) + lane_of(x, 48));
}
D_ void bar() { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); }

// The declared size is what gives a wave its registers: for an unknown one the compiler assumes 1024 threads and stops at 128 VGPRs.
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(WAVES * 64, WAVES * 64))) void attn_res(char* y, char* pref, const char* bank, const char* ps, const char* add1, const char* add2, const float* sw, const char* ow,
                                    uint64_t bank_t, uint64_t bank_b, uint64_t pref_t, uint64_t ps_t, uint64_t add1_t, uint64_t add2_t, float eps, float out_eps) {
  const uint32_t t = blockIdx.x, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), lane = threadIdx.x & 63;
  const bool last = wv == WAVES - 1;
  auto at = [&](int q) { return ((last && q >= LAST ? 0 : wv * Q + q) * 64 + lane) * 16; };  // byte offset of this lane's piece of its q-th chunk
  auto row = [&](const char* base) { Row r; sfor<0, Q>([&](auto q) { r.q[q] = *(const v4i*)(base + at(q)); }); return r; };
  Row p0 = row(ps + t * ps_t), p1{}, p2{}, v[NB];
  if constexpr (ADDS > 0) p1 = row(add1 + t * add1_t);
  if constexpr (ADDS > 1) p2 = row(add2 + t * add2_t);
  v4f w4[2 * Q]; sfor<0, 2 * Q>([&](auto q) { w4[q] = *(const v4f*)((const char*)sw + at(q / 2) * 2 + q % 2 * 16); });
  sfor<0, NB>([&](auto i) { v[i] = row(bank + t * bank_t + i * bank_b); });
  Row o = row(ow);
  auto score = [&](int p) { v4f w = w4[p / 2]; v2f r; r.x = w[p % 2 * 2]; r.y = w[p % 2 * 2 + 1]; return r; };

  v2f x[P];  // the summed prefix, fp32
  sfor<0, P>([&](auto p) {
    x[p] = pair(p0, p);
    if constexpr (ADDS > 0) x[p] += pair(p1, p);
    if constexpr (ADDS > 1) x[p] += pair(p2, p);
  });
  auto save = [&](char* base, v2f* f) {
    v4i q[Q];
    sfor<0, P>([&](auto p) { q[p / 4][p % 4] = __builtin_bit_cast(int, __builtin_convertvector(f[p], v2b)); });
    sfor<0, Q>([&](auto k) { if (!(last && k >= LAST)) *(v4i*)(base + at(k)) = q[k]; });
  };
  if (pref) save(pref + t * pref_t, x);

  constexpr int C = NB + 1;
  // [0] over the chunks every wave has, [1] over those the last wave does not
  auto close = [&](v2f* e) { v2f r = last ? e[0] : e[0] + e[1]; return wave_sum(r.x + r.y); };
  v2f ss[C][2], sd[C][2];
  sfor<0, C>([&](auto i) {
    sfor<0, 2>([&](auto h) { ss[i][h] = sd[i][h] = (v2f)(0.f); });
    sfor<0, P>([&](auto p) { constexpr int h = p / 4 >= LAST; v2f a; if constexpr (i < NB) a = pair(v[i], p); else a = x[p]; ss[i][h] += a * a; sd[i][h] += a * score(p); });
  });
  sfor<0, C>([&](auto i) {
    float a = close(ss[i]), b = close(sd[i]);
    if (lane == 0) { sums[wv][2 * i] = a; sums[wv][2 * i + 1] = b; }
  });
  bar();
  auto total = [&](int k) { float r = sums[0][k]; sfor<1, WAVES>([&](auto j) { r += sums[j][k]; }); return r; };  // in wave order
  float share[C];
  if (lane == 0) {
    float s[C], m = -__builtin_inff(), z = 0.f;
    sfor<0, C>([&](auto i) {
      float a = total(2 * i), b = total(2 * i + 1);
      s[i] = b * __builtin_amdgcn_rsqf(a / H + eps); m = __builtin_fmaxf(m, s[i]);
    });
    sfor<0, C>([&](auto i) { share[i] = __expf(s[i] - m); z += share[i]; });
    sfor<0, C>([&](auto i) { share[i] /= z; });
  }
  sfor<0, C>([&](auto i) { share[i] = first(share[i]); });
  v2f yy[2]; yy[0] = yy[1] = (v2f)(0.f);
  sfor<0, P>([&](auto p) {
    v2f a = x[p] * share[NB];
    sfor<0, NB>([&](auto i) { a += pair(v[i], p) * share[i]; });
    x[p] = a; yy[p / 4 >= LAST] += a * a;
  });
  float n = close(yy);
  if (lane == 0) sums[wv][2 * C] = n;
  bar();
  if (lane == 0) n = __builtin_amdgcn_rsqf(total(2 * C) / H + out_eps);
  n = first(n);
  sfor<0, P>([&](auto p) { x[p] = x[p] * n * pair(o, p); });
  save(y + t * (H * 2), x);
}
