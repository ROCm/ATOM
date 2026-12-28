// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// Kimi-K3's attention residual with its banks summed once a block, for decode rows on gfx950 (res_banks.py).  A site mixes the closed banks v_i and its prefix x:
//   y = (sum_i e^s_i v_i + e^s_x x) / (sum_i e^s_i + e^s_x),   s = <v, sw> / sqrt(mean(v^2) + eps),   out = BF16(y / sqrt(mean(y^2) + out_eps) * ow)
// Only s_x and x come from the prefix.  With m = max_i s_i, a site's banks are  u = sum_i e^(s_i - m) v_i  (fp32, H values),  m  and  z = sum_i e^(s_i - m), and they are
// known as soon as the last of them is closed.
//   bank_sums (SUMS=1): u, m and z of every site that reads the NB banks, in one launch behind the close.  A workgroup makes one row for SITES sites.
//   attn_res_sums (SUMS=0): the residual of one site from them, a workgroup a row as in attn_res.hip; SELF=1: of a site with one bank, which is its own sum and is scored
//     here.  mean(y^2) comes from the sums of x^2, x u and u^2, taken with x sw in the one pass over the row; if x and u nearly cancel, from y itself.
//     A CU has few misses under way at a time, and u and the addends are not in the L2: a second workgroup a row, a multiple of 8 further on and so on the same XCD, asks
//     for the same lines (0.2 to 0.7 us less at 7 to 98 rows).
// No workgroup waits for another.  A row of u lies in the order of the lanes that make and read it: every load and store is one contiguous KB.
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
constexpr int CHUNKS = H / 512, Q = CHUNKS / WAVES, P = Q * 4;  // a wave: Q chunks of 512 columns; a lane: 8 columns = 4 pairs of each
static_assert(H % 512 == 0 && CHUNKS % WAVES == 0, "shape");

template <int I, int E, class F> D_ void sfor(F&& f) {
  if constexpr (I < E) { f(std::integral_constant<int, I>{}); sfor<I + 1, E>(f); }
}
struct Row { v4i q[Q]; };  // BF16
D_ v2f pair(const Row& r, int p) {  // columns 2p and 2p + 1 as fp32
  int d = r.q[p / 4][p % 4]; v2f v; v.x = __builtin_bit_cast(float, d << 16); v.y = __builtin_bit_cast(float, d & (int)0xffff0000); return v;
}
D_ v2f half(const v4f& w, int h) { v2f r; r.x = w[h * 2]; r.y = w[h * 2 + 1]; return r; }
template <int C> D_ float dpp(float x) { return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x), C, 15, 15, true)); }
D_ float lane_of(float x, int l) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), l)); }
D_ void bar() { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); }

// Many sums over the lanes at once: a level adds a lane's value to its partner's and lets one of the two lanes go on with another sum, so 16 sums over 16 lanes take
// 15 additions instead of 64.  Partners: lane ^ 1, ^ 2, ^ 7 and ^ 8.  A lane of a row of 16 ends with sum `slot`: its number, the low two bits flipped where bit 2 is set
// (its own inverse).  T::want(i): sum i is needed.
D_ constexpr int slot(int l) { return l & 4 ? l ^ 3 : l; }
constexpr int PARTNER[5] = {0, 0xB1, 0x4E, 0x141, 0x128};
template <class T> constexpr bool any(int k, int i) { for (int j = i << k; j < (i + 1) << k; j++) if (T::want(j)) return true; return false; }
template <class T, int K, int I> D_ float tree(const float* q, const bool* hi) {
  if constexpr (K == 0) return q[I];
  else {
    float a = tree<T, K - 1, 2 * I>(q, hi), pa = dpp<PARTNER[K]>(a);
    if constexpr (!any<T>(K - 1, 2 * I + 1)) return a + pa;
    else { float b = tree<T, K - 1, 2 * I + 1>(q, hi), pb = dpp<PARTNER[K]>(b); return (hi[K] ? b : a) + (hi[K] ? pb : pa); }
  }
}
#define HI(l) {false, ((l ^ l >> 2) & 1) != 0, ((l >> 1 ^ l >> 2) & 1) != 0, (l & 4) != 0, (l & 8) != 0}
#define KERNEL extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(WAVES * 64, WAVES * 64))) void

#if SUMS
constexpr int S = SITES;
static_assert(S <= 7 && NB >= 1 && NB <= 8, "shape");
struct Want { static constexpr bool want(int j) { return j / 8 <= S && j % 8 < NB; } };  // sum 8 s + i: <v_i, sw_s>;  8 S + i: |v_i|^2
static __shared__ float part[WAVES][64][4] __attribute__((aligned(16)));

KERNEL bank_sums(char* u, v2f* mz, const char* bank, const char* sw, uint64_t bank_t, uint64_t bank_b, uint32_t rows, uint32_t sites, float eps) {
  const uint32_t t = blockIdx.x, g = blockIdx.y * S, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), lane = threadIdx.x & 63;
  auto at = [&](int q) { return ((wv * Q + q) * 64 + lane) * 16; };
  auto site = [&](int s) { return g + s < sites ? g + s : g; };  // a last, shorter group repeats its first site and stores it once
  Row v[NB]; v4f w[S][2 * Q];
  sfor<0, NB>([&](auto i) { sfor<0, Q>([&](auto q) { v[i].q[q] = *(const v4i*)(bank + t * bank_t + i * bank_b + at(q)); }); });
  sfor<0, S>([&](auto s) { sfor<0, 2 * Q>([&](auto q) { w[s][q] = *(const v4f*)(sw + (uint64_t)site(s) * (H * 4) + at(q / 2) * 2 + q % 2 * 16); }); });
  v2f d[S + 1][NB]; sfor<0, S + 1>([&](auto s) { sfor<0, NB>([&](auto i) { d[s][i] = (v2f)(0.f); }); });
  sfor<0, P>([&](auto p) { sfor<0, NB>([&](auto i) {
    v2f a = pair(v[i], p); d[S][i] += a * a;
    sfor<0, S>([&](auto s) { d[s][i] += a * half(w[s][p / 2], p % 2); });
  }); });
  float q[64]; sfor<0, 64>([&](auto j) { if constexpr (Want::want(j)) q[j] = d[j / 8][j % 8].x + d[j / 8][j % 8].y; else q[j] = 0.f; });
  const int l = lane & 15; const bool hi[5] = HI(l);
  v4f r = (v4f)(0.f); sfor<0, 4>([&](auto k) { if constexpr (any<Want>(4, k)) r[(int)k] = tree<Want, 4, k>(q, hi); });
  *(v4f*)part[wv][lane] = r;
  bar();
  // Lane `lane` has site lane / 16 * 2 + slot / 8 and bank slot % 8: its score, and over the 8 lanes of the site the softmax up to the common factor e^m.
  auto total = [&](int l, int k) { float r = part[0][l][k]; sfor<1, WAVES * 4>([&](auto j) { r += part[j / 4][j % 4 * 16 + l][k]; }); return r; };
  const int me = slot(l), i = me & 7;
  float s = total(l, lane >> 4) * __builtin_amdgcn_rsqf(total(slot(S % 2 * 8 + i), S / 2) / H + eps);
  if (i >= NB) s = -__builtin_inff();
  float m = s; m = __builtin_fmaxf(m, dpp<0xB1>(m)); m = __builtin_fmaxf(m, dpp<0x4E>(m)); m = __builtin_fmaxf(m, dpp<0x141>(m));
  const float e = i < NB ? __expf(s - m) : 0.f;
  float z = e; z += dpp<0xB1>(z); z += dpp<0x4E>(z); z += dpp<0x141>(z);
  float c[S][NB]; sfor<0, S>([&](auto s) { sfor<0, NB>([&](auto i) { c[s][i] = lane_of(e, s / 2 * 16 + slot(s % 2 * 8 + i)); }); });
  const uint32_t mine = lane / 16 * 2 + me / 8;
  if (wv == 0 && i == 0 && mine < S && g + mine < sites) { v2f o; o.x = m; o.y = z; mz[(g + mine) * rows + t] = o; }
  sfor<0, 2 * Q>([&](auto j) {
    v2f a[2][NB]; sfor<0, NB>([&](auto i) { a[0][i] = pair(v[i], j * 2); a[1][i] = pair(v[i], j * 2 + 1); });
    sfor<0, S>([&](auto s) {
      v2f x = a[0][0] * c[s][0], y = a[1][0] * c[s][0]; sfor<1, NB>([&](auto i) { x += a[0][i] * c[s][i]; y += a[1][i] * c[s][i]; });
      v4f o; o.x = x.x; o.y = x.y; o.z = y.x; o.w = y.y;
      // Non-temporal: 24 sites of 63 rows are 43 MB, more than the L2s hold.
      if (g + s < sites) __builtin_nontemporal_store(o, (v4f*)(u + ((uint64_t)t * sites + g + s) * (H * 4) + (wv * 2 * Q + j) * 1024 + lane * 16));
    });
  });
}
#else
constexpr int R = 1 + SELF;  // registers the sums take: xx, x sw, x u, u u | u sw
struct Four { static constexpr bool want(int j) { return j < 4; } };
struct One { static constexpr bool want(int j) { return j < 1; } };
static __shared__ float part[R][WAVES][16];

// A dword of each line of u and the addends of row r: 448 lines, the most 7 waves ask for in one load.
D_ void ask(uint32_t r, const char* u, uint64_t u_t, const char* add1, uint64_t add1_t, const char* add2, uint64_t add2_t) {
  constexpr uint32_t U = SELF ? H * 2 : H * 4, A = H * 2;
  uint32_t l = threadIdx.x * 128; const char* at = nullptr;
  if (l < U) at = u + r * u_t + l;
  else if ((l -= U) < ADDS * A) at = l < A ? (ADDS > 1 ? add2 + r * add2_t : add1 + r * add1_t) + l : add1 + r * add1_t + l - A;
  int got = 0; if (at) got = *(const int*)at;
  asm volatile("" : : "v"(got));  // the load stays, and ends before the wave does
}

// u: the site's sum of row 0, u_t: from a row to the next; SELF: the only bank, BF16
KERNEL attn_res_sums(char* y, char* pref, const char* u, const v2f* mz, const char* ps, const char* add1, const char* add2, const char* sw, const char* ow,
                     uint64_t u_t, uint64_t pref_t, uint64_t ps_t, uint64_t add1_t, uint64_t add2_t, float eps, float out_eps, uint32_t rows) {
  // All arguments are read ahead of the branch: behind it the residual would wait for a second read of them, 0.27 us.
  asm volatile("" : : "s"(y), "s"(pref), "s"(u), "s"(mz), "s"(ps), "s"(add1), "s"(add2), "s"(sw), "s"(ow), "s"(u_t), "s"(pref_t), "s"(ps_t), "s"(add1_t), "s"(add2_t), "s"(eps), "s"(out_eps));
  if (__builtin_expect(blockIdx.x >= rows, 0)) {
    const uint32_t r = blockIdx.x - (rows + 7 & ~7u);
    if (r < rows) ask(r, u, u_t, add1, add1_t, add2, add2_t);  // rows .. the next multiple of 8: nothing to do
    return;
  }
  const uint32_t t = blockIdx.x, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), lane = threadIdx.x & 63;
  auto at = [&](int q) { return ((wv * Q + q) * 64 + lane) * 16; };
  auto row = [&](const char* base) { Row r; sfor<0, Q>([&](auto q) { r.q[q] = *(const v4i*)(base + at(q)); }); return r; };
  Row p0 = row(ps + t * ps_t), p1{}, p2{}, v{};
  if constexpr (ADDS > 0) p1 = row(add1 + t * add1_t);
  if constexpr (ADDS > 1) p2 = row(add2 + t * add2_t);
  v4f w[2 * Q], b[2 * Q];
  if constexpr (SELF) v = row(u + t * u_t);
  else sfor<0, 2 * Q>([&](auto q) { b[q] = *(const v4f*)(u + t * u_t + (wv * 2 * Q + q) * 1024 + lane * 16); });
  sfor<0, 2 * Q>([&](auto q) { w[q] = *(const v4f*)(sw + at(q / 2) * 2 + q % 2 * 16); });
  Row o = row(ow);
  auto banks = [&](int p) { if constexpr (SELF) return pair(v, p); else return half(b[p / 2], p % 2); };
  v2f x[P], d[4 + SELF]; sfor<0, 4 + SELF>([&](auto k) { d[k] = (v2f)(0.f); });
  sfor<0, P>([&](auto p) {
    x[p] = pair(p0, p);
    if constexpr (ADDS > 0) x[p] += pair(p1, p);
    if constexpr (ADDS > 1) x[p] += pair(p2, p);
    v2f a = banks(p), s = half(w[p / 2], p % 2); d[0] += x[p] * x[p]; d[1] += x[p] * s; d[2] += x[p] * a; d[3] += a * a;
    if constexpr (SELF) d[4] += a * s;
  });
  auto save = [&](char* base, v2f* f) {
    v4i q[Q]; sfor<0, P>([&](auto p) { q[p / 4][p % 4] = __builtin_bit_cast(int, __builtin_convertvector(f[p], v2b)); });
    sfor<0, Q>([&](auto k) { *(v4i*)(base + at(k)) = q[k]; });
  };
  if (pref) save(pref + t * pref_t, x);
  float q[8] = {}; sfor<0, 4 + SELF>([&](auto k) { q[k] = d[k].x + d[k].y; });
  const int l = lane & 15; const bool hi[5] = HI(l);
  auto across = [&](float r) { r += dpp<0x141>(r); return r + dpp<0x128>(r); };  // a row of 16 lanes: sum k in the lanes of slot 4 j + k
  // The four rows' partial sums and the waves' go through the LDS; then lane k has sum k.
  auto meet = [&](float* r, auto n) {
    sfor<0, n>([&](auto k) { if (l < 4) part[k][wv][lane / 16 * 4 + l] = r[k]; });
    bar();
    sfor<0, n>([&](auto k) {
      float a = part[k][0][l]; sfor<1, WAVES>([&](auto j) { a += part[k][j][l]; });
      a += dpp<0x124>(a); r[k] = a + dpp<0x128>(a);
    });
  };
  float r[R]; r[0] = across(tree<Four, 2, 0>(q, hi)); if constexpr (SELF) r[1] = across(tree<One, 2, 0>(q + 4, hi));
  meet(r, std::integral_constant<int, R>{});
  const float xx = lane_of(r[0], 0), xs = lane_of(r[0], 1), xu = lane_of(r[0], 2), uu = lane_of(r[0], 3);
  v2f bank; if constexpr (SELF) { bank.x = lane_of(r[1], 0) * __builtin_amdgcn_rsqf(uu / H + eps); bank.y = 1.f; } else bank = mz[t];  // m, z
  const float s = xs * __builtin_amdgcn_rsqf(xx / H + eps), m = __builtin_fmaxf(s, bank.x), cx = __expf(s - m), cb = __expf(bank.x - m), z = cx + cb * bank.y, kx = cx / z, kb = cb / z;
  const float squares = kx * kx * xx + kb * kb * uu; float yy = squares + 2.f * kx * kb * xu;
  if (__builtin_expect(lane_of(yy, 0) < lane_of(squares, 0) * 0x1p-8f, 0)) {  // x and u cancel: the square sum of what is left
    v2f e = (v2f)(0.f); sfor<0, P>([&](auto p) { v2f a = x[p] * kx + banks(p) * kb; e += a * a; });
    float q[8] = {e.x + e.y}, r[1]; r[0] = across(tree<One, 2, 0>(q, hi)); bar(); meet(r, std::integral_constant<int, 1>{}); yy = lane_of(r[0], 0);
  }
  const float n = __builtin_amdgcn_rsqf(yy / H + out_eps), fx = lane_of(kx * n, 0), fb = lane_of(kb * n, 0);
  sfor<0, P>([&](auto p) { x[p] = (x[p] * fx + banks(p) * fb) * pair(o, p); });
  save(y + t * (H * 2), x);
}
#endif
