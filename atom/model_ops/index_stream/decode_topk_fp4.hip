// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// The K = 2,048 best keys of every row of a decode step on gfx950, for an index in MXFP4: a few requests of NR rows each, every row over all keys of its request, which are read where they lie:
// groups of 64 keys in the "mfma" layout, behind a block table a request.
//   logit[r, j] = sum_h w[r, h] relu(x_h),  x_h = q[r, h] . key[j],  32 heads of 128 dims
// As prefill_topk_fp4.hip does, the scan compares 2 logit = sum_h w |x_h| + Q . key with Q = sum_h w q, held in four vectors of E2M3: one instruction a value instead of two.
// Three launches, and nothing of a step is known on the host: the requests' lengths are in `end`, so that a recorded step follows them.
//   index_decode4_sample  scores a sample of every request's keys, makes the vectors of Q and cuts the scan into 256 runs. A wave each, no more than the SIMDs there are for a usual step.
//   index_decode4_scan    a workgroup a CU, 8 waves with all rows of a request in registers. A run finds its rows' thresholds in the sample, scores its keys and lists those that reach them.
//   index_decode4_choose  a workgroup a row: exactly K of what its runs listed, and their cache slots.
// No key below the threshold can be among the K best if K keys reach it. Where fewer do, or more than the lists hold, the last launch scores the row's keys again, on one CU: exact however bad the
// threshold, but 0.5 to 2 ms for a long context. Thousands of equal keys, which a text that repeats itself has, are no reason for it: decode_threshold.h. The ids are an exact top K of the sums, whose
// rounding is within 2e-6 of the row's largest logit unless sum_h |w x_h| is many times that logit: where nearly all products of a row cancel, the error follows the terms.
#define SGPR_GAP "s_nop 4\n\t"
#include "fp4.h"
#include "decode_threshold.h"
#include "topk_select.h"
#ifndef NR
#define NR 7          // rows of a request, 1 .. 8
#endif
#ifndef PARTS
#define PARTS 64      // waves that share a request's sample
#endif
#ifndef NS
#define NS 2          // groups of keys in a wave's registers: the one computed and those on their way
#endif
#ifndef HOLD
#define HOLD 384      // entries of a buffer in LDS: of one wave and a pair of rows
#endif
#ifndef DIRECT
#define DIRECT 3072   // entries of a run's own list for a row
#endif
#ifndef LIST_COST
#define LIST_COST 64  // groups of keys that take as long as what a request's rows list
#endif
#ifdef TURNS          // for tests: launch 3 leaves how often it parted the bin of a row's K-th best in the first place of the row's sample
#define TOLD(N) if (threadIdx.x == 0) a.sample[row * SLOTS] = N;
#else
#define TOLD(N)
#endif
constexpr int NP = NR / 2, ODD = NR & 1, PAIRS = NP + ODD, ITEMS = NR + 1, DV = 4;
constexpr uint32_t RUNS = 256, WAVES = 8, SLOTS = PARTS * 32;
typedef float v2f __attribute__((ext_vector_type(2)));
typedef float v32f __attribute__((ext_vector_type(32)));
struct Run { uint32_t b, nth, runs, keys, whole, rest, none[2]; };  // of a workgroup of the scan: the nth of the runs of request b, which has `keys` keys; a wave of these runs gets `whole` groups, the first `rest` one more
struct Share { uint32_t first, runs, keys, zero; };                 // of a request: its runs
struct Step {
  const char *q, *qs; const uint16_t* w;  // the rows: MXFP4 [B NR, 32, 64], scales [B NR, 2, 32, 2], head weights BF16 [B NR, 32]
  const char *kv, *ks;                    // the keys: [groups, 4, 64, 16], scales [groups, 2, 32, 4]
  const int *table, *end;                 // [B, width] blocks of 2^shift groups; [B NR] keys a row sees
  char* lin; uint8_t* lins;               // Q: [B NR, DV, 4, 24], scales [B NR, DV, 4]
  int* sample; v2f* thr;                  // [B NR, SLOTS] orders of sums; [B NR]: a row's lower threshold and the best of its sample
  Run* run; Share* share;                 // [RUNS]; [B]
  Entry* lists; uint32_t* counts;         // [RUNS, 8, DIRECT]; [RUNS, 8]
  int* ids;                               // [B NR, stride]
  const int *slots, *slots_first, *row_request, *row_place; int* slots_out;  // null, or what gives the cache slots of the ids too: see Slots
  uint32_t B, width, shift, groups, K, stride;
};
template <int I, int E, class F> D_ bool sany(F&& f) { if constexpr (I < E) { if (f(ic<I>{})) return true; return sany<I + 1, E>(f); } else return false; }  // f(I) .. f(E - 1), up to the first that says true
D_ uint32_t lane_of(uint32_t v, uint32_t l) { return __builtin_amdgcn_readlane(v, l); }
D_ uint32_t up_to(uint32_t v, uint32_t lane) {  // the sum over the lanes 0 .. lane
  sfor<0, 4>([&](auto i) { v += __builtin_amdgcn_update_dpp(0u, v, 0x110 | 1 << i, 0xf, 0xf, 0); });
  const uint32_t a = lane_of(v, 15), b = a + lane_of(v, 31), c = b + lane_of(v, 47); return v + (lane < 16 ? 0 : lane < 32 ? a : lane < 48 ? b : c);
}
template <class T> D_ T sget(const T* p) { return *(const __attribute__((address_space(4))) T*)(uint64_t)p; }  // a scalar load of what no kernel writes while this one runs
constexpr int LEAST = -2147483647 - 1;
D_ int most(int v) {  // the largest of the lanes' numbers
  sfor<0, 4>([&](auto i) { v = max(v, (int)__builtin_amdgcn_update_dpp((uint32_t)LEAST, (uint32_t)v, 0x110 | 1 << i, 0xf, 0xf, 0)); });
  return max(max((int)lane_of(v, 15), (int)lane_of(v, 31)), max((int)lane_of(v, 47), (int)lane_of(v, 63)));
}
D_ int order_of_sum(float v) { const int b = __builtin_bit_cast(int, v); return b ^ (b >> 31 & 0x7fffffff); }  // as an integer that compares as the sum does, and back
D_ float sum_of(int o) { return __builtin_bit_cast(float, o ^ (o >> 31 & 0x7fffffff)); }
constexpr int XDL8 = 12;  // wait states from the issue of an MFMA of 8 passes to its results (CDNA 4 ISA, table 38)
// acc = a b or acc += a b. A in E2M1 (v4i) or E2M3 (v6i), B in E2M1, a scale for each 32 dims: bytes SA and SB of the registers sa and sb.
template <bool MORE, int SA, int SB, class A> D_ void mfma(v16f& acc, A a, v4i b, int sa, int sb) {
#define MFMA4(C) "v_mfma_scale_f32_32x32x64_f8f6f4 %0, %1, %2, " C ", %3, %4 op_sel:[%5,%6,0] op_sel_hi:[%7,%8,0] cbsz:%9 blgp:4"
#define MFMA4_IN "v"(a), "v"(b), "v"(sa), "v"(sb), "i"(SA & 1), "i"(SB & 1), "i"(SA >> 1), "i"(SB >> 1), "i"(sizeof(A) > 16 ? 2 : 4)
  if constexpr (MORE) asm volatile(MFMA4("%0") : "+&v"(acc) : MFMA4_IN); else asm volatile(MFMA4("0") : "=&v"(acc) : MFMA4_IN);
}
D_ void swap_add(float& x, float& y) { asm volatile("s_nop 1\n\tv_permlane32_swap_b32 %0, %1\n\ts_nop 0\n\tv_add_f32_e32 %0, %0, %1" : "+&v"(x), "+&v"(y)); }  // lanes 0-31 leave with x's halves added, lanes 32-63 with y's
D_ float bf16(uint32_t w) { return __builtin_bit_cast(float, w << 16); }

// ------------------------------------------------------------------------------------------------------------------------------ launch 1
// c += w[i] relu(x[i]) over an item's 16 values, lane i of every 16 holding w[i]
#define RELU(I, X) "v_max_f32_e32 %[t], 0, %" X "\n\tv_fmac_f32_dpp %[c], %[w], %[t] row_newbcast:" I " row_mask:0xf bank_mask:0xf\n\t"
D_ float fold_relu(float w, const v16f& x) {
  float c, t;
  asm volatile("v_mov_b32_e32 %[c], 0\n\t" RELU("0", "3") RELU("1", "4") RELU("2", "5") RELU("3", "6") RELU("4", "7") RELU("5", "8") RELU("6", "9") RELU("7", "10") RELU("8", "11") RELU("9", "12") RELU("10", "13") RELU("11", "14") RELU("12", "15") RELU("13", "16") RELU("14", "17") RELU("15", "18")
               : [c] "=&v"(c), [t] "=&v"(t) : [w] "v"(w), "v"(x[0]), "v"(x[1]), "v"(x[2]), "v"(x[3]), "v"(x[4]), "v"(x[5]), "v"(x[6]), "v"(x[7]), "v"(x[8]), "v"(x[9]), "v"(x[10]), "v"(x[11]), "v"(x[12]), "v"(x[13]), "v"(x[14]), "v"(x[15]));
  return c;
}
// The vectors of Q for 4 rows. A lane sums 8 heads over 32 dims of one row, the four lanes beside each other all 32 heads. Each vector is the rest of the ones before, rounded to E2M3 under
// the smallest power of two that holds its largest value.
D_ void vectors(const Step& a, uint32_t first, uint32_t lane) {
  const uint32_t r = first + (lane >> 4), b = lane >> 2 & 3, hh = (lane & 3) * 8; if (first >= a.B * NR) return;
  const uint32_t row = min(r, a.B * NR - 1); v4i c[8]; uint32_t e[8]; float x[8], s[32];
#pragma unroll
  for (int i = 0; i < 8; ++i) { c[i] = *(const v4i*)(a.q + row * 2048 + (hh + i) * 64 + b * 16); e[i] = ((const uint8_t*)a.qs)[row * 128 + (b & 1) * 64 + (hh + i) * 2 + (b >> 1)]; x[i] = bf16(a.w[row * 32 + hh + i]); }
#pragma unroll
  for (int i = 0; i < 32; ++i) s[i] = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float t = __builtin_bit_cast(float, e[i] << 23) * x[i];  // the scale of the 32 dims times the head's weight: exact
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const v2f v = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4((uint32_t)c[i][k / 4] >> (k % 4) * 8 & 0xff, 1.0f, false);
      s[2 * k] = __builtin_fmaf(v.x, t, s[2 * k]); s[2 * k + 1] = __builtin_fmaf(v.y, t, s[2 * k + 1]);
    }
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) { s[i] += __builtin_amdgcn_update_dpp(0.0f, s[i], 0xb1, 0xf, 0xf, 0); }  // the lane beside
#pragma unroll
  for (int i = 0; i < 32; ++i) { s[i] += __builtin_amdgcn_update_dpp(0.0f, s[i], 0x4e, 0xf, 0xf, 0); }  // the pair beside
#pragma unroll
  for (int d = 0; d < DV; ++d) {
    float top = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) top = __builtin_fmaxf(top, __builtin_fabsf(s[i]));
    int ex; const float m = __builtin_frexpf(top * (1.0f / 7.5f), &ex); ex -= m == 0.5f; ex = top > 0 ? max(ex, -120) : 0; const float sc = __builtin_bit_cast(float, (uint32_t)(ex + 127) << 23); v16f u, v;
#pragma unroll
    for (int i = 0; i < 16; ++i) { u[i] = s[2 * i]; v[i] = s[2 * i + 1]; }  // the instruction packs its two sources alternately
    const v6i cd = to_e2m3(u, v, sc);
    const v32f back = __builtin_amdgcn_cvt_scalef32_pk32_f32_fp6(cd, sc);
#pragma unroll
    for (int i = 0; i < 32; ++i) s[i] -= back[i];
    if (hh == 0 && r < a.B * NR) {
      int* const to = (int*)(a.lin + (r * DV + d) * 96 + b * 24); *(Entry2*)to = (Entry2){cd[0], cd[1], cd[2], cd[3]}; *(v2i*)(to + 4) = (v2i){cd[4], cd[5]}; a.lins[(r * DV + d) * 4 + b] = (uint8_t)(ex + 127);
    }
  }
}
constexpr uint32_t LISTED = 12288, LISTING = LIST_COST;  // a row lists at most so many keys but once in 10^8 or so: a request gets so many runs that they fit
D_ void plan(const Step& a, uint32_t lane) {  // the scan's runs: as many for a request as make the longest run as short as 256 allow
  const uint32_t keys = lane < a.B ? (uint32_t)max(a.end[min(lane, a.B - 1) * NR + NR - 1], 0) : 0u, steps = (keys + 63) / 64, total = lane_of(up_to(steps, lane), 63), least = keys > a.K ? (min(keys, LISTED) + DIRECT - 1) / DIRECT : 0;
  const float x = (float)(steps + LISTING) - 0.5f; const uint32_t lo = max((total + RUNS - 1) / RUNS, 1u), by = lo / 32 + 1; uint32_t runs = 0, to = 0;
  for (uint32_t t = lo;; t += by) { runs = least ? max((uint32_t)__builtin_ceilf(x * (1.0f / (float)t)), least) : 0u; to = up_to(runs, lane); if (lane_of(to, 63) <= RUNS) break; }
  const uint32_t first = to - runs, waves = max(runs, 1u) * WAVES, whole = steps / waves, rest = steps - whole * waves; if (lane < a.B) *(v4i*)(a.share + lane) = (v4i){(int)first, (int)runs, (int)keys, 0};
  for (uint32_t g = lane; g < RUNS; g += 64) {
    uint32_t b_ = 0, n = 0, i = 0, ky = 0, wh = 0, re = 0; for (uint32_t b = 0; b < a.B; ++b) { const uint32_t k = g - lane_of(first, b), r = lane_of(runs, b); if (k < r) { b_ = b; n = r; i = k; ky = lane_of(keys, b); wh = lane_of(whole, b); re = lane_of(rest, b); } }
    *(v4i*)(a.run + g) = (v4i){(int)b_, (int)i, (int)n, (int)ky}; *(v2i*)((char*)(a.run + g) + 16) = (v2i){(int)wh, (int)re};
  }
}
// The sample (decode_threshold.h). Wave i of a request's PARTS scores tiles i, i + PARTS, .. of 32 of its keys against all its rows and keeps each lane's best.
extern "C" __global__ __launch_bounds__(64) void index_decode4_sample(Step a) {
  const uint32_t lane = threadIdx.x, n = lane & 31, h = lane >> 5, nv = (a.B * NR + 3) / 4; const int g_ = blockIdx.x - nv;
  if (g_ < 0) { vectors(a, blockIdx.x * 4, lane); return; }
  if (g_ == 0) { plan(a, lane); return; }
  const uint32_t b = (g_ - 1) / PARTS, i = (g_ - 1) % PARTS, r0 = b * NR; const int keys = sget(a.end + r0 + NR - 1) - NR + 1; const Sample smp = sample_of(keys); const int m = smp.m, tiles = (m + 31) / 32; if (m < smp.want) return;
  int* const to = a.sample + r0 * SLOTS + sample_slot(i * 32 + n); float best[PAIRS]; sfor<0, PAIRS>([&](auto p) { best[p] = -__builtin_inff(); });
  if ((int)i < tiles) {
    v4i q[NR][2]; int qs[NR]; float w[NR];
    sfor<0, NR>([&](auto r) {
      sfor<0, 2>([&](auto kt) { q[r][kt] = *(const v4i*)(a.q + (r0 + r) * 2048 + n * 64 + (kt * 2 + h) * 16); }); qs[r] = ((const uint16_t*)a.qs)[(r0 + r) * 64 + lane]; w[r] = bf16(a.w[(r0 + r) * 32 + (lane & 15) / 4 * 8 + h * 4 + (lane & 3)]);
    });
    constexpr int MT = 4; const uint32_t per = (1u << a.shift) - 1; uint32_t j[MT], group[MT]; v4i k[MT][2]; int sk[MT]; const int nt = min((tiles - (int)i + PARTS - 1) / PARTS, MT);
    sfor<0, MT>([&](auto t) { if (t < nt) { const uint32_t s = (i + t * PARTS) * 32 + n; j[t] = min(sampled_key(s, smp.rate), (uint32_t)keys - 1); group[t] = (uint32_t)a.table[(uint64_t)b * a.width + (j[t] >> (6 + a.shift))]; } });
    sfor<0, MT>([&](auto t) { if (t < nt) {
      const uint64_t g = group[t] << a.shift | (j[t] >> 6 & per); sfor<0, 2>([&](auto kt) { k[t][kt] = *(const v4i*)(a.kv + g * 4096 + (kt * 2 + h) * 1024 + (j[t] & 63) * 16); }); sk[t] = *(const int*)(a.ks + g * 256 + h * 128 + (j[t] & 31) * 4);
    } });
    sfor<0, MT>([&](auto t) { if (t < nt) {
      float x[NR + 1]; int s4 = sk[t] >> (j[t] >> 5 & 1) * 8; landed(s4); v4i k0 = k[t][0], k1 = k[t][1]; landed(k0); landed(k1); const bool in = (int)((i + t * PARTS) * 32 + n) < m;
      sfor<0, NR>([&](auto r) { v16f acc; v4i q0 = q[r][0], q1 = q[r][1]; int s0 = qs[r]; landed(q0); landed(q1); landed(s0); nops<2>(); mfma<false, 0, 0>(acc, q0, k0, s0, s4); mfma<true, 1, 2>(acc, q1, k1, s0, s4); nops<XDL8>(); x[r] = fold_relu(w[r], acc); });
      if constexpr (ODD) { x[NR] = x[NR - 1]; landed(x[NR]); }
      sfor<0, PAIRS>([&](auto p) { swap_add(x[2 * p], x[2 * p + 1]); if (in) best[p] = __builtin_fmaxf(best[p], x[2 * p]); });
    } });
  }
  sfor<0, PAIRS>([&](auto p) { const uint32_t r = 2 * p + h; if (r < NR) to[r * SLOTS] = order_of_sum(best[p]); });

}

// ------------------------------------------------------------------------------------------------------------------------------ launch 2
// The rows of a request in a wave's registers and a tile of 32 keys. An item is a pair of 32x32x64 MFMAs, dims 0-63 and 64-127, and leaves 16 values a lane: value i of lanes 32 g .. 32 g + 31 is
// MFMA row 8 (i / 4) + 4 g + i % 4. Item 0 is Q . key for all rows, value i being vector i % 4 of row 2 (i / 4) + g; item 1 + 2 p + s is head 16 s + i of row 2 p + g; the last row of an odd number has
// an item alone, value i being head 16 g + i, so that its sum lies in two lanes.
// Loads LLVM does not see, so that it waits for none of them: vmcnt is counted by hand.
#define GLOAD(NAME, T, OP) D_ T NAME(const void* p, uint32_t off) { T v; asm volatile(OP " %0, %1, %2" : "=&v"(v) : "v"(off), "s"(p) : "memory"); return v; }
GLOAD(gload16, v4i, "global_load_dwordx4") GLOAD(gload8, v2i, "global_load_dwordx2") GLOAD(gload4, uint32_t, "global_load_dword") GLOAD(gload2, uint32_t, "global_load_ushort")
struct Rows { v4i q[NR][2]; v6i l[2]; int qs[PAIRS], ls; float w[NR]; };
// The rows come once a workgroup: every wave loads some of the registers and leaves them in LDS for all.
struct RowsImage { v4i q[NR * 2][64], l[2][64]; v2i l_[2][64]; uint16_t qs[PAIRS][64][2]; uint32_t ls[64]; float w[NR][64]; };
static __shared__ RowsImage l_rows __attribute__((aligned(16)));
struct RowsShare { v4i q[2], l; v2i l_; uint32_t qs, w, ls; };  // a wave's: seven loads
D_ void ask_rows(RowsShare& x, const Step& a, uint32_t r0, uint32_t lane, uint32_t wv) {
  const uint32_t n = lane & 31, h = lane >> 5, g = n >> 2 & 1, i = (n >> 3) * 4 + (n & 3);  // MFMA row n: value i of lanes 32 g ..
  auto row_of = [&](uint32_t t, uint32_t half) { return r0 + (t == 2 * NP ? t : (t & ~1u) + half); }; auto head_of = [&](uint32_t t) { return (t == 2 * NP ? g : t & 1) * 16 + i; };
  sfor<0, 2>([&](auto k) { const uint32_t u = min(wv + k * 8, (uint32_t)NR * 2 - 1), t = u >> 1; x.q[k] = gload16(a.q, row_of(t, g) * 2048 + head_of(t) * 64 + ((u & 1) * 2 + h) * 16); });
  const uint32_t t = min(wv, (uint32_t)NR - 1), v = (r0 + min(i / DV * 2 + g, (uint32_t)NR - 1)) * DV + i % DV, f = v * 96 + ((wv & 1) * 2 + h) * 24;
  x.qs = gload2(a.qs, (row_of(t, g) * 64 + h * 32 + head_of(t)) * 2); x.w = gload2(a.w, (row_of(t, h) * 32 + (t == 2 * NP ? h : t & 1) * 16 + (lane & 15)) * 2); x.l = gload16(a.lin, f); x.l_ = gload8(a.lin, f + 16); x.ls = gload4(a.lins, v * 4);
}
D_ void share_rows(RowsShare& x, uint32_t lane, uint32_t wv) {  // after a wait for them
  landed(x.q[0]); landed(x.q[1]); landed(x.l); landed(x.l_); landed(x.qs); landed(x.w); landed(x.ls); const uint32_t n = lane & 31; const bool none = (n >> 3) * 2 + (n >> 2 & 1) >= NR;
  if (wv < NR * 2) l_rows.q[wv][lane] = x.q[0]; if (wv + 8 < NR * 2) l_rows.q[wv + 8][lane] = x.q[1];
  if (wv < 2) { l_rows.l[wv][lane] = none ? (v4i){0, 0, 0, 0} : x.l; l_rows.l_[wv][lane] = none ? (v2i){0, 0} : x.l_; } if (wv == 2) l_rows.ls[lane] = x.ls >> (lane >> 5) * 8;
  if (wv < NR) { l_rows.qs[wv >> 1][lane][wv & 1] = (uint16_t)x.qs; l_rows.w[wv][lane] = bf16(x.w); }
}
D_ void take_rows(Rows& b, uint32_t lane) {
  sfor<0, NR>([&](auto t) { b.q[t][0] = l_rows.q[2 * t][lane]; b.q[t][1] = l_rows.q[2 * t + 1][lane]; b.w[t] = l_rows.w[t][lane]; }); sfor<0, PAIRS>([&](auto p) { b.qs[p] = *(const LDSP int*)(uint32_t)(uintptr_t)&l_rows.qs[p][lane][0]; });
  b.ls = l_rows.ls[lane]; sfor<0, 2>([&](auto kt) { const v4i u = l_rows.l[kt][lane]; const v2i v = l_rows.l_[kt][lane]; b.l[kt] = (v6i){u.x, u.y, u.z, u.w, v.x, v.y}; });
}
D_ void rows_ready(Rows& b) { sfor<0, NR>([&](auto t) { landed(b.q[t][0]); landed(b.q[t][1]); landed(b.w[t]); }); sfor<0, PAIRS>([&](auto p) { landed(b.qs[p]); }); landed(b.ls); landed(b.l[0]); landed(b.l[1]); }
#define ABS4(I, X) "v_fmac_f32_dpp %0, %1, |%" X "| row_newbcast:" I " row_mask:0xf bank_mask:0xf\n\t"
D_ void fold_heads1(float& c, float w, const v16f& x) { asm volatile(ABS4("0", "2") ABS4("1", "3") ABS4("2", "4") ABS4("3", "5") : "+v"(c) : "v"(w), "v"(x[0]), "v"(x[1]), "v"(x[2]), "v"(x[3])); }
D_ void fold_heads2(float& c, float w, const v16f& x) {
  asm volatile(ABS4("4", "2") ABS4("5", "3") ABS4("6", "4") ABS4("7", "5") ABS4("8", "6") ABS4("9", "7") ABS4("10", "8") ABS4("11", "9") ABS4("12", "10") ABS4("13", "11") ABS4("14", "12") ABS4("15", "13")
               : "+v"(c) : "v"(w), "v"(x[4]), "v"(x[5]), "v"(x[6]), "v"(x[7]), "v"(x[8]), "v"(x[9]), "v"(x[10]), "v"(x[11]), "v"(x[12]), "v"(x[13]), "v"(x[14]), "v"(x[15]));
}
struct Sums { v16f acc[2]; float c[NP + 2]; };  // sums of the pairs; with an odd number of rows the last one's of either tile behind them
template <int J> constexpr int sum_at(int p) { return p < NP ? p : NP + J; }
template <int J> D_ void fold_linear1(Sums& s, const v16f& x) {
  float *c = s.c;
  if constexpr (PAIRS == 4) asm volatile("v_add_f32_e32 %0, %4, %5\n\tv_add_f32_e32 %1, %6, %7\n\tv_add_f32_e32 %2, %8, %9\n\tv_add_f32_e32 %3, %10, %11" : "=&v"(c[0]), "=&v"(c[1]), "=&v"(c[2]), "=&v"(c[sum_at<J>(3)])
               : "v"(x[0]), "v"(x[1]), "v"(x[4]), "v"(x[5]), "v"(x[8]), "v"(x[9]), "v"(x[12]), "v"(x[13]));
  else sfor<0, PAIRS>([&](auto p) { float t; asm volatile("v_add_f32_e32 %0, %1, %2" : "=v"(t) : "v"(x[4 * p]), "v"(x[4 * p + 1])); c[sum_at<J>(p)] = t; });
}
template <int J> D_ void fold_linear2(Sums& s, const v16f& x) {
  float *c = s.c;
  if constexpr (PAIRS == 4) asm volatile("v_add_f32_e32 %0, %0, %4\n\tv_add_f32_e32 %1, %1, %5\n\tv_add_f32_e32 %2, %2, %6\n\tv_add_f32_e32 %3, %3, %7\n\tv_add_f32_e32 %0, %0, %8\n\tv_add_f32_e32 %1, %1, %9\n\tv_add_f32_e32 %2, %2, %10\n\tv_add_f32_e32 %3, %3, %11"
               : "+v"(c[0]), "+v"(c[1]), "+v"(c[2]), "+v"(c[sum_at<J>(3)]) : "v"(x[2]), "v"(x[6]), "v"(x[10]), "v"(x[14]), "v"(x[3]), "v"(x[7]), "v"(x[11]), "v"(x[15]));
  else sfor<0, PAIRS>([&](auto p) { float t = c[sum_at<J>(p)]; asm volatile("v_add_f32_e32 %0, %0, %1\n\tv_add_f32_e32 %0, %0, %2" : "+v"(t) : "v"(x[4 * p + 2]), "v"(x[4 * p + 3])); c[sum_at<J>(p)] = t; });
}
template <int N> D_ void wait_states() { if constexpr (N > 0) nops<N>(); }
template <int I, int J> D_ void fold1(Sums& s, const Rows& b, const v16f& x) { if constexpr (I == 0) fold_linear1<J>(s, x); else fold_heads1(s.c[sum_at<J>((I - 1) / 2)], b.w[I - 1], x); }
template <int I, int J> D_ void fold2(Sums& s, const Rows& b, const v16f& x) { if constexpr (I == 0) fold_linear2<J>(s, x); else fold_heads2(s.c[sum_at<J>((I - 1) / 2)], b.w[I - 1], x); }
constexpr int behind(int item) { return item == 0 ? (PAIRS == 4 ? 8 : 2 * PAIRS) : 12; }  // vector instructions of an item's second fold
// Tile J of a group against the rows. leave(p) comes when pair p, or the row alone, has its sum: for the last item's in the NEXT tile, whose first MFMA issues before; after(i) behind item i.
template <int J, class Leave, class After> D_ void score(Sums& s, const Rows& b, const v4i (&k)[2], int scale, Leave&& leave, After&& after) {
  sfor<0, ITEMS>([&](auto i) INLINE {
    constexpr int C = (J * ITEMS + i) & 1, P = C ^ 1, F = (i + ITEMS - 1) % ITEMS, FJ = i == 0 ? J ^ 1 : J, before = behind((i + 2 * ITEMS - 2) % ITEMS);  // F: the item to fold, of tile FJ
    if constexpr (i == 0) mfma<false, 0, J>(s.acc[C], b.l[0], k[0], b.ls, scale); else mfma<false, ((i - 1) & 1) * 2, J>(s.acc[C], b.q[i - 1][0], k[0], b.qs[(i - 1) / 2], scale);
    wait_states<XDL8 - 1 - before>(); fold1<F, FJ>(s, b, s.acc[P]);
    if constexpr (i == 0) mfma<true, 2, 2 + J>(s.acc[C], b.l[1], k[1], b.ls, scale); else mfma<true, ((i - 1) & 1) * 2 + 1, 2 + J>(s.acc[C], b.q[i - 1][1], k[1], b.qs[(i - 1) / 2], scale);
    fold2<F, FJ>(s, b, s.acc[P]);
    if constexpr (F > 0 && (F % 2 == 0 || F == 2 * NP + 1)) leave(ic<(F - 1) / 2>{}, ic<FJ>{});
    after(i);
  });
}
template <class Leave> D_ void score_last(Sums& s, const Rows& b, Leave&& leave) { constexpr int F = ITEMS - 1, C = (2 * ITEMS - 1) & 1; nops<XDL8>(); fold1<F, 1>(s, b, s.acc[C]); fold2<F, 1>(s, b, s.acc[C]); leave(ic<(F - 1) / 2>{}, ic<1>{}); }
D_ v4i vload16(v4i rs, uint32_t vo, uint32_t so, uint32_t o) { v4i v; asm volatile(SGPR_GAP "buffer_load_dwordx4 %0, %1, %2, %3 offen offset:%4 nt" : "=&v"(v) : "v"(vo), "s"(rs), "s"(so), "i"(o) : "memory"); return v; }
D_ int vload4(v4i rs, uint32_t vo, uint32_t so) { int v; asm volatile(SGPR_GAP "buffer_load_dword %0, %1, %2, %3 offen nt" : "=&v"(v) : "v"(vo), "s"(rs), "s"(so) : "memory"); return v; }
D_ uint32_t sload1(v4i rs, uint32_t so) { uint32_t v; asm volatile("s_buffer_load_dword %0, %1, %2" : "=&s"(v) : "s"(rs), "s"(rfl(so)) : "memory"); return v; }
D_ void vmwait0() { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); }
struct Group { v4i k[2][2]; int s; }; constexpr int NL = 5;  // 64 keys in registers, two tiles: five loads
D_ void ask_group(Group& x, v4i rk, v4i rs, uint32_t v16, uint32_t v4, uint32_t kv, uint32_t ks) { sfor<0, 2>([&](auto j) { sfor<0, 2>([&](auto kt) { x.k[j][kt] = vload16(rk, v16, kv, kt * 2048 + j * 512); }); }); x.s = vload4(rs, v4, ks); }
D_ void group_landed(Group& x) { sfor<0, 2>([&](auto j) { landed(x.k[j][0]); landed(x.k[j][1]); }); landed(x.s); }
template <int L> D_ void write_lanes(uint32_t& v, uint32_t a, uint32_t b) { asm("v_writelane_b32 %0, %1, %3\n\tv_writelane_b32 %0, %2, %4" : "+v"(v) : "s"(a), "s"(b), "i"(L), "i"(L + 1)); }  // to lanes L and L + 1
D_ int mth_of(const int (&v)[2], uint32_t m) {  // the m-th largest of the 128 numbers the lanes hold, two each
  uint32_t x = (uint32_t)LEAST;
#pragma unroll
  for (int bit = 31; bit >= 0; --bit) { const uint32_t y = x + (1u << bit), c = count((int)y <= v[0]) + count((int)y <= v[1]); if (c >= m) x = y; }
  return (int)x;
}
static __shared__ Entry l_hold[WAVES][PAIRS][HOLD] __attribute__((aligned(16)));
static __shared__ uint32_t l_count[8]; static __shared__ Threshold l_thr[8];
D_ void barrier_lds() { lgkm0(); bar(); }  // what waves wrote to LDS is there for the others
extern "C" __global__ __launch_bounds__(WAVES * 64) __attribute__((amdgpu_waves_per_eu(2, 2))) void index_decode4_scan(Step a) {
  const uint32_t lane = threadIdx.x & 63, wv = rfl(threadIdx.x >> 6), n = lane & 31, h = lane >> 5, me = blockIdx.x, mine = me * 8 + wv;
  const Run run = sget(a.run + me); if (!run.runs) return;
  // Group k of the request's keys is the wave k / runs % 8 of run k % runs: what lies close together, as good keys do, is shared by all. (Not in a loop of just 64 runs keys, of which each run sees the same
  // 64: one of them then has more than DIRECT to list in one row of 100 to 400 with 16 to 25 runs, one of 5 with 4.)
  const uint32_t r0 = run.b * NR, s0 = run.nth + run.runs * wv, hop = run.runs * WAVES; const int keys = run.keys, cnt = run.whole + (s0 < run.rest), clean = max(keys - NR + 1, 0) / 64;  // from group `clean` on not every row sees all
  // ---- the rows, the sample of row wv, the table's first entries and the first keys, asked for before anything waits
  RowsShare in; ask_rows(in, a, r0, lane, wv); const Sample sample = sample_of(keys - NR + 1); constexpr int NV = SLOTS / 256; v4i smp[NV]; sfor<0, NV>([&](auto c) { smp[c] = gload16(a.sample, ((r0 + min(wv, (uint32_t)NR - 1)) * SLOTS + c * 256 + lane * 4) * 4); });
  const v4i table = mkrsrc((uint64_t)(a.table + (uint64_t)run.b * a.width), a.width * 4), rk = mkrsrc((uint64_t)a.kv, a.groups * 4096), rs = mkrsrc((uint64_t)a.ks, a.groups * 256);
  const uint32_t per = (1u << a.shift) - 1, v16 = h * 1024 + n * 16, v4 = lane * 4; const float never = __builtin_nanf("");
  auto lookup = [&](int i) INLINE { return sload1(table, (s0 + i * hop) >> a.shift << 2); };
  uint32_t page[NS]; sfor<0, NS>([&](auto i) { page[i] = lookup(i); }); if (threadIdx.x < 8) l_count[threadIdx.x] = 0;
  lgkm0(); sfor<0, NS>([&](auto i) { landed_s(page[i]); }); uint32_t next = page[NS - 1];
  Group group[NS]; constexpr int N = (NS - 2) * NL;  // loads younger than a group's when it is waited for
  auto request = [&](int i, Group& x, uint32_t entry) INLINE {  // no entry behind the last block is followed: past the descriptor's end
    const uint32_t g = rfl(i < cnt ? entry << a.shift | (s0 + i * hop & per) : a.groups); ask_group(x, rk, rs, v16, v4, g * 4096, g * 256);
  };
  sfor<0, NS - 1>([&](auto i) { request(i, group[i], page[i]); });
  vmwait<(NS - 1) * NL>(); share_rows(in, lane, wv); barrier_lds(); Rows row; take_rows(row, lane);  // all but the keys
  // ---- the thresholds: a wave finds one row's
  if (wv < NR) {
    Threshold t = plain(-__builtin_inff()); float top = t.open;
    if (sample.m >= sample.want) {
      int v[2] = {LEAST, LEAST}; sfor<0, NV>([&](auto c) { landed(smp[c]); sfor<0, 4>([&](auto e) { v[e & 1] = max(v[e & 1], smp[c][0 + e]); }); });
      const int x = mth_of(v, sample.want); t = plain(2.0f * sum_of(x));  // the scan's sums are twice the logits
      if (run.nth == 0) top = 2.0f * sum_of(most(max(v[0], v[1])));
      if (count(v[0] == x) + count(v[1] == x) > 3) {  // crowded: 2 at most in 120,000 rows of real prompts
        int above = 0, same = 0, far = LEAST;  // far: the largest without its sign, moved so that the infinity in a place without a sample is the least
        sfor<0, NV>([&](auto c) { sfor<0, 4>([&](auto e) { const int y = smp[c][0 + e]; above += count(y > x); same += count(y == x); far = max(far, (int)((uint32_t)(y ^ y >> 31) + 0x800000u)); }); });
        t = crowded(t.open, above, same, 2.0f * __builtin_bit_cast(float, (uint32_t)most(far) - 0x800000u), sample.rate);
      }
    } else sfor<0, NV>([&](auto c) { landed(smp[c]); });
    if (keys - NR + 1 + (int)wv <= (int)a.K) t = plain(never);
    if (lane == 0) { l_thr[wv] = t; if (run.nth == 0) a.thr[r0 + wv] = (v2f){t.open, top}; }
  } else sfor<0, NV>([&](auto c) { landed(smp[c]); });
  barrier_lds();
  float th[PAIRS]; int en[PAIRS]; sfor<0, PAIRS>([&](auto p) { const uint32_t r = p < NP ? 2 * p + h : NR - 1; const Threshold t = l_thr[r]; th[p] = lane_number(p < NP ? n : lane, s0) < t.share ? t.open : t.shut; en[p] = keys - NR + 1 + r; landed(th[p]); }); rows_ready(row);
  // ---- the buffers of this wave, one for a pair of rows: entries at hold[p] .. at[p]
  uint32_t hold[PAIRS], at[PAIRS]; sfor<0, PAIRS>([&](auto p) { at[p] = hold[p] = rfl((uint32_t)(uintptr_t)&l_hold[wv][p][0]); });
  auto empty = [&]() INLINE {  // all entries to the lists of their rows, 64 of each buffer at a time, with one atomic operation for all
    uint32_t left[PAIRS], most = 0; sfor<0, PAIRS>([&](auto p) { left[p] = rfl(at[p] - hold[p]) / 8; most = max(most, left[p]); at[p] = hold[p]; });
    for (uint32_t i = 0; i < most; i += 64) {
      Entry e[PAIRS]; sfor<0, PAIRS>([&](auto p) { if (i < left[p]) e[p] = ((const LDSP Entry*)hold[p])[i + lane]; });
      uint64_t k0[PAIRS], k1[PAIRS]; uint32_t add = 0; bool odd[PAIRS];
      sfor<0, PAIRS>([&](auto p) INLINE { k0[p] = k1[p] = 0; if (i < left[p]) { const bool in = i + lane < left[p]; odd[p] = p < NP && e[p].y < 0; k0[p] = ballot(in && !odd[p]); k1[p] = ballot(in && odd[p]); } write_lanes<2 * decltype(p)::value>(add, __builtin_popcountll(k0[p]), __builtin_popcountll(k1[p])); });
      uint32_t to = 0; if (lane < 2 * PAIRS) to = atomicAdd(&l_count[lane], add);
      sfor<0, PAIRS>([&](auto p) INLINE { if (i < left[p]) {
        const uint32_t t0 = lane_of(to, 2 * p), t1 = lane_of(to, 2 * p + 1), place = odd[p] ? t1 + below(k1[p]) : t0 + below(k0[p]), off = ((2 * p + (odd[p] ? 1 : 0)) * DIRECT + place) * 8; const Entry out = {e[p].x, e[p].y & 0x7fffffff};
        if (i + lane < left[p] && place < DIRECT) *(Entry*)((char*)(a.lists + (uint64_t)me * 8 * DIRECT) + off) = out;
      } });
    }
  };
  // ---- the loop. now: the thresholds of the tile at hand; the last item's comparison comes in the next tile, with the threshold and the ids of its own.
  Sums s; asm volatile("" : "=v"(s.acc[0]), "=v"(s.acc[1])); sfor<0, NP + 2>([&](auto q) { s.c[q] = 0; landed(s.c[q]); });
  float now[PAIRS], late[2] = {never, never}; uint32_t id[2] = {0, 0}, id_late = 0; const uint32_t odd = n | h << 31; sfor<0, PAIRS>([&](auto p) { now[p] = th[p]; landed(now[p]); }); landed(late[0]); landed(late[1]);
  auto leave = [&](auto p, auto j) INLINE {  // j: the tile the sum is of
    if constexpr (p == NP) { if constexpr (j == 1) { swap_add(s.c[NP], s.c[NP + 1]); append(s.c[NP], late[0], id_late, at[p]); } }  // both halves of the row alone, for the 64 keys of a group
    else if constexpr (!ODD && p == NP - 1) append(s.c[p], late[j], id[j], at[p]);
    else append(s.c[p], now[p], id[j], at[p]);
  };
  auto tile = [&](int i, auto slot, auto j) INLINE {
    const int k = s0 + i * hop, key = k * 64 + j * 32; Group& x = group[slot];
    if constexpr (j == 0) { vmwait<N>(); group_landed(x); lgkm0(); landed_s(next); }
    id[j] = rfl(key) + odd; landed(id[j]);
    if (__builtin_expect(k >= clean, 0)) { const int y = key + n; sfor<0, NP>([&](auto p) { now[p] = y < en[p] ? th[p] : never; }); }
    score<j>(s, row, x.k[j], x.s, leave, [&](auto it) INLINE {
      if constexpr (it == 0) {  // the last comparison of the tile before is done: now this tile's
        if constexpr (ODD) { if constexpr (j == 0) { id_late = rfl(key) + lane; landed(id_late); if (i == 0) { late[0] = th[NP]; landed(late[0]); } if (__builtin_expect(k >= clean, 0)) late[0] = key + (int)lane < en[NP] ? th[NP] : never; } }
        else late[j] = now[NP - 1];
      }
      if constexpr (it == 1 && j == 0) { request(i + NS - 1, group[(slot + NS - 1) % NS], next); next = lookup(i + NS); }
    });
  };
  int i = 0;
  if (cnt > 0) {
    while (!sany<0, NS>([&](auto slot) INLINE {
      tile(i, slot, ic<0>{}); tile(i, slot, ic<1>{});
      // room for what the next group may add, all of its keys: few waves come near it but where a sample misleads
      uint32_t most = 0; sfor<0, PAIRS>([&](auto p) { most = max(most, rfl(at[p]) - hold[p]); }); if (__builtin_expect(rfl(most) > (HOLD - 128) * 8, 0)) empty();
      return ++i == cnt;
    })) {}
    score_last(s, row, leave);
  }
  lgkm0(); landed_s(next); vmwait0(); sfor<0, NS>([&](auto i) { group_landed(group[i]); });
  empty(); barrier_lds(); if (threadIdx.x < 8) {  // an odd list ends with one more entry, of no key and the lowest logit: they are copied by twos
    const uint32_t c = l_count[threadIdx.x]; a.counts[me * 8 + threadIdx.x] = c;
    if ((c & 1) && c < DIRECT) a.lists[((uint64_t)me * 8 + threadIdx.x) * DIRECT + c] = (Entry){__builtin_bit_cast(int, -__builtin_inff()), -1};
  }

}

// ------------------------------------------------------------------------------------------------------------------------------ launch 3
constexpr uint32_t FW = 16, HELD = 14336, NEAR = 512, BINS = 128;  // waves of a workgroup; entries of a row in LDS; those of the K-th best's bin that are told apart; bins of the first count
static __shared__ Entry f_held[HELD + FW * 128] __attribute__((aligned(16)));
static __shared__ uint32_t f_bins[4][256], g_cut[4], f_count[2], f_near[NEAR], f_near_key[NEAR]; static __shared__ int f_ids[2048], f_range[2];
// 128 entries from memory to LDS, by the lanes of `mask`, two each.
D_ void copy_entries(uint64_t mask, uint32_t to, uint32_t lane16, v4i from, uint32_t at) {
  uint64_t save; asm volatile("s_and_saveexec_b64 %0, %1\n\ts_mov_b32 m0, %2\n\ts_nop 4\n\tbuffer_load_dwordx4 %3, %4, %5 offen lds\n\ts_mov_b64 exec, %0" : "=&s"(save) : "s"(mask), "s"(to), "v"(lane16), "s"(from), "s"(at) : "memory", "scc");
}
D_ uint32_t to_index(float v) { uint32_t i; asm("v_cvt_u32_f32_e32 %0, %1" : "=v"(i) : "v"(v)); return i; }  // toward 0; 0 for what is negative or NaN
D_ void clear_bins() { f_bins[threadIdx.x >> 8][threadIdx.x & 255] = 0; }
D_ void count_in(uint32_t bin, bool in) { if (in) __atomic_fetch_add((LDSP uint32_t*)&f_bins[threadIdx.x & 3][bin], 1u, __ATOMIC_RELAXED); }
// The bin of `bins` with the K-th best entry, `above` better ones known from before: by wave 0 for all.
D_ void find_bin(int bins, uint32_t K, uint32_t lane, uint32_t wv, uint32_t& bin, uint32_t& above, uint32_t& in_it) {
  __syncthreads();
  if (wv == 0) {
    uint32_t before = above;
    for (int top = bins - 1; top >= 0; top -= 64) {
      const uint32_t at = top - lane, x = f_bins[0][at] + f_bins[1][at] + f_bins[2][at] + f_bins[3][at], s = before + up_to(x, lane); const uint64_t m = ballot(s >= K);
      if (m) { if (lane == __builtin_ctzll(m)) { g_cut[0] = at; g_cut[1] = s - x; g_cut[2] = x; } break; }
      before = lane_of(s, 63);
    }
  }
  __syncthreads(); bin = rfl(g_cut[0]); above = rfl(g_cut[1]); in_it = rfl(g_cut[2]);
}
// From all keys of a row, scored again by relu and multiply-add, a pass for each byte of the order and one for the ids. For the rows whose list does not do; NaN has the lowest order.
D_ void choose_again(const Step& a, uint32_t row, uint32_t b, int len, uint32_t lane, uint32_t wv) {
  const uint32_t h = lane >> 5, n = lane & 31, per = (1u << a.shift) - 1, groups = (len + 63) / 64; const int* const table = a.table + (uint64_t)b * a.width;
  v4i q0 = *(const v4i*)(a.q + row * 2048 + n * 64 + h * 16), q1 = *(const v4i*)(a.q + row * 2048 + n * 64 + (2 + h) * 16); int qs = ((const uint16_t*)a.qs)[row * 64 + lane]; landed(q0); landed(q1); landed(qs);
  float w[16]; sfor<0, 16>([&](auto i) { w[i] = bf16(a.w[row * 32 + i / 4 * 8 + h * 4 + i % 4]); });
  uint32_t pivot = 0, above = 0, in_it = 0;
  for (int shift = 24; shift >= -8; shift -= 8) {
    if (shift >= 0) clear_bins(); else if (threadIdx.x == 0) f_count[0] = f_count[1] = 0;
    __syncthreads();
    for (uint32_t i = wv; i < groups; i += FW) {
      const uint64_t g = (uint32_t)table[i >> a.shift] << a.shift | (i & per); const char* const at = a.kv + g * 4096 + h * 1024 + n * 16; v4i k[2][2]; sfor<0, 2>([&](auto t) { sfor<0, 2>([&](auto kt) { k[t][kt] = *(const v4i*)(at + kt * 2048 + t * 512); }); }); int sk = *(const int*)(a.ks + g * 256 + lane * 4); float x[2];
      sfor<0, 2>([&](auto t) { landed(k[t][0]); landed(k[t][1]); landed(sk); nops<2>(); v16f acc; mfma<false, 0, t>(acc, q0, k[t][0], qs, sk); mfma<true, 1, 2 + t>(acc, q1, k[t][1], qs, sk); nops<XDL8>(); landed(acc); x[t] = 0; sfor<0, 16>([&](auto y) { const float z = acc[0 + y]; x[t] = __builtin_fmaf(z < 0 ? 0.0f : z, w[y], x[t]); }); });
      swap_add(x[0], x[1]); const float v = x[0]; const uint32_t key = i * 64 + lane, o = v == v ? order_of(v) : 0u; const bool in = (int)key < len;
      if (shift >= 0) count_in(o >> shift & 255, in && (shift == 24 || o >> (shift + 8) == pivot >> (shift + 8)));
      else {
        const uint64_t k0 = ballot(in && o > pivot), k1 = ballot(in && o == pivot); uint32_t to = 0; if (lane < 2) to = atomicAdd(&f_count[lane], (uint32_t)(lane ? __builtin_popcountll(k1) : __builtin_popcountll(k0))); const uint32_t t0 = lane_of(to, 0), t1 = lane_of(to, 1);
        if (in && o > pivot) f_ids[t0 + below(k0)] = key; if (in && o == pivot && above + t1 + below(k1) < a.K) f_ids[above + t1 + below(k1)] = key;
      }
    }
    if (shift >= 0) { uint32_t bin; find_bin(256, a.K, lane, wv, bin, above, in_it); pivot |= bin << shift; }
  }
}
// The cache slots of a row's ids, as the decode's attention reads them: the row's request (below 0: a row of padding) has `have` of them from `base` on; the ids' go to the `room` places from `to` on.
struct Slots { int base, have, to, room; };
D_ Slots slots_of(const Step& a, uint32_t row) {
  Slots s = {0, 0, 0, 0}; if (!a.slots) return s;
  const int req = sget(a.row_request + row), to = sget(a.row_place + row), end = sget(a.row_place + row + 1); s.to = to; s.room = end - to; if (req >= 0) { const int b = sget(a.slots_first + req), e = sget(a.slots_first + req + 1); s.base = b; s.have = e - b; } return s;
}
D_ void put_out(const Step& a, uint32_t row, const Slots& s, const int (&id)[2]) {  // ids t and t + 1024 of thread t
  int* const out = a.ids + (uint64_t)row * a.stride; sfor<0, 2>([&](auto u) { if (threadIdx.x + u * 1024 < a.K) out[threadIdx.x + u * 1024] = id[u]; }); if (!a.slots) return;
  int v[2]; sfor<0, 2>([&](auto u) { v[u] = id[u] >= 0 && id[u] < s.have ? a.slots[s.base + id[u]] : 0; }); sfor<0, 2>([&](auto u) { if ((int)(threadIdx.x + u * 1024) < min(s.room, (int)a.K)) a.slots_out[s.to + threadIdx.x + u * 1024] = v[u]; });
}
extern "C" __global__ __launch_bounds__(FW * 64) void index_decode4_choose(Step a) {
  const uint32_t lane = threadIdx.x & 63, wv = rfl(threadIdx.x >> 6), row = blockIdx.x, b = row / NR, q = row - b * NR;
  const Share share = sget(a.share + b); const v2f scale = sget(a.thr + row); const float thr = scale.x; const uint32_t n = share.runs; const int len = max((int)share.keys - NR + 1 + (int)q, 0); const Slots map = slots_of(a, row);
  clear_bins(); if (threadIdx.x < 2) { f_count[threadIdx.x] = 0; f_range[threadIdx.x] = LEAST; }
  int id[2] = {(int)threadIdx.x, (int)threadIdx.x + 1024}; if (len <= (int)a.K) { sfor<0, 2>([&](auto u) { if (id[u] >= len) id[u] = -1; }); put_out(a, row, map, id); return; }
  // ---- the row's lists, one for each of its runs, end to end into LDS
  uint32_t cnt[4], at[4], total = 0, odd = 0; bool over = false;
  sfor<0, 4>([&](auto j) { cnt[j] = gload4(a.counts, ((share.first + min(j * 64 + lane, n - 1)) * 8 + q) * 4); }); vmwait0(); sfor<0, 4>([&](auto j) { landed(cnt[j]); });
  sfor<0, 4>([&](auto j) INLINE { if (j * 64 < n) { const uint32_t c = j * 64 + lane < n ? cnt[j] : 0u, even = (c + 1) & ~1u, to = up_to(even, lane); at[j] = total + to - even; total += lane_of(to, 63); odd += count(c & 1); over = over || ballot(c > DIRECT); } });
  if (!over && total - odd >= a.K && total <= HELD) {
    const v4i lists = mkrsrc((uint64_t)a.lists, RUNS * 8 * DIRECT * 8); const uint32_t held = rfl((uint32_t)(uintptr_t)&f_held[0]), lane16 = lane * 16;
    for (uint32_t i = wv; i < n; i += FW) {
      const uint32_t j = i >> 6, c = lane_of(j == 0 ? cnt[0] : j == 1 ? cnt[1] : j == 2 ? cnt[2] : cnt[3], i & 63), to = held + lane_of(j == 0 ? at[0] : j == 1 ? at[1] : j == 2 ? at[2] : at[3], i & 63) * 8, list = ((share.first + i) * 8 + q) * DIRECT * 8;
      for (uint32_t v = 0; v < c; v += 128) { const uint32_t lanes = (c - v + 1) / 2; copy_entries(lanes >= 64 ? ~0ull : (1ull << lanes) - 1, rfl(to + v * 8), lane16, lists, rfl(list + v * 8)); }
    }

    constexpr uint32_t UB = 2, TURN = FW * 64 * UB; const uint32_t end = (total + TURN - 1) / TURN * TURN;  // the waves read twice 64 entries at a time; what lies behind the last one is an entry of no key too
    const Entry none = {__builtin_bit_cast(int, -__builtin_inff()), -1}; sfor<0, UB>([&](auto u) { f_held[total + threadIdx.x + u * FW * 64] = none; });
    vmwait0(); __syncthreads();
    // Bins of one width from the threshold to the best of the sample and one for all beyond: the K-th best is mostly one of some 60 entries of its bin. Entries of no key are in the first, and
    // never needed: the keys listed are enough.
    const LDSP char* const word = (const LDSP char*)(uint32_t)(uintptr_t)&f_held[0];
    auto by_twos = [&](auto&& f) INLINE { for (uint32_t i = wv * 64; i < end; i += TURN) f(word + (i + lane) * 8); };
    float low = thr, high = scale.y;
    if (!(thr > -__builtin_inff())) {  // a request too short for a sample, fewer than 5,120 keys: all are listed, and the bins go from their least to their best. In one bin they would be parted turn by turn
      int best = LEAST, least = LEAST; by_twos([&](const LDSP char* at) INLINE { sfor<0, UB>([&](auto u) INLINE {
        const Entry e = *(const LDSP Entry*)(at + u * FW * 512); const int o = order_of_sum(__builtin_bit_cast(float, e.x)); best = max(best, e.y >= 0 ? o : LEAST); least = max(least, e.y >= 0 ? ~o : LEAST); }); });
      best = most(best); least = most(least); if (lane < 2) atomicMax(&f_range[lane], lane ? least : best);
      __syncthreads(); high = sum_of(rfl(f_range[0])); low = sum_of(~(int)rfl(f_range[1]));
    }
    const float inv = high > low && low > -__builtin_inff() ? (float)(BINS - 1) / (high - low) : 0.0f;
    auto index_of = [&](float v) INLINE { return min(to_index((v - low) * inv), BINS - 1); };
    by_twos([&](const LDSP char* at) INLINE { float v[UB]; sfor<0, UB>([&](auto u) { v[u] = *(const LDSP float*)(at + u * FW * 512); }); sfor<0, UB>([&](auto u) { __atomic_fetch_add((LDSP uint32_t*)&f_bins[lane & 3][index_of(v[u])], 1u, __ATOMIC_RELAXED); }); });
    uint32_t bin, above = 0, in_it; find_bin(BINS, a.K, lane, wv, bin, above, in_it);
    // Crowded: the bin is parted around the order of one of its entries until few are left or equal ones alone. As a rule that is at once: what crowds a bin is a sum that many keys have.
    // [first, last] of the orders holds the K-th best then.
    uint32_t first = 0, last = ~0u; auto within = [&](uint32_t o) INLINE { return (o >= first) & (o <= last); }; auto left = [&](const Entry& e, float v, uint32_t o) INLINE { return (e.y >= 0) & (index_of(v) == bin) & within(o); };
    TOLD(0) for (int turn = 0; in_it > NEAR && first < last; ++turn) {
      TOLD(turn + 1) __syncthreads();
      if (wv == 0) {  // one of 256 entries from all over the lists, the middle where none is of the bin or eight have not done
        uint32_t mid = first + (last - first) / 2; const uint32_t apart = end / 256;
        if (turn < 8) sfor<0, 4>([&](auto u) INLINE { const Entry e = f_held[(u * 64 + lane) * apart + turn]; const float v = __builtin_bit_cast(float, e.x); const uint32_t o = order_of(v); const uint64_t m = ballot(left(e, v, o)); if (m) mid = lane_of(o, __builtin_ctzll(m)); });
        if (lane < 4) g_cut[lane] = lane ? 0u : mid;
      }
      __syncthreads(); const uint32_t mid = rfl(g_cut[0]); uint32_t n0 = 0, n1 = 0, n2 = 0;
      by_twos([&](const LDSP char* at) INLINE { sfor<0, UB>([&](auto u) INLINE {
        const Entry e = *(const LDSP Entry*)(at + u * FW * 512); const float v = __builtin_bit_cast(float, e.x); const uint32_t o = order_of(v); const bool in = left(e, v, o);
        n0 += count(in & (o > mid)); n1 += count(in & (o == mid)); n2 += count(in & (o < mid));
      }); });
      if (lane < 3) atomicAdd(&g_cut[lane + 1], lane == 0 ? n0 : lane == 1 ? n1 : n2);
      __syncthreads(); const uint32_t more = rfl(g_cut[1]), same = rfl(g_cut[2]), less = rfl(g_cut[3]);
      if (above + more >= a.K) { first = mid + 1; in_it = more; } else if (above + more + same >= a.K) { first = last = mid; above += more; in_it = same; } else { last = mid - 1; above += more + same; in_it = less; }
    }

    // Those beyond are in. Those that are left go beside each other to be told apart; if they are all equal, the first ones fill up.
    const uint32_t need = a.K - above;
    by_twos([&](const LDSP char* at) INLINE {
      Entry e[UB]; bool in[UB], near[UB]; uint32_t n0 = 0, n1 = 0; sfor<0, UB>([&](auto u) { e[u] = *(const LDSP Entry*)(at + u * FW * 512); });
      sfor<0, UB>([&](auto u) INLINE {
        const float v = __builtin_bit_cast(float, e[u].x); const uint32_t c = index_of(v); in[u] = c > bin; near[u] = c == bin && e[u].y >= 0;
        if (first > 0 || ~last) { const uint32_t o = order_of(v); in[u] = in[u] || (near[u] && o > last); near[u] = near[u] && within(o); }
        n0 += count(in[u]); n1 += count(near[u]);
      });
      uint32_t to = 0; if (lane < 2) to = atomicAdd(&f_count[lane], lane ? n1 : n0); uint32_t t0 = lane_of(to, 0), t1 = lane_of(to, 1);
      sfor<0, UB>([&](auto u) INLINE {
        const uint64_t k = ballot(in[u]), m = ballot(near[u]); if (in[u]) f_ids[t0 + below(k)] = e[u].y; t0 += __builtin_popcountll(k);
        if (m) { if (near[u]) { const uint32_t p = t1 + below(m); if (first == last) { if (p < need) f_ids[above + p] = e[u].y; } else { f_near[p] = order_of(__builtin_bit_cast(float, e[u].x)); f_near_key[p] = e[u].y; } } t1 += __builtin_popcountll(m); }
      });
    });
    __syncthreads();
    if (wv == 0 && first < last) {  // the best `need` of the bin
      in_it = rfl(f_count[1]); constexpr int NB = NEAR / 64; const int V = (in_it + 63) / 64; uint32_t y[NB], x = 0, to_ = above, hi = 0, low = ~0u;
      sfor<0, NB>([&](auto u) INLINE { y[u] = 0; if (u < V) { const bool have = u * 64 + lane < in_it; const uint32_t o = f_near[u * 64 + lane]; y[u] = have ? o : 0u; hi = max(hi, y[u]); low = have ? min(low, o) : low; } });
      sfor<0, 4>([&](auto i) { hi = max(hi, (uint32_t)__builtin_amdgcn_update_dpp(0u, hi, 0x110 | 1 << i, 0xf, 0xf, 0)); low = min(low, (uint32_t)__builtin_amdgcn_update_dpp(~0u, low, 0x110 | 1 << i, 0xf, 0xf, 0)); });
      const uint32_t h_ = max(max(lane_of(hi, 15), lane_of(hi, 31)), max(lane_of(hi, 47), lane_of(hi, 63))), l_ = min(min(lane_of(low, 15), lane_of(low, 31)), min(lane_of(low, 47), lane_of(low, 63)));
      sfor<0, NB>([&](auto u) INLINE { if (u < V) y[u] = u * 64 + lane < in_it ? y[u] - l_ + 1 : 0u; });  // 0: none
      for (int bit = 31 - __builtin_clz(h_ - l_ + 1); bit >= 0; --bit) { uint32_t c = 0; sfor<0, NB>([&](auto u) INLINE { if (u < V) c += count(y[u] >= (x | 1u << bit)); }); if (c >= need) x |= 1u << bit; }
      uint32_t beyond = 0; sfor<0, NB>([&](auto u) INLINE { if (u < V) beyond += count(y[u] > x); }); uint32_t ties = need - beyond;
      sfor<0, NB>([&](auto u) INLINE { if (u < V) {
        const uint64_t t = ballot(y[u] == x); const bool keep = y[u] > x || (y[u] == x && below(t) < ties); ties -= min(ties, (uint32_t)__builtin_popcountll(t)); const uint64_t g = ballot(keep); if (keep) f_ids[to_ + below(g)] = f_near_key[u * 64 + lane]; to_ += __builtin_popcountll(g);
      } });
    }
  } else choose_again(a, row, b, len, lane, wv);
  __syncthreads(); sfor<0, 2>([&](auto u) { id[u] = f_ids[threadIdx.x + u * 1024]; }); put_out(a, row, map, id);

}
