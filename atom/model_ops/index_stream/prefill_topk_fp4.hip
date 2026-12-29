// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// The K best keys of every prefill row on gfx950 for an index in MXFP4, read where it lies: groups of 64 keys in the "mfma" layout, behind a block table a request.
//   logit[r, j] = sum_h w[r, h] relu(x_h),  x_h = q[r, h] . key[j],  32 heads of 128 dims
// With FP4 the products are cheap and a relu and a multiply-add for each head are the limit. relu(x) = (x + |x|) / 2, so these kernels compare
//   2 logit[r, j] = sum_h w[r, h] |x_h| + Q[r] . key[j],  Q[r] = sum_h w[r, h] q[r, h]
// where the absolute value costs nothing and the second sum is one more product a row, not 32. Q is held in four vectors of MXFP6 (E2M3, each the nearest to what
// the ones before leave), which keeps the sum within 2e-6 of the row's largest logit. Hence the ids: an exact top K but for keys that lie that close to the K-th. The rounding follows the terms,
// not their sum: where nearly all products of a row cancel, sum_h |w x_h| being many times its largest logit, the error is that much larger.
// Rows are taken in blocks of 8 of one request, the last one short. Five kernels, a launch each:
//   index_topk4_prepare    the vectors of Q, a sample of every request's keys (one in K / EXPECT), the first row of every block, all counters at zero.
//   index_topk4_threshold  scores the sample and takes for each row the logit that some more than K of all its keys should reach.
//   index_topk4_scan       scores all keys. The few at or above their row's threshold go to a buffer in LDS and from there to the list of their pair of rows.
//   index_topk4_final      selects exactly K of a pair's listed keys. No key below the threshold can be among the K best if K keys reach it.
//   index_topk4_retry      selects from all keys of a row, scored again by relu, where fewer than K reach the threshold or the list ran over.
// The threshold is a guess that only costs time when it is bad: one CU then goes over all keys of the row again, two to five times. Equal keys, thousands of them in a prompt that repeats
// itself, would make it bad for many rows of a pass; prefill_threshold.h says which of them are listed.
// Requests of one launch differ in length by any factor, so both the threshold and the scan are cut into tasks of about one length, one wave with a block's rows in its registers against some of
// the keys. A workgroup of the scan takes one after another until none is left.
#define SGPR_GAP "s_nop 4\n\t"
#include "fp4.h"
#include "prefill_threshold.h"
#include "topk_select.h"
#ifndef EXPECT
#define EXPECT 48    // of a row's K best keys, those in the sample its threshold is guessed from
#endif
#ifndef SAMPLES
#define SAMPLES 16384  // keys in a request's sample, at most
#endif
#ifndef SIGMAS
#define SIGMAS 5.0f
#endif
#ifndef NS
#define NS 2         // groups of keys in registers: the one computed and those on their way
#endif
#ifndef CHUNK
#define CHUNK 256    // entries that go to a list at a time
#endif
#ifndef CAP
#define CAP 12288    // entries of a list
#endif
#ifndef FINE
#define FINE 8       // of a request's blocks, one in FINE is scanned in tasks four times shorter, after all others, so that the launch ends evenly
#endif
#ifndef TASKS
#define TASKS 5      // tasks of the scan a workgroup gets, about, before the short ones
#endif
#ifndef UN
#define UN 8         // loads of a list a wave has on their way
#endif
constexpr int WR = 8, NP = WR / 2, DV = 4, ITEMS = WR + 1;       // rows and pairs of a block, vectors of Q, pairs of MFMAs for a block against 32 keys
constexpr uint32_t HOLD = CHUNK + 128, LIST_ALL = 3584;          // rows of so few keys list every one
constexpr uint32_t WORKERS = 2048, DIES = 8, QUEUE = 32;         // two waves a SIMD; a task counter every 128 bytes, one for each die
typedef float v2f __attribute__((ext_vector_type(2)));
typedef float v32f __attribute__((ext_vector_type(32)));

struct Pass {
  const char *q, *qs; const uint16_t* w;  // the rows: MXFP4 [R, 32, 64], scales [R, 2, 32, 2], head weights BF16 [R, 32]
  const char *kv, *ks;                    // the keys: [groups, 4, 64, 16], scales [groups, 2, 32, 4]
  const int *table, *start, *end;         // [B, width] blocks of 2^shift groups; [B + 1] first row of each request; [R] keys a row sees, not falling in a request
  char* lin; uint8_t* lins;               // Q: [R, DV, 4, 24], scales [R, DV, 4]
  char *skv, *sks;                        // the samples, laid out as the keys: [groups of all requests, 4, 64, 16], [.., 2, 32, 4]
  Bar* thr; Entry* lists;                 // [R]; [blocks NP, CAP]
  uint32_t *failed, *rows_of, *counts, *done, *queue;  // [R]; [blocks]; entries of each list [blocks NP + 1], the last for `failed`; [blocks]; [(DIES + 1) QUEUE]
  int* ids;                               // [R, stride]
  uint32_t R, B, width, shift, groups, blocks, words, K, stride, part;  // words: of rows_of, counts, done and queue, which follow each other; part: groups of the sample a task
};
D_ uint32_t lane_of(uint32_t v, uint32_t l) { return __builtin_amdgcn_readlane(v, l); }
D_ uint32_t bits_of(float v) { return __builtin_bit_cast(uint32_t, v); }
D_ float float_of(uint32_t v) { return __builtin_bit_cast(float, v); }
D_ uint32_t up_to(uint32_t v, uint32_t lane) {  // the sum over the lanes 0 .. lane
  sfor<0, 4>([&](auto i) { v += __builtin_amdgcn_update_dpp(0u, v, 0x110 | 1 << i, 0xf, 0xf, 0); });
  const uint32_t a = lane_of(v, 15), b = a + lane_of(v, 31), c = b + lane_of(v, 47); return v + (lane < 16 ? 0 : lane < 32 ? a : lane < 48 ? b : c);
}
// The requests, one a lane: rows q0 .. q1 - 1, their blocks, the blocks of the requests before, the keys the last row sees. And the sample: a key from each `stretch`,
// `groups` groups of 64 behind the `group0` of the requests before.
struct Requests { uint32_t q0, q1, blocks, first, keys, stretch, groups, group0; };
D_ Requests requests_of(const Pass& a, uint32_t lane) {
  Requests p; p.q0 = a.start[min(lane, a.B)]; p.q1 = a.start[min(lane + 1, a.B)]; p.blocks = (p.q1 - p.q0 + WR - 1) / WR; p.first = up_to(p.blocks, lane) - p.blocks;
  p.keys = p.blocks ? (uint32_t)max(a.end[p.q1 - 1], 0) : 0u; p.stretch = max(a.K / EXPECT, p.keys / SAMPLES + 1); p.groups = (p.keys / p.stretch + 63) / 64; p.group0 = up_to(p.groups, lane) - p.groups; return p;
}
D_ uint32_t request_of(uint32_t i, uint32_t to) { return rfl(__builtin_ctzll(ballot(i < to))); }  // the first lane with i < to
D_ uint32_t next_task(uint32_t* queue, uint32_t lane) { uint32_t i = 0; if (lane == 0) i = __hip_atomic_fetch_add(queue, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); return rfl(i); }

// ---------------------------------------------------------------------------------------------------------------------------------- prepare
extern "C" __global__ __launch_bounds__(64) void index_topk4_prepare(Pass a) {
  const uint32_t lane = threadIdx.x, me = blockIdx.x * 64 + lane, all = gridDim.x * 64;
  for (uint32_t i = me; i < a.words; i += all) a.rows_of[i] = 0;
  const Requests p = requests_of(a, lane);
  for (uint32_t i = me; rfl(i) < a.blocks; i += all) {  // block i: its first row, and above that how many more it has
    uint32_t v = 0; for (uint32_t b = 0; b < a.B; ++b) { const uint32_t k = i - lane_of(p.first, b), q0 = lane_of(p.q0, b); if (k < lane_of(p.blocks, b)) v = (q0 + k * WR) | (min(lane_of(p.q1, b) - q0 - k * WR, (uint32_t)WR) - 1) << 28; }
    if (i < a.blocks) a.rows_of[i] = v;
  }
  // The samples (prefill_threshold.h). A lane copies a key.
  const uint32_t groups_to = p.group0 + p.groups, groups = lane_of(groups_to, 63), per = (1u << a.shift) - 1;
  for (uint32_t w = blockIdx.x; w < groups; w += gridDim.x) {
    const uint32_t b = request_of(w, groups_to), i = sample_at(w - lane_of(p.group0, b), lane), stretch = lane_of(p.stretch, b), j = sampled_key(i, stretch);
    char* const to = a.skv + (uint64_t)w * 4096 + lane * 16; uint8_t* const scale = (uint8_t*)a.sks + (uint64_t)w * 256 + (lane & 31) * 4 + (lane >> 5);
    if (i < lane_of(p.keys, b) / stretch) {
      const uint64_t g = (uint32_t)a.table[(uint64_t)b * a.width + (j >> (6 + a.shift))] << a.shift | (j >> 6 & per);
      sfor<0, 4>([&](auto d) { *(v4i*)(to + d * 1024) = *(const v4i*)(a.kv + g * 4096 + d * 1024 + (j & 63) * 16); });
      sfor<0, 2>([&](auto d) { const uint32_t e = *(const uint32_t*)(a.ks + g * 256 + d * 128 + (j & 31) * 4) >> (j >> 5 & 1) * 8; scale[d * 128] = (uint8_t)e; scale[d * 128 + 2] = (uint8_t)(e >> 16); });
    } else sfor<0, 2>([&](auto d) { scale[d * 128] = scale[d * 128 + 2] = 255; });
  }
  // A lane has 32 dims of one row: nothing crosses lanes.
  const uint32_t r = blockIdx.x * 16 + (lane >> 2), b = lane & 3; if (r >= a.R) return;
  float s[32]; for (int i = 0; i < 32; ++i) s[i] = 0;
#pragma unroll
  for (int hh = 0; hh < 32; hh += 8) {
    v4i c[8]; uint32_t e[8]; float x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      c[i] = *(const v4i*)(a.q + (uint64_t)r * 2048 + (hh + i) * 64 + b * 16); e[i] = ((const uint8_t*)a.qs)[(uint64_t)r * 128 + (b & 1) * 64 + (hh + i) * 2 + (b >> 1)];
      x[i] = __builtin_bit_cast(float, (uint32_t)a.w[(uint64_t)r * 32 + hh + i] << 16);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float t = __builtin_bit_cast(float, e[i] << 23) * x[i];  // the scale of the 32 dims times the head's weight: exact
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const v2f v = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4((uint32_t)c[i][k / 4] >> (k % 4) * 8 & 0xff, 1.0f, false);
        s[2 * k] = __builtin_fmaf(v.x, t, s[2 * k]); s[2 * k + 1] = __builtin_fmaf(v.y, t, s[2 * k + 1]);
      }
    }
  }
#pragma unroll
  for (int d = 0; d < DV; ++d) {
    float top = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) top = __builtin_fmaxf(top, __builtin_fabsf(s[i]));
    // The smallest scale 2^e that holds `top` in 7.5, or half of it where saturating a few leaves less in squares.
    int ex; const float m = __builtin_frexpf(top * (1.0f / 7.5f), &ex); ex -= m == 0.5f; ex = top > 0 ? max(ex, -120) : 0; float best = 0; v6i code; float rest[32]; int at = 0;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
      const float sc = __builtin_bit_cast(float, (uint32_t)(ex - o + 127) << 23); v16f u, v;
#pragma unroll
      for (int i = 0; i < 16; ++i) { u[i] = s[2 * i]; v[i] = s[2 * i + 1]; }  // the instruction packs its two sources alternately
      const v6i cd = to_e2m3(u, v, sc); const v32f back = __builtin_amdgcn_cvt_scalef32_pk32_f32_fp6(cd, sc); float sum = 0, left[32];
#pragma unroll
      for (int i = 0; i < 32; ++i) { left[i] = s[i] - back[i]; sum = __builtin_fmaf(left[i], left[i], sum); }
      const bool take = o == 0 || sum < best; best = take ? sum : best; at = take ? ex - o : at;
#pragma unroll
      for (int i = 0; i < 32; ++i) rest[i] = take ? left[i] : rest[i];
#pragma unroll
      for (int i = 0; i < 6; ++i) code[i] = take ? cd[i] : code[i];
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) s[i] = rest[i];
    int* const to = (int*)(a.lin + ((uint64_t)r * DV + d) * 96 + b * 24);
#pragma unroll
    for (int i = 0; i < 6; ++i) to[i] = code[i];
    a.lins[((uint64_t)r * DV + d) * 4 + b] = (uint8_t)(at + 127);
  }
}

// ---------------------------------------------------------------------------------------------------------------- a block's rows against 32 keys
// An item is a pair of 32x32x64 MFMAs, dims 0-63 and 64-127, and leaves 16 values a lane. Lanes 0-31 get those of the MFMA rows 0-3, 8-11, 16-19 and 24-27, lanes 32-63
// the others. So the first lanes work for the even row of a pair and the last for the odd one, and a lane ends with a whole logit: value i of row 2 p + g is MFMA row
// 8 (i / 4) + 4 g + i % 4. Item 0 is Q . key for all rows of the block, value i being vector i % 4 of pair i / 4; item 1 + 2 p + s is head 16 s + i of pair p.
struct Block { v4i q[WR][2]; v6i l[2]; int qs[NP], ls; float w[WR]; };
struct BlockLoads { v4i q[WR][2], l[2]; v2i l_[2]; uint32_t qs[WR], w[WR], ls; };  // on their way
constexpr int XDL8 = 12;  // wait states from the issue of an MFMA of 8 passes to its results (CDNA 4 ISA, table 38)
D_ void load_block(BlockLoads& x, const Pass& a, uint32_t r0, uint32_t top, uint32_t lane) {  // rows r0 .. r0 + 7, those past `top` as `top`
  const uint32_t n = lane & 31, h = lane >> 5, g = n >> 2 & 1, i = (n >> 3) * 4 + (n & 3);  // MFMA row n: value i of row 2 p + g
  sfor<0, WR>([&](auto t) {
    const uint32_t r = min(r0 + (t & ~1) + g, top), head = (t & 1) * 16 + i;
    sfor<0, 2>([&](auto kt) { x.q[t][kt] = *(const v4i*)(a.q + (uint64_t)r * 2048 + head * 64 + (kt * 2 + h) * 16); }); x.qs[t] = ((const uint16_t*)a.qs)[(uint64_t)r * 64 + h * 32 + head];
    x.w[t] = a.w[(uint64_t)min(r0 + (t & ~1) + h, top) * 32 + (t & 1) * 16 + (lane & 15)];
  });
  const uint64_t v = (uint64_t)min(r0 + i / DV * 2 + g, top) * DV + i % DV;  // value i of the linear term's item: vector i % 4 of the pair i / 4
  sfor<0, 2>([&](auto kt) { const char* const f = a.lin + v * 96 + (kt * 2 + h) * 24; x.l[kt] = *(const Entry2*)f; x.l_[kt] = *(const v2i*)(f + 16); }); x.ls = ((const uint32_t*)a.lins)[v];
}
D_ void block_landed(Block& b, BlockLoads& x, uint32_t lane) {  // after a wait for all of them
  sfor<0, WR>([&](auto t) { landed(x.q[t][0]); landed(x.q[t][1]); landed(x.qs[t]); landed(x.w[t]); b.q[t][0] = x.q[t][0]; b.q[t][1] = x.q[t][1]; b.w[t] = __builtin_bit_cast(float, x.w[t] << 16); landed(b.w[t]); });
  sfor<0, NP>([&](auto p) { b.qs[p] = x.qs[2 * p] | x.qs[2 * p + 1] << 16; landed(b.qs[p]); });
  landed(x.ls); b.ls = x.ls >> (lane >> 5) * 8; landed(b.ls);  // the two scales in bytes 0 and 2
  sfor<0, 2>([&](auto kt) { landed(x.l[kt]); landed(x.l_[kt]); const v4i u = x.l[kt]; const v2i v = x.l_[kt]; b.l[kt] = (v6i){u.x, u.y, u.z, u.w, v.x, v.y}; landed(b.l[kt]); });
}
// acc = a b or acc += a b. A in E2M1 (v4i) or E2M3 (v6i), B in E2M1, a scale for each 32 dims: bytes SA and SB of the registers sa and sb.
template <bool MORE, int SA, int SB, class A> D_ void mfma(v16f& acc, A a, v4i b, int sa, int sb) {
#define MFMA4(C) "v_mfma_scale_f32_32x32x64_f8f6f4 %0, %1, %2, " C ", %3, %4 op_sel:[%5,%6,0] op_sel_hi:[%7,%8,0] cbsz:%9 blgp:4"
#define MFMA4_IN "v"(a), "v"(b), "v"(sa), "v"(sb), "i"(SA & 1), "i"(SB & 1), "i"(SA >> 1), "i"(SB >> 1), "i"(sizeof(A) > 16 ? 2 : 4)
  if constexpr (MORE) asm volatile(MFMA4("%0") : "+&v"(acc) : MFMA4_IN); else asm volatile(MFMA4("0") : "=&v"(acc) : MFMA4_IN);
}
// c += w[i] |x[i]| for the values 0-3 and 4-15 of an item, lane i of every 16 holding w[i]; and for item 0 the sum of each pair's four vectors. One assembly statement a
// piece: LLVM puts an s_nop between two statements of which one reads what the other wrote.
#define ABS4(I, X) "v_fmac_f32_dpp %0, %1, |%" X "| row_newbcast:" I " row_mask:0xf bank_mask:0xf\n\t"
D_ void fold_heads1(float& c, float w, const v16f& x) { asm volatile(ABS4("0", "2") ABS4("1", "3") ABS4("2", "4") ABS4("3", "5") : "+v"(c) : "v"(w), "v"(x[0]), "v"(x[1]), "v"(x[2]), "v"(x[3])); }
D_ void fold_heads2(float& c, float w, const v16f& x) {
  asm volatile(ABS4("4", "2") ABS4("5", "3") ABS4("6", "4") ABS4("7", "5") ABS4("8", "6") ABS4("9", "7") ABS4("10", "8") ABS4("11", "9") ABS4("12", "10") ABS4("13", "11") ABS4("14", "12") ABS4("15", "13")
               : "+v"(c) : "v"(w), "v"(x[4]), "v"(x[5]), "v"(x[6]), "v"(x[7]), "v"(x[8]), "v"(x[9]), "v"(x[10]), "v"(x[11]), "v"(x[12]), "v"(x[13]), "v"(x[14]), "v"(x[15]));
}
D_ void fold_linear1(float (&c)[NP], const v16f& x) {
  asm volatile("v_add_f32_e32 %0, %4, %5\n\tv_add_f32_e32 %1, %6, %7\n\tv_add_f32_e32 %2, %8, %9\n\tv_add_f32_e32 %3, %10, %11" : "=&v"(c[0]), "=&v"(c[1]), "=&v"(c[2]), "=&v"(c[3])
               : "v"(x[0]), "v"(x[1]), "v"(x[4]), "v"(x[5]), "v"(x[8]), "v"(x[9]), "v"(x[12]), "v"(x[13]));
}
D_ void fold_linear2(float (&c)[NP], const v16f& x) {
  asm volatile("v_add_f32_e32 %0, %0, %4\n\tv_add_f32_e32 %1, %1, %5\n\tv_add_f32_e32 %2, %2, %6\n\tv_add_f32_e32 %3, %3, %7\n\tv_add_f32_e32 %0, %0, %8\n\tv_add_f32_e32 %1, %1, %9\n\tv_add_f32_e32 %2, %2, %10\n\tv_add_f32_e32 %3, %3, %11"
               : "+v"(c[0]), "+v"(c[1]), "+v"(c[2]), "+v"(c[3]) : "v"(x[2]), "v"(x[6]), "v"(x[10]), "v"(x[14]), "v"(x[3]), "v"(x[7]), "v"(x[11]), "v"(x[15]));
}
template <int N> D_ void wait_states() { if constexpr (N > 0) nops<N>(); }
struct Sums { v16f acc[2]; float c[NP]; };
template <int I> D_ void fold1(Sums& s, const Block& b, const v16f& x) { if constexpr (I == 0) fold_linear1(s.c, x); else fold_heads1(s.c[(I - 1) / 2], b.w[I - 1], x); }
template <int I> D_ void fold2(Sums& s, const Block& b, const v16f& x) { if constexpr (I == 0) fold_linear2(s.c, x); else fold_heads2(s.c[(I - 1) / 2], b.w[I - 1], x); }
// The block against a tile of 32 keys, k[kt] a lane's 16 bytes of dims 64 kt .. 64 kt + 63, whose scales are bytes J and 2 + J of `scale`. T: the tile's place in the loop,
// as each has nine items and the two accumulators take turns. An item's MFMAs issue around the fold of the item before: while one runs, the waves of a SIMD share one
// vector instruction every 4 cycles, and those are the limit. leave(p) comes when s.c[p] is the sum of pair p, for p = 3 in the NEXT tile; after(i) behind item i.
template <int T, int J, class Leave, class After> D_ void score(Sums& s, const Block& b, const v4i (&k)[2], int scale, Leave&& leave, After&& after) {
  sfor<0, ITEMS>([&](auto i) INLINE {
    constexpr int C = (T + i) & 1, P = C ^ 1, F = (i + ITEMS - 1) % ITEMS, before = (i + ITEMS - 2) % ITEMS == 0 ? 8 : 12;  // F: the item to fold; vector instructions since its second MFMA
    if constexpr (i == 0) mfma<false, 0, J>(s.acc[C], b.l[0], k[0], b.ls, scale); else mfma<false, ((i - 1) & 1) * 2, J>(s.acc[C], b.q[i - 1][0], k[0], b.qs[(i - 1) / 2], scale);
    wait_states<XDL8 - 1 - before>(); fold1<F>(s, b, s.acc[P]);
    if constexpr (i == 0) mfma<true, 2, 2 + J>(s.acc[C], b.l[1], k[1], b.ls, scale); else mfma<true, ((i - 1) & 1) * 2 + 1, 2 + J>(s.acc[C], b.q[i - 1][1], k[1], b.qs[(i - 1) / 2], scale);
    fold2<F>(s, b, s.acc[P]);
    if constexpr (F > 0 && F % 2 == 0) leave(ic<F / 2 - 1>{});
    after(i);
  });
}
template <int T, class Leave> D_ void score_last(Sums& s, const Block& b, Leave&& leave) { nops<XDL8>(); fold1<ITEMS - 1>(s, b, s.acc[(T + ITEMS - 1) & 1]); fold2<ITEMS - 1>(s, b, s.acc[(T + ITEMS - 1) & 1]); leave(ic<NP - 1>{}); }
// Loads LLVM does not see: vmcnt is counted by hand. Past the descriptor's end they return 0, without traffic.
D_ v4i vload16(v4i rs, uint32_t vo, uint32_t so, uint32_t o) { v4i v; asm volatile(SGPR_GAP "buffer_load_dwordx4 %0, %1, %2, %3 offen offset:%4" : "=&v"(v) : "v"(vo), "s"(rs), "s"(so), "i"(o) : "memory"); return v; }
D_ int vload4(v4i rs, uint32_t vo, uint32_t so) { int v; asm volatile(SGPR_GAP "buffer_load_dword %0, %1, %2, %3 offen" : "=&v"(v) : "v"(vo), "s"(rs), "s"(so) : "memory"); return v; }
D_ uint32_t sload1(v4i rs, uint32_t so) { uint32_t v; asm volatile("s_buffer_load_dword %0, %1, %2" : "=&s"(v) : "s"(rs), "s"(rfl(so)) : "memory"); return v; }
D_ void vmwait0() { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); }
// A group of 64 keys in registers, two tiles: five loads from its 4 KB of values and 256 bytes of scales.
struct Step { v4i k[2][2]; int s; }; constexpr int NL = 5;
D_ void ask_step(Step& x, v4i rk, v4i rs, uint32_t v16, uint32_t v4, uint32_t kv, uint32_t ks) { sfor<0, 2>([&](auto j) { sfor<0, 2>([&](auto kt) { x.k[j][kt] = vload16(rk, v16, kv, kt * 2048 + j * 512); }); }); x.s = vload4(rs, v4, ks); }
D_ void step_landed(Step& x) { sfor<0, 2>([&](auto j) { landed(x.k[j][0]); landed(x.k[j][1]); }); landed(x.s); }

// ---------------------------------------------------------------------------------------------------------------------------------- threshold
// Of the sample's logits a lane computes for a pair of rows it keeps the largest, in order: 32 lanes a row. The threshold is the 85th best of all or so, not three a lane.
constexpr int KEEP = 4, MERGED = 6;  // values a lane keeps in a task, and of all tasks of a block
#define DOWN(I, J) "v_med3_f32 %" J ", %" I ", %" J ", %[v]\n\t"  // place J of the ordered list once v is in: v ranks among places I and J, or passes them by
D_ void insert(float (&a)[4], float v) { asm volatile(DOWN("2", "3") DOWN("1", "2") DOWN("0", "1") "v_max_f32_e32 %0, %0, %[v]" : "+v"(a[0]), "+v"(a[1]), "+v"(a[2]), "+v"(a[3]) : [v] "v"(v)); }
D_ void insert(float (&a)[6], float v) {
  asm volatile(DOWN("4", "5") DOWN("3", "4") DOWN("2", "3") DOWN("1", "2") DOWN("0", "1") "v_max_f32_e32 %0, %0, %[v]" : "+v"(a[0]), "+v"(a[1]), "+v"(a[2]), "+v"(a[3]), "+v"(a[4]), "+v"(a[5]) : [v] "v"(v));
}
// For the rows of lanes 0-31 and 32-63: at most the m-th largest of all values the lanes keep, and how many reach it: the m-th itself where these are more than m, since several are equal, and
// else a number between it and the next one down, no more than 1/256 below it. It lies between the least and the greatest of the lanes' own values number (m - 1) / 32, counted from 0: every
// lane has one more at or above the least, and none as many above the greatest.
template <int N> D_ void mth_of_lanes(const float (&a)[N], uint32_t m, uint32_t h, float (&out)[2], uint32_t (&reach)[2]) {
  uint32_t o[N], lo = 0; sfor<0, N>([&](auto i) { o[i] = order_of(a[i]); if (i == min((m - 1) / 32, (uint32_t)N - 1)) lo = o[i]; }); uint32_t hi = lo;
  sfor<0, 4>([&](auto i) { hi = max(hi, (uint32_t)__builtin_amdgcn_update_dpp(0u, hi, 0x110 | 1 << i, 0xf, 0xf, 0)); lo = min(lo, (uint32_t)__builtin_amdgcn_update_dpp(~0u, lo, 0x110 | 1 << i, 0xf, 0xf, 0)); });
  uint32_t x[2] = {min(lane_of(lo, 15), lane_of(lo, 31)), min(lane_of(lo, 47), lane_of(lo, 63))}; const uint32_t far = max(max(lane_of(hi, 15), lane_of(hi, 31)) - x[0], max(lane_of(hi, 47), lane_of(hi, 63)) - x[1]);
  auto count_at = [&](const uint32_t (&y)[2], uint32_t (&n)[2]) INLINE {
    const uint32_t z = h ? y[1] : y[0]; n[0] = n[1] = 0; sfor<0, N>([&](auto i) { const uint64_t g = ballot(o[i] >= z); n[0] += __builtin_popcount((uint32_t)g); n[1] += __builtin_popcount((uint32_t)(g >> 32)); });
  };
  auto try_bit = [&](int bit) INLINE {  // max: past the largest number y starts again at 0
    const uint32_t y[2] = {x[0] + (1u << bit), x[1] + (1u << bit)}; uint32_t n[2]; count_at(y, n);
    x[0] = n[0] < m ? x[0] : max(x[0], y[0]); reach[0] = n[0] < m ? reach[0] : min(reach[0], n[0]); x[1] = n[1] < m ? x[1] : max(x[1], y[1]); reach[1] = n[1] < m ? reach[1] : min(reach[1], n[1]);
  };
  int bit = 31 - __builtin_clz(far | 1); reach[0] = reach[1] = ~0u;  // not known
  for (; bit >= 15; --bit) try_bit(bit);
  for (; bit >= 0 && max(reach[0], reach[1]) > m; --bit) try_bit(bit);
  if (__builtin_expect(max(reach[0], reach[1]) == ~0u, 0)) count_at(x, reach);
  out[0] = value_of(x[0]); out[1] = value_of(x[1]);
}
// The dies have a 2nd level cache each: what one writes another reads only if the store passes it and the load does too. (An atomic with acquire and release would write
// back and drop the whole cache, a task's.)
D_ void store_shared(void* p, uint32_t at, v4f v) { asm volatile("global_store_dwordx4 %0, %1, %2 sc1" :: "v"(at), "v"(v), "s"(p) : "memory"); }
D_ v4f load_shared(const void* p, uint32_t at) { v4f v; asm volatile("global_load_dwordx4 %0, %1, %2 sc1" : "=&v"(v) : "v"(at), "s"(p) : "memory"); return v; }
// A workgroup is a task: some groups of the sample against a block, all blocks of a request against the same groups first. (Not a queue: a thousand waves that ask one
// counter for the next task wait 17 ns each for each other.) The task that ends last of a block, which `done` tells, takes the values of all and finds the thresholds.
// Those values also show a crowd at a row's threshold (prefill_threshold.h), but not how large it is, as a lane keeps few. So that task then looks at all of the block's sample once more.
extern "C" __global__ __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(2, 2))) void index_topk4_threshold(Pass a) {
  const uint32_t lane = threadIdx.x, n = lane & 31, h = lane >> 5, part = a.part; const Requests p = requests_of(a, lane);
  const uint32_t tasks_to = up_to(p.blocks * max((p.groups + part - 1) / part, 1u), lane), all = lane_of(p.group0 + p.groups, 63); uint32_t i_ = blockIdx.x; if (i_ >= lane_of(tasks_to, 63)) return;
  const uint32_t b = request_of(i_, tasks_to); if (b) i_ -= lane_of(tasks_to, b - 1);
  const uint32_t nb = lane_of(p.blocks, b), nth = i_ / nb, kb = i_ - nth * nb, blk = lane_of(p.first, b) + kb, r0 = lane_of(p.q0, b) + kb * WR, top = lane_of(p.q1, b) - 1, stretch = lane_of(p.stretch, b);
  // The rows, and the sample as if the block saw all of it: what is too much is seen from `span`, the keys all its rows see.
  const uint32_t from = nth * part, group0 = lane_of(p.group0, b), upto = min(from + part, lane_of(p.groups, b)); const int* const end = a.end + r0;
  const v4i rk = mkrsrc((uint64_t)a.skv, all * 4096), rs = mkrsrc((uint64_t)a.sks, all * 256); const uint32_t v16 = h * 1024 + n * 16, v4 = lane * 4; const float never = __builtin_nanf("");
  const int seen = *end; BlockLoads in; load_block(in, a, r0, top, lane);
  Step step[NS]; auto request = [&](uint32_t i, uint32_t to, Step& x) INLINE { const uint32_t g = i < to ? group0 + i : all; ask_step(x, rk, rs, v16, v4, rfl(g * 4096), rfl(g * 256)); };
  sfor<0, NS - 1>([&](auto i) { request(from + i, upto, step[i]); });
  Block row; vmwait<(NS - 2) * NL>(); block_landed(row, in, lane);
  const uint32_t span = rfl(max(seen, 0)), samples = span / stretch, groups = (samples + 63) / 64, parts = span <= LIST_ALL ? 1 : (groups + part - 1) / part;
  if (nth >= parts || span <= LIST_ALL) {  // a row of at most K keys lists none: it gets them all
    vmwait0(); sfor<0, NS>([&](auto i) { step_landed(step[i]); }); if (nth == 0 && lane < WR && r0 + lane <= top) a.thr[r0 + lane] = plain_bar(bits_of(a.end[r0 + lane] <= (int)a.K ? never : -__builtin_inff())); return;
  }
  Sums s; asm volatile("" : "=v"(s.acc[0]), "=v"(s.acc[1])); float best[NP][KEEP]; sfor<0, NP>([&](auto q) { s.c[q] = never; landed(s.c[q]); sfor<0, KEEP>([&](auto i) { best[q][i] = -__builtin_inff(); landed(best[q][i]); }); });
  // The block against groups g .. g + cnt - 1 of the sample; the first NS - 1 are on their way, and none from `to` on is asked for. NaN has to pass `leave` by: the tile before the first, and keys that are none.
  auto look = [&](uint32_t g, uint32_t to, int cnt, auto&& leave) INLINE {
    auto turn = [&](int i, auto slot) INLINE {
      Step& x = step[slot]; vmwait<(NS - 2) * NL>(); step_landed(x);
      if (__builtin_expect(g + i + 1 == groups, 0)) { const uint32_t y = sample_at(g + i, n); x.s |= (y >= samples ? 0x00ff00ff : 0) | (y + 32 >= samples ? 0xff00ff00 : 0); landed(x.s); }  // past the block's keys: scales that make the logit NaN
      sfor<0, 2>([&](auto j) INLINE { score<j, j>(s, row, x.k[j], x.s, leave, [&](auto it) INLINE { if constexpr (it == 1 && j == 0) request(g + i + NS - 1, to, step[(slot + NS - 1) % NS]); }); });
    };
    for (int i = 0; i < cnt; i += NS) sfor<0, NS>([&](auto slot) INLINE { if (i + slot < cnt) turn(i + slot, slot); });
    score_last<1>(s, row, leave); vmwait0(); sfor<0, NS>([&](auto i) { step_landed(step[i]); });
  };
  look(from, upto, min(groups - from, part), [&](auto q) INLINE { insert(best[q], s.c[q]); });
  // The threshold is the sample's `want`-th best: SIGMAS standard deviations of the count of K best keys in it further down than their mean.
  const float mean = (float)a.K * (float)samples / (float)span; const uint32_t want = min((uint32_t)(mean + SIGMAS * __builtin_sqrtf(mean)) + 3, samples);
  float mine[NP]; Bar bar[NP]; uint32_t crowds = 0;  // of the lane's row of each pair; the rows whose threshold CROWD values more reach than were wanted, a bit each
  auto settle = [&](auto q, const auto& kept) INLINE { float t[2]; uint32_t reach[2]; mth_of_lanes(kept, want, h, t, reach); mine[q] = h ? t[1] : t[0]; bar[q] = plain_bar(bits_of(mine[q])); sfor<0, 2>([&](auto r) { crowds |= (uint32_t)(reach[r] >= want + CROWD) << (2 * q + r); }); };
  if (parts == 1) sfor<0, NP>([&](auto q) INLINE { settle(q, best[q]); });
  else {
    v4f* const box = (v4f*)(a.lists + (uint64_t)blk * NP * CAP);  // [parts, NP, 64], where the block's lists come later
    sfor<0, NP>([&](auto q) { store_shared(box, ((nth * NP + q) * 64 + lane) * 16, (v4f){best[q][0], best[q][1], best[q][2], best[q][3]}); }); vmwait0();
    if (next_task(a.done + blk, lane) + 1 < parts) return;
    float m[NP][MERGED]; sfor<0, NP>([&](auto q) { sfor<0, MERGED>([&](auto i) { m[q][i] = -__builtin_inff(); }); });
    for (uint32_t u = 0; u < parts; u += 4) {
      v4f v[4][NP]; sfor<0, 4>([&](auto i) { sfor<0, NP>([&](auto q) { v[i][q] = load_shared(box, ((min(u + i, parts - 1) * NP + q) * 64 + lane) * 16); }); }); vmwait0();
      sfor<0, 4>([&](auto i) { sfor<0, NP>([&](auto q) { landed(v[i][q]); if (u + i < parts) sfor<0, KEEP>([&](auto k) { insert(m[q], v[i][q][0 + k]); }); }); });
    }
    sfor<0, NP>([&](auto q) INLINE { settle(q, m[q]); });
  }
  if (__builtin_expect(crowds, 0)) {
    uint32_t first = r0; landed_s(first); BlockLoads once_more; load_block(once_more, a, first, top, lane); sfor<0, NS - 1>([&](auto i) { request(i, groups, step[i]); }); vmwait<(NS - 2) * NL>(); block_landed(row, once_more, lane);  // the lanes' values took the rows' registers
    uint32_t above[NP], reached[NP]; sfor<0, NP>([&](auto q) { above[q] = reached[q] = 0; s.c[q] = never; landed(s.c[q]); });
    look(0, groups, groups, [&](auto q) INLINE { above[q] += s.c[q] > mine[q]; reached[q] += s.c[q] >= mine[q]; });
    auto total = [&](uint32_t v) { sfor<0, 4>([&](auto i) { v += __builtin_amdgcn_update_dpp(0u, v, 0x110 | 1 << i, 0xf, 0xf, 0); }); const uint32_t even = lane_of(v, 15) + lane_of(v, 31), odd = lane_of(v, 47) + lane_of(v, 63); return h ? odd : even; };
    sfor<0, NP>([&](auto q) INLINE {
      const uint32_t x = total(above[q]), y = total(reached[q]); if (crowds >> (2 * q + h) & 1) bar[q] = crowd_bar(bits_of(mine[q]), want, x, y);
    });
  }
  sfor<0, NP>([&](auto q) { if (n == 0 && r0 + 2 * q + h <= top) a.thr[r0 + 2 * q + h] = bar[q]; });
}

// --------------------------------------------------------------------------------------------------------------------------------------- scan
static __shared__ Entry lds_hold[NP][HOLD] __attribute__((aligned(16)));
// What a task needs of the requests, in LDS as it is asked for between tasks only: q0, q1, first and blocks; the blocks that come last, in short tasks; the cuts, 2^cut for
// a long task and 2^cut_late for a short one; the tasks of each queue up to and with this request's, the long ones and then the short ones.
struct Plan { uint32_t q0[64], q1[64], first[64], blocks[64], late[64], cut[64], cut_late[64], to[64], to_late[64]; };
static __shared__ Plan plan;
// A task: a block against one of 2^e interleaved cuts of the keys, steps s0, s0 + 2^e, .. of 64. A queue for each die holds the cuts that are its number modulo 8, so that
// the 2nd level caches share the keys among them; a workgroup whose queue is empty goes on to the next, since the dies are not equally fast.
extern "C" __global__ __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(2, 2))) void index_topk4_scan(Pass a) {
  const uint32_t lane = threadIdx.x, n = lane & 31, h = lane >> 5; const Requests p = requests_of(a, lane);
  uint32_t long_tasks, tasks;
  {
    const uint32_t steps = (p.keys + 63) / 64, share = lane_of(up_to(p.blocks * steps, lane), 63) / WORKERS, longest = min(max(share / TASKS, 32u), 256u); uint32_t e = 0; while (ballot((steps >> e) > longest)) e += (steps >> e) > longest;
    const uint32_t late = p.blocks / FINE, e_late = min(e + 2, max(e, (uint32_t)(31 - __builtin_clz(steps / 8 | 1))));  // no cut of fewer than eight steps
    auto tasks_of = [](uint32_t blocks, uint32_t e) INLINE { return e < 3 ? ((blocks << e) + 7) / 8 : blocks << (e - 3); };  // in each queue
    const uint32_t to = up_to(tasks_of(p.blocks - late, e), lane); long_tasks = lane_of(to, 63); const uint32_t to_late = long_tasks + up_to(tasks_of(late, e_late), lane); tasks = lane_of(to_late, 63);
    plan.q0[lane] = p.q0; plan.q1[lane] = p.q1; plan.first[lane] = p.first; plan.blocks[lane] = p.blocks; plan.late[lane] = late; plan.cut[lane] = e; plan.cut_late[lane] = e_late; plan.to[lane] = to; plan.to_late[lane] = to_late;
  }
  const v4i rk = mkrsrc((uint64_t)a.kv, a.groups * 4096), rs = mkrsrc((uint64_t)a.ks, a.groups * 256); const uint32_t per = (1u << a.shift) - 1, v16 = h * 1024 + n * 16, v4 = lane * 4; const float never = __builtin_nanf("");
  uint32_t hold[NP]; sfor<0, NP>([&](auto q) { hold[q] = rfl((uint32_t)(uintptr_t)&lds_hold[q][0]); });
  uint32_t die = blockIdx.x % DIES;
  for (uint32_t empty = 0; empty < DIES;) {
    uint32_t* const queue = a.queue + die * QUEUE;
    const uint32_t task = empty && __hip_atomic_load(queue, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >= tasks ? tasks : next_task(queue, lane);  // an atomic operation on one word takes 17 ns, whoever finds nothing holds up the last tasks
    if (task >= tasks) { die = (die + 1) % DIES; ++empty; continue; }
    const bool late = task >= long_tasks; const LDSP uint32_t* const to = (const LDSP uint32_t*)(late ? &plan.to_late[0] : &plan.to[0]); const uint32_t b = request_of(task, to[lane]);
    const uint32_t i_ = rfl(task - (b ? to[b - 1] : late ? long_tasks : 0u)), e = rfl(late ? plan.cut_late[b] : plan.cut[b]), end = rfl(late ? plan.late[b] : plan.blocks[b]), some = late ? end : end - rfl(plan.late[b]);  // blocks end - some .. end - 1
    const uint32_t nth = e < 3 ? (i_ * DIES + die) >> e : i_ % some; if (nth >= some) continue;  // the longest rows first, a cut at a time
    const uint32_t s0 = e < 3 ? (i_ * DIES + die) & ((1u << e) - 1) : i_ / some * DIES + die, kb = end - 1 - nth, r0 = rfl(plan.q0[b]) + kb * WR, top = rfl(plan.q1[b]) - 1, pair = (rfl(plan.first[b]) + kb) * NP;
    // ---- the rows, their ends and the table's first entries, asked for before anything waits
    const v4i table = mkrsrc((uint64_t)(a.table + (uint64_t)b * a.width), a.width * 4); auto lookup = [&](int i) INLINE { return sload1(table, (s0 + ((uint32_t)i << e)) >> a.shift << 2); };
    uint32_t page[NS]; sfor<0, NS>([&](auto i) { page[i] = lookup(i); });
    float th[NP]; uint32_t lim[NP]; int en[NP]; sfor<0, NP>([&](auto q) { const uint32_t r = min(r0 + 2 * q + h, top); const Bar t = a.thr[r]; th[q] = float_of(t.low); lim[q] = t.limit; en[q] = a.end[r]; }); BlockLoads in; load_block(in, a, r0, top, lane);
    lgkm0(); sfor<0, NS>([&](auto i) { landed_s(page[i]); }); uint32_t next = page[NS - 1];
    const int last = lane_of(en[NP - 1], 32), clean = lane_of(en[0], 0) / 64, steps = (last + 63) / 64, cnt = (steps - (int)s0 + (1 << e) - 1) >> e;  // from step `clean` on not every row sees all
    if ((int)s0 >= steps || last <= (int)a.K) continue;
    Step step[NS]; constexpr int N = (NS - 2) * NL;  // loads younger than a step's when it is waited for
    auto request = [&](int i, Step& x, uint32_t entry) INLINE {  // no entry behind the rows' last block is followed
      const bool live = i < cnt; const uint32_t g = entry << a.shift | (s0 + ((uint32_t)i << e) & per); ask_step(x, rk, rs, v16, v4, rfl(live ? g * 4096 : a.groups * 4096), rfl(live ? g * 256 : a.groups * 256));
    };
    sfor<0, NS - 1>([&](auto i) { request(i, step[i], page[i]); });
    // ---- the buffers: entries of pair q at hold[q] .. at[q]
    uint32_t at[NP]; sfor<0, NP>([&](auto q) { at[q] = hold[q]; });
    auto flush = [&](auto q) INLINE {  // CHUNK entries to the list, the rest to the front
      uint32_t to = 0; if (lane == 0) to = __hip_atomic_fetch_add(a.counts + pair + q, CHUNK, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); to = rfl(to); LDSP v4i* const l = (LDSP v4i*)hold[q];
      if (to + CHUNK <= CAP) sfor<0, CHUNK / 128>([&](auto c) { ((Entry2*)(a.lists + (uint64_t)(pair + q) * CAP + to))[c * 64 + lane] = l[c * 64 + lane]; });
      l[lane] = l[CHUNK / 2 + lane]; at[q] -= CHUNK * 8;
    };
    const int slow = ballot((lim[0] & lim[1] & lim[2] & lim[3]) != NO_CROWD) ? 0 : clean;  // from step `slow` on each tile has thresholds of its own: all of them where a row has a crowd
    // ---- the loop. now: the thresholds of the tile at hand; pair 3's comparison comes in the next tile, so it has one for each tile of a step, and so has the id.
    Block row; vmwait<N>(); block_landed(row, in, lane);
    Sums s; asm volatile("" : "=v"(s.acc[0]), "=v"(s.acc[1])); sfor<0, NP>([&](auto q) { s.c[q] = 0; if (r0 + 2 * q + h > top) th[q] = never; landed(th[q]); });
    float now[NP - 1], now3[2] = {th[NP - 1], never}; uint32_t id[2] = {0, 0}; const uint32_t odd = n | h << 31; sfor<0, NP - 1>([&](auto q) { now[q] = th[q]; landed(now[q]); }); landed(now3[0]); landed(now3[1]);
    auto leave = [&](auto j, auto q) INLINE { if constexpr (q == NP - 1) append(s.c[q], now3[j ^ 1], id[j ^ 1], at[q]); else append(s.c[q], now[q], id[j], at[q]); };
    auto tile = [&](int i, auto slot, auto j) INLINE {
      const int k = s0 + ((uint32_t)i << e), key = k * 64 + j * 32; Step& x = step[slot];
      if constexpr (j == 0) { vmwait<N>(); step_landed(x); lgkm0(); landed_s(next); }
      id[j] = rfl(key) + odd; landed(id[j]);
      if (__builtin_expect(k >= slow, 0)) {
        float t[NP]; const uint32_t number = number_of(k * 2 + j, n); sfor<0, NP>([&](auto q) { t[q] = float_of(bar_for(bits_of(th[q]), lim[q], number)); });
        if (k >= clean) { const int y = key + n; sfor<0, NP>([&](auto q) { t[q] = y < en[q] ? t[q] : never; }); }
        sfor<0, NP - 1>([&](auto q) { now[q] = t[q]; }); now3[j] = t[NP - 1];
      } else if constexpr (j == 1 && slot == 0) { if (i == 0) now3[1] = th[NP - 1]; }
      score<j, j>(s, row, x.k[j], x.s, [&](auto q) INLINE { leave(j, q); }, [&](auto it) INLINE { if constexpr (it == 1 && j == 0) { request(i + NS - 1, step[(slot + NS - 1) % NS], next); next = lookup(i + NS); } });  // the registers of the step before are free
    };
    for (int i = 0; i < cnt; i += NS)
      sfor<0, NS>([&](auto slot) INLINE {
        if (i + slot < cnt) {
          tile(i + slot, slot, ic<0>{}); tile(i + slot, slot, ic<1>{});
          sfor<0, NP>([&](auto q) INLINE { if (__builtin_expect(at[q] >= hold[q] + CHUNK * 8, 0)) flush(q); });
        }
      });
    score_last<1>(s, row, [&](auto q) INLINE { leave(ic<0>{}, q); });
    lgkm0(); landed_s(next); vmwait0(); sfor<0, NS>([&](auto i) { step_landed(step[i]); });
    // ---- what is left of the four buffers, their places from one atomic instruction
    uint32_t m[NP]; sfor<0, NP>([&](auto q) { m[q] = (at[q] - hold[q]) / 8; });
    uint32_t place = 0; if (lane < NP) place = __hip_atomic_fetch_add(a.counts + pair + lane, lane == 0 ? m[0] : lane == 1 ? m[1] : lane == 2 ? m[2] : m[3], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    sfor<0, NP>([&](auto q) INLINE { const uint32_t to = lane_of(place, q); const LDSP Entry* const l = (const LDSP Entry*)hold[q]; if (to + m[q] <= CAP) for (uint32_t i = lane; i < m[q]; i += 64) a.lists[(uint64_t)(pair + q) * CAP + to + i] = l[i]; });
  }
}

// -------------------------------------------------------------------------------------------------------------------------------------- final
D_ void swap_add(float& x, float& y) { asm volatile("s_nop 1\n\tv_permlane32_swap_b32 %0, %1\n\ts_nop 0\n\tv_add_f32_e32 %0, %0, %1" : "+&v"(x), "+&v"(y)); }  // lanes 0-31 leave with x's halves added, lanes 32-63 with y's
// Row `row` from all its keys, scored again by relu and multiply-add, as the source of the selection: from the same threshold if its list ran over, else from two octaves
// below, and if need be from the lowest order, where NaN goes too.
D_ void select_again(const Pass& a, uint32_t row, bool over, uint32_t lane, uint32_t wv) {
  const uint32_t h = lane >> 5, n = lane & 31, b = rfl(__builtin_ctzll(ballot(row < (uint32_t)a.start[min(lane + 1, a.B)]))), per = (1u << a.shift) - 1; const int len[2] = {max(a.end[row], 0), 0}; const int* const table = a.table + (uint64_t)b * a.width;
  const uint32_t low = order_of(float_of(threshold_of(a.thr[row])) * 0.5f); uint32_t base = over ? low : low > 1u << 24 ? low - (1u << 24) : 0; bool open[2] = {true, false};
  v4i q[2]; sfor<0, 2>([&](auto kt) { q[kt] = *(const v4i*)(a.q + (uint64_t)row * 2048 + n * 64 + (kt * 2 + h) * 16); }); int qs = ((const uint16_t*)a.qs)[(uint64_t)row * 64 + lane];
  float w[16]; sfor<0, 16>([&](auto i) { w[i] = __builtin_bit_cast(float, (uint32_t)a.w[(uint64_t)row * 32 + i / 4 * 8 + h * 4 + i % 4] << 16); });
  auto scored = [&](auto&& f) INLINE {  // groups of 64 keys, UK of a wave on their way
    constexpr int UK = 4; const uint32_t m = len[0], groups = (m + 63) / 64;
    for (uint32_t i = wv; i < groups; i += FT / 64 * UK) {
      v4i k[UK][2][2]; int s[UK];
      sfor<0, UK>([&](auto u) {
        const uint32_t j = min(i + u * (FT / 64), groups - 1), g = (uint32_t)table[j >> a.shift] << a.shift | (j & per); const char* const at = a.kv + (uint64_t)g * 4096 + h * 1024 + n * 16;
        sfor<0, 2>([&](auto t) { sfor<0, 2>([&](auto kt) { k[u][t][kt] = *(const v4i*)(at + kt * 2048 + t * 512); }); }); s[u] = *(const int*)(a.ks + (uint64_t)g * 256 + lane * 4);
      });
      sfor<0, UK>([&](auto u) INLINE {
        const uint32_t j = i + u * (FT / 64); if (j >= groups) return; float x[2];
        sfor<0, 2>([&](auto t) {  // LLVM may move the operands: 2 wait states from that to the MFMA that reads them (CDNA 4 ISA, table 38)
          v4i k0 = k[u][t][0], k1 = k[u][t][1]; int sk = s[u], sq = qs; landed(k0); landed(k1); landed(sk); landed(sq); nops<2>(); v16f acc; mfma<false, 0, t>(acc, q[0], k0, sq, sk); mfma<true, 1, 2 + t>(acc, q[1], k1, sq, sk); nops<XDL8>(); landed(acc);
          x[t] = 0; sfor<0, 16>([&](auto y) { const float z = acc[0 + y]; x[t] = __builtin_fmaf(z < 0 ? 0.0f : z, w[y], x[t]); });  // NaN stays NaN
        });
        swap_add(x[0], x[1]); const float v = x[0]; const uint32_t key = j * 64 + lane, o = v == v ? order_of(v) : 0u; f(o - base, key, false, key < m && o >= base);
      });
    }
  };
  for (int go = 0; go < 2 && open[0]; ++go, base = 0) select(scored, [&](uint32_t, uint32_t i, uint32_t key) { a.ids[(uint64_t)row * a.stride + i] = (int)key; }, open, len, a.K, lane, wv);
}
extern "C" __global__ __launch_bounds__(FT) void index_topk4_final(Pass a) {
  const uint32_t lane = threadIdx.x & 63, wv = rfl(threadIdx.x >> 6), pair = blockIdx.x, rows = a.rows_of[pair / NP], r0 = (rows & 0xfffffff) + pair % NP * 2, end = (rows & 0xfffffff) + (rows >> 28) + 1;
  if (r0 >= end) return;
  const Bar t0 = a.thr[r0], t1 = a.thr[min(r0 + 1, end - 1)]; const bool crowd = rfl(t0.limit & t1.limit) != NO_CROWD; const uint32_t first = crowd ? CROWD_ORDER : 0u, base0 = order_of(float_of(threshold_of(t0))) - first, base1 = order_of(float_of(threshold_of(t1))) - first;
  const bool two = r0 + 1 < end; const uint32_t n = a.counts[pair]; const bool over = n > CAP; const Entry* const from = a.lists + (uint64_t)pair * CAP;
  const int len[2] = {max(a.end[r0], 0), max(a.end[min(r0 + 1, end - 1)], 0)}; bool open[2] = {len[0] > (int)a.K, two && len[1] > (int)a.K};  // rows still without ids
  sfor<0, 2>([&](auto r) { if (!open[r] && (r == 0 || two)) for (uint32_t i = threadIdx.x; i < a.K; i += FT) a.ids[(uint64_t)(r0 + r) * a.stride + i] = (int)i < len[r] ? (int)i : -1; });  // a row of at most K keys has them all
  if (!open[0] && !open[1]) return;
  if (!over) {
    auto listed = [&](auto&& f) INLINE {
      for (uint32_t i = wv * 64; i < n; i += FT * UN) {
        Entry e[UN]; sfor<0, UN>([&](auto u) { e[u] = from[min(i + u * FT + lane, n - 1)]; });
        sfor<0, UN>([&](auto u) INLINE { if (i + u * FT >= n) return; const bool odd = e[u].y < 0; f(order_of(__builtin_bit_cast(float, e[u].x)) - (odd ? base1 : base0), (uint32_t)e[u].y & ~ROW1, odd, i + u * FT + lane < n); });
      }
    };
    select(listed, [&](uint32_t r, uint32_t i, uint32_t key) { a.ids[(uint64_t)(r0 + r) * a.stride + i] = (int)key; }, open, len, a.K, lane, wv, crowd);
  }
  if (threadIdx.x < 2 && (threadIdx.x ? open[1] : open[0])) a.failed[__hip_atomic_fetch_add(a.counts + a.blocks * NP, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)] = (r0 + threadIdx.x) | (over ? ROW1 : 0u);
}
constexpr uint32_t RETRY = 256;  // workgroups that share the rows the threshold failed; without any they are gone at once
extern "C" __global__ __launch_bounds__(FT) __attribute__((amdgpu_waves_per_eu(2, 2))) void index_topk4_retry(Pass a) {
  const uint32_t lane = threadIdx.x & 63, wv = rfl(threadIdx.x >> 6), rows = a.counts[a.blocks * NP];
  for (uint32_t i = blockIdx.x; i < rows; i += RETRY) { const uint32_t row = rfl(a.failed[i]); select_again(a, row & ~ROW1, row >> 31, lane, wv); __syncthreads(); }
}
