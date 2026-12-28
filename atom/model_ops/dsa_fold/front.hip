// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// K3.1-Pro decode rows on gfx950: everything the qkv_a projection feeds, in one launch. x [M, 2272] bf16 is that projection's output,
// [q_a 1536 | kv_a 512 | k_rope 64 | index key 128 | index head weights 32].
//   q_proj, K-up:  q_a, normed, through q_proj [18432, 1536], BF16: 96 heads of 128 + 64. The 128 go through W_K [96, 512, 128], BF16 again, and with the 64,
//                  which K3.1-Pro gives no positional encoding, into q_out [M, 96, 512 + 64] fp8.
//   index query:   q_a, normed, through wq_b [4096, 1536], BF16, then fp8 with one fp32 scale a (row, head) of 128: qo [M, 32, 128]; the head weights take the
//                  scales: wo [M, 32] fp32.
//   rows:          kv_a, normed, and k_rope -> fp8 in the KV cache at slot[row]; the index key, LayerNorm, BF16, fp8 with a power-of-two scale -> its index page.
//                  None below slot 0. A value outside fp8's range saturates (AITER's cache kernel makes a NaN of one among the 64).
// Both products read the same rows and neither waits for the index scorer, so their 82 MB of weights are one stream and their start and end are paid once.
//
// 256 workgroups, one a CU: 192 take half of a q_proj head (96 columns), 64 half of an index head (64 columns), over all of K. Weights stream through a ring
// of DB blocks (KBLK k elements) in LDS, W_K behind q_proj's into the slots that come free; a wave a 16 rows streams these through a ring of its own. While
// the first weights are on their way, the CUs of each XCD norm the rows of q_a, one a wave, and hand them to each other through the XCD's L2: both products
// read what the norm's own launch would have written. The halves of a head share an XCD (ids 8 apart) and meet on flags there too: q_proj's swap their BF16
// columns, each then makes half of the K-up's outputs; the index's swap each row's largest value, which sets its scale. A loader wave of workgroup r < M then
// makes row r's cache entries. The two halves of a head must be resident together: they wait for each other.
// MFMA: rows are src0, weights src1: lane L holds rows 4 (L / 16) .. + 3 against weight row c = L % 16 of a fragment. Neighbouring columns go to STEP
// fragments: number STEP i + j holds the weight rows 16 STEP i + STEP c + j, so a lane has STEP neighbours of each of its rows, 2 for q_proj, 4 for the index.
#include "common.h"
#ifndef MR
#define MR 64  // rows, 64 or 128
#endif
constexpr int HEADS = 96, OUT = HEADS * 576;  // OUT: bytes a row of q_out [M, 96, 512 + 64] fp8
constexpr int K = 1536, KBLK = 64, KL = K / KBLK, KB = KBLK * 2, WROW = K * 2, CW = MR / 16;
#ifndef LW
#define LW (MR > 64 ? 2 : 3)  // loader waves
#endif
#ifndef DA
#define DA (MR > 64 ? 3 : 4)  // blocks in a wave's ring of rows
#endif
#ifndef DB
#define DB 8  // blocks in the ring
#endif
#ifndef PATIENCE
#define PATIENCE 64  // looks at the flags of its rows before a wave makes them itself, some 30-60 us
#endif
constexpr int QC = 96, IC = 64, WSLOT = QC * KB, ASLOT = 16 * KB, QGROUPS = 2 * HEADS, KUP_ROWS = 256;  // columns a workgroup; LDS bytes of a block of weights, of 16 rows
constexpr int PIECES = (KUP_ROWS * 256 + WSLOT - 1) / WSLOT, Q = WSLOT / 1024 / LW;  // slots W_K fills; loads a loader wave issues a slot
static_assert(KL % DB == 0 && PIECES <= DB && WSLOT % (LW * 1024) == 0, "ring");
constexpr int RING = DB * WSLOT, ROWS = CW * DA * ASLOT, FLAG_LINES = 256 * 64;  // bytes of the halves' flags; behind them one a row and XCD
static __shared__ __attribute__((aligned(1024))) char lds[RING + ROWS];

// RMSNorm with a gain of N * 512 BF16 values, chunk i of the row at i * 1024: put(i, values) takes 8 normed ones a lane for each chunk.
template <int N, class F> D_ void norm(const v4i* x, const char* gain, uint32_t lane, float eps, F put) {
  v4i g[N]; sfor<0, N>([&](auto i) { g[i] = get(gain + i * 1024 + lane * 16); });
  float sq = 0.f; sfor<0, N * 8>([&](auto i) { const float v = at16(x[i / 8], i % 8); sq += v * v; });
  const float rms = __builtin_amdgcn_rsqf(wave_sum(sq) / (N * 512) + eps);
  sfor<0, N>([&](auto i) { v8b o; sfor<0, 8>([&](auto e) { o[+e] = (__bf16)(at16(x[i], e) * rms * at16(g[i], e)); }); put(i, o); });
}

// The index key of a row: 8 values a lane in the first 16. The formula and its constants are those of the Triton kernel.
struct Pages { const float *k_gain, *k_bias; char* pages; uint32_t page_rows, page_row_bytes; float k_eps; };
D_ void key(const Pages& a, const char* k, long slot, uint32_t lane) {
  if (lane > 15) return;
  const v4i x = get(k + lane * 16); const float *g = a.k_gain + lane * 8, *b = a.k_bias + lane * 8;
  const v4f gn[2] = {*(const v4f*)g, *(const v4f*)(g + 4)}, bs[2] = {*(const v4f*)b, *(const v4f*)(b + 4)};
  auto add = [](float p, float q) { return p + q; }; auto top = [](float p, float q) { return __builtin_fmaxf(p, q); };
  float v[8], s = 0.f; sfor<0, 8>([&](auto i) { v[i] = at16(x, i); s += v[i]; });
  const float mean = reduce16(s, add) * (1.f / 128); s = 0.f;
  sfor<0, 8>([&](auto i) { v[i] -= mean; s += v[i] * v[i]; });
  const float r = __builtin_amdgcn_rsqf(reduce16(s, add) * (1.f / 128) + a.k_eps); float m = 0.f;
  sfor<0, 8>([&](auto i) { const float t = v[i] * r * bf(gn[i / 4][i % 4]); v[i] = bf(t + bf(bs[i / 4][i % 4])); m = __builtin_fmaxf(m, __builtin_fabsf(v[i])); });
  const float scale = exp2f(ceilf(log2f(__builtin_fmaxf(reduce16(m, top), 1.0e-4f) / 448.f))), inv = 1.f / scale;
  if (slot < 0) return;
  char* page = a.pages + slot / a.page_rows * (long)a.page_rows * a.page_row_bytes; const uint32_t at = slot % a.page_rows;
  const v2i o = {pack_fp8(sat(v[0] * inv), sat(v[1] * inv), sat(v[2] * inv), sat(v[3] * inv)), pack_fp8(sat(v[4] * inv), sat(v[5] * inv), sat(v[6] * inv), sat(v[7] * inv))};
  *(v2i*)(page + at / 16 * 2048 + (lane >> 1) * 256 + at % 16 * 16 + (lane & 1) * 8) = o;  // tiles of 16 rows x 16 columns
  if (lane == 0) *(float*)(page + a.page_rows * 128 + at * 4) = scale;
}

// Row `slot` of the KV cache [.., 512 + 64] fp8 from its bf16 values, 8 a lane.
D_ void cache_nope(char* kv, long slot, v4i x, float ik, uint32_t lane) { const v2i o = fp8x8(x, ik); if (slot >= 0) *(v2i*)(kv + slot * 576 + lane * 8) = o; }
D_ void cache_rope(char* kv, long slot, const char* kp, float ik, uint32_t lane) {
  if (lane < 8) { const v2i o = fp8x8(get(kp + lane * 16), ik); if (slot >= 0) *(v2i*)(kv + slot * 576 + 512 + lane * 8) = o; }
}

// The K-up of one head for 16 `tiles` rows from row0 and the 64 outputs from `column`: bf16 rows [.., 128] and weights [64, 128] in LDS, 256 bytes a row, chunk
// x of 16 bytes at x ^ c for the lanes' row c, so that eight lanes at a time hit different banks. Writes the head's q_out (oh) in fp8.
template <class T> D_ void k_up(char* oh, int head, int M, uint32_t column, int row0, uint32_t weights, uint32_t rows_at, float iq, uint32_t lane, T) {
  constexpr int tiles = T::value; const uint32_t c = lane & 15, kq = lane >> 4;
  // Rows past the last are outside the buffer: their stores are dropped, whole tiles of them skipped.
  const uint64_t oa = (uint64_t)oh; const uint32_t o_lo = rfl((uint32_t)oa), o_hi = rfl((uint32_t)(oa >> 32)), o_len = rfl(M * OUT - head * 576);
  const uint32_t at = kq * 4 * OUT + column + c * 4;
  const v2f iq2 = {iq, iq};
  v8b w[4][4], x[4], y[4]; v4f a[4], b[4];
  auto rows = [&](v8b (&o)[4], auto t, auto s) { o[s] = rd(rows_at + (t * 16 + c) * 256 + ((s * 4 + kq) ^ c) * 16); };
  sfor<0, 4>([&](auto s) { rows(x, std::integral_constant<int, 0>{}, s); sfor<0, 4>([&](auto j) { w[j][s] = rd(weights + (c * 4 + j) * 256 + ((s * 4 + kq) ^ c) * 16); }); });
  sched();
  // A tile's conversions, in 16 steps, run between the 16 MFMAs of the next one: an MFMA keeps its unit for four instructions.
  struct { v2b p, q; v2f l, h; int o; } u;
  auto convert = [&](auto t, auto i) {
    constexpr int e = i / 4, part = i % 4; auto cl = [](float v) { return __builtin_amdgcn_fmed3f(v, -448.f, 448.f); };
    auto up = [](v2b v) { const uint32_t z = __builtin_bit_cast(uint32_t, v); return (v2f){__builtin_bit_cast(float, z << 16), __builtin_bit_cast(float, z & 0xffff0000u)}; };
    if constexpr (part == 0) { u.p = __builtin_convertvector((v2f){a[0][e], a[1][e]}, v2b); u.q = __builtin_convertvector((v2f){a[2][e], a[3][e]}, v2b); u.l = up(u.p) * iq2; }
    if constexpr (part == 1) { u.h = up(u.q) * iq2; u.l.x = cl(u.l.x); u.l.y = cl(u.l.y); }
    if constexpr (part == 2) { u.h.x = cl(u.h.x); u.h.y = cl(u.h.y); u.o = __builtin_amdgcn_cvt_pk_fp8_f32(u.l.x, u.l.y, 0, false); }
    if constexpr (part == 3) { u.o = __builtin_amdgcn_cvt_pk_fp8_f32(u.h.x, u.h.y, u.o, true); __builtin_amdgcn_raw_buffer_store_b32(u.o, __builtin_amdgcn_make_buffer_rsrc((void*)((uint64_t)o_hi << 32 | o_lo), 0, o_len, (7 << 12) | (4 << 15)), at, (row0 + t * 16 + e) * OUT, 0); }
  };
  auto tile = [&](auto t, auto last) {  // tile t's products into b, tile t - 1 out of a, tile t + 1's rows on their way
    if constexpr (!last) sfor<0, 4>([&](auto s) { rows(y, std::integral_constant<int, t + 1>{}, s); });
    sfor<0, 16>([&](auto i) {
      constexpr int s = i / 4, j = i % 4;
      b[j] = mfma(x[s], w[j][s], s ? b[j] : (v4f)(0.f)); if constexpr (t > 0) convert(std::integral_constant<int, t - 1>{}, i); sched();
    });
    sfor<0, 4>([&](auto j) { a[j] = b[j]; x[j] = y[j]; });
  };
  auto from = [&](auto self, auto t) -> void {
    constexpr bool last = t == tiles - 1;
    tile(t, std::bool_constant<last>{});
    if constexpr (!last) if (row0 + t * 16 + 16 < M) return self(self, std::integral_constant<int, t + 1>{});
    sfor<0, 16>([&](auto i) { convert(t, i); });
  };
  from(from, std::integral_constant<int, 0>{});
}

struct Args {
  const char* x; uint32_t ldx, M;
  const char *wq, *wi, *wk, *q_gain, *kv_gain; char *q, *out, *kv, *qo; float* wo;
  const float *q_scale, *k_scale; const long* slot; long slots; Pages key; float eps, w_scale; char *flags; float* peaks; char* normed;  // normed: [8 XCDs, 128 rows, 1536] bf16
};

D_ void bar() { asm volatile("s_barrier" ::: "memory"); }
template <int N> D_ void vmwait() { asm volatile("s_waitcnt vmcnt(%0)" ::"i"(N) : "memory"); }

extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(64 * (CW + LW), 64 * (CW + LW)))) void front(Args a TS_ARG) {
  STAMPS stamp(0);
  const uint32_t lane = threadIdx.x & 63, wave = rfl(threadIdx.x >> 6), g = rfl(blockIdx.x), L0 = rfl((uint32_t)(uintptr_t)&lds[0]), M = a.M;
  const bool index = g >= QGROUPS; const uint32_t u = index ? g - QGROUPS : g;  // the halves of a head are neighbours on its XCD: if one has a CU, so has the other soon
  const uint32_t head = (u >> 4) * 8 + (u & 7), half = u >> 3 & 1, nc = index ? IC : QC, sh = index ? 2 : 1;
  const uint32_t turn = ((index ? 24 + half * 4 : half * 12) + head / 8) * KL / 32;  // the CUs of an XCD start at different blocks: they do not ask the L2 for the same rows at once
  const uint32_t row8 = lane >> 3, x8 = lane & 7;
  if (wave >= CW) {  // ------------------------------------------------ loader waves
    const uint32_t lw = wave - CW; const char* w0 = index ? a.wi + (uint64_t)(head * 128 + half * IC) * WROW : a.wq + (uint64_t)(head * 192 + half * QC) * WROW;
    const v4i rw = mkrsrc((uint64_t)w0, nc * WROW), rk = mkrsrc((uint64_t)a.wk + (uint64_t)(head * 2 + half) * 65536, 65536);
    uint32_t vo[Q];  // eight rows of a block, 128 bytes each
    sfor<0, Q>([&](auto q) { const uint32_t n = (q * LW + lw) * 8 + row8; vo[q] = n < nc ? n * WROW + ((x8 ^ (n >> sh & 7)) * 16) : OOR; });
    const int pieces = KL + (index ? 0 : PIECES);
    auto issue = [&](int n) {
      const uint32_t slot = L0 + n % DB * WSLOT;
      if (n < KL) { const uint32_t so = (n + turn) % KL * KB; sfor<0, Q>([&](auto q) { dma<ONCE>(slot + (q * LW + lw) * 1024, vo[q], rw, so); }); }
      else {  // chunk x of W_K's row r at x ^ (r / 4 % 16): a piece starts at row 48 (n - KL), so its fours count on from 12 (n - KL)
        const uint32_t at = (n - KL) * WSLOT, turned = (n - KL) * (WSLOT / 1024);
        sfor<0, Q>([&](auto q) { const uint32_t p = q * LW + lw; dma<ONCE>(slot + p * 1024, p * 1024 + (lane >> 4) * 256 + ((lane & 15) ^ (p + turned & 15)) * 16, rk, at); });
      }
    };
    for (int n = 0; n < DB - 1; n++) issue(n);
    vmwait<(DB - 2) * Q>();
    for (int n = DB - 1; n < pieces; n++) { bar(); issue(n); vmwait<(DB - 2) * Q>(); }
    sfor<0, DB - 1>([&](auto i) { bar(); if constexpr (i + 1 < DB - 1) vmwait<(DB - 3 - i) * Q>(); });
    if (lw || g >= M) return;
    // Row g's cache entries (M <= QGROUPS), beside the K-up: these loads are back when the compute waves' two barriers are through.
    const char* r = a.x + (uint64_t)g * a.ldx; const v4i k = get(r + 3072 + lane * 16); const long slot = g < a.slots ? a.slot[g] : -1; const float ik = 1.f / *a.k_scale;
    __atomic_signal_fence(__ATOMIC_SEQ_CST); bar(); bar();
    norm<1>(&k, a.kv_gain, lane, a.eps, [&](auto, v8b o) { cache_nope(a.kv, slot, __builtin_bit_cast(v4i, o), ik, lane); });
    cache_rope(a.kv, slot, r + 4096, ik, lane);
    key(a.key, r + 4224, slot, lane);
    return;
  }
  // ---------------------------------------------------------------------------------- compute waves
  const uint32_t c = lane & 15, kq = lane >> 4, m0 = wave * 16, AR = L0 + RING + wave * DA * ASLOT, line = g * 64 + wave * 4, xcd = g & 7; const auto fl = buf(a.flags);
  const uint32_t launches = __builtin_amdgcn_raw_buffer_load_b32(fl, line, 0, 2);  // of this wave; the first four waves' count all launches
  char* rows = a.normed + (uint64_t)xcd * 128 * WROW; const uint32_t row_flags = FLAG_LINES + xcd * 512;
  {
    const uint32_t all = rfl(wave < 4 ? launches : __builtin_amdgcn_raw_buffer_load_b32(fl, line - 16, 0, 2)) + 1, r = (g >> 3) + 32 * wave;
    auto make = [&](uint32_t r) {
      if (r < M) {
        v4i x[3]; sfor<0, 3>([&](auto i) { x[i] = get(a.x + (uint64_t)r * a.ldx + i * 1024 + lane * 16); });
        norm<3>(x, a.q_gain, lane, a.eps, [&](auto i, v8b o) { *(v8b*)(rows + (uint64_t)r * WROW + i * 1024 + lane * 16) = o; });
      }
      __atomic_signal_fence(__ATOMIC_SEQ_CST); asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      if (lane == 0) __builtin_amdgcn_raw_buffer_store_b32(all, fl, row_flags + r * 4, 0, 0);
    };
    if (wave < 4) make(r);
    // Rows that do not come have no CU yet, held by a launch of another queue that may itself wait for one: this wave makes its rows alone, the same bits.
    if (!arrived_within(fl, row_flags + (m0 + c) * 4, all, PATIENCE)) for (uint32_t i = 0; i < 16; i++) make(m0 + i);
  }
  const v4i rx = mkrsrc((uint64_t)rows, 128 * WROW);
  uint32_t vr[2]; sfor<0, 2>([&](auto i) { const uint32_t r = i * 8 + row8; vr[i] = m0 + r < M ? (m0 + r) * WROW + ((x8 ^ (r & 7)) * 16) : OOR; });
  auto fetch = [&](int n) { const uint32_t so = (n + turn) % KL * KB, s = AR + n % DA * ASLOT; sfor<0, 2>([&](auto i) { dma(s + i * 1024, vr[i], rx, so); }); };
  for (int n = 0; n < DA; n++) fetch(n);
  constexpr int F = QC / 16;
  v4f acc[F]; sfor<0, F>([&](auto f) { acc[f] = (v4f)(0.f); });
  // Fragment f's weight rows: STEP c + f for the index (STEP 4), 32 (f / 2) + STEP c + f % 2 for q_proj (STEP 2). The lane's part of an operand's address is
  // made once, a block's part once a step, a fragment's is an offset in the instruction.
  auto stream = [&](auto kind) {
    constexpr bool I = decltype(kind)::value; constexpr int N = I ? IC / 16 : F;
    struct Ops { v8b x[2], w[2][N]; } one, two;
    uint32_t wl[2], rl[2]; sfor<0, 2>([&](auto s) { const uint32_t t = ((s * 4 + kq) ^ (c & 7)) * 16; wl[s] = c * (I ? 4 : 2) * KB + t; rl[s] = c * KB + t; });
    auto read = [&](Ops& o, int n) {
      const uint32_t ws = L0 + n % DB * WSLOT, rs = AR + n % DA * ASLOT;
      sfor<0, 2>([&](auto s) {
        const uint32_t w = ws + wl[s]; o.x[s] = rd(rs + rl[s]);
        sfor<0, N>([&](auto f) { o.w[s][f] = rd(w + (I ? +f : f / 2 * 32 + f % 2) * KB); });
      });
      sched();
    };
    auto mul = [&](const Ops& o) { sfor<0, 2>([&](auto s) { sfor<0, N>([&](auto f) { acc[f] = mfma(o.x[s], o.w[s][f], acc[f]); }); }); sched(); };
    // Block n - 1 is in registers once its reads are back: its slots are free, and block n's operands leave LDS while it is computed.
    auto next = [&](const Ops& before, Ops& o, int n) {
      if (n + DA - 1 < KL) { asm volatile("s_waitcnt vmcnt(%0) lgkmcnt(0)" ::"i"((DA - 2) * 2) : "memory"); fetch(n + DA - 1); }
      else asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
      bar(); read(o, n); mul(before);
    };
    static_assert(KL % 2 == 0);
    vmwait<(DA - 1) * 2>(); bar(); stamp(1);
    read(one, 0);
    for (int n = 1; n + 1 < KL; n += 2) { next(one, two, n); next(two, one, n + 1); }
    next(one, two, KL - 1);
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    mul(two);
  };
  if (index) stream(std::true_type{}); else stream(std::false_type{});
  stamp(2);
  const uint32_t gen = rfl(launches) + 1, other = (g ^ 8) * 64 + wave * 4;
  auto post = [&]() {  // this wave's part is in the L2
    __atomic_signal_fence(__ATOMIC_SEQ_CST); asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); if (lane == 0) __builtin_amdgcn_raw_buffer_store_b32(gen, fl, line, 0, 0);
  };
  if (index) {
    float top[4]; v4f v[4];
    sfor<0, 4>([&](auto e) { sfor<0, 4>([&](auto j) { v[e][+j] = bf(acc[j][+e]); }); top[e] = 0.f; sfor<0, 4>([&](auto j) { top[e] = __builtin_fmaxf(top[e], __builtin_fabsf(v[e][+j])); }); });
    sfor<0, 4>([&](auto e) { top[e] = reduce16(top[e], [](float p, float q) { return __builtin_fmaxf(p, q); }); });
    float* mine = a.peaks + (head * 2 + half) * 128 + m0 + kq * 4; const uint32_t theirs = ((head * 2 + (half ^ 1)) * 128 + m0 + kq * 4) * 4;
    if (c == 0) *(v4f*)mine = (v4f){top[0], top[1], top[2], top[3]};
    post(); await(fl, other, gen); stamp(3);
    // nt, past the L1: the peaks of two waves share a 128-byte line, and the one that reads first may bring in the other's part before it is written.
    const v4f t = __builtin_bit_cast(v4f, __builtin_amdgcn_raw_buffer_load_b128(buf(a.peaks), theirs, 0, 2));
    sfor<0, 4>([&](auto e) {
      const uint32_t r = m0 + kq * 4 + e; const float scale = __builtin_fmaxf(__builtin_fmaxf(top[e], t[+e]), 1.0e-10f) * (float)(1.0 / 448.0), inv = 1.f / scale;
      if (r < M) {
        *(int*)(a.qo + (uint64_t)r * 4096 + head * 128 + half * IC + c * 4) = pack_fp8(sat(v[e].x * inv), sat(v[e].y * inv), sat(v[e].z * inv), sat(v[e].w * inv));
        if (c == 0 && !half) a.wo[r * 32 + head] = (float)*(const __bf16*)(a.x + (uint64_t)r * a.ldx + 4480 + head * 2) * scale * a.w_scale;
      }
    });
    STAMP_OUT(g)
    return;
  }
  // q_proj's output, as its own launch would leave it: [row][head][192] bf16
  char* qh = a.q + head * 384;
  sfor<0, F / 2>([&](auto i) { sfor<0, 4>([&](auto e) {
    const uint32_t r = m0 + kq * 4 + e; const v2b o = __builtin_convertvector((v2f){acc[i * 2][+e], acc[i * 2 + 1][+e]}, v2b);
    if (r < M) *(v2b*)(qh + (uint64_t)r * (HEADS * 384) + half * 192 + i * 64 + c * 4) = o;
  }); });
  post();
  static_assert(PIECES < DB); sfor<0, PIECES>([&](auto) { bar(); });  // W_K, asked for when the last blocks were read, has taken the ring's slots
  await(fl, other, gen); stamp(3);
  // The K-up's rows, 256 bytes each, where the rows of q_a were. A wave multiplies 64 rows with 64 of the outputs.
  const uint32_t TOK = L0 + RING; const v4i rq = mkrsrc((uint64_t)qh, M * HEADS * 384 - head * 384);
  bar();
  sfor<0, 4>([&](auto i) { const uint32_t r = m0 + i * 4 + kq; dma(TOK + (m0 + i * 4) * 256, r < M ? r * (HEADS * 384) + (c ^ (r & 15)) * 16 : OOR, rq, 0); });
  const int pr = (wave >> 2) * 64 + half * 32 + (wave & 3) * 8 + row8; const v4i pe = get(qh + (uint64_t)(pr < (int)M ? pr : 0) * (HEADS * 384) + 256 + x8 * 16);
  const float iq = 1.0f / *a.q_scale; char* oh = a.out + head * 576;
  arrived(); stamp(4);
  k_up(oh, head, M, half * 256 + (wave & 3) * 64, (wave >> 2) * 64, L0 + (wave & 3) * 64 * 256, TOK + (wave >> 2) * 64 * 256, iq, lane, std::integral_constant<int, 4>{});
  { const v2i o = fp8x8(pe, iq); if (pr < (int)M) *(v2i*)(oh + (long)pr * OUT + 512 + x8 * 8) = o; }
  stamp(5);
  STAMP_OUT(g)
}
