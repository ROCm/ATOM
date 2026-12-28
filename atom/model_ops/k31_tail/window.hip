// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// The released Kimi-K3.1 DSpark draft's attention over its window ring on gfx950, one launch a layer: T block rows a request, 6 q heads a kv head,
// BF16 q, FP8 K and V; row i attends the last W keys up to itself (causal), as far as its page table reaches.
//
// AITER's unified_attention gives every block row a sequence of its own, so a request's window is read T times, and merges segments in a second launch.
// The T rows of a request see the same keys but for T - 1 at the ends, so here a workgroup takes one kv head of one request with all of its T * 6 queries:
//  * WAVES waves cut the window's 16-key tiles between them and take them in pairs. A pair: K (16 bytes a lane, straight into the MFMA operand) @ q^T, the row's
//    mask, the running maximum, P = exp2(s - max) in BF16, V^T (through LDS, the transposed read) @ P. A wave rescales its sums when its maximum grows.
//  * the waves' sums, maxima and weights meet in LDS, where V was, and each wave writes D / WAVES dims of every query.
// Workgroups g and g + 8 (one XCD) hold neighbouring kv heads, whose 64-byte key rows share a 128-byte L2 line.
//
// Compile-time: ROWS (T), WINDOW (W), PAGE (E, keys a page), RING (R, keys a ring).
#include <hip/hip_runtime.h>

#include <utility>
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v2f __attribute__((ext_vector_type(2)));
typedef __bf16 v2b __attribute__((ext_vector_type(2)));
typedef __bf16 v4b __attribute__((ext_vector_type(4)));
typedef __bf16 v8b __attribute__((ext_vector_type(8)));
typedef short v4s __attribute__((ext_vector_type(4)));
typedef short v8s __attribute__((ext_vector_type(8)));
#define D_ __device__ __forceinline__
constexpr int T = ROWS, W = WINDOW, E = PAGE, R = RING;  // a macro of one letter would hit the headers
constexpr int HKV = 16, G = 6, D = 64, WAVES = 8, PF = 4;  // PF: tiles a wave keeps on the way
constexpr int NC = T * G, NT = (NC + 15) / 16, KEYS = W + E - 1 + T - 1, TPW = ((KEYS + 15) / 16 + WAVES - 1) / WAVES;  // queries, their tiles; keys at most; tiles a wave
constexpr int KROW = HKV * D, HQ = HKV * G;  // bytes of a key's row in a plane; q heads
constexpr uint32_t VT = 2048, VB = WAVES * 4 * VT, PSZ = NT * 16 * D * 4, ML = WAVES * PSZ, SUMS = ML + WAVES * NT * 16 * 8, LDSB = VB > SUMS ? VB : SUMS;
constexpr float LOW = -1e30f;  // of a masked score
static_assert(R % E == 0 && E % 16 == 0 && R >= KEYS && KEYS / 16 * 16 + 16 <= R + E && LDSB <= 160 * 1024, "shape");
static __shared__ char lds[LDSB] __attribute__((aligned(1024)));
typedef __attribute__((address_space(3))) v4f l4f;
typedef __attribute__((address_space(3))) v8b l8b;
typedef __attribute__((address_space(3))) v2f l2f;
typedef __attribute__((address_space(3))) v4s l4s;

template <int I, int N, class F> D_ void sfor(F&& f) {
  if constexpr (I < N) { f(std::integral_constant<int, I>{}); sfor<I + 1, N>(f); }
}
D_ uint32_t rfl(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }
D_ void order() { asm volatile("" ::: "memory"); __builtin_amdgcn_sched_barrier(0); }
D_ v4f MF(v8b a, v8b b, v4f c) { return __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b, c, 0, 0, 0); }       // c[key 4 grp + e][query col] += Sum_d a[key][d] b[query][d]
D_ v4f PV(v4s a, v4s b, v4f c) { return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, c, 0, 0, 0); }    // c[dim 4 grp + e][query col] += Sum_key a[dim][key] b[query][key]
D_ v8b both(v4s a, v4s b) { v8s x; x.lo = a; x.hi = b; return __builtin_bit_cast(v8b, x); }
D_ void meet() { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); }
D_ float ex2(float x) { return __builtin_amdgcn_exp2f(x); }
D_ float of(uint32_t lane, float x) { return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(lane * 4, __builtin_bit_cast(int, x))); }
// 16 FP8 values as BF16, exactly
D_ void widen(v4i w, v8b& a, v8b& b) {
  int o[8];  // words of two: put together from halves, the compiler shuffles them
  sfor<0, 8>([&](auto q) { constexpr int i = decltype(q)::value; o[i] = __builtin_bit_cast(int, __builtin_convertvector(__builtin_amdgcn_cvt_pk_f32_fp8(w[i / 2], i % 2), v2b)); });
  v4i x, y; sfor<0, 4>([&](auto q) { constexpr int i = decltype(q)::value; x[i] = o[i]; y[i] = o[i + 4]; }); a = __builtin_bit_cast(v8b, x); b = __builtin_bit_cast(v8b, y);
}
D_ v4s narrow(v4f p) {
  v2f l, h; l.x = p.x; l.y = p.y; h.x = p.z; h.y = p.w; v2b x = __builtin_convertvector(l, v2b), y = __builtin_convertvector(h, v2b);
  v2i o; o.x = __builtin_bit_cast(int, x); o.y = __builtin_bit_cast(int, y);
  return __builtin_bit_cast(v4s, o);
}

extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(64 * WAVES, 64 * WAVES))) void window_read(
    char* out, const char* q, const char* k_plane, uint64_t v_offset, const int* tables, const int* lens, const float* k_scale, const float* v_scale, uint32_t cols, float scale) {
  const uint32_t lane = threadIdx.x & 63, wv = rfl(threadIdx.x >> 6), g = rfl(blockIdx.x), L = rfl((uint32_t)(uintptr_t)&lds[0]);
  const uint32_t b = g >> 4, h = (g & 7) << 1 | (g >> 3 & 1), col = lane & 15, grp = lane >> 4;
  // The request's keys count from the first page any of its rows reads: key u is the ring's row (start + u) mod R of the request's slot. That is row 0's page, or
  // `back` keys before it in the step where a hole of the ring leaves the window: row 0 still starts behind the hole, on the next page, and a later row does not.
  const int own = rfl(lens[b * T]), page0 = rfl(tables[b * T * cols]), slot = page0 / (R / E);
  int back = 0; for (int i = 1; i < T; i++) back = max(back, lens[b * T + i] - i - own);
  back = rfl(back); const int len0 = own + back, start = (page0 % (R / E) * E - back + R) % R;
  const char* ring = k_plane + (uint64_t)slot * R * KROW;
  // Query n = 16 nt + col is row n / 6, head n % 6 of the kv head; it sees keys lo .. hi. Row i's own table starts i + len0 - lens[i] keys after row 0's.
  v8b qa[NT], qb[NT]; int lo[NT], hi[NT];
  sfor<0, NT>([&](auto nt) {
    const uint32_t n = nt * 16 + col, i = n < NC ? n / G : 0; const char* p = q + ((uint64_t)(b * T + i) * HQ + h * G + n - i * G) * (D * 2) + grp * 32;
    if (n < NC) { qa[nt] = *(const v8b*)p; qb[nt] = *(const v8b*)(p + 16); } else { qa[nt] = (v8b)(0.f); qb[nt] = (v8b)(0.f); }
    hi[nt] = n < NC ? len0 - 1 + (int)i : -1; lo[nt] = max((int)i + len0 - lens[b * T + i], hi[nt] - W + 1);
  });
  int inner = 0; for (int i = 0; i < T; i++) inner = max(inner, max(i + len0 - lens[b * T + i], len0 + i - W)); inner = rfl(inner);  // keys inner .. len0 - 1 are every row's
  const float c = scale * *k_scale * 1.4426950408889634f;

  const uint32_t ko = col * KROW + h * D + grp * 16, vo = (lane >> 2) * KROW + h * D + (lane & 3) * 16;
  constexpr int RS = PF + 2; v4i kr[RS], vr[RS];  // tile i in slot i mod RS
  auto tile = [&](int i) { return (int)(wv * TPW + i) * 16; };  // its first key
  // Tiles past the last key a request can have read the last tile again: their keys are nobody's.
  auto load = [&](auto s, int i) { int r = start + min(tile(i), KEYS / 16 * 16); r = r >= R ? r - R : r; const char* p = ring + (uint64_t)(uint32_t)r * KROW; kr[s] = *(const v4i*)(p + ko); vr[s] = *(const v4i*)(p + v_offset + vo); };
  const uint32_t vbuf = L + wv * 4 * VT;  // V of tile i in slot i mod 4
  auto spill = [&](auto s, int i) { v8b x, y; widen(vr[s], x, y); uint32_t a = vbuf + (i & 3) * VT + (lane >> 2) * (D * 2) + (lane & 3) * 32; *(l8b*)a = x; *(l8b*)(a + 16) = y; };

  v4f sum[NT][4]; float mx[NT], ws[NT];
  sfor<0, NT>([&](auto nt) { mx[nt] = LOW; ws[nt] = 0.f; sfor<0, 4>([&](auto d) { sum[nt][d] = (v4f)(0.f); }); });
  sfor<0, PF>([&](auto s) { load(s, s); });
  sfor<0, 2>([&](auto s) { spill(s, s); });
  // All of them in a row: a loop of six tiles a turn has a third of the code and took 2 us more, cold and warm.
  sfor<0, (TPW + 1) / 2>([&](auto it) {
    constexpr int i = decltype(it)::value * 2, B = i + 1 < TPW ? 2 : 1;  // tiles i .. i + B - 1
    sfor<PF, PF + 2>([&](auto a) { constexpr int n = i + decltype(a)::value; if constexpr (n < TPW) load(std::integral_constant<int, n % RS>{}, n); });
    v8b ka[B], kb[B]; sfor<0, B>([&](auto t) { widen(kr[(i + t) % RS], ka[t], kb[t]); });
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); order();  // V of these tiles was stored a step ago, by other lanes: nothing the compiler sees orders the two
    v4s vt[B][4]; sfor<0, B * 4>([&](auto x) { constexpr int t = x / 4, d = x % 4; vt[t][d] = __builtin_amdgcn_ds_read_tr16_b64_v4i16((l4s*)(vbuf + ((i + t) & 3) * VT + (lane >> 2) * (D * 2) + (lane & 3) * 8 + d * 32)); });
    order();
    sfor<2, 4>([&](auto a) { constexpr int n = i + decltype(a)::value; if constexpr (n < TPW) spill(std::integral_constant<int, n % RS>{}, n); });
    v4f s[B][NT]; float top[NT];
    sfor<0, B * NT>([&](auto x) { constexpr int t = x / NT, nt = x % NT; s[t][nt] = MF(ka[t], qa[nt], (v4f)(0.f)); });
    sfor<0, B * NT>([&](auto x) { constexpr int t = x / NT, nt = x % NT; s[t][nt] = MF(kb[t], qb[nt], s[t][nt]); });
    sfor<0, B>([&](auto t) {
      const int u = tile(i + t) + grp * 4;  // lane holds the scores of keys u .. u + 3
      sfor<0, NT>([&](auto nt) { s[t][nt] *= c; });
      if (tile(i + t) < inner || tile(i + t) + 15 >= len0)
        sfor<0, NT>([&](auto nt) { sfor<0, 4>([&](auto e) { constexpr int j = decltype(e)::value; s[t][nt][j] = u + j >= lo[nt] && u + j <= hi[nt] ? s[t][nt][j] : LOW; }); });
    });
    sfor<0, NT>([&](auto nt) {
      top[nt] = mx[nt]; sfor<0, B>([&](auto t) { v4f v = s[t][nt]; top[nt] = fmaxf(top[nt], fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w))); });
    });
    sfor<0, NT>([&](auto nt) { top[nt] = fmaxf(top[nt], of(lane ^ 16, top[nt])); });
    sfor<0, NT>([&](auto nt) { top[nt] = fmaxf(top[nt], of(lane ^ 32, top[nt])); });
    bool grew = false; sfor<0, NT>([&](auto nt) { grew |= top[nt] > mx[nt]; });
    if (__builtin_amdgcn_ballot_w64(grew)) sfor<0, NT>([&](auto nt) { float a = ex2(mx[nt] - top[nt]); ws[nt] *= a; sfor<0, 4>([&](auto d) { sum[nt][d] *= a; }); mx[nt] = top[nt]; });
    v4s pb[B][NT];
    sfor<0, B * NT>([&](auto x) {
      constexpr int t = x / NT, nt = x % NT;
      v4f p; sfor<0, 4>([&](auto e) { constexpr int j = decltype(e)::value; p[j] = ex2(s[t][nt][j] - mx[nt]); });
      ws[nt] += (p.x + p.y) + (p.z + p.w); pb[t][nt] = narrow(p);
    });
    sfor<0, NT * 4>([&](auto x) {
      constexpr int nt = x / 4, d = x % 4;
      if constexpr (B == 2) sum[nt][d] = MF(both(vt[0][d], vt[1][d]), both(pb[0][nt], pb[1][nt]), sum[nt][d]); else sum[nt][d] = PV(vt[0][d], pb[0][nt], sum[nt][d]);
    });
  });

  // ---- the waves' parts to LDS, then dims 8 wv .. 8 wv + 7 of every query
  sfor<0, NT>([&](auto nt) { ws[nt] += of(lane ^ 16, ws[nt]); });
  sfor<0, NT>([&](auto nt) { ws[nt] += of(lane ^ 32, ws[nt]); });
  meet();  // V is read
  sfor<0, NT>([&](auto nt) {
    sfor<0, 4>([&](auto d) { *(l4f*)(L + wv * PSZ + (nt * 16 + col) * (D * 4) + d * 64 + grp * 16) = sum[nt][d]; });
    if (grp == 0) { v2f m; m.x = mx[nt]; m.y = ws[nt]; *(l2f*)(L + ML + (wv * NT * 16 + nt * 16 + col) * 8) = m; }
  });
  meet();
  if (lane >= NC) return;
  v2f m[WAVES]; v4f x[WAVES], y[WAVES]; float best = LOW, total = 0.f;
  sfor<0, WAVES>([&](auto p) { m[p] = *(l2f*)(L + ML + (p * NT * 16 + lane) * 8); uint32_t a = L + p * PSZ + lane * (D * 4) + wv * 32; x[p] = *(l4f*)a; y[p] = *(l4f*)(a + 16); });
  sfor<0, WAVES>([&](auto p) { best = fmaxf(best, m[p].x); });
  v4f sx = (v4f)(0.f), sy = (v4f)(0.f);
  sfor<0, WAVES>([&](auto p) { float w = ex2(m[p].x - best); total += w * m[p].y; sx += x[p] * w; sy += y[p] * w; });
  const float f = *v_scale / total; v8b o; v4b ox = __builtin_convertvector(sx * f, v4b), oy = __builtin_convertvector(sy * f, v4b); o.lo = ox; o.hi = oy;
  *(v8b*)(out + ((uint64_t)(b * T + lane / G) * HQ + h * G + lane % G) * (D * 2) + wv * 16) = o;
}
