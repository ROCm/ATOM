// SPDX-License-Identifier: MIT
#include <hip/hip_runtime.h>

// gfx1250 wave32. One workgroup per logical row. All dispatch below
// uses device lengths: a graph can replay with different lengths, pages
// and padding. The packed score workspace rounds each row to 64 floats,
// including the last row. Padded values never participate in a selection.
using U = unsigned;
using V = U __attribute__((ext_vector_type(4)));
namespace {
__device__ __forceinline__ U one(U a) { return __builtin_amdgcn_readfirstlane(a); }
__device__ __forceinline__ U slot(U i, int l) {
    i += __builtin_amdgcn_update_dpp(0, i, 0x110 + 1, 15, 15, true);
    i += __builtin_amdgcn_update_dpp(0, i, 0x110 + 2, 15, 15, true);
    i += __builtin_amdgcn_update_dpp(0, i, 0x110 + 4, 15, 15, true);
    i += __builtin_amdgcn_update_dpp(0, i, 0x110 + 8, 15, 15, true);
    U lo = __builtin_amdgcn_readlane(i, 15);
    return i + (l >= 16 ? lo : 0);
}
// The native stable radix ranks NaNs above +inf. Zero is a sentinel
// outside the range of any ordered input (including -inf).
__device__ __forceinline__ U order(U v) {
    U a = v ^ (0x80000000u | (int(v) >> 31));
    return (v & 0x7fffffffu) > 0x7f800000u ? ~0u : a;
}
template <int B> __device__ __forceinline__ U bin(U v) {
    // Map sign + 16 exponents/sign + the leading mantissa bits.
    constexpr int H = B / 2, Shift = (27 - __builtin_ctz(H));
    int wide = int(v >> Shift);
    int centre = 1 << (31 - Shift);
    int drop = 118 << (23 - Shift);
    int mag = wide >= centre ? wide - centre : centre - 1 - wide;
    int b = min(H - 1, max(0, mag - drop));
    return wide >= centre ? H + b : H - 1 - b;
}
// The histogram is monotone but clips the exponent range. Return the
// winning bin, residual rank and bin size. No clipped key is discarded.
template <int N, int B> __device__ __forceinline__ void refine(U *h, U *waves, U *res, U rank) {
    constexpr int F = B / N, W = N / 32;
    int t = threadIdx.x, l = t % 32, w = t / 32;
    int base = B - F - t * F;
    U c[F], sum = 0;
#pragma unroll
    for (int i = 0; i < F; i++) {
        c[i] = h[base + i];
        sum += c[i];
    }
    U part = slot(sum, l);
    if (l == 31) {
        waves[w] = part;
    }
    __syncthreads();
    U run = slot(l < W ? waves[l] : 0, l);
    U prior = w ? __builtin_amdgcn_readlane(run, one(w - 1) & 31) : 0;
    U end = prior + part;
#pragma unroll
    for (int i = 0; i < F; i++) {
        if (end >= rank && end - c[i] < rank) {
            res[0] = base + i;
            res[1] = rank - (end - c[i]);
            res[2] = c[i];
        }
        end -= c[i];
    }
    __syncthreads();
}
// Exact fallback. Refine the Kth ordered key one byte at a time. The
// remaining rank is the number of equal keys to emit in column order.
template <int N, int K>
__device__ __forceinline__ void more(const U *x, int n, U *h, U *wave, U *res, const int *ids) {
    int t = threadIdx.x;
    U code = 0, mask = 0, rank = K;
#pragma unroll 1
    for (int sh = 24; sh >= 0; sh -= 8) {
        if (t < 256) {
            h[t] = 0;
        }
        __syncthreads();
        for (int i = t; i < n; i += N) {
            U key = order(x[ids ? ids[i / 8] * 8 + i % 8 : i]);
            if ((key & mask) == code) {
                atomicAdd(h + ((key >> sh) & 255), 1u);
            }
        }
        __syncthreads();
        if (t < 256) {
            U count = h[255 - t], run = slot(count, t % 32);
            if (t % 32 == 31) {
                wave[t / 32] = run;
            }
        }
        __syncthreads();
        if (t < 256) {
            int w = t / 32, l = t % 32;
            U count = h[255 - t], run = slot(count, l);
            U total = slot(l < 8 ? wave[l] : 0, l);
            U pos = run + (w ? __builtin_amdgcn_readlane(total, one(w - 1) & 31) : 0);
            if (pos >= rank && pos - count < rank) {
                res[0] = 255 - t;
                res[1] = rank - pos + count;
            }
        }
        __syncthreads();
        code |= one(res[0]) << sh;
        rank = one(res[1]);
        mask |= 255u << sh;
        __syncthreads();
    }
    if (!t) {
        res[0] = code;
        res[1] = rank;
    }
    __syncthreads();
}

template <int N, int K = 512>
__device__ __forceinline__ void rescue(const U *x, int n, U *h, U *wave, U *res, int *out,
                                       const int *ids = nullptr) {
    int t = threadIdx.x, l = t % 32, w = t / 32;
    constexpr int W = N / 32;
    more<N, K>(x, n, h, wave, res, ids);
    U key = one(res[0]), ntie = one(res[1]);
    U gt = 0, et = 0;
    for (int start = 0; start < n; start += N) {
        int i = start + t;
        U v = i < n ? order(x[ids ? ids[i / 8] * 8 + i % 8 : i]) : 0;
        U g = __builtin_amdgcn_ballot_w32(v > key);
        U e = __builtin_amdgcn_ballot_w32(v == key);
        if (!l) {
            wave[w] = __popc(g) + (__popc(e) << 16);
        }
        __syncthreads();
        U ptr = slot(l < W ? wave[l] : 0, l);
        U all = __builtin_amdgcn_readlane(ptr, 31);
        U off = w ? __builtin_amdgcn_readlane(ptr, one(w - 1) & 31) : 0;
        U before = gt + (off & 65535) + __popc(g & ((1u << l) - 1));
        U eq = et + (off >> 16) + __popc(e & ((1u << l) - 1));
        if (v > key || (v == key && eq < ntie)) {
            out[before + min(eq, ntie)] = i;
        }
        gt += all & 65535;
        et += all >> 16;
        __syncthreads();
    }
}

// Rank the boundary bin using the entire ordered float and the actual
// column as a tie-breaker. This also handles the saturated bins near
// zero and infinity without re-reading the original row. Both arrays
// are zero-padded. Every live ordered float has a nonzero key.
__device__ __forceinline__ void boundary_rank(U *vals, U *idx, U *res, U rank, U count) {
    const int l = threadIdx.x % 32, w = threadIdx.x / 32;
    __syncthreads();
    U v0 = vals[l], v1 = vals[l + 32], i0 = idx[l], i1 = idx[l + 32];
#pragma unroll
    for (int j = 0; j < 64; j += 32) {
        int p = j + w;
        U v = vals[p], i = idx[p];
        U greater = __popc(__builtin_amdgcn_ballot_w32(v0 > v || (v0 == v && i0 < i))) +
                    __popc(__builtin_amdgcn_ballot_w32(v1 > v || (v1 == v && i1 < i)));
        if (!l && p < count && greater + 1 == rank) {
            res[0] = v;
            res[1] = i;
        }
    }
    __syncthreads();
}
// In producer mode ids are ascending and the last block is pinned.
// This makes the only partial block the last one in the compact plane.
// Emit PAGE bindings while reading those eight-key blocks. Consumers
// instead have a dense plane of scores already in the same order.
struct Selection {
    const U *x;
    const int *ends;
    int *cands;
    const int *starts, *batch, *pages;
    int *out, *table, *lengths;
    int stride;
    const int *block_starts;
    float *maxima;
};
template <int N, int L, int B, bool Plain, bool Bind>
__device__ __forceinline__ void quick(Selection m, U *hist, U *wave, U *res, U *vals, U *win,
                                      int *ids, V *cache) {
    auto x = m.x;
    auto ends = m.ends;
    auto cands = m.cands;
    auto out = m.out;

    int row = blockIdx.x, t = threadIdx.x, l = t % 32, w = t / 32;
    constexpr int W = N / 32;
    x += (Plain || Bind) ? m.starts[row] : row * 16384;
    out += row * 512;
    if constexpr (Bind) {
        cands = ids;
    } else if constexpr (!Plain) {
        cands += row * 2048;
    }
    const int end = ends[row];
    const int n = Bind ? min(end, 16384 - ((-end) & 7)) : end;

    constexpr int F = L / 4;

    V v[F];
    if constexpr (Plain) {
#pragma unroll
        for (int j = 0; j < F; j++) {
            int vi = t * F + j;
            v[j] = (4 * vi < n) ? reinterpret_cast<const V *>(x)[vi] : V{};
        }
    } else if constexpr (Bind) {
        int req = m.batch[row];
#pragma unroll
        for (int j = 0; j < 2048 / N; j++) {
            int slot = j * N + t;
            int bid = cands[slot];

            bool live = req >= 0 && bid >= 0;
            int page = live ? m.pages[req * m.stride + bid / 16] : 0;
            m.table[row * 2048 + slot] = live ? page * 16 + bid % 16 : 0;
            if (j * 2 < F) {
                int col = bid * 8;
                v[2 * j] = bid >= 0 ? *reinterpret_cast<const V *>(x + col) : V{};
                v[2 * j + 1] = bid >= 0 ? *reinterpret_cast<const V *>(x + col + 4) : V{};
            }
        }
        if (!t) {
            m.lengths[row] = n;
        }
    } else {
#pragma unroll
        for (int j = 0; j < 2048 / N; j++) {
            ids[t + j * N] = cands[t + j * N];
        }
    }
    if (n <= 512) {
        if (t < 512) {
            out[t] = t < n ? (Plain ? t : cands[t / 8] * 8 + (t % 8)) : -1;
        }
        return;
    }
    constexpr bool flat = !Bind;
    if (!Plain && flat) {
#pragma unroll
        for (int j = 0; j < F; j++) {
            int vi = w * 32 * F + j * 32 + l;
            v[j] = (4 * vi < n) ? reinterpret_cast<const V *>(x)[vi] : V{};
        }
    }
    for (int j = t; j < B; j += N) {
        hist[j] = 0;
    }
    if (!t) {
        res[3] = 0;
    }
    if (t < 64) {
        vals[t] = 0;
        win[t] = 0;
    }
    if constexpr (!Plain) {
#pragma unroll
        for (int j = 0; j < F; j++) {
            int i = flat ? w * 32 * F + j * 32 + l : ((j / 2) * N + t) * 2 + (j & 1);
            cache[i + i / F] = v[j];
        }
    }
    __syncthreads();
    if constexpr (!Plain) {
        for (int j = 0; j < F; j++) {
            v[j] = cache[t * (F + 1) + j];
        }
    }
    U a[L];
    cands = ids;
#pragma unroll
    for (int j = 0; j < L; j++) {
        U ord = order(v[j / 4][j % 4]);
        bool valid = t * L + j < n;
        a[j] = valid ? ord : 0;

        if (valid) {
            atomicAdd(hist + bin<B>(ord), 1u);
        }
    }
    __syncthreads();
    refine<N, B>(hist, wave, res, 512);
    U d = one(res[0]), rank = one(res[1]), many = one(res[2]);
    constexpr int H = B / 2, Shift = 27 - __builtin_ctz(H), Drop = 118 << (23 - Shift);
    U high = d < H ? (1u << (31 - Shift)) - H - Drop + d : (1u << (31 - Shift)) + d - H + Drop;
    // Invert the monotone bin. The bins at the extremes and on either
    // side of zero also contain the clipped exponents.
    U lo = d == 0 ? 1u : d == H ? 0x80000000u : (high << Shift);
    U hi = d == B - 1 ? 0xffffffffu : d == H - 1 ? 0x7fffffffu : (((high + 1) << Shift) - 1);
    if (many > 64) {
        rescue<N>(x, n, hist, wave, res, (int *)win, flat ? nullptr : ids);
        if (t < 512) {
            int id = win[t];
            out[t] = Plain ? id : cands[id / 8] * 8 + id % 8;
        }
        return;
    }
#pragma unroll
    for (int j = 0; j < L; j++) {
        if (U(a[j] - lo) <= hi - lo) {
            U dest = atomicAdd(res + 3, 1u);
            vals[dest] = a[j];
            win[dest] = t * L + j;
        }
    }
    boundary_rank(vals, win, res, rank, many);
    U th = one(res[0]), eq = one(res[1]), yes = 0;
#pragma unroll
    for (int j = 0; j < L; j++) {
        yes |= U(a[j] > th || (a[j] == th && t * L + j <= eq)) << j;
    }
    U count = __popc(yes), inc = slot(count, l);
    if (l == 31) {
        wave[w] = inc;
    }
    __syncthreads();
    U run = slot(l < W ? wave[l] : 0, l);
    U prior = w ? __builtin_amdgcn_readlane(run, one(w - 1) & 31) : 0;
    U dest = prior + inc - count;
    while (yes) {
        int id = __ffs(yes) - 1;
        win[dest++] = t * L + id;
        yes &= yes - 1;
    }
    __syncthreads();
    if (t < 512) {
        U id = win[t];
        out[t] = Plain ? id : cands[id / 8] * 8 + id % 8;
    }
}

// Only the initial threshold is sampled. The full row is scanned once
// with that threshold and compacted in column order. Re-select over the
// entire original row on underflow, wave overflow or a crowded final bin.
template <int N, int L, int B, int UROLL>
__device__ __forceinline__ void skim(const U *__restrict__ x, const int *__restrict__ ends,
                                     int *__restrict__ out, const int *__restrict__ starts) {
    constexpr int W = N / 32, K = 512, C = L * 8;
    const int row = blockIdx.x, t = threadIdx.x, l = t % 32, w = t / 32;
    const int n = ends[row];
    out += row * K;
    if (n <= K) {
        if (t < K) {
            out[t] = t < n ? t : -1;
        }
        return;
    }
    x += starts[row];

    __shared__ U hist[B], wave[32], res[4], vals[64], win[512];
    __shared__ unsigned short cols[C * W];
    __shared__ V list[C * W];
    constexpr int SB = 2048;
    // Evenly spaced waves can repeatedly hit the same memory channels
    // for near power-of-two row sizes. Offset the stride by two 128-key
    // vectors per wave in that case. Only the last active wave is short.
    int span = (n + W * 32 - 1) / (W * 32) * 32;
    if (span >= 1024 && (span & 1023) <= 32) {
        span += 256;
    }
    const int lo = w * span, hi = min(n, lo + span);
    bool complete = lo + 128 <= n;
    int sid = complete ? lo + l * 4 : ((n / 128) * w / W) * 128 + l * 4;
    V v = *reinterpret_cast<const V *>(x + sid);
    int sid2 = lo + 256 <= n ? lo + 128 + l * 4 : sid;
    V v2 = *reinterpret_cast<const V *>(x + sid2);
    // Load one more vector while estimating the threshold. Tail waves
    // can borrow a sample, but always scan their own columns below.
    int sid3 = lo + 256 + l * 4;
    V v3 = sid3 < hi ? *reinterpret_cast<const V *>(x + sid3) : V{};
    for (int j = t; j < SB; j += N) {
        hist[j] = 0;
    }
    __syncthreads();
    // One vote for each pair of sampled vectors. A low estimate can
    // admit extra candidates. A high estimate must still pass the
    // full-row count check below before any columns are discarded.
    float peak = fmaxf(fmaxf(__uint_as_float(v[0]), __uint_as_float(v[1])),
                       fmaxf(__uint_as_float(v[2]), __uint_as_float(v[3])));
    float peak2 = fmaxf(fmaxf(__uint_as_float(v2[0]), __uint_as_float(v2[1])),
                        fmaxf(__uint_as_float(v2[2]), __uint_as_float(v2[3])));
    peak = fmaxf(peak, peak2);
    atomicAdd(hist + bin<SB>(order(__float_as_uint(peak))), 1u);
    __syncthreads();
    float mean = float(512 * N * 8) / n;
    int want = min(int(mean + 4.8f * sqrtf(mean) + 5.f), N);
    refine<N, SB>(hist, wave, res, want);
    U d = one(res[0]);
    constexpr int H = SB / 2, Shift = 27 - __builtin_ctz(H), Drop = 118 << (23 - Shift);
    U bound = (d ? (d < H ? (1u << (31 - Shift)) - H - Drop + d
                          : (d > H ? (1u << (31 - Shift)) + d - H + Drop : 1u << (31 - Shift)))
                       << Shift
                 : 1u);
    const float threshold =
        d ? __uint_as_float((bound >> 31) ? (bound ^ 0x80000000u) : ~bound) : -__builtin_inff();
    V *buf = list + C * w;
    auto cx = cols + C * w;
    U hits = 0;
    auto visit = [&](V data, int col) {
        bool ok = false;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            ok |= !(__uint_as_float(data[k]) < threshold);
        }
        ok = ok && col < hi;
        U mask = __builtin_amdgcn_ballot_w32(ok);
        U dst = __builtin_amdgcn_mbcnt_lo(mask, hits);
        if (ok && dst < C) {
            buf[dst] = data;
            cx[dst] = (col - lo) >> 2;
        }
        hits += __popc(mask);
    };
    auto load = [&](int col) { return col < hi ? *reinterpret_cast<const V *>(x + col) : V{}; };
    int base = lo + 4 * l;
    visit(complete ? v : load(base), base);
    visit(lo + 256 <= n ? v2 : load(base + 128), base + 128);
    visit(v3, sid3);
#pragma unroll 1
    for (int pos = lo + 384; pos < hi; pos += UROLL * 32) {
        V cand[UROLL / 4];
#pragma unroll
        for (int j = 0; j < UROLL / 4; j++) {
            cand[j] = load(pos + j * 128 + l * 4);
        }
#pragma unroll
        for (int j = 0; j < UROLL / 4; j++) {
            visit(cand[j], pos + j * 128 + l * 4);
        }
    }
    if (l == 0) {
        wave[w] = hits;
    }
    for (int j = t; j < B; j += N) {
        hist[j] = 0;
    }
    if (!t) {
        res[3] = 0;
    }
    if (t < 64) {
        vals[t] = 0;
        win[t] = 0;
    }
    __syncthreads();
    U ct = l < W ? wave[l] : 0;
    U total = __builtin_amdgcn_readlane(slot(ct, l), 31);
    U over = __builtin_amdgcn_ballot_w32(ct > C);

    __syncthreads();
    // Keep the entire vector when any of its four scores qualifies.
    // At most one hit can be solely padding in the last vector.
    // More than K hit vectors therefore guarantee at least K real hits.
    if (total <= K || over || span > 262144) {
        rescue<N>(x, n, hist, wave, res, out);
        return;
    }
    U a[L], bins[L], col[L];
#pragma unroll
    for (int j = 0; j < L; j++) {
        int id = j * 8 + l / 4;
        U ix = id < hits ? lo + cx[id] * 4 + l % 4 : n;
        U v = id < hits ? reinterpret_cast<U *>(buf)[j * 32 + l] : 0;
        a[j] = ix < n ? order(v) : 0;
        col[j] = ix;
        bins[j] = bin<B>(a[j]);
    }
#pragma unroll
    for (int j = 0; j < L; j++) {
        if (a[j]) {
            atomicAdd(hist + bins[j], 1u);
        }
    }
    __syncthreads();
    refine<N, B>(hist, wave, res, 512);
    U digit = one(res[0]), rank = one(res[1]), many = one(res[2]);
    if (many > 64) {
        rescue<N>(x, n, hist, wave, res, out);
        return;
    }
#pragma unroll
    for (int j = 0; j < L; j++) {
        if (a[j] && bins[j] == digit) {
            U id = atomicAdd(res + 3, 1u);
            vals[id] = a[j];
            win[id] = col[j];
        }
    }
    boundary_rank(vals, win, res, rank, many);
    U th = one(res[0]), eq = one(res[1]);
    U keep[L], rank_in_wave[L], tot = 0;
#pragma unroll
    for (int j = 0; j < L; j++) {
        keep[j] = a[j] > th || (a[j] == th && col[j] <= eq);
        U mask = __builtin_amdgcn_ballot_w32(keep[j]);
        rank_in_wave[j] = tot + __popc(mask & ((1u << l) - 1));
        tot += __popc(mask);
    }
    if (!l) {
        wave[w] = tot;
    }
    __syncthreads();
    U prev = slot(l < W ? wave[l] : 0, l);
    U before = w ? __builtin_amdgcn_readlane(prev, one(w - 1) & 31) : 0;
#pragma unroll
    for (int j = 0; j < L; j++) {
        if (keep[j]) {
            win[before + rank_in_wave[j]] = col[j];
        }
    }
    __syncthreads();
    if (t < 512) {
        out[t] = win[t];
    }
}
__device__ __forceinline__ float peak(V p, V q) {
    float a = fmaxf(__uint_as_float(p[0]), __uint_as_float(p[1]));
    float b = fmaxf(__uint_as_float(p[2]), __uint_as_float(p[3]));
    float c = fmaxf(__uint_as_float(q[0]), __uint_as_float(q[1]));
    float d = fmaxf(__uint_as_float(q[2]), __uint_as_float(q[3]));
    return fmaxf(fmaxf(a, b), fmaxf(c, d));
}
__device__ __forceinline__ U key(V p, V q, int i, int n) {
    float v = peak(p, q);
    v = fmaxf(v, -__builtin_inff());
    v = fminf(v, __uint_as_float(0x7f7fffffu));
    v = i == n - 1 ? __builtin_inff() : v;
    U raw = __float_as_uint(v);
    return raw ^ (0x80000000u | (int(raw) >> 31));
}
struct Blocks {
    const V *x;
    const int *offsets, *ends, *bs;
    int *out;
    float *maxima;
};

// Only the last block can have an incomplete load. Its key is always
// +inf. All other infinities are clipped and all-NaN blocks become -inf.
// A row that needs more than 16 bits for a block ID uses the full path.
__device__ __forceinline__ void long_blocks(Blocks a, U *hist, U *wave, U *res) {
    int row = blockIdx.x, t = threadIdx.x;
    auto x = a.x + a.offsets[row] / 4;
    auto m = a.maxima + a.bs[row];
    int n = (a.ends[row] + 7) / 8;
    for (int i = t; i < n; i += 1024) {
        U k = key(x[i * 2], x[i * 2 + 1], i, n);
        m[i] = __uint_as_float((k >> 31) ? (k ^ 0x80000000u) : ~k);
    }
    __syncthreads();
    rescue<1024, 2048>(reinterpret_cast<const U *>(m), n, hist, wave, res, a.out);
}
template <int N, int L, int B, int R>
__device__ __forceinline__ void combined(Blocks a, U *hist, U *wave, U *res, U *vals, U *map,
                                         U *save) {
    const int row = blockIdx.x, t = threadIdx.x, w = t / 32, l = t % 32;
    constexpr int W = N / 32;
    auto x = a.x + a.offsets[row] / 4;
    auto out = a.out;
    int n = (a.ends[row] + 7) / 8;
    static_assert(N == 1024 && L % 8 == 0 && L % R == 0 && L <= 40);

    for (int i = t; i < B; i += N) {
        hist[i] = 0;
    }
    if (!t) {
        res[3] = 0;
    }
    if (t < 128) {
        vals[t] = 0;
    }

    // Spill only the first stripes to LDS. The short path has no
    // backing store for keys and avoids scanning unused stripes.
    constexpr int Q = L == 40 ? 28 : 0;

    U keys[L - Q] = {};
    auto put = [&](int k, U v) {
        if (k < Q) {
            save[k * N + t] = v;
        } else {
            keys[k - Q] = v;
        }
    };
    auto get = [&](int k) { return k < Q ? save[k * N + t] : keys[k - Q]; };
    __syncthreads();
#pragma unroll
    for (int j = 0; j < L; j += R) {
        if (j * N >= n) {
            continue;
        }
        V p[R], q[R];
#pragma unroll
        for (int u = 0; u < R; u++) {
            int i = t + (j + u) * N;
            using X = U __attribute__((ext_vector_type(8)));
            X data = i < n ? reinterpret_cast<const X *>(x)[i] : X{};
            p[u] = data.lo;
            q[u] = data.hi;
        }
#pragma unroll
        for (int u = 0; u < R; u++) {
            int i = t + (j + u) * N;
            U val = key(p[u], q[u], i, n);
            put(j + u, i < n ? val : 0);
            if (i < n) {
                atomicAdd(hist + bin<B>(val), 1u);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();
    refine<N, B>(hist, wave, res, 2048);
    U d = one(res[0]), rank = one(res[1]), many = one(res[2]);
    constexpr int H = B / 2, Shift = 27 - __builtin_ctz(H), Drop = 118 << (23 - Shift);
    U th = 0, ties = 0;
    if (many <= 128 && d != 0 && d != B - 1 && d != H && d != H - 1) {
        U high = d < H ? (1u << (31 - Shift)) - H - Drop + d : (1u << (31 - Shift)) + d - H + Drop;
#pragma unroll
        for (int j = 0; j < L; j += 8) {
            if (j * N >= n) {
                continue;
            }

            U mask = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                mask |= U((j + k) * N < n && (get(j + k) >> Shift) == high) << k;
            }
            U off = mask ? atomicAdd(res + 3, __popc(mask)) : 0;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                if ((mask >> k) & 1) {
                    U dst = off + __popc(mask & ((1u << k) - 1));
                    vals[dst] = (get(j + k) << 16) | (65535u - (t + (j + k) * N));
                }
            }
        }
        __syncthreads();
        U v0 = vals[l], v1 = vals[l + 32], v2 = vals[l + 64], v3 = vals[l + 96];
#pragma unroll
        for (int i = 0; i < 128; i += W) {
            int p = w + i;
            U v = vals[p];
            U greater = __popc(__builtin_amdgcn_ballot_w32(v0 > v)) +
                        __popc(__builtin_amdgcn_ballot_w32(v1 > v)) +
                        __popc(__builtin_amdgcn_ballot_w32(v2 > v)) +
                        __popc(__builtin_amdgcn_ballot_w32(v3 > v));
            if (!l && p < many && greater + 1 == rank) {
                res[0] = v;
            }
        }
        __syncthreads();
        U cut = one(res[0]);
        th = (high << Shift) | ((cut >> 16) & ((1u << Shift) - 1));
        ties = 65535u - (cut & 65535u);
    } else {
        long_blocks(a, hist, wave, res);
        return;
    }
#pragma unroll
    for (int j = 0; j < L; j++) {
        if (j * N >= n) {
            if (!l) {
                map[j * 32 + w] = 0;
            }
            continue;
        }

        U id = t + N * j;
        U bits = __builtin_amdgcn_ballot_w32(get(j) > th || (get(j) == th && id <= ties));
        if (!l) {
            map[(t + N * j) / 32] = bits;
        }
    }
    __syncthreads();
    // The ballot map is a bit per input block in logical order. Scan
    // population counts to assign output slots without a global sort.
    U bits[2], inc[2], tot = 0;
    constexpr int C = (L + 31) / 32;
#pragma unroll
    for (int j = 0; j < C; j++) {
        U v = (32 * j + l < L) ? map[w * L + 32 * j + l] : 0;
        bits[j] = v;
        U count = __popc(v), run = slot(count, l);
        inc[j] = tot + run - count;
        tot += __builtin_amdgcn_readlane(run, 31);
    }
    if (!l) {
        wave[w] = tot;
    }
    __syncthreads();
    U run = slot(wave[l], l);
    U prior = w ? __builtin_amdgcn_readlane(run, one(w - 1) & 31) : 0;
#pragma unroll
    for (int j = 0; j < C; j++) {
        U dst = prior + inc[j], m = bits[j];
        while (m) {
            int id = __ffs(m) - 1;
            if (dst < 2048) {
                hist[dst++] = 32 * (w * L + 32 * j + l) + id;
            }
            m &= m - 1;
        }
    }
    __syncthreads();
    out[t] = hist[t];
    out[1024 + t] = hist[1024 + t];
}

// The producer first selects ascending block IDs, then simultaneously
// binds PAGEs and selects its 512 columns. After the barrier the stripe
// buffer is reused for the IDs plus a transposed 16K score plane. The
// ballot map becomes the final 512-column result buffer.
__global__ __launch_bounds__(1024, 2) void produce(Selection p) {
    __shared__ U hist[8192], wave[32], res[4], vals[128], map[32 * 40];
    __shared__ __attribute__((aligned(16))) U save[28 * 1024];
    auto ids = reinterpret_cast<int *>(save);
    Blocks a{reinterpret_cast<const V *>(p.x), p.starts, p.ends, p.block_starts, ids, p.maxima};
    int row = blockIdx.x, t = threadIdx.x;
    int n = (p.ends[row] + 7) / 8;
    if (n <= 2048) {
        auto out = a.out;
        out[t] = t < n ? t : -1;
        out[t + 1024] = t + 1024 < n ? t + 1024 : -1;
    } else if (n <= 16384) {
        combined<1024, 16, 8192, 2>(a, hist, wave, res, vals, map, save);
    } else if (n <= 40960) {
        combined<1024, 40, 8192, 4>(a, hist, wave, res, vals, map, save);
    } else {
        long_blocks(a, hist, wave, res);
    }
    __syncthreads();
    p.cands[row * 2048 + t] = ids[t];
    p.cands[row * 2048 + t + 1024] = ids[1024 + t];
    quick<1024, 16, 8192, false, true>(p, hist, wave, res, vals, map, ids,
                                       reinterpret_cast<V *>(save + 2048));
}

template <int L, int B, bool Plain> __device__ __forceinline__ void dense(Selection a) {
    __shared__ U hist[B], wave[32], res[4], vals[64], win[512];
    __shared__ int ids[Plain ? 1 : 2048];
    __shared__ V cache[Plain ? 1 : 1024 * (L / 4 + 1)];
    quick<1024, L, B, Plain, false>(a, hist, wave, res, vals, win, ids, cache);
}
__global__ __launch_bounds__(1024) void full(Selection a) {
    if (a.ends[blockIdx.x] <= 8192) {
        dense<8, 4096, true>(a);
    } else if (a.ends[blockIdx.x] <= 16384) {
        dense<16, 8192, true>(a);
    } else {
        skim<1024, 12, 8192, 24>(a.x, a.ends, a.out, a.starts);
    }
}
__global__ __launch_bounds__(1024) void compact(Selection a) { dense<16, 8192, false>(a); }
} // namespace
extern "C" int ix_select(const Selection *a, hipStream_t stream, int rows) {
    if (a->table) {
        produce<<<rows, 1024, 0, stream>>>(*a);
    } else if (a->cands) {
        compact<<<rows, 1024, 0, stream>>>(*a);
    } else {
        full<<<rows, 1024, 0, stream>>>(*a);
    }
    return hipGetLastError();
}
