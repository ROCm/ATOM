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

// In producer mode ids are ascending and the last block is pinned.
// This makes the only partial block the last one in the compact plane.
// Emit PAGE bindings while reading those eight-key blocks. Consumers
// instead have a dense plane of scores already in the same order.
struct Selection {
    const U *x;
    const int *ends, *cands, *starts, *batch, *pages;
    int *out, *table, *lengths;
    int stride;
};
template <int N, int L, int B, bool Plain> __device__ __forceinline__ void quick(Selection m) {
    auto x = m.x;
    auto ends = m.ends;
    auto cands = m.cands;
    auto out = m.out;
    const bool bind = !Plain && m.table != nullptr;

    int row = blockIdx.x, t = threadIdx.x, l = t % 32, w = t / 32;
    constexpr int W = N / 32;
    x += (Plain || bind) ? m.starts[row] : row * 16384;
    out += row * 512;
    if constexpr (!Plain) {
        cands += row * 2048;
    }
    const int end = ends[row];
    const int n = bind ? min(end, 16384 - ((-end) & 7)) : end;
    __shared__ int ids[Plain ? 1 : 2048];
    __shared__ U hist[B], wave[32], res[4], vals[64], win[512];
    constexpr int F = L / 4;
    __shared__ V cache[Plain ? 1 : N * (F + 1)];
    V v[F];
    if constexpr (Plain) {
#pragma unroll
        for (int j = 0; j < F; j++) {
            int vi = t * F + j;
            v[j] = (4 * vi < n) ? reinterpret_cast<const V *>(x)[vi] : V{};
        }
    } else if (bind) {
        int req = m.batch[row];
#pragma unroll
        for (int j = 0; j < 2048 / N; j++) {
            int slot = j * N + t;
            int bid = cands[slot];
            ids[slot] = bid;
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
    bool flat = !bind;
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
    if (many > 64 || d == 0 || d == B - 1 || d == H || d == H - 1) {
        rescue<N>(x, n, hist, wave, res, (int *)win, flat ? nullptr : ids);
        if (t < 512) {
            int id = win[t];
            out[t] = Plain ? id : cands[id / 8] * 8 + id % 8;
        }
        return;
    }
    // With at most 64 keys in this interior bin, the remaining
    // mantissa bits and the inverted column fit in one 32-bit word.
    // Compare pairs in parallel, then emit in original column order.
    static_assert(Shift <= 17 && N * L <= 32768);
    U high = d < H ? (1u << (31 - Shift)) - H - Drop + d : (1u << (31 - Shift)) + d - H + Drop;
    U mask = 0, yes = 0;
#pragma unroll
    for (int j = 0; j < L; j++) {
        mask |= U((a[j] >> Shift) == high) << j;
        yes |= U((a[j] >> Shift) > high) << j;
    }
    U off = mask ? atomicAdd(res + 3, __popc(mask)) : 0;
#pragma unroll
    for (int j = 0; j < L; j++) {
        if ((mask >> j) & 1) {
            U dst = off + __popc(mask & ((1u << j) - 1));
            vals[dst] = ((a[j] << 15) | (32767u - (t * L + j)));
        }
    }
    __syncthreads();
    U other0 = vals[l], other1 = vals[l + 32];
#pragma unroll
    for (int i = 0; i < 64; i += W) {
        int p = w + i;
        U key = vals[p];
        U greater = __popc(__builtin_amdgcn_ballot_w32(other0 > key)) +
                    __popc(__builtin_amdgcn_ballot_w32(other1 > key));
        if (!l && p < many && greater + 1 == rank) {
            res[0] = key;
        }
    }
    __syncthreads();
    U th = one(res[0]);
    U eq = 0;
#pragma unroll
    for (int j = 0; j < L; j++) {
        U key = (a[j] << 15) | (32767u - (t * L + j));
        eq |= U(key >= th) << j;
    }
    yes |= mask & eq;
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
    __shared__ U hist[B], wave[32], res[4], vals[64], win[512], ix[64];
    __shared__ unsigned short cols[C * W];
    __shared__ V list[C * W];
    constexpr int S = 4;
    constexpr int SB = 2048;
    if (n < N * S) {
        rescue<N>(x, n, hist, wave, res, out);
        return;
    }
    int sid = ((n / 128) * w / W) * 128 + l * 4;
    V v = *reinterpret_cast<const V *>(x + sid);
    for (int j = t; j < SB; j += N) {
        hist[j] = 0;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < S; j++) {
        atomicAdd(hist + bin<SB>(order(v[j])), 1u);
    }
    __syncthreads();
    float mean = float(512 * N * S) / n;
    int want = min(int(mean + 4.1f * sqrtf(mean) + 4.f), int(N * S));
    refine<N, SB>(hist, wave, res, want);
    U d = one(res[0]);
    constexpr int H = SB / 2, Shift = 27 - __builtin_ctz(H), Drop = 118 << (23 - Shift);
    U bound = (d ? (d < H ? (1u << (31 - Shift)) - H - Drop + d
                          : (d > H ? (1u << (31 - Shift)) + d - H + Drop : 1u << (31 - Shift)))
                       << Shift
                 : 1u);
    const float threshold = __uint_as_float((bound >> 31) ? (bound ^ 0x80000000u) : ~bound);
    const int span = (n + W * 4 - 1) / (W * 4) * 4;
    int lo = w * span, hi = min(n, lo + span);
    V *buf = list + C * w;
    auto cx = cols + C * w;
    U hits = 0;
#pragma unroll 1
    for (int pos = lo; pos < hi; pos += UROLL * 32) {
        V cand[UROLL / 4];
#pragma unroll
        for (int j = 0; j < UROLL / 4; j++) {
            int col = pos + j * 128 + l * 4;
            cand[j] = col < hi ? *reinterpret_cast<const V *>(x + col) : V{};
        }
#pragma unroll
        for (int j = 0; j < UROLL / 4; j++) {
            int col = pos + j * 128 + l * 4;

            V v = cand[j];
            bool ok;
            ok = false;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                ok |= !(__uint_as_float(v[k]) < threshold);
            }
            ok = ok && col < hi;
            U mask = __builtin_amdgcn_ballot_w32(ok);
            U dst = __builtin_amdgcn_mbcnt_lo(mask, hits);
            if (ok && dst < C) {
                buf[dst] = v;
                cx[dst] = (col - lo) >> 2;
            }
            hits += __popc(mask);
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
        ix[t] = 0;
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
    if (many <= 64) {
        U mask = 0;
#pragma unroll
        for (int j = 0; j < L; j++) {
            mask |= U(bins[j] == digit && a[j]) << j;
        }
        U off = mask ? atomicAdd(res + 3, __popc(mask)) : 0;
#pragma unroll
        for (int j = 0; j < L; j++) {
            if (mask & (1u << j)) {
                int dst = off + __popc(mask & ((1u << j) - 1));
                vals[dst] = a[j];
                ix[dst] = col[j];
            }
        }
        __syncthreads();
        U other0 = vals[l], other1 = vals[l + 32], idx0 = ix[l], idx1 = ix[l + 32];
#pragma unroll
        for (int i = 0; i < 64; i += W) {
            int p = w + i;
            U key = vals[p], id = ix[p];
            U greater =
                __popc(__builtin_amdgcn_ballot_w32(other0 > key || (other0 == key && idx0 < id))) +
                __popc(__builtin_amdgcn_ballot_w32(other1 > key || (other1 == key && idx1 < id)));
            if (!l && p < many && greater + 1 == rank) {
                res[0] = key;
                res[1] = id;
            }
        }
        __syncthreads();
    } else {

        rescue<N>(x, n, hist, wave, res, out);
        return;
    }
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
    rescue<1024, 2048>(reinterpret_cast<const U *>(m), n, hist, wave, res, a.out + 2048 * row);
}
template <int N, int L, int B, int R>
__device__ __forceinline__ void combined(Blocks a, U *hist, U *wave, U *res, U *vals, U *map) {
    const int row = blockIdx.x, t = threadIdx.x, w = t / 32, l = t % 32;
    constexpr int W = N / 32;
    auto x = a.x + a.offsets[row] / 4;
    auto out = a.out + row * 2048;
    int n = (a.ends[row] + 7) / 8;
    static_assert(N == 1024 && L % 8 == 0 && N * L < 65536);
    int base = w * 32 * L + l;
    for (int i = t; i < B; i += N) {
        hist[i] = 0;
    }
    if (!t) {
        res[3] = 0;
    }
    if (t < 128) {
        vals[t] = 0;
    }
    U keys[L];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < L; j += R) {
        V p[R], q[R];
#pragma unroll
        for (int u = 0; u < R; u++) {
            int i = base + (j + u) * 32;
            p[u] = i < n ? x[i * 2] : V{};
            q[u] = i < n ? x[i * 2 + 1] : V{};
        }
#pragma unroll
        for (int u = 0; u < R; u++) {
            int i = base + (j + u) * 32;
            U val = key(p[u], q[u], i, n);
            keys[j + u] = i < n ? val : 0;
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
            U mask = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                mask |= U((keys[j + k] >> Shift) == high) << k;
            }
            U off = mask ? atomicAdd(res + 3, __popc(mask)) : 0;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                if ((mask >> k) & 1) {
                    U dst = off + __popc(mask & ((1u << k) - 1));
                    vals[dst] = (keys[j + k] << 16) | (65535u - (base + (j + k) * 32));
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
        U id = base + 32 * j;
        U bits = __builtin_amdgcn_ballot_w32(keys[j] > th || (keys[j] == th && id <= ties));
        if (!l) {
            map[w * L + j] = bits;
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

__global__ __launch_bounds__(1024) void select_blocks(Blocks a) {
    __shared__ U hist[8192], wave[32], res[4], vals[128], map[32 * 40];
    int row = blockIdx.x, t = threadIdx.x;
    int n = (a.ends[row] + 7) / 8;
    if (n <= 2048) {
        auto out = a.out + row * 2048;
        out[t] = t < n ? t : -1;
        out[t + 1024] = t + 1024 < n ? t + 1024 : -1;
    } else if (n <= 24576) {
        combined<1024, 24, 8192, 4>(a, hist, wave, res, vals, map);
    } else if (n <= 40960) {
        combined<1024, 40, 8192, 4>(a, hist, wave, res, vals, map);
    } else {
        long_blocks(a, hist, wave, res);
    }
}
__global__ __launch_bounds__(1024) void full(Selection a) {
    if (a.ends[blockIdx.x] <= 8192) {
        quick<1024, 8, 4096, true>(a);
    } else {
        skim<1024, 12, 8192, 32>(a.x, a.ends, a.out, a.starts);
    }
}
__global__ __launch_bounds__(1024) void compact(Selection a) { quick<1024, 16, 8192, false>(a); }
} // namespace
extern "C" int ix_blocks(const Blocks *a, hipStream_t stream, int rows) {
    select_blocks<<<rows, 1024, 0, stream>>>(*a);
    return hipGetLastError();
}
extern "C" int ix_select(const Selection *a, hipStream_t stream, int rows) {
    if (a->cands) {
        compact<<<rows, 1024, 0, stream>>>(*a);
    } else {
        full<<<rows, 1024, 0, stream>>>(*a);
    }
    return hipGetLastError();
}
