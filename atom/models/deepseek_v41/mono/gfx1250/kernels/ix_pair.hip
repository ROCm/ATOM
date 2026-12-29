// SPDX-License-Identifier: MIT
#include <hip/hip_runtime.h>
#include <opus/opus.hpp>
using U = unsigned;
using B = __bf16;
using B16 = B __attribute__((ext_vector_type(16)));
using B8 = B __attribute__((ext_vector_type(8)));
using Acc = float __attribute__((ext_vector_type(8)));
// Issue disjoint work to complete clusters. One kind computes an entire
// 16x32 weights_proj tile. The other rotates and quantizes query heads.
// The cluster shape and the weight accumulation order match AITER's
// t16x32x128x6_w1x2_sk8 implementation (K=5120).
namespace ix_project {
struct Arg {
    const B16 *x, *w, *q;
    const long long *pos;
    const B8 *cs;
    B *out;
    U *y;
    unsigned char *sc;
    float *temp;
    int m;
};

__device__ __forceinline__ B16 inter(const B8 *x) {
    B8 lo = x[0], hi = x[2];
    B16 b;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        b[i] = lo[i];
        b[8 + i] = hi[i];
    }
    return b;
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1250__)

__device__ __forceinline__ void weigh(const Arg &a, int tile, int part, int t) {
    constexpr int W = 2, S = 5;
    int wave = __builtin_amdgcn_readfirstlane(t / 32), l = t % 32;
    const int r0 = (tile / (2 / W)) * 16, c0 = tile % (2 / W) * 16 * W;
    using T = opus::u8_t;
    constexpr int K = 128, P = K + 8;
    constexpr int H = 16 + 16 * W, Size = H * P * 2;
    __shared__ __attribute__((aligned(16))) T smem[Size * S];
    using Pad = opus::tdm_traits::padding<T, K * 2, 16>;
    using Cache = opus::tdm_traits::cache<0>;
    using AX = opus::tdm<T, opus::seq<K * 2, 16 / W>, Pad, Cache>;
    using BY = opus::tdm<T, opus::seq<K * 2, 16>, Pad, Cache>;
    auto x = (const T *)a.x + (r0 + wave * (16 / W)) * 10240 + part * 1280;
    auto y = (const T *)a.w + (c0 + wave * 16) * 10240 + part * 1280;
    auto issue = [&](int it) {
        // Pass the actual LDS allocation to TDM. A constant zero address
        // hides the writes from LLVM and can eliminate the shared buffer.
        U base = static_cast<U>(reinterpret_cast<uintptr_t>(smem)) + it * Size;
        auto ax = opus::make_tdm<AX>(base + wave * (16 / W) * P * 2, x + it * 256, 256u, 16 / W,
                                     10240ull, 0u, 0u);
        auto by = opus::make_tdm<BY>(base + (16 + wave * 16) * P * 2, y + it * 256, 256u, 16,
                                     10240ull, 0u, 0u);
        ax.async_load();
        by.async_load();
    };
#pragma unroll
    for (int j = 0; j < S; j++) {
        issue(j);
    }
    Acc z = {};
    // Match the 8-element fragment interleave of the original WMMA.
    // Packing 16 consecutive values changes the rounding of the dot.
    const int off = (l % 16) * P / 8 + l / 16;
    auto ptr = reinterpret_cast<B8 *>(smem) + off;
    opus::static_for<5>([&](auto jc) {
        constexpr int j = jc.value;
        constexpr int left = (4 - j) < S - 1 ? (4 - j) : S - 1;
        opus::s_wait_tensorcnt<2 * left>();
        if constexpr (W > 1) {
            __syncthreads();
        }
        auto xx = ptr + (j % S) * Size / 16;
        auto yy = xx + (16 + 16 * wave) * P / 8;
        B16 ax[4], by[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            ax[i] = inter(xx + 4 * i);
            by[i] = inter(yy + 4 * i);
        }
#pragma unroll
        for (int i = 0; i < 4; i++)
            z = __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, ax[i], false, by[i], 0, z, false,
                                                        false);
    });
    constexpr int N = W * 32;
    auto out = reinterpret_cast<Acc *>(a.temp) + tile * 8 * N + t;
    // Retire both waves' global writes before the one-signal cluster
    // rendezvous. Only split zero sums the eight fp32 partials, in order.
    out[part * N] = z;
    asm volatile("s_wait_storecnt 0" ::: "memory");
    if constexpr (W > 1) {
        __syncthreads();
    }
    if (!wave) {
        __builtin_amdgcn_s_barrier_signal(-3);
    }
    __builtin_amdgcn_s_barrier_wait(-3);
    asm volatile("" ::: "memory");
    if (part == 0) {
        Acc sum = out[0];
#pragma unroll
        for (int i = 1; i < 8; i++) {
            sum += out[i * N];
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            a.out[(r0 + l / 16 * 8 + j) * 32 + c0 + wave * 16 + l % 16] = B(sum[j]);
        }
    }
}
#endif
__device__ __forceinline__ void rope(const Arg &a, int i) {
    int token = i / 256;
    if (token >= a.m) {
        return;
    }
    int blk = i % 8;
    B16 vals = a.q[i];
    Acc x, y;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        x[j] = float(vals[j]);
        y[j] = float(vals[j + 8]);
    }
    if (blk >= 4) {
        int pos = a.pos[token];
        B8 c = a.cs[pos * 8 + blk - 4];
        B8 s = a.cs[pos * 8 + blk];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float u = float(vals[2 * j]), v = float(vals[2 * j + 1]);
            float lo = float(B(u * float(c[j]) - v * float(s[j])));
            float hi = float(B(v * float(c[j]) + u * float(s[j])));
            if (j < 4) {
                x[2 * j] = lo;
                x[2 * j + 1] = hi;
            } else {
                y[2 * j - 8] = lo;
                y[2 * j - 7] = hi;
            }
        }
    }
    float am = 6.0f * __uint_as_float(0x00800000);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        am = fmaxf(am, fmaxf(fabsf(x[j]), fabsf(y[j])));
    }
    am = fmaxf(am, __shfl_xor(am, 1));
    U scale = min(255u, (__float_as_uint(am * (1.f / 6.f)) + 0x7fffffu) >> 23);
    float sc = __uint_as_float(scale << 23);
    if (!(i & 1)) {
        a.sc[i / 2] = scale;
    }
    reinterpret_cast<uint2 *>(a.y)[i] =
        make_uint2(__builtin_amdgcn_cvt_scalef32_pk8_fp4_f32(x, sc),
                   __builtin_amdgcn_cvt_scalef32_pk8_fp4_f32(y, sc));
}

__global__ __attribute__((cluster_dims(8, 1, 1))) __launch_bounds__(64) void both(Arg a) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1250__)
    constexpr int W = 2, R = 2;
    int n = a.m / 16;
    int b = blockIdx.x / 8, part = blockIdx.x % 8, t = threadIdx.x;
    if (b < n) {
        __builtin_amdgcn_s_setprio(3);
        weigh(a, b, part, t);
    } else {
        int start = (blockIdx.x - n * 8) * W * 32 * R + t;
#pragma unroll
        for (int j = 0; j < R; j++) {
            int i = start + j * W * 32;
            // One kind of head fragment per wave. Adjacent 16-value
            // fragments still share their original 32-value scale.
            i = (i & ~255) + ((i & 28) << 1) + ((i & 32) >> 3) + (i & 3) + (i & 192);
            rope(a, i);
        }
    }
#endif
}

} // namespace ix_project
using ix_project::Arg;
extern "C" int ix_pair(const Arg *arg, hipStream_t s, int rows) {
    Arg a = *arg;
    if (a.m != rows || a.m % 16) {
        return hipErrorInvalidValue;
    }
    int tiles = a.m / 16;
    int cnt = a.m / 4;
    hipLaunchAttribute attr{};
    attr.id = hipLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = 8;
    attr.val.clusterDim.y = 1;
    attr.val.clusterDim.z = 1;
    const hipLaunchConfig_t cfg{dim3((cnt + tiles) * 8), dim3(64), 0, s, &attr, 1};
    return hipLaunchKernelEx(&cfg, ix_project::both, a);
}
