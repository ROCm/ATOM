# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MI455X (gfx1250) V=129280 zero-materialization 1-pass online-softmax + Top-K/Top-P sampler.

Eliminates PyTorch's FP32 `[M_rows, 129280]` `cunn_SoftMaxForwardGmem` HBM
materialization (99-174 MB/step at B=32..56, k=5) by streaming BF16 logits
directly from L2 (20B scratch, 0-spill revision), computing exact online
(row_max, Z), exact 256-bin + LDS bitonic-sort Top-K/Top-P thresholds with
O(1) bin-255 reconstruction, and drawing via SplitMix64 nonlinear avalanche +
hardware `v_prng_b32` whitening on `at::cuda::getCurrentCUDAStream()`.

Zero side effects on CPU or non-gfx1250 imports: JIT compilation runs lazily
only when `can_use_fused_v41_sampler(...)` succeeds on `gfx1250`, and falls
back gracefully if compilation is unavailable.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import torch

from atom.sampling_params import SAMPLER_EPS
from atom.utils import envs

logger = logging.getLogger(__name__)

V41_VOCAB_SIZE = 129280

_EXT_LOCK = threading.Lock()
_EXT_MOD: Any = None  # None = uninitialized, False = failed/unavailable, module = ready

_HIP_SRC = r"""
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <cmath>
#include <cfloat>

namespace atom_v41_sampler {

using bf16 = __hip_bfloat16;

struct alignas(16) bf16x8 {
    bf16 v[8];
};

// Standard Philox-4x32 fallback (used when hardware v_prng_b32 is disabled or unavailable).
__device__ __forceinline__ uint4 philox_4x32(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    uint32_t k0, uint32_t k1, int n_rounds = 10
) {
    constexpr uint32_t PHILOX_M0 = 0xD2511F53u;
    constexpr uint32_t PHILOX_M1 = 0xCD9E8D57u;
    constexpr uint32_t PHILOX_W0 = 0x9E3779B9u;
    constexpr uint32_t PHILOX_W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < n_rounds; ++r) {
        uint64_t p0 = static_cast<uint64_t>(PHILOX_M0) * c0;
        uint64_t p1 = static_cast<uint64_t>(PHILOX_M1) * c2;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += PHILOX_W0;
        k1 += PHILOX_W1;
    }
    return make_uint4(c0, c1, c2, c3);
}

// Hardware gfx1250 v_prng_b32 mixed with nonlinear SplitMix64 avalanche -> uniform (0, 1) float32.
// Note: v_prng_b32 on gfx1250 is a 1-step GF(2)-linear LFSR; SplitMix64 avalanche MUST
// precede it to prevent GF(2) correlation across sequential (row * V + vid) counters.
__device__ __forceinline__ float gfx1250_uniform01(uint32_t seed, uint64_t counter, bool use_hw_prng) {
    uint32_t rbits;
#if defined(__gfx1250__) && __has_builtin(__builtin_amdgcn_prng_b32)
    if (use_hw_prng) {
        uint64_t z = counter + (static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL) + 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        uint32_t h = static_cast<uint32_t>(z ^ (z >> 31));
        rbits = __builtin_amdgcn_prng_b32(h) ^ (h * 0x85EBCA6Bu);
        rbits ^= (rbits >> 16);
    } else
#endif
    {
        uint4 out = philox_4x32(
            static_cast<uint32_t>(counter),
            static_cast<uint32_t>(counter >> 32),
            0u, 0u, seed, 0u, 10
        );
        rbits = out.x;
    }
    // Map uint32 -> strictly positive (0, 1) in (2^-25, 1 - 2^-25).
    return (static_cast<float>(rbits >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

// Map log-gap to [0, NUM_BINS - 1] safely in float BEFORE static_cast<int>.
// Prevents UB / negative wrap on +inf, NaN, or huge gaps (-inf logits / tiny temp).
__device__ __forceinline__ int gap_to_bin(float gap) {
    constexpr int NUM_BINS = 256;
    return (gap <= 0.0f)
        ? 0
        : ((!(gap < 21.25f)) ? (NUM_BINS - 1) : (1 + static_cast<int>(gap * 12.0f)));
}

// ============================================================================
// Zero-Materialization 1-Pass Online-Softmax + Exact Top-K/Top-P Sampler
// (gfx1250, V=129280, L2-streaming 0-spill / 20B-scratch revision).
//   - Input: logits [M_rows, 129280] contiguous BF16
//   - Zero [M_rows, V] FP32 HBM write (eliminates cunn_SoftMaxForwardGmem)
//   - Block: 1024 threads (32 Wave32 warps), 1 CTA per row
// ============================================================================
__global__ __launch_bounds__(1024, 1)
void c3_zero_mat_online_softmax_sample_v129280_kernel(
    const bf16* __restrict__ logits,          // [M_rows, 129280] BF16
    const float* __restrict__ temperatures,   // [M_rows]
    const int32_t* __restrict__ top_ks,       // optional [M_rows] / [1] (<=0 disabled)
    const float* __restrict__ top_ps,         // optional [M_rows] / [1] (>=1.0 disabled)
    int32_t* __restrict__ sampled_ids,        // [M_rows] sampled token id
    int M_rows,
    int32_t top_k_scalar,
    float top_p_scalar,
    int top_k_stride,
    int top_p_stride,
    uint32_t rng_seed,
    float greedy_eps,
    bool use_hw_prng
) {
    constexpr int V = 129280;
    constexpr int BLOCK_THREADS = 1024;
    constexpr int NUM_WARPS = 32;
    constexpr int VEC_ITERS = 16; // 16 * 1024 * 8 = 131072 >= 129280; L2-streaming -> 0 VGPR spill
    constexpr int NUM_BINS = 256;
    constexpr int EDGE_CAP = 2048;

    __shared__ float s_warp_max[32];
    __shared__ float s_warp_sum[32];
    __shared__ float s_warp_raw_val[32];
    __shared__ int32_t s_warp_raw_id[32];
    __shared__ uint32_t s_hist_cnt[NUM_BINS];
    __shared__ float s_hist_mass[NUM_BINS];
    __shared__ float s_edge_prob[EDGE_CAP];
    __shared__ int32_t s_edge_id[EDGE_CAP];
    __shared__ uint32_t s_edge_len;
    __shared__ float s_scalars[8];   // row_max, inv_Z, tau_prob, rem_p, strict_mass, kept_norm_inv, radix_rp, radix_strict_m
    __shared__ int32_t s_ints[8];    // raw_argmax, cut_bin, rem_k, tie_max_id
    __shared__ uint32_t s_radix[4];  // prefix_val, prefix_mask, rk/take_tie/rem_rank, hi_bin

    const int row = blockIdx.x;
    if (row >= M_rows) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float temp = temperatures[row];
    const bool is_greedy = (temp <= greedy_eps);
    const float inv_temp = 1.0f / fmaxf(temp, greedy_eps);
    const int32_t req_topk = (top_ks != nullptr) ? top_ks[row * top_k_stride] : top_k_scalar;
    const float req_topp   = (top_ps != nullptr) ? top_ps[row * top_p_stride] : top_p_scalar;

    // 1. Vectorized 128-bit HBM read of 129,280 BF16 logits (online softmax + raw argmax).
    //    Initialize with -HUGE_VALF (-INFINITY) so an all--inf row yields token 0,
    //    not 2147483647, and guard (-inf) - (-inf) in online softmax updates.
    float m_local = -HUGE_VALF;
    float d_local = 0.0f;
    float raw_max = -HUGE_VALF;
    int32_t raw_id = 2147483647;

    const bf16* row_ptr = logits + static_cast<int64_t>(row) * V;

    #pragma unroll
    for (int it = 0; it < VEC_ITERS; ++it) {
        const int col_base = (it * BLOCK_THREADS + tid) * 8;
        if (col_base < V) {
            bf16x8 v_cur = *reinterpret_cast<const bf16x8*>(row_ptr + col_base);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float raw = __bfloat162float(v_cur.v[j]);
                int32_t vid = col_base + j;
                if (raw > raw_max || (raw == raw_max && vid < raw_id)) {
                    raw_max = raw;
                    raw_id = vid;
                }
                float sc = raw * inv_temp;
                if (sc > -HUGE_VALF) {
                    float m_new = fmaxf(m_local, sc);
                    float scale = (m_local == m_new) ? 1.0f : __expf(m_local - m_new);
                    d_local = d_local * scale + __expf(sc - m_new);
                    m_local = m_new;
                }
            }
        }
    }

    // Reduce raw argmax + online (m, d) across Wave32.
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_raw = __shfl_xor(raw_max, offset, 32);
        int32_t other_id = __shfl_xor(raw_id, offset, 32);
        if (other_raw > raw_max || (other_raw == raw_max && other_id < raw_id)) {
            raw_max = other_raw;
            raw_id = other_id;
        }
        float other_m = __shfl_xor(m_local, offset, 32);
        float other_d = __shfl_xor(d_local, offset, 32);
        float m_comb = fmaxf(m_local, other_m);
        float s1 = (m_local == m_comb) ? 1.0f : __expf(m_local - m_comb);
        float s2 = (other_m == m_comb) ? 1.0f : __expf(other_m - m_comb);
        d_local = d_local * s1 + other_d * s2;
        m_local = m_comb;
    }

    if (lane == 0) {
        s_warp_raw_val[warp_id] = raw_max;
        s_warp_raw_id[warp_id]  = raw_id;
        s_warp_max[warp_id]     = m_local;
        s_warp_sum[warp_id]     = d_local;
    }
    if (tid < NUM_BINS) {
        s_hist_cnt[tid]  = 0u;
        s_hist_mass[tid] = 0.0f;
    }
    if (tid == 0) {
        s_edge_len = 0u;
    }
    __syncthreads();

    if (tid < 32) {
        float r_val = (tid < NUM_WARPS) ? s_warp_raw_val[tid] : -HUGE_VALF;
        int32_t r_id = (tid < NUM_WARPS) ? s_warp_raw_id[tid] : 2147483647;
        float m_w = (tid < NUM_WARPS) ? s_warp_max[tid] : -HUGE_VALF;
        float d_w = (tid < NUM_WARPS) ? s_warp_sum[tid] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float or_val = __shfl_xor(r_val, offset, 32);
            int32_t or_id = __shfl_xor(r_id, offset, 32);
            if (or_val > r_val || (or_val == r_val && or_id < r_id)) {
                r_val = or_val;
                r_id = or_id;
            }
            float om = __shfl_xor(m_w, offset, 32);
            float od = __shfl_xor(d_w, offset, 32);
            float mc = fmaxf(m_w, om);
            float s1 = (m_w == mc) ? 1.0f : __expf(m_w - mc);
            float s2 = (om == mc) ? 1.0f : __expf(om - mc);
            d_w = d_w * s1 + od * s2;
            m_w = mc;
        }
        if (tid == 0) {
            s_ints[0]    = (r_id < V) ? r_id : 0;
            s_scalars[0] = m_w;
            s_scalars[1] = (d_w > 0.0f) ? (1.0f / d_w) : 0.0f;
        }
    }
    __syncthreads();

    // Greedy fastpath: lowest-id argmax tie-break.
    if (is_greedy) {
        if (tid == 0) {
            sampled_ids[row] = s_ints[0];
        }
        return;
    }

    const float row_max = s_scalars[0];
    const float inv_Z   = s_scalars[1];
    const bool need_filter = ((req_topk > 0 && req_topk < V) || (req_topp < 1.0f));

    float tau_prob = 0.0f;
    int32_t tie_max_id = V;
    float kept_norm_inv = 1.0f;

    if (need_filter) {
        // 2. Build 256-bin log-gap histogram in LDS from L2-hot BF16 logits.
        //    Skip bin 255 atomics and reconstruct bin 255 in O(1) on thread 0.
        #pragma unroll
        for (int it = 0; it < VEC_ITERS; ++it) {
            const int col_base = (it * BLOCK_THREADS + tid) * 8;
            if (col_base < V) {
                bf16x8 v_cur = *reinterpret_cast<const bf16x8*>(row_ptr + col_base);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float sc = __bfloat162float(v_cur.v[j]) * inv_temp;
                    float gap = row_max - sc;
                    float p = (sc > -HUGE_VALF) ? (__expf(-gap) * inv_Z) : 0.0f;
                    int bin = gap_to_bin(gap);
                    if (bin < NUM_BINS - 1) {
                        atomicAdd(&s_hist_cnt[bin], 1u);
                        atomicAdd(&s_hist_mass[bin], p);
                    }
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t sum_c254 = 0u;
            float sum_m254 = 0.0f;
            for (int b = 0; b < NUM_BINS - 1; ++b) {
                sum_c254 += s_hist_cnt[b];
                sum_m254 += s_hist_mass[b];
            }
            s_hist_cnt[NUM_BINS - 1]  = static_cast<uint32_t>(V) - sum_c254;
            s_hist_mass[NUM_BINS - 1] = fmaxf(0.0f, 1.0f - sum_m254);
            int32_t k_lim = (req_topk > 0 && req_topk < V) ? req_topk : V;
            uint32_t cum_c = 0u;
            float cum_m = 0.0f;
            int cut_bin = NUM_BINS - 1;
            uint32_t rem_k = static_cast<uint32_t>(k_lim);
            float rem_p = req_topp;
            for (int b = 0; b < NUM_BINS; ++b) {
                uint32_t c = s_hist_cnt[b];
                float m = s_hist_mass[b];
                bool k_cross = (cum_c + c >= static_cast<uint32_t>(k_lim));
                bool p_cross = (req_topp < 1.0f) && (cum_m + m >= req_topp);
                if (k_cross || p_cross) {
                    cut_bin = b;
                    rem_k = static_cast<uint32_t>(k_lim) - cum_c;
                    rem_p = req_topp - cum_m;
                    break;
                }
                cum_c += c;
                cum_m += m;
            }
            s_ints[1]    = cut_bin;
            s_ints[2]    = static_cast<int32_t>(rem_k);
            s_scalars[3] = rem_p;
            s_scalars[4] = cum_m; // strict mass above cut_bin
        }
        __syncthreads();

        const int cut_bin = s_ints[1];
        // Compact boundary bin items into LDS.
        #pragma unroll
        for (int it = 0; it < VEC_ITERS; ++it) {
            const int col_base = (it * BLOCK_THREADS + tid) * 8;
            if (col_base < V) {
                bf16x8 v_cur = *reinterpret_cast<const bf16x8*>(row_ptr + col_base);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float sc = __bfloat162float(v_cur.v[j]) * inv_temp;
                    float gap = row_max - sc;
                    int bin = gap_to_bin(gap);
                    if (bin == cut_bin) {
                        uint32_t pos = atomicAdd(&s_edge_len, 1u);
                        if (pos < EDGE_CAP) {
                            s_edge_prob[pos] = (sc > -HUGE_VALF) ? (__expf(-gap) * inv_Z) : 0.0f;
                            s_edge_id[pos]   = col_base + j;
                        }
                    }
                }
            }
        }
        __syncthreads();

        // Handle boundary bin overflow (s_edge_len > EDGE_CAP) 100% on-device
        // with zero host sync via 4-pass IEEE-754 float-bit radix refinement
        // + 2-pass vid selection (reusing s_hist_cnt / s_hist_mass).
        if (s_edge_len > static_cast<uint32_t>(EDGE_CAP)) {
            if (tid == 0) {
                s_radix[0]   = 0u;
                s_radix[1]   = 0u;
                s_radix[2]   = static_cast<uint32_t>(s_ints[2]);
                s_scalars[6] = s_scalars[3];
                s_scalars[7] = s_scalars[4];
            }
            __syncthreads();

            for (int shift = 24; shift >= 0; shift -= 8) {
                if (tid < NUM_BINS) {
                    s_hist_cnt[tid]  = 0u;
                    s_hist_mass[tid] = 0.0f;
                }
                __syncthreads();

                const uint32_t pval  = s_radix[0];
                const uint32_t pmask = s_radix[1];
                #pragma unroll
                for (int it = 0; it < VEC_ITERS; ++it) {
                    const int col_base = (it * BLOCK_THREADS + tid) * 8;
                    if (col_base < V) {
                        bf16x8 v_cur = *reinterpret_cast<const bf16x8*>(row_ptr + col_base);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            float sc = __bfloat162float(v_cur.v[j]) * inv_temp;
                            float gap = row_max - sc;
                            if (gap_to_bin(gap) == cut_bin) {
                                float p = (sc > -HUGE_VALF) ? (__expf(-gap) * inv_Z) : 0.0f;
                                if (!(p > 0.0f)) p = 0.0f;
                                uint32_t u = __float_as_uint(p);
                                if ((u & pmask) == pval) {
                                    uint32_t sub = 255u - ((u >> shift) & 0xFFu);
                                    atomicAdd(&s_hist_cnt[sub], 1u);
                                    atomicAdd(&s_hist_mass[sub], p);
                                }
                            }
                        }
                    }
                }
                __syncthreads();

                if (tid == 0) {
                    uint32_t rk = s_radix[2];
                    float rp = s_scalars[6];
                    float strict_m = s_scalars[7];
                    uint32_t cum_c = 0u;
                    float cum_m = 0.0f;
                    int csub = 0;
                    bool found = false;
                    int last_ne = 0;
                    uint32_t last_cum_c = 0u;
                    float last_cum_m = 0.0f;
                    for (int sub = 0; sub < NUM_BINS; ++sub) {
                        uint32_t c = s_hist_cnt[sub];
                        float m = s_hist_mass[sub];
                        if (c > 0u) {
                            last_ne = sub;
                            last_cum_c = cum_c;
                            last_cum_m = cum_m;
                        }
                        bool k_cross = (c > 0u) && (cum_c + c >= rk);
                        bool p_cross = (c > 0u) && (req_topp < 1.0f) && (cum_m + m >= rp);
                        if (k_cross || p_cross) {
                            csub = sub;
                            found = true;
                            break;
                        }
                        cum_c += c;
                        cum_m += m;
                    }
                    if (!found) {
                        csub = last_ne;
                        cum_c = last_cum_c;
                        cum_m = last_cum_m;
                    }
                    uint32_t byte_val = 255u - static_cast<uint32_t>(csub);
                    s_radix[0]   = pval | (byte_val << shift);
                    s_radix[1]   = pmask | (0xFFu << shift);
                    s_radix[2]   = (rk > cum_c) ? (rk - cum_c) : 0u;
                    s_scalars[6] = rp - cum_m;
                    s_scalars[7] = strict_m + cum_m;
                    if (shift == 0) {
                        uint32_t n_tie = s_hist_cnt[csub];
                        float t_prob = __uint_as_float(s_radix[0]);
                        uint32_t k_take = min(s_radix[2], n_tie);
                        uint32_t take_tie = k_take;
                        if (req_topp < 1.0f) {
                            uint32_t p_cnt = 0u;
                            float rem_p_now = s_scalars[6];
                            if (rem_p_now > 0.0f && t_prob > 0.0f) {
                                float f_cnt = ceilf(rem_p_now / t_prob);
                                p_cnt = (f_cnt >= static_cast<float>(n_tie))
                                    ? n_tie
                                    : static_cast<uint32_t>(f_cnt);
                                if (p_cnt == 0u) p_cnt = 1u;
                                while (p_cnt > 1u && static_cast<float>(p_cnt - 1u) * t_prob >= rem_p_now) {
                                    --p_cnt;
                                }
                                while (p_cnt < n_tie && static_cast<float>(p_cnt) * t_prob < rem_p_now) {
                                    ++p_cnt;
                                }
                            } else if (s_scalars[7] == 0.0f && n_tie > 0u) {
                                p_cnt = 1u;
                            }
                            take_tie = min(k_take, p_cnt);
                            if (s_scalars[7] == 0.0f && take_tie == 0u && n_tie > 0u) {
                                take_tie = 1u;
                            }
                        }
                        s_radix[2]   = take_tie;
                        s_scalars[2] = t_prob;
                        float total_kept_mass = s_scalars[7] + static_cast<float>(take_tie) * t_prob;
                        s_scalars[5] = (total_kept_mass > 0.0f) ? (1.0f / total_kept_mass) : 1.0f;
                        if (take_tie == 0u) {
                            s_ints[3] = -1;
                        }
                    }
                }
                __syncthreads();
            }

            const uint32_t take_tie = s_radix[2];
            if (take_tie > 0u) {
                const uint32_t tau_bits = s_radix[0];
                if (tid < NUM_BINS) {
                    s_hist_cnt[tid] = 0u;
                }
                __syncthreads();

                #pragma unroll
                for (int it = 0; it < VEC_ITERS; ++it) {
                    const int col_base = (it * BLOCK_THREADS + tid) * 8;
                    if (col_base < V) {
                        bf16x8 v_cur = *reinterpret_cast<const bf16x8*>(row_ptr + col_base);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            float sc = __bfloat162float(v_cur.v[j]) * inv_temp;
                            float gap = row_max - sc;
                            if (gap_to_bin(gap) == cut_bin) {
                                float p = (sc > -HUGE_VALF) ? (__expf(-gap) * inv_Z) : 0.0f;
                                if (!(p > 0.0f)) p = 0.0f;
                                if (__float_as_uint(p) == tau_bits) {
                                    int32_t vid = col_base + j;
                                    atomicAdd(&s_hist_cnt[vid >> 9], 1u);
                                }
                            }
                        }
                    }
                }
                __syncthreads();

                if (tid == 0) {
                    uint32_t cum = 0u;
                    uint32_t hi = 0u;
                    uint32_t rem_rank = take_tie;
                    for (uint32_t b = 0u; b < NUM_BINS; ++b) {
                        uint32_t c = s_hist_cnt[b];
                        if (c > 0u && cum + c >= take_tie) {
                            hi = b;
                            rem_rank = take_tie - cum;
                            break;
                        }
                        cum += c;
                    }
                    s_radix[3] = hi;
                    s_radix[2] = rem_rank;
                }
                __syncthreads();

                const uint32_t hi_bin = s_radix[3];
                if (tid < 16) {
                    s_hist_cnt[tid] = 0u;
                }
                __syncthreads();

                #pragma unroll
                for (int it = 0; it < VEC_ITERS; ++it) {
                    const int col_base = (it * BLOCK_THREADS + tid) * 8;
                    if (col_base < V && (static_cast<uint32_t>(col_base) >> 9) == hi_bin) {
                        bf16x8 v_cur = *reinterpret_cast<const bf16x8*>(row_ptr + col_base);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            float sc = __bfloat162float(v_cur.v[j]) * inv_temp;
                            float gap = row_max - sc;
                            if (gap_to_bin(gap) == cut_bin) {
                                float p = (sc > -HUGE_VALF) ? (__expf(-gap) * inv_Z) : 0.0f;
                                if (!(p > 0.0f)) p = 0.0f;
                                if (__float_as_uint(p) == tau_bits) {
                                    uint32_t lo = static_cast<uint32_t>(col_base + j) & 511u;
                                    atomicOr(&s_hist_cnt[lo >> 5], 1u << (lo & 31u));
                                }
                            }
                        }
                    }
                }
                __syncthreads();

                if (tid == 0) {
                    uint32_t rem_rank = s_radix[2];
                    int32_t found_id = -1;
                    for (uint32_t w = 0u; w < 16u; ++w) {
                        uint32_t mask = s_hist_cnt[w];
                        uint32_t pop = static_cast<uint32_t>(__popc(mask));
                        if (pop >= rem_rank) {
                            uint32_t seen = 0u;
                            for (uint32_t bit = 0u; bit < 32u; ++bit) {
                                if (mask & (1u << bit)) {
                                    ++seen;
                                    if (seen == rem_rank) {
                                        found_id = static_cast<int32_t>((hi_bin << 9) | (w << 5) | bit);
                                        break;
                                    }
                                }
                            }
                            break;
                        }
                        rem_rank -= pop;
                    }
                    s_ints[3] = found_id;
                }
                __syncthreads();
            }
        } else {
            // Parallel bitonic sort of boundary items in LDS (n_edge <= EDGE_CAP).
            const int n_edge = static_cast<int>(s_edge_len);
            int pow2 = 1;
            while (pow2 < n_edge) pow2 <<= 1;
            for (int i = tid; i < pow2; i += BLOCK_THREADS) {
                if (i >= n_edge && i < EDGE_CAP) {
                    s_edge_prob[i] = -1.0f;
                    s_edge_id[i]   = 2147483647;
                }
            }
            __syncthreads();

            for (int k_step = 2; k_step <= pow2; k_step <<= 1) {
                for (int j_step = k_step >> 1; j_step > 0; j_step >>= 1) {
                    for (int idx = tid; idx < pow2; idx += BLOCK_THREADS) {
                        int ixj = idx ^ j_step;
                        if (ixj > idx && ixj < EDGE_CAP) {
                            bool desc = ((idx & k_step) == 0);
                            float pi = s_edge_prob[idx], pj = s_edge_prob[ixj];
                            int32_t ii = s_edge_id[idx], ij = s_edge_id[ixj];
                            bool i_better = (pi > pj) || (pi == pj && ii < ij);
                            if (desc != i_better) {
                                s_edge_prob[idx] = pj; s_edge_id[idx] = ij;
                                s_edge_prob[ixj] = pi; s_edge_id[ixj] = ii;
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            if (tid == 0) {
                int rem_k = s_ints[2];
                float rem_p = s_scalars[3];
                float strict_mass = s_scalars[4];
                int take_edge = min(rem_k, n_edge);
                float edge_mass = 0.0f;
                if (req_topp < 1.0f) {
                    int p_cnt = 0;
                    for (int i = 0; i < take_edge; ++i) {
                        edge_mass += s_edge_prob[i];
                        p_cnt = i + 1;
                        if (edge_mass >= rem_p) break;
                    }
                    if (strict_mass == 0.0f && p_cnt == 0 && n_edge > 0) {
                        p_cnt = 1;
                        edge_mass = s_edge_prob[0];
                    }
                    take_edge = min(take_edge, p_cnt);
                } else {
                    for (int i = 0; i < take_edge; ++i) edge_mass += s_edge_prob[i];
                }
                if (take_edge > 0 && take_edge <= n_edge) {
                    s_scalars[2] = s_edge_prob[take_edge - 1];
                    s_ints[3]    = s_edge_id[take_edge - 1];
                } else {
                    s_scalars[2] = FLT_MAX;
                    s_ints[3]    = -1;
                }
                float total_kept_mass = strict_mass + edge_mass;
                s_scalars[5] = (total_kept_mass > 0.0f) ? (1.0f / total_kept_mass) : 1.0f;
            }
            __syncthreads();
        }

        tau_prob      = s_scalars[2];
        tie_max_id    = s_ints[3];
        kept_norm_inv = s_scalars[5];
    }

    // 3. Final L2-streaming pass: exponential race over filtered target distribution.
    const int cut_bin_final = need_filter ? s_ints[1] : NUM_BINS;
    float best_key = -1.0f;
    int32_t best_id = s_ints[0];

    #pragma unroll
    for (int it = 0; it < VEC_ITERS; ++it) {
        const int col_base = (it * BLOCK_THREADS + tid) * 8;
        if (col_base < V) {
            bf16x8 v_cur = *reinterpret_cast<const bf16x8*>(row_ptr + col_base);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int32_t vid = col_base + j;
                float sc = __bfloat162float(v_cur.v[j]) * inv_temp;
                float gap = row_max - sc;
                float p = (sc > -HUGE_VALF) ? (__expf(-gap) * inv_Z) : 0.0f;
                if (!(p > 0.0f)) p = 0.0f;
                bool keep = true;
                if (need_filter) {
                    int bin = gap_to_bin(gap);
                    if (bin < cut_bin_final) {
                        keep = true;
                    } else if (bin > cut_bin_final) {
                        keep = false;
                    } else {
                        keep = (p > tau_prob) || (p == tau_prob && vid <= tie_max_id);
                    }
                }
                float p_filt = keep ? (p * kept_norm_inv) : 0.0f;
                if (p_filt > 0.0f) {
                    uint64_t ctr = static_cast<uint64_t>(row) * V + static_cast<uint64_t>(vid);
                    float u = gfx1250_uniform01(rng_seed, ctr, use_hw_prng);
                    float key = p_filt / fmaxf(-__logf(u), 1e-37f);
                    if (key > best_key || (key == best_key && vid < best_id)) {
                        best_key = key;
                        best_id = vid;
                    }
                }
            }
        }
    }

    // Wave32 + 32-warp reduction of best (key, lowest_id).
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ok = __shfl_xor(best_key, offset, 32);
        int32_t oi = __shfl_xor(best_id, offset, 32);
        if (ok > best_key || (ok == best_key && oi < best_id)) {
            best_key = ok;
            best_id = oi;
        }
    }
    if (lane == 0) {
        s_warp_max[warp_id]    = best_key;
        s_warp_raw_id[warp_id] = best_id;
    }
    __syncthreads();

    if (tid < 32) {
        float bk = (tid < NUM_WARPS) ? s_warp_max[tid] : -1.0f;
        int32_t bi = (tid < NUM_WARPS) ? s_warp_raw_id[tid] : 2147483647;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ok = __shfl_xor(bk, offset, 32);
            int32_t oi = __shfl_xor(bi, offset, 32);
            if (ok > bk || (ok == bk && oi < bi)) {
                bk = ok;
                bi = oi;
            }
        }
        if (tid == 0) {
            sampled_ids[row] = (bk > 0.0f) ? bi : s_ints[0];
        }
    }
}

} // namespace atom_v41_sampler

void launch_zero_mat_online_softmax_sample(
    torch::Tensor logits,
    torch::Tensor temperatures,
    c10::optional<torch::Tensor> top_ks,
    c10::optional<torch::Tensor> top_ps,
    torch::Tensor sampled_ids,
    int64_t top_k_scalar,
    double top_p_scalar,
    int top_k_stride,
    int top_p_stride,
    int64_t rng_seed,
    double greedy_eps,
    bool use_hw_prng
) {
    const int M_rows = logits.size(0);
    if (M_rows == 0) return;
    atom_v41_sampler::c3_zero_mat_online_softmax_sample_v129280_kernel<<<
        M_rows, 1024, 0, at::cuda::getCurrentCUDAStream()
    >>>(
        reinterpret_cast<const atom_v41_sampler::bf16*>(logits.data_ptr()),
        temperatures.data_ptr<float>(),
        top_ks.has_value() ? top_ks.value().data_ptr<int32_t>() : nullptr,
        top_ps.has_value() ? top_ps.value().data_ptr<float>() : nullptr,
        sampled_ids.data_ptr<int32_t>(),
        M_rows,
        static_cast<int32_t>(top_k_scalar),
        static_cast<float>(top_p_scalar),
        top_k_stride,
        top_p_stride,
        static_cast<uint32_t>(rng_seed),
        static_cast<float>(greedy_eps),
        use_hw_prng
    );
}
"""

_CPP_DECL = r"""
void launch_zero_mat_online_softmax_sample(
    torch::Tensor logits,
    torch::Tensor temperatures,
    c10::optional<torch::Tensor> top_ks,
    c10::optional<torch::Tensor> top_ps,
    torch::Tensor sampled_ids,
    int64_t top_k_scalar,
    double top_p_scalar,
    int top_k_stride,
    int top_p_stride,
    int64_t rng_seed,
    double greedy_eps,
    bool use_hw_prng
);
"""


def _next_rng_seed(device: torch.device | None = None) -> int:
    """Derive a 32-bit seed from PyTorch's RNG state so `torch.manual_seed`
    (and `torch.cuda.manual_seed`) control reproducibility without a private
    `os.urandom` state or GPU synchronization."""
    seed = int(torch.randint(0, 1 << 32, (1,), dtype=torch.int64).item())
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        seed ^= int(torch.cuda.initial_seed()) & 0xFFFFFFFF
    return seed & 0xFFFFFFFF


def _load_extension() -> Any:
    """Lazy-compile the gfx1250 HIP sampler extension once; return None on failure."""
    global _EXT_MOD
    if _EXT_MOD is False:
        return None
    if _EXT_MOD is not None:
        return _EXT_MOD
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None
    with _EXT_LOCK:
        if _EXT_MOD is False:
            return None
        if _EXT_MOD is not None:
            return _EXT_MOD
        try:
            from torch.utils.cpp_extension import load_inline

            _EXT_MOD = load_inline(
                name="atom_v41_fused_sampler_gfx1250",
                cpp_sources=_CPP_DECL,
                cuda_sources=_HIP_SRC,
                functions=["launch_zero_mat_online_softmax_sample"],
                extra_cuda_cflags=["-O3", "--offload-arch=gfx1250"],
                verbose=False,
            )
            return _EXT_MOD
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "atom_v41_fused_sampler_gfx1250 JIT compile failed (%s); "
                "falling back to Triton/aiter sampler. Set ATOM_FUSED_V41_SAMPLER=0 "
                "to silence.",
                exc,
            )
            _EXT_MOD = False
            return None


def _is_valid_top_k(top_ks: int | torch.Tensor | None, num_rows: int) -> bool:
    if top_ks is None or (isinstance(top_ks, int) and not isinstance(top_ks, bool)):
        return True
    if isinstance(top_ks, torch.Tensor):
        return (
            top_ks.is_cuda
            and top_ks.dtype == torch.int32
            and top_ks.is_contiguous()
            and top_ks.dim() == 1
            and top_ks.numel() in (1, num_rows)
        )
    return False


def _is_valid_top_p(top_ps: float | torch.Tensor | None, num_rows: int) -> bool:
    if top_ps is None or (
        isinstance(top_ps, (int, float)) and not isinstance(top_ps, bool)
    ):
        return True
    if isinstance(top_ps, torch.Tensor):
        return (
            top_ps.is_cuda
            and top_ps.dtype == torch.float32
            and top_ps.is_contiguous()
            and top_ps.dim() == 1
            and top_ps.numel() in (1, num_rows)
        )
    return False


def can_use_zero_mat_sampler(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: int | torch.Tensor | None,
    top_ps: float | torch.Tensor | None,
    *,
    keep_top_k_ties: bool = False,
) -> bool:
    """Return True iff the gfx1250 V=129280 zero-mat HIP sampler can serve this call."""
    if not envs.ATOM_FUSED_V41_SAMPLER:
        return False
    if keep_top_k_ties:
        # Lossless ratio verify expects whole tie groups at the top-k cut;
        # keep the tie-preserving aiter path when armed.
        return False
    if not envs._runs_on_gfx1250():
        return False
    if (
        not logits.is_cuda
        or logits.dim() != 2
        or logits.shape[0] <= 0
        or logits.shape[1] != V41_VOCAB_SIZE
        or logits.dtype != torch.bfloat16
        or not logits.is_contiguous()
    ):
        return False
    num_rows = logits.shape[0]
    if (
        not temperatures.is_cuda
        or temperatures.dim() != 1
        or temperatures.shape[0] != num_rows
        or temperatures.dtype != torch.float32
        or not temperatures.is_contiguous()
    ):
        return False
    return _is_valid_top_k(top_ks, num_rows) and _is_valid_top_p(top_ps, num_rows)


def zero_mat_online_softmax_sample(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: int | torch.Tensor | None = None,
    top_ps: float | torch.Tensor | None = None,
    *,
    rng_seed: int | None = None,
    greedy_eps: float = SAMPLER_EPS,
    use_hw_prng: bool = True,
) -> torch.Tensor | None:
    """Launch the gfx1250 V=129280 zero-materialization sampler, or return None if unavailable."""
    mod = _load_extension()
    if mod is None:
        return None

    if isinstance(top_ks, torch.Tensor):
        top_k_tensor: torch.Tensor | None = top_ks
        top_k_scalar = -1
        top_k_stride = 0 if top_ks.numel() == 1 else 1
    else:
        top_k_tensor = None
        top_k_scalar = -1 if top_ks is None else int(top_ks)
        top_k_stride = 1

    if isinstance(top_ps, torch.Tensor):
        top_p_tensor: torch.Tensor | None = top_ps
        top_p_scalar = 1.0
        top_p_stride = 0 if top_ps.numel() == 1 else 1
    else:
        top_p_tensor = None
        top_p_scalar = 1.0 if top_ps is None else float(top_ps)
        top_p_stride = 1

    seed = (
        _next_rng_seed(logits.device)
        if rng_seed is None
        else (int(rng_seed) & 0xFFFFFFFF)
    )
    sampled_ids = torch.empty(logits.shape[0], dtype=torch.int32, device=logits.device)
    mod.launch_zero_mat_online_softmax_sample(
        logits,
        temperatures,
        top_k_tensor,
        top_p_tensor,
        sampled_ids,
        top_k_scalar,
        top_p_scalar,
        top_k_stride,
        top_p_stride,
        seed,
        float(greedy_eps),
        bool(use_hw_prng),
    )
    return sampled_ids


# Backward-compatible aliases.
can_use_fused_v41_sampler = can_use_zero_mat_sampler
zero_mat_online_softmax_sample_v129280 = zero_mat_online_softmax_sample
