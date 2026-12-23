// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// The forward's last all-reduce + residual add + Gemma RMSNorm (aiter's k5 one-shot, Gluon order, bf16 out) with its
// residual output written at a row stride: aiter's kernel body (csrc/include/ar_k5_gfx1250.cuh, unchanged, so its
// protocol, its counters and its bits), the residual pointer moved per row. A DSpark tap buffer holds a tap's rows as
// a column block of the joined taps, which aiter's launch cannot address. Built with IEEE fp32 denormals (the hipcc
// default), as aiter builds its Gluon-order kernels.
#include "ar_k5_gfx1250.cuh"

using namespace aiter::k5ar;

struct LastArgs
{
    Args a;
    long res_stride; // packs (8 bf16) between the residual output's rows
};

template <bool TAIL>
__global__ void __launch_bounds__(kThreads) last_ar_kernel(LastArgs g)
{
    const int wave = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if((int)blockIdx.x < g.a.rows)
    {
        send_slab<TAIL, false>(g.a, blockIdx.x, wave, lane);
        return;
    }
    const int r = blockIdx.x - g.a.rows;
    g.a.res_out += (long)r * (g.res_stride - kRowPacks);
    Slab sl;
    receive_slab<TAIL, false>(g.a, r, wave, lane, sl);
    gluon_epilogue<false>(g.a, sl, r, wave, lane);
}

extern "C" int last_ar_args_bytes() { return (int)sizeof(LastArgs); }

extern "C" int last_ar_launch(const LastArgs* g, void* stream)
{
    const dim3 grid(2 * g->a.rows), block(kThreads);
    (void)hipGetLastError();
    if(g->a.x == nullptr)
        last_ar_kernel<true><<<grid, block, 0, (hipStream_t)stream>>>(*g);
    else
        last_ar_kernel<false><<<grid, block, 0, (hipStream_t)stream>>>(*g);
    return (int)hipGetLastError();
}
