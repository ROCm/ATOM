# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K1-DP's gate against the production gate it replaces, one gfx1250 GPU.

Per KDA layer of a ReplaySSM verify at K3's D shapes (96 heads, k = 7: 8 rows a
request, an fp16 checkpoint, 16 record slots), at each request count:

* production: f_a's per_1x128 E8M0 FP8 quant, the FP8 f_b_proj GEMM
  (``gemm_a8w8_blockscale_bpreshuffle``) and the fused conv + ReplaySSM kernel
  handed the gate;
* conv alone: that kernel handed a gate (what the production step spends in it);
* K1-DP: the same kernel making the gate of f_a and the bf16 f_b_proj weight.

``--layers`` copies of every state and weight are cycled, as a step's layers do;
each measurement is a CUDA graph of all of them, replayed ``--iters`` times.

    python3 tools/kimi_k3_k1_dp_gate_bench.py --requests 8,16,18,20,24
"""

import argparse

import torch

HEADS, DIM, CAP, WINDOW = 96, 128, 16, 8
BF16 = torch.bfloat16


def _timed(fn, iters):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / iters


def _layer(requests, seed):
    """One layer's verify inputs and state, as the D model hands them."""
    from aiter.ops.shuffle import shuffle_weight

    g = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, dtype=torch.float32, scale=1.0):
        return (torch.randn(*shape, device="cuda", generator=g) * scale).to(dtype)

    rows, width, slots = requests * WINDOW, 3 * HEADS * DIM, requests + 5
    perm = torch.randperm(slots, device="cuda", generator=g)
    # f_b_proj as the online quant leaves it: FP8, 16 x 16 preshuffle, E8M0 128 x 128
    w_plain = randn(HEADS * DIM, DIM, scale=DIM**-0.5).to(torch.float8_e4m3fn)
    w_scale = torch.full(
        (HEADS * DIM // 128, 1), 127, device="cuda", dtype=torch.uint8
    ).view(torch.float8_e8m0fnu)
    projection = randn(rows, 4 * DIM, dtype=BF16)  # a column view's row stride
    return {
        "x": randn(rows, width, dtype=BF16),
        "conv_state": randn(slots, 2 + WINDOW, width, dtype=BF16).transpose(1, 2),
        "conv_weight": randn(width, 4, scale=0.5),
        "slots": perm[:requests].to(torch.int32),
        "accepted": torch.randint(
            1, WINDOW + 1, (requests,), device="cuda", generator=g, dtype=torch.int32
        ),
        "beta": randn(rows, 2 * HEADS, dtype=BF16)[:, :HEADS].unsqueeze(0),
        "A_log": randn(HEADS, scale=0.5),
        "dt_bias": randn(HEADS * DIM, scale=0.1),
        "ckpt": randn(slots, HEADS, DIM, DIM, dtype=torch.float16, scale=0.1),
        "buf_k": randn(slots, HEADS, CAP, DIM, dtype=BF16, scale=0.1),
        "buf_u": randn(slots, HEADS, CAP, DIM, dtype=BF16, scale=0.1),
        "buf_g": -randn(slots, HEADS, CAP, DIM, scale=0.05).abs(),
        # a step past its first: every request's cursor in 1..8, so every step flushes
        "write_pos": torch.randint(
            1, WINDOW + 1, (slots,), device="cuda", generator=g, dtype=torch.int32
        ),
        "cu_seqlens": torch.arange(
            0, rows + 1, WINDOW, device="cuda", dtype=torch.int32
        ),
        "f_a": projection[:, DIM : 2 * DIM],
        "w_fp8": shuffle_weight(w_plain, (16, 16)),
        "w_scale": w_scale,
        "w_bf16": w_plain.to(BF16),
        "out": torch.empty(rows, HEADS, DIM, device="cuda", dtype=BF16),
    }


def _conv(conv_op, layer, gate=None, fused=False):
    rows = layer["x"].shape[0]
    extra = {"f_a": layer["f_a"], "f_b_weight": layer["w_bf16"]} if fused else {}
    conv_op.replayssm_kda_conv_gluon(
        layer["x"],
        layer["conv_state"],
        layer["conv_weight"],
        layer["slots"],
        layer["accepted"],
        None if fused else gate.view(1, rows, HEADS, DIM),
        layer["beta"],
        layer["A_log"],
        layer["dt_bias"],
        layer["ckpt"],
        layer["buf_k"],
        layer["buf_u"],
        layer["buf_g"],
        layer["write_pos"],
        layer["slots"],
        layer["cu_seqlens"],
        WINDOW,
        HEADS,
        conv_state_indices_in=layer["slots"],
        o=layer["out"],
        use_qk_l2norm_in_kernel=True,
        lower_bound=-5.0,
        **extra,
    )


def _production_gate(layer):
    from aiter import dtypes
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle
    from aiter.ops.quant import per_group_quant_hip

    f_a, f_a_scale = per_group_quant_hip(
        layer["f_a"],
        quant_dtype=dtypes.fp8,
        group_size=128,
        transpose_scale=True,
        scale_type=dtypes.fp8_e8m0,
    )
    return gemm_a8w8_blockscale_bpreshuffle(
        f_a, layer["w_fp8"], f_a_scale, layer["w_scale"], BF16
    )


def _measure(conv_op, requests, n_layers, iters):
    """Microseconds a layer: production's gate, the conv handed it, both, K1-DP."""
    layers = [_layer(requests, seed) for seed in range(n_layers)]
    gates = [_production_gate(layer) for layer in layers]

    def gate_only():
        for layer in layers:
            _production_gate(layer)

    def conv_only():
        for layer, gate in zip(layers, gates):
            _conv(conv_op, layer, gate)

    def production():
        for layer in layers:
            _conv(conv_op, layer, _production_gate(layer))

    def fused():
        for layer in layers:
            _conv(conv_op, layer, fused=True)

    return [
        _timed(fn, iters) / n_layers for fn in (gate_only, conv_only, production, fused)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", default="1,8,12,16,18,20,24")
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    import aiter.ops.triton.attention.kda_replayssm_conv as conv_op

    print(
        f"{'requests':>8} {'rows':>5} | {'prod gate':>9} {'+ conv':>7} {'= prod':>7} "
        f"| {'K1-DP':>7} | {'saved':>6}"
    )
    for requests in (int(r) for r in args.requests.split(",")):
        t_gate, t_conv, t_prod, t_fused = _measure(
            conv_op, requests, args.layers, args.iters
        )
        print(
            f"{requests:8d} {requests * WINDOW:5d} | {t_gate:8.1f}u {t_conv:6.1f}u "
            f"{t_prod:6.1f}u | {t_fused:6.1f}u | {t_prod - t_fused:5.1f}u"
        )


if __name__ == "__main__":
    main()
