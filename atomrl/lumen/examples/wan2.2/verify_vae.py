#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Single-GPU check of LumenConfig(aiter_conv=True) on SimWAM's Wan2.2 VAE at NAVSIM GRPO's shapes.

Encodes one frame (1, 3, 1, 384, 672) to the (1, 48, 1, 24, 42) latent, as the GRPO
rollout and the navtest action-only eval do (neither decodes), through the stock
BF16 WanVideoVAE38 and through the patched one, and reports:

  * convolution calls on aiter vs torch (a fallback is otherwise silent) and how many
    latent elements are not finite
  * patched against stock BF16 at rtol = atol = 1e-5: max|d| and how many elements
    are outside, for information only (BF16 ulp drift puts most of them outside; the
    tests mark this comparison xfail)
  * SNR of stock and patched against an FP32 encode, and ms per call

then runs every distinct convolution of that encode on {-1, 0, 1} data, where the
exact answer is known (wan22_vae.ternary_conv_check / flydsl_conv.ternary_check), at
the same tolerance. A NaN or Inf on either side of a comparison counts as outside.

RESULT is PASS when the encode made no torch convolution call and gave a finite
latent, and the ternary check found no failure (``--skip-ternary``: the encode alone).

``--backend triton`` (default) patches with ``LumenConfig(aiter_conv=True)`` (aiter's
Triton conv). ``--backend flydsl`` patches with ``flydsl_conv.patch_vae``:
``LumenConfig(aiter_conv="flydsl")`` (aiter's FlyDSL implicit-GEMM conv) plus the exact
T=1 rewrite of the causal convolutions; a call the kernel rejects fails the run. Without
ROCm/aiter#7372's Wan2.2 table its tile lookups take the heuristic tile (slower, still
correct; aiter logs them).

    SIMWAM_DIR=... WAN22_VAE=... python3 verify_vae.py

Needs aiter with Triton conv3d (aiter >= c8325e00c; see README).
"""

import argparse
import copy
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wan22_vae as W

RTOL = ATOL = 1e-5


def snr_db(ref, test):
    noise = (ref.float() - test.float()).pow(2).sum()
    return (
        float("inf")
        if noise == 0
        else (10 * torch.log10(ref.float().pow(2).sum() / noise)).item()
    )


def timed(fn, iters, warmup=2):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def compare(got, want):
    """max|d|, elements outside rtol = atol = 1e-5, element count. NaN compares False
    against any tolerance, so a non-finite element on either side is counted outside
    explicitly."""
    got, want = got.float(), want.float()
    d = (got - want).abs()
    outside = (
        (d > ATOL + RTOL * want.abs()) | ~torch.isfinite(got) | ~torch.isfinite(want)
    )
    return d.max().item(), outside.sum().item(), want.numel()


def encode_ok(calls, latent):
    """The encode's verdict: no torch convolution call and a finite latent."""
    return calls["torch"] == 0 and bool(torch.isfinite(latent).all())


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument(
        "--skip-ternary",
        action="store_true",
        help="skip the per-convolution exact check",
    )
    ap.add_argument("--backend", choices=("triton", "flydsl"), default="triton",
                    help="triton: LumenConfig(aiter_conv=True) (Lumen's library path); "
                         "flydsl: LumenConfig(aiter_conv='flydsl') plus flydsl_conv.py's T=1 rewrite")  # fmt: skip
    args = ap.parse_args()

    if args.backend == "triton":
        from atomrl.lumen.config import LumenConfig
    else:
        import flydsl_conv as FC

    base = W.load(device="cpu")
    n_c3 = sum(type(m).__name__ == "CausalConv3d" for m in base.modules())
    n_c2 = sum(type(m) is torch.nn.Conv2d for m in base.modules())
    print(f"WanVideoVAE38: {sum(p.numel() for p in base.parameters()) / 1e9:.4f}B params, {n_c3} CausalConv3d, "
          f"{n_c2} Conv2d, z_dim {base.z_dim}, spatial {base.upsampling_factor}x, "
          f"temporal {base.temporal_downsample_factor}x")  # fmt: skip

    torch.manual_seed(0)
    x32 = torch.rand(W.NAVSIM_FRAME, device="cuda") * 2 - 1
    vae32 = copy.deepcopy(base).cuda()
    z32 = W.encode(vae32, x32)
    del vae32
    per_frame, tokens = W.dit_tokens(z32.shape)
    print(f"input {tuple(x32.shape)} -> latent {tuple(z32.shape)} (no decode); "
          f"DiT patch {list(W.DIT_PATCH)}: {per_frame} tokens per latent frame, {tokens} total")  # fmt: skip
    if tuple(z32.shape) != W.NAVSIM_LATENT or tokens != 252:
        raise SystemExit("shapes do not match SimWAM NAVSIM GRPO")

    stock = copy.deepcopy(base).cuda().bfloat16()
    patched = copy.deepcopy(base).cuda().bfloat16()
    if args.backend == "triton":
        LumenConfig(aiter_conv=True).enable(patched)
        bound = sum(
            getattr(m._conv_forward, "_lumen_conv", False) for m in W.convs(patched)
        )
        print(
            f"LumenConfig(aiter_conv=True): {bound} of {n_c3 + n_c2} convolutions bound"
        )
    else:
        c3, c2, t1 = FC.patch_vae(patched)
        print(
            f"flydsl_conv.patch_vae: {c3} CausalConv3d ({t1} with the T=1 -> conv2d rewrite) and {c2} Conv2d bound"
        )
    x = x32.bfloat16()

    verdict = True
    want = W.encode(stock, x)
    if args.backend == "triton":
        with W.ConvCalls(patched) as calls:
            got = W.encode(patched, x)
        cc = calls.as_dict()
    else:
        with W.ConvCalls(patched) as calls, FC.Trace() as trace:
            got = W.encode(patched, x)
        cc = calls.as_dict()
        print(f"FlyDSL: {len(trace.calls)} distinct convolutions, "
              f"{trace.rejected} calls rejected by the kernel")  # fmt: skip
        verdict &= trace.rejected == 0
    ms_stock = timed(lambda: W.encode(stock, x), args.iters)
    ms_patched = timed(lambda: W.encode(patched, x), args.iters)
    d, outside, n = compare(got, want)
    nonfinite = (~torch.isfinite(got)).sum().item()
    ok = encode_ok(cc, got)
    verdict &= ok
    print(f"encode: conv calls {cc}, {nonfinite} non-finite latent elements "
          f"-> {'PASS' if ok else 'FAIL'}")  # fmt: skip
    print(f"        patched vs stock BF16 max|d| {d:.3e}, "
          f"{outside}/{n} outside rtol=atol=1e-5 (informational)")  # fmt: skip
    print(f"        SNR vs FP32: stock {snr_db(z32, want):5.1f} dB, patched {snr_db(z32, got):5.1f} dB;"
          f"   ms: stock {ms_stock:7.1f}, patched {ms_patched:7.1f}")  # fmt: skip

    if not args.skip_ternary and args.backend == "flydsl":
        gen = torch.Generator().manual_seed(0)
        failed = []
        for call in trace.calls:
            with FC.Trace() as guard:
                n_fly, d, got_t, ref = FC.ternary_check(call, gen)
            if n_fly != 1 or guard.rejected or compare(got_t, ref)[1]:
                failed.append((call, n_fly, guard.rejected, d))
        print(f"ternary per-convolution check, {len(trace.calls)} FlyDSL calls of the 1-frame encode: "
              f"{len(trace.calls) - len(failed)} exact at rtol=atol=1e-5, {len(failed)} failed")  # fmt: skip
        for call, n_fly, rejected, d in failed:
            print(
                f"    FAILED {call}: {n_fly} aiter calls, {rejected} rejected, max|d| {d:.3e}"
            )
        verdict &= not failed
    elif not args.skip_ternary:
        gen = torch.Generator().manual_seed(0)
        sigs = W.conv_signatures(base)
        exact = fallback = 0
        failed, winograd = [], []
        for sig in sigs:
            route = W.aiter_route(sig)
            aiter_calls, d, got, ref = W.ternary_conv_check(sig, gen)
            if aiter_calls != 1:
                fallback += 1
                failed.append((sig, route, "torch fallback"))
                continue
            if W.is_winograd(route):
                winograd.append((sig, route, d))
            elif compare(got, ref)[1] == 0:
                exact += 1
            else:
                failed.append((sig, route, f"max|d| {d:.3e}"))
        print(f"ternary per-convolution check, {len(sigs)} GRPO-encode shapes: {exact} exact at rtol=atol=1e-5, "
              f"{len(winograd)} Winograd (not exact by construction, not asserted), "
              f"{len(failed)} failed ({fallback} fell back to torch)")  # fmt: skip
        for sig, route, d in winograd:
            print(f"    Winograd {route}: {sig} max|d| {d:.3e}")
        for sig, route, why in failed:
            print(f"    FAILED {route}: {sig} {why}")
        verdict &= not failed
    print("RESULT:", "PASS" if verdict else "FAIL")
    sys.exit(0 if verdict else 1)


if __name__ == "__main__":
    main()
