"""GPU cost of scoring packed log-probs against ATOM's masked vocabulary.

ATOM rollout blanks the padded lm_head tail (``logits[..., true_vocab:] = -inf``;
151669 of 151936 columns on Qwen3) before ``log_softmax``. The trainer must score
against the same normalizer. This compares, for bf16 logits, forward + backward of
``packed_token_log_probs``:

* ``A`` fused Triton cross-entropy, no mask (vLLM-backed runs);
* ``B`` fused cross-entropy with the tail blanked in its input (current code);
* ``C`` the previous masked path: row-chunked float32 ``log_softmax`` with the tail
  blanked on a copy (reconstructed here from ``packing.py`` before 7bfef79f4).

It also checks that ``B`` and ``C`` agree on log-probs and logits gradients.

Usage (needs a ROCm/CUDA GPU, torch and aiter)::

    python benchmarks/bench_masked_packed_logprobs.py --tokens 8192 32768
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch
import torch.nn.functional as F
from atomrl.engine.training import packing


def _masked_chunked_reference(logits, packed_ids, cu_seqlens, mask_from, chunk=4096):
    """``packed_token_log_probs`` masked fallback as it was before 7bfef79f4."""
    total_real = int(cu_seqlens[-1].item())
    logits = logits[:total_real]
    packed_ids = packed_ids[:total_real]
    device = logits.device
    not_last = torch.ones(total_real, dtype=torch.bool, device=device)
    not_last[cu_seqlens[1:].long() - 1] = False
    not_first = torch.ones(total_real, dtype=torch.bool, device=device)
    not_first[cu_seqlens[:-1].long()] = False
    shifted_logits = logits[not_last]
    shifted_targets = packed_ids[not_first].unsqueeze(-1)
    parts = []
    for start in range(0, shifted_logits.shape[0], chunk):
        end = min(start + chunk, shifted_logits.shape[0])
        values = shifted_logits[start:end].float().clone()
        values[..., mask_from:] = float("-inf")
        row_lp = F.log_softmax(values, dim=-1)
        parts.append(row_lp.gather(-1, shifted_targets[start:end]).squeeze(-1))
    return torch.cat(parts, dim=0).float()


def _set_mask(mask_from: int) -> None:
    if mask_from:
        packing.configure_sampled_logprob_vocab(mask_from)
    else:
        import os

        os.environ["ATOMRL_TRAIN_VOCAB_MASK"] = "0"
        packing.reset_env_cache()


def _make_inputs(tokens, vocab, seq_len, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    # Realistic-ish scale: lm_head logits have std of a few units.
    base = torch.randn(tokens, vocab, generator=g, device=device) * 3.0
    base = base.to(torch.bfloat16)
    ids = torch.randint(0, 151669, (tokens,), generator=g, device=device)
    lens = [seq_len] * (tokens // seq_len)
    if tokens % seq_len:
        lens.append(tokens % seq_len)
    cu = torch.zeros(len(lens) + 1, dtype=torch.int32, device=device)
    cu[1:] = torch.tensor(lens, device=device).cumsum(0)
    w = torch.randn(tokens - len(lens), generator=g, device=device)
    return base, ids, cu, w


def _run(arm, base, ids, cu, w, mask_from, consume):
    """One forward + backward; returns (log-probs, logits grad)."""
    # ``logits`` stands in for the lm_head output: a non-leaf that owns its buffer,
    # as in the engines (so consume_logits=True is legal).
    leaf = base.detach().requires_grad_(True)
    logits = leaf * 1.0
    if arm == "C":
        lp = _masked_chunked_reference(logits, ids, cu, mask_from)
    else:
        lp = packing.packed_token_log_probs(logits, ids, cu, consume_logits=consume)
    (lp * w).sum().backward()
    return lp.detach(), leaf.grad


def _bench(arm, base, ids, cu, w, mask_from, consume, iters, warmup):
    _set_mask(mask_from if arm == "B" else 0)
    for _ in range(warmup):
        _run(arm, base, ids, cu, w, mask_from, consume)
    torch.cuda.synchronize()
    times = []
    peaks = []
    for _ in range(iters):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        _run(arm, base, ids, cu, w, mask_from, consume)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
        peaks.append(torch.cuda.max_memory_allocated() - before)
    return statistics.median(times), max(peaks)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, nargs="+", default=[8192, 32768])
    p.add_argument("--vocab", type=int, default=151936)
    p.add_argument("--mask-from", type=int, default=151669)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--warmup", type=int, default=3)
    args = p.parse_args()
    device = torch.device("cuda")
    gib = 1024**3
    print(f"device: {torch.cuda.get_device_name(device)}  torch {torch.__version__}")
    results = []
    for tokens in args.tokens:
        base, ids, cu, w = _make_inputs(tokens, args.vocab, args.seq_len, 0, device)
        logits_gib = base.numel() * base.element_size() / gib
        print(
            f"\n== tokens={tokens} V={args.vocab} mask_from={args.mask_from} "
            f"seqs={cu.numel() - 1} bf16 logits={logits_gib:.2f} GiB"
        )
        for consume in (True, False):
            for arm in ("A", "B", "C"):
                if arm == "C" and not consume:
                    continue  # C never writes into its input.
                ms, peak = _bench(
                    arm,
                    base,
                    ids,
                    cu,
                    w,
                    args.mask_from,
                    consume,
                    args.iters,
                    args.warmup,
                )
                row = {
                    "tokens": tokens,
                    "arm": arm,
                    "consume_logits": consume if arm != "C" else None,
                    "fwd_bwd_ms": round(ms, 3),
                    "peak_extra_gib": round(peak / gib, 3),
                }
                results.append(row)
                print(json.dumps(row))
        # Numerics: B vs C (same mask), and A vs C (what masking changes).
        _set_mask(args.mask_from)
        lp_b, g_b = _run("B", base, ids, cu, w, args.mask_from, True)
        lp_c, g_c = _run("C", base, ids, cu, w, args.mask_from, True)
        _set_mask(0)
        lp_a, g_a = _run("A", base, ids, cu, w, args.mask_from, True)
        gb, gc, ga = g_b.float(), g_c.float(), g_a.float()
        num = {
            "tokens": tokens,
            "lp_B_vs_C_max_abs": (lp_b - lp_c).abs().max().item(),
            "lp_A_vs_C_max_abs": (lp_a - lp_c).abs().max().item(),
            "grad_B_vs_C_max_abs": (gb - gc).abs().max().item(),
            "grad_B_vs_C_rel_fro": ((gb - gc).norm() / gc.norm()).item(),
            "grad_A_vs_C_rel_fro": ((ga - gc).norm() / gc.norm()).item(),
            "grad_C_max_abs": gc.abs().max().item(),
            "grad_B_tail_max_abs": gb[:, args.mask_from :].abs().max().item(),
            "grad_C_tail_max_abs": gc[:, args.mask_from :].abs().max().item(),
        }
        print(json.dumps(num))
        del base, ids, cu, w, g_a, g_b, g_c, gb, gc, ga
        torch.cuda.empty_cache()
    _set_mask(0)


if __name__ == "__main__":
    main()
