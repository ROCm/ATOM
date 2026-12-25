# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Per-token log-prob differences between two scorings of the same tokens, from the files
``train_infer_dump`` writes (one ``step<N>.pt`` per dumped step):

* trainer against rollout engine (``old_log_probs`` against ``rollout_log_probs``),
* trainer against itself (the same sequences scored twice),
* rollout engine against itself: two greedy generations of the same prompts agree token for token
  until the engine's noise flips an argmax, and on that common prefix both scored identical contexts.

    python -m atomrl.utils.train_infer_diff <dump dir or files> [--json out.json]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from itertools import pairwise
from typing import Any

import torch

# Response-position bins (tokens into the response), for where along a response the difference grows.
POSITION_BINS = (0, 64, 256, 1024, 2048)


def diff_stats(
    a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor
) -> dict[str, float]:
    """|a - b| over the tokens ``mask`` selects: mean, p99, max, the share bitwise equal, and k3 with
    ``a`` the trainer's side, as ``rollout_corr/k3_kl`` (``exp(a - b) - (a - b) - 1``, token mean).
    """
    m = mask.bool()
    if not bool(m.any()):
        return {"tokens": 0}
    x, y = a[m], b[m]
    d = x.double() - y.double()
    ad = d.abs()
    return {
        "tokens": int(d.numel()),
        "mean_abs": float(ad.mean()),
        "p99_abs": float(torch.quantile(ad.float(), 0.99)),
        "max_abs": float(ad.max()),
        "bitwise_equal": float((x == y).double().mean()),
        "k3": float((torch.exp(d) - d - 1).mean()),
    }


def response_positions(mask: torch.Tensor) -> torch.Tensor:
    """Each token's index within its row's response (``mask`` true positions counted from 0)."""
    m = mask.long()
    return m.cumsum(-1) - 1


def by_position(
    a: torch.Tensor,
    b: torch.Tensor,
    mask: torch.Tensor,
    bins: tuple[int, ...] = POSITION_BINS,
) -> list[dict[str, Any]]:
    pos = response_positions(mask)
    edges = list(bins) + [1 << 62]
    rows = []
    for lo, hi in pairwise(edges):
        sel = mask.bool() & (pos >= lo) & (pos < hi)
        if bool(sel.any()):
            rows.append(
                {
                    "from": lo,
                    "to": hi if hi < (1 << 62) else None,
                    **diff_stats(a, b, sel),
                }
            )
    return rows


def by_token(
    a: torch.Tensor,
    b: torch.Tensor,
    mask: torch.Tensor,
    token_ids: torch.Tensor,
    top: int = 15,
    min_count: int = 50,
) -> list[dict[str, Any]]:
    """The tokens with the largest mean |a - b| among those seen at least ``min_count`` times;
    ``token_ids`` is aligned with ``a`` (the token each log-prob scores)."""
    m = mask.bool()
    d = (a[m].double() - b[m].double()).abs()
    t = token_ids[m].long()
    if t.numel() == 0:
        return []
    uniq, inv, counts = torch.unique(t, return_inverse=True, return_counts=True)
    sums = torch.zeros(uniq.numel(), dtype=torch.float64).index_add_(0, inv, d)
    means = sums / counts
    keep = counts >= min_count
    order = torch.argsort(
        torch.where(keep, means, torch.full_like(means, -1.0)), descending=True
    )
    out = []
    for i in order[:top].tolist():
        if not bool(keep[i]):
            break
        out.append(
            {
                "token": int(uniq[i]),
                "count": int(counts[i]),
                "mean_abs": float(means[i]),
            }
        )
    return out


def greedy_prefix_noise(runs: list[list[dict[str, torch.Tensor]]]) -> dict[str, Any]:
    """Run 0 against each later run, row by row, over the tokens both generated before they first
    differ (the token where they differ is left out: its two log-probs score different tokens).
    """
    if len(runs) < 2:
        return {}
    a_all, b_all, pos_all, prefix, lengths = [], [], [], [], []
    for other in runs[1:]:
        for ra, rb in zip(runs[0], other):
            ta, tb = ra["tokens"], rb["tokens"]
            n = min(ta.numel(), tb.numel())
            same = ta[:n] == tb[:n]
            k = int(n if bool(same.all()) else int((~same).nonzero()[0]))
            prefix.append(k)
            lengths.append(int(ta.numel()))
            a_all.append(ra["log_probs"][:k])
            b_all.append(rb["log_probs"][:k])
            pos_all.append(torch.arange(k))
    if not a_all:
        return {}
    a, b, pos = torch.cat(a_all), torch.cat(b_all), torch.cat(pos_all)
    ones = torch.ones_like(a, dtype=torch.bool)
    edges = list(POSITION_BINS) + [1 << 62]
    bins = []
    for lo, hi in pairwise(edges):
        sel = (pos >= lo) & (pos < hi)
        if bool(sel.any()):
            bins.append(
                {
                    "from": lo,
                    "to": hi if hi < (1 << 62) else None,
                    **diff_stats(a, b, sel),
                }
            )
    pf = torch.tensor(prefix, dtype=torch.float64)
    return {
        "pairs": len(prefix),
        "identical_rows": int(sum(p == n for p, n in zip(prefix, lengths))),
        "prefix_mean": float(pf.mean()),
        "prefix_median": float(pf.median()),
        **diff_stats(a, b, ones),
        "by_position": bins,
    }


def summarize(dump: dict[str, Any]) -> dict[str, Any]:
    # Column t of each scores token t + 1, but the widths need not agree: the response mask and the
    # rollout log-probs are built shifted (S - 1) while a Megatron actor pads its log-probs to S
    # (`rollout_correction._clean_batch_logprobs`); the common width lines them up.
    keys = (
        "response_mask",
        "old_log_probs",
        "old_log_probs_repeat",
        "rollout_log_probs",
    )
    width = min(dump[k].shape[-1] for k in keys if dump.get(k) is not None)
    cut = {k: (dump[k][..., :width] if dump.get(k) is not None else None) for k in keys}
    mask = cut["response_mask"].bool()
    old, rollout = cut["old_log_probs"], cut["rollout_log_probs"]
    tokens = dump["input_ids"][:, 1:][..., :width]
    out: dict[str, Any] = {
        "step": dump.get("step"),
        "temperature": dump.get("temperature"),
        "sequences": int(mask.shape[0]),
        "response_tokens": int(mask.sum()),
    }
    if rollout is not None:
        exact_zero = mask & (rollout == 0)
        out["rollout_exact_zero"] = int(exact_zero.sum())
        out["train_vs_rollout"] = diff_stats(old, rollout, mask)
        out["train_vs_rollout_nonzero"] = diff_stats(old, rollout, mask & ~exact_zero)
        out["train_vs_rollout_by_position"] = by_position(old, rollout, mask)
        out["train_vs_rollout_by_token"] = by_token(old, rollout, mask, tokens)
    if cut["old_log_probs_repeat"] is not None:
        out["train_vs_train"] = diff_stats(old, cut["old_log_probs_repeat"], mask)
    if dump.get("greedy_runs"):
        out["rollout_vs_rollout_greedy"] = greedy_prefix_noise(dump["greedy_runs"])
    return out


def _fmt(s: dict[str, Any]) -> str:
    if not s or not s.get("tokens"):
        return "(no tokens)"
    return (
        f"tokens {s['tokens']}, |d| mean {s['mean_abs']:.4g} p99 {s['p99_abs']:.4g} max {s['max_abs']:.4g}, "
        f"bitwise equal {s['bitwise_equal']:.4f}, k3 {s['k3']:.3e}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("paths", nargs="+")
    p.add_argument("--json", default="")
    args = p.parse_args()
    files = []
    for path in args.paths:
        files += (
            sorted(glob.glob(os.path.join(path, "step*.pt")))
            if os.path.isdir(path)
            else [path]
        )
    summaries = []
    for f in files:
        s = summarize(torch.load(f, map_location="cpu", weights_only=False))
        summaries.append(s)
        print(
            f"== {f}: step {s['step']}, temperature {s['temperature']}, {s['sequences']} sequences, "
            f"{s['response_tokens']} response tokens"
        )
        if "train_vs_rollout" in s:
            print(
                f"trainer vs rollout engine: {_fmt(s['train_vs_rollout'])} "
                f"({s['rollout_exact_zero']} rollout log-probs exactly 0)"
            )
            print(f"  without those: {_fmt(s['train_vs_rollout_nonzero'])}")
            for r in s["train_vs_rollout_by_position"]:
                print(f"  response tokens {r['from']}-{r['to'] or 'end'}: {_fmt(r)}")
            print(
                "  tokens with the largest mean |d|: "
                + ", ".join(
                    f"{t['token']} ({t['count']}x) {t['mean_abs']:.3g}"
                    for t in s["train_vs_rollout_by_token"]
                )
            )
        if "train_vs_train" in s:
            print(
                f"trainer vs trainer (same sequences, scored again): {_fmt(s['train_vs_train'])}"
            )
        g = s.get("rollout_vs_rollout_greedy")
        if g:
            print(
                f"rollout engine vs itself (greedy, common prefixes): {_fmt(g)}; {g['pairs']} pairs, "
                f"{g['identical_rows']} identical, prefix mean {g['prefix_mean']:.0f} median {g['prefix_median']:.0f}"
            )
            for r in g["by_position"]:
                print(f"  response tokens {r['from']}-{r['to'] or 'end'}: {_fmt(r)}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(summaries, f, indent=2)


if __name__ == "__main__":
    main()
