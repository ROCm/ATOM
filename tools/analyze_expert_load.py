"""Summarize MoE expert load imbalance from EPLB load snapshots.

Reads the ``expert_load_*.npz`` files written by
``EPLBManager._dump_expert_load_snapshot`` when ``ATOM_EPLB_LOAD_DUMP_DIR`` is
set, and reports how unevenly real traffic lands on experts and on GPUs.

Capture a series (placement frozen, so slot k means the same expert in every
snapshot)::

    export ATOM_EPLB_LOAD_DUMP_DIR=/tmp/eplb_load
    python -m atom.entrypoints.openai_server --model <model> -tp 8 \\
        --enable-expert-parallel --enable-dp-attention --eplb-enable \\
        --eplb-config '{"num_redundant_experts":0,"load_window_size":200,
                        "rebalance_interval":200,"rebalance_min_balancedness":0.0}'

Then::

    python tools/analyze_expert_load.py /tmp/eplb_load          # all snapshots, summed
    python tools/analyze_expert_load.py /tmp/eplb_load --per-layer
    python tools/analyze_expert_load.py /tmp/eplb_load --csv out.csv

Three different numbers, which are easy to conflate:

- ``expert max/mean`` -- routing skew over LOGICAL experts. What the router
  does, independent of placement.
- ``top-k share`` -- fraction of tokens taken by the hottest k logical experts.
  The ceiling on what ``placement_policy="biased"`` (replicate the hottest
  experts everywhere) can remove from cross-GPU dispatch.
- ``gpu max/mean`` -- per-GPU load spread, computed from PHYSICAL slots so
  replica traffic is already split correctly. This is the one that maps to
  wall-clock: EP ranks sync at the dispatch/combine barrier, so the hottest GPU
  sets the step time. It is the reciprocal of the balancedness EPLB gates on
  (``eplb.py:_compute_balancedness``, which reports mean/max).

Only the snapshots' recorded window is covered, and ATOM commits load to that
window on non-dummy PURE-PREFILL forwards only -- decode routing is not in
these files. Row index is the checkpoint layer id; dense (non-MoE) layers are
present as all-zero rows and are dropped here.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def load_snapshots(path: Path) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """Sum every snapshot under `path` (or load one file).

    Returns (logical [L, Lg], physical [L, P], ep_size, num_local_physical,
    num_snapshots). Summing is valid because each snapshot holds integer token
    counts over its own window; the windows do not overlap across dumps.
    """
    files = sorted(path.glob("expert_load_*.npz")) if path.is_dir() else [path]
    if not files:
        sys.exit(f"no expert_load_*.npz found in {path}")

    logical = physical = None
    ep_size = num_local = 0
    for f in files:
        d = np.load(f)
        lg = d["logical"].astype(np.int64)
        ph = d["physical"].astype(np.int64)
        if logical is None:
            logical, physical = lg, ph
            ep_size = int(d["ep_size"])
            num_local = int(d["num_local_physical"])
            continue
        if lg.shape != logical.shape or ph.shape != physical.shape:
            sys.exit(
                f"{f.name}: shape {lg.shape}/{ph.shape} differs from the first "
                f"snapshot {logical.shape}/{physical.shape}; snapshots from "
                "different runs cannot be summed"
            )
        logical += lg
        physical += ph
    return logical, physical, ep_size, num_local, len(files)


def ratios(load: np.ndarray) -> tuple[float, float]:
    """(max/mean, min/mean) of a 1-D load row; (0, 0) when the row is empty."""
    total = load.sum()
    if total <= 0:
        return 0.0, 0.0
    mean = load.mean()
    return float(load.max() / mean), float(load.min() / mean)


def top_share(load: np.ndarray, k: int) -> float:
    total = load.sum()
    if total <= 0:
        return 0.0
    return float(np.sort(load)[-k:].sum() / total)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("path", type=Path, help="dump directory or a single .npz")
    ap.add_argument("--per-layer", action="store_true", help="one row per MoE layer")
    ap.add_argument("--top-k", type=int, default=8, help="hottest-expert share (8)")
    ap.add_argument("--csv", type=Path, help="also write the per-layer table here")
    args = ap.parse_args()

    logical, physical, ep_size, num_local, n_files = load_snapshots(args.path)
    moe_rows = np.flatnonzero(logical.sum(axis=1) > 0)
    if moe_rows.size == 0:
        sys.exit(
            "every layer row is zero -- no load was recorded. ATOM commits the "
            "load window on non-dummy pure-prefill forwards only; check the "
            "workload actually ran prefill."
        )

    num_layers, num_logical = logical.shape
    num_physical = physical.shape[1]
    print(
        f"{n_files} snapshot(s), {len(moe_rows)} MoE layers of {num_layers} "
        f"(rows are checkpoint layer ids), {num_logical} logical / "
        f"{num_physical} physical experts, ep_size={ep_size} "
        f"({num_local} slots per GPU), {logical.sum():,} routed tokens"
    )

    rows = []
    for layer in moe_rows:
        lg = logical[layer].astype(np.float64)
        per_gpu = physical[layer].reshape(ep_size, num_local).sum(axis=1)
        e_max, e_min = ratios(lg)
        g_max, g_min = ratios(per_gpu.astype(np.float64))
        rows.append(
            {
                "layer": int(layer),
                "expert_max_over_mean": e_max,
                "expert_min_over_mean": e_min,
                f"top{args.top_k}_share": top_share(lg, args.top_k),
                "gpu_max_over_mean": g_max,
                "gpu_min_over_mean": g_min,
                "balancedness": 1.0 / g_max if g_max > 0 else 0.0,
                "hottest_gpu": int(per_gpu.argmax()),
                "tokens": int(lg.sum()),
            }
        )

    if args.per_layer:
        top_col = f"top{args.top_k} share"
        hdr = (
            f"{'layer':>5} {'expert max/mean':>15} {top_col:>11} "
            f"{'gpu max/mean':>12} {'gpu min/mean':>12} {'balanced':>9} {'hot gpu':>7}"
        )
        print()
        print(hdr)
        print("-" * len(hdr))
        for r in rows:
            print(
                f"{r['layer']:5d} {r['expert_max_over_mean']:15.2f} "
                f"{r[f'top{args.top_k}_share'] * 100:10.1f}% "
                f"{r['gpu_max_over_mean']:12.2f} {r['gpu_min_over_mean']:12.2f} "
                f"{r['balancedness']:9.3f} {r['hottest_gpu']:7d}"
            )

    bal = np.array([r["balancedness"] for r in rows])
    gmax = np.array([r["gpu_max_over_mean"] for r in rows])
    emax = np.array([r["expert_max_over_mean"] for r in rows])
    shares = np.array([r[f"top{args.top_k}_share"] for r in rows])
    worst = rows[int(bal.argmin())]

    print(
        f"\nper-GPU balancedness : min {bal.min():.3f} (layer {worst['layer']}, "
        f"hottest GPU {worst['hottest_gpu']} at {worst['gpu_max_over_mean']:.2f}x mean)"
        f"\n                       mean {bal.mean():.3f}, max {bal.max():.3f}"
        f"\n{'expert max/mean':<20} : min {emax.min():.2f}, "
        f"mean {emax.mean():.2f}, max {emax.max():.2f}"
        f"\n{f'top-{args.top_k} share':<20} : mean {shares.mean() * 100:.1f}%, "
        f"max {shares.max() * 100:.1f}%"
    )
    print(
        "\nEPLB gates on the min-over-layers balancedness by default "
        f"(rebalance_balancedness_agg='min'): {bal.min():.3f}. The hottest GPU "
        f"does {gmax.max():.2f}x the mean MoE work in its worst layer, and the "
        "rest of the EP group waits on it at the combine barrier."
    )

    # Hottest logical experts summed over MoE layers -- candidates for replication.
    totals = logical[moe_rows].sum(axis=0)
    hottest = np.argsort(totals)[-16:][::-1]
    print(
        "\nhottest logical experts (summed over layers), id:share -> "
        + ", ".join(f"{e}:{totals[e] / totals.sum() * 100:.2f}%" for e in hottest)
    )

    if args.csv:
        import csv

        with args.csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
