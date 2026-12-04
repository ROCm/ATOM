# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""NAVSIM v1 PDM score of the trajectories ``run_navtest_eval.sh`` saves.

SimWAM's eval writes one ``pred_actions/<token>.npy`` per token: 8 ego-frame poses
(x, y, heading) at 0.5 s. Each is scored against the token's navtest metric cache with
NAVSIM's ``pdm_score``, a 40-pose 0.1 s simulation and the default ``PDMScorerConfig``
(the reported weights: progress 5, TTC 5, comfort 2; not the training reward's 10, 5, 2).
The PDMS is the mean per-token score; the sub-metrics are means too.

    python3 score_pdms.py --pred-dir $OUT/pred_actions --out $OUT/pdms.json \\
        [--metric-cache $NAVSIM_METRIC_CACHE_PATH] [--scene-filter a.yaml b.yaml] [--workers 16]

With ``--scene-filter`` the tokens of those filters are the expected set: missing
predictions are reported and predictions outside the set are ignored.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

_STATE = {}


def _init(metric_cache: str) -> None:
    from navsim.common.dataloader import MetricCacheLoader
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import (
        PDMScorer,
        PDMScorerConfig,
    )
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
        PDMSimulator,
    )
    from nuplan.planning.simulation.trajectory.trajectory_sampling import (
        TrajectorySampling,
    )

    proposal = TrajectorySampling(time_horizon=4.0, interval_length=0.1)
    _STATE.update(
        loader=MetricCacheLoader(Path(metric_cache)),
        simulator=PDMSimulator(proposal),
        scorer=PDMScorer(proposal, PDMScorerConfig()),
        proposal=proposal,
    )


def _score(item):
    token, path = item
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from nuplan.planning.simulation.trajectory.trajectory_sampling import (
        TrajectorySampling,
    )

    loader = _STATE["loader"]
    if token not in loader.metric_cache_paths:
        return token, None, "no metric cache"
    poses = np.load(path).astype(np.float32)
    trajectory = Trajectory(
        poses, TrajectorySampling(num_poses=poses.shape[0], interval_length=0.5)
    )
    result = pdm_score(
        metric_cache=loader.get_from_token(token),
        model_trajectory=trajectory,
        future_sampling=_STATE["proposal"],
        simulator=_STATE["simulator"],
        scorer=_STATE["scorer"],
    )
    return token, {k: float(v) for k, v in asdict(result).items()}, None


def _filter_tokens(paths):
    import yaml

    tokens = []
    for path in paths:
        tokens.extend(yaml.safe_load(Path(path).read_text())["tokens"])
    return tokens


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--metric-cache", default=os.environ.get("NAVSIM_METRIC_CACHE_PATH")
    )
    parser.add_argument("--scene-filter", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    args = parser.parse_args()
    if not args.metric_cache:
        parser.error("--metric-cache (or NAVSIM_METRIC_CACHE_PATH) is required")

    preds = {p.stem: p for p in sorted(args.pred_dir.glob("*.npy"))}
    expected = _filter_tokens(args.scene_filter) if args.scene_filter else list(preds)
    missing_pred = [t for t in expected if t not in preds]
    items = [(t, preds[t]) for t in expected if t in preds]

    with ProcessPoolExecutor(
        args.workers, initializer=_init, initargs=(args.metric_cache,)
    ) as pool:
        results = list(pool.map(_score, items, chunksize=16))

    per_token = {t: r for t, r, _ in results if r is not None}
    failed = {t: why for t, r, why in results if r is None}
    keys = list(next(iter(per_token.values()))) if per_token else []
    means = {
        k: 100.0 * float(np.mean([r[k] for r in per_token.values()])) for k in keys
    }
    summary = {
        "pdms": means.get("score"),
        "means_x100": means,
        "scored": len(per_token),
        "expected": len(expected),
        "missing_predictions": missing_pred,
        "not_scored": failed,
        "weights": {"progress": 5.0, "ttc": 5.0, "comfort": 2.0},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "per_token": per_token}))
    pdms = "n/a" if summary["pdms"] is None else f"{summary['pdms']:.2f}"
    print(
        f"PDMS {pdms} over {len(per_token)} of {len(expected)} tokens "
        f"({len(missing_pred)} without a prediction, {len(failed)} not scored)"
    )
    for k, v in means.items():
        print(f"  {k}: {v:.2f}")


if __name__ == "__main__":
    main()
