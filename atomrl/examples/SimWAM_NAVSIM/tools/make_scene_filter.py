# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Write the hard-subset scene filter that training can actually load.

SimWAM's published hard filter (``navtrain_pdm_score_below0p9``, 17389 tokens) lists
frames whose camera image is not in the OpenScene tarballs. The scene loader reads every
CAM_F0 frame of the 14-frame window, so the first missing file aborts startup. This keeps
the tokens whose CAM_F0 frames all exist and that have a metric cache, in the published
order, and writes them as a SceneFilter YAML for ``data.train.scene_filter``.

With the full OpenScene navtrain data this gives the 2784 tokens the reference runs used;
the script prints whether the result matches them.

    python3 make_scene_filter.py --out $WORK/simwam/navtrain_pdm_score_below0p9_complete.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import yaml

PUBLISHED = Path(
    "navsim/planning/script/config/common/train_test_split/scene_filter/"
    "navtrain_pdm_score_below0p9.yaml"
)
# sha256 of the newline-joined, sorted tokens of the 2784-token filter the reference runs used
REFERENCE_COUNT = 2784
REFERENCE_SHA256 = "04fe1246d5dfa136238107c8c629f49fb9995392bad2d6f907c83237eeee93a8"


def token_digest(tokens) -> str:
    return hashlib.sha256(
        "".join(f"{t}\n" for t in sorted(tokens)).encode()
    ).hexdigest()


def complete_tokens(spec: dict, logs: Path, blobs: Path, metric_cache: Path) -> list:
    from navsim.common.dataclasses import SceneFilter
    from navsim.common.dataloader import MetricCacheLoader, filter_scenes

    fields = {k: v for k, v in spec.items() if not k.startswith("_")}
    scenes = filter_scenes(logs, SceneFilter(**fields))
    cached = set(MetricCacheLoader(metric_cache).tokens)
    kept = []
    for token in spec["tokens"]:
        frames = scenes.get(token)
        if frames is None or token not in cached:
            continue
        cams = [frame.get("cams", {}).get("CAM_F0") for frame in frames]
        if all(
            cam is not None and (blobs / cam["data_path"]).is_file() for cam in cams
        ):
            kept.append(token)
    return kept


def main() -> None:
    simwam = Path(os.environ.get("SIMWAM_ROOT", ""))
    navsim = Path(os.environ.get("NAVSIM_DEVKIT_ROOT", simwam / "navsim"))
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--published", type=Path, default=navsim / "navsim" / PUBLISHED)
    parser.add_argument("--logs", type=Path, default=os.environ.get("NAVSIM_LOG_PATH"))
    parser.add_argument(
        "--sensor-blobs", type=Path, default=os.environ.get("NAVSIM_SENSOR_BLOBS_PATH")
    )
    parser.add_argument(
        "--metric-cache", type=Path, default=os.environ.get("NAVSIM_METRIC_CACHE_PATH")
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for name in ("logs", "sensor_blobs", "metric_cache"):
        if getattr(args, name) is None:
            parser.error(
                f"--{name.replace('_', '-')} (or its NAVSIM_* variable) is required"
            )

    spec = yaml.safe_load(args.published.read_text())
    kept = complete_tokens(spec, args.logs, args.sensor_blobs, args.metric_cache)
    out = dict(spec, tokens=kept)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        f.write(
            f"# {args.published.stem} tokens whose {spec['num_history_frames']}"
            f"+{spec['num_future_frames']} CAM_F0 frames and metric cache exist.\n"
            f"# kept: {len(kept)}  checked: {len(spec['tokens'])}\n"
        )
        yaml.safe_dump(out, f, sort_keys=False)
    match = len(kept) == REFERENCE_COUNT and token_digest(kept) == REFERENCE_SHA256
    print(
        f"wrote {args.out}: {len(kept)} of {len(spec['tokens'])} tokens; "
        f"{'matches' if match else 'differs from'} the {REFERENCE_COUNT}-token reference filter"
    )


if __name__ == "__main__":
    main()
