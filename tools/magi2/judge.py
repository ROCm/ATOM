# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Pass or fail for one suite run against the reference. CPU only.

judge.py REF_DIR NEW_DIR [--lossy] [--blind OUT_DIR]

--lossy   for changes that trade accuracy for speed (FP8, sparse attention,
          skipped steps): the step and layer numbers are printed but do not fail
          the run, and the clips must be judged by people. The text-feature
          limit still applies.
--blind   writes each clip pair side by side in random order, each side alone
          with its sound, and key.json, which says which side is which.

Exit code 0 = pass, 1 = fail.
"""

import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path

LIMITS = json.loads(Path(__file__).with_name("limits.json").read_text())


def judge(ref, new, lossy=False):
    """Rows of (ok, name, text). ok is None for information only."""
    # A run that stopped early, or lost a layer, must not pass on what is left.
    steps, layers = set(LIMITS["numbers"]), len(ref["layers"])
    complete = set(new["numbers"]) == steps and len(new["layers"]) == layers
    rows = [
        (
            complete,
            "complete",
            f"steps {', '.join(new['numbers'])}; {len(new['layers'])} of {layers} layers",
        )
    ]
    if not complete:
        return rows
    for step, d in new["numbers"].items():
        for kind in ("video", "audio"):
            limit = LIMITS["numbers"][step][kind]
            rows.append(
                (
                    None if lossy else d[kind] <= limit,
                    f"step {step} {kind}",
                    f"{d[kind]:.2%} (limit {limit:.2%})",
                )
            )
    over = {i: v for i, v in enumerate(new["layers"]) if not v <= LIMITS["layer"]}
    worst = max(range(len(new["layers"])), key=lambda i: new["layers"][i])
    text = (
        ", ".join(f"layer {i} {v:.2%}" for i, v in over.items())
        or f"worst is layer {worst}, {new['layers'][worst]:.2%}"
    )
    rows.append(
        (
            None if lossy else not over,
            "each layer alone",
            f"{text} (limit {LIMITS['layer']:.2%})",
        )
    )
    rows.append(
        (
            new["text"] <= LIMITS["text"],
            "text features",
            f"{new['text']:.2%} (limit {LIMITS['text']:.2%})",
        )
    )
    a, b = ref["speed"], new["speed"]
    ratio = b["step_s"] / a["step_s"]
    a_node, b_node = ref["node"], new["node"]
    for who, s in (("reference", a), ("new", b)):
        ms = s["gpu_ms"]
        rows.append(
            (
                None,
                f"slowest GPU, {who}",
                f"GPU {ms.index(max(ms))}, {max(ms) / sorted(ms)[len(ms) // 2] - 1:+.0%} against the median",
            )
        )
    same = a_node == b_node != ""
    rows.append(
        (
            ratio <= LIMITS["slower"] if same else None,
            "step time",
            (
                ""
                if same
                else f"NOT COMPARABLE, {a_node or 'unnamed'} and {b_node or 'unnamed'}: "
            )
            + f"{a['step_s']:.3f} -> {b['step_s']:.3f} s ({ratio - 1:+.1%}, limit {LIMITS['slower'] - 1:+.0%})",
        )
    )
    rows.append(
        (None, "10 s clip, total", f"{a['total_s']:.1f} -> {b['total_s']:.1f} s")
    )
    rows.append(
        (
            b["peak_gib"] <= a["peak_gib"] + LIMITS["memory_gib"],
            "peak memory",
            f"{a['peak_gib']:.1f} -> {b['peak_gib']:.1f} GiB",
        )
    )
    if not new["clips"]:
        rows.append((False, "clips", "none in this run"))
    for name, c in new["clips"].items():
        if name not in ref["clips"]:
            rows.append((False, f"clip {name}", "not in the reference"))
            continue
        r, bad = ref["clips"][name], []
        if not c["finite"]:
            bad.append("NaN or Inf")
        if c["frozen"] > r["frozen"] + 0.1:
            bad.append(f"frozen frames {c['frozen']:.0%}")
        if c["silent"] > r["silent"] + 0.3:
            bad.append(f"silent {c['silent']:.0%}")
        if c["jump"] > max(LIMITS["jump"] * r["jump"], 10):
            bad.append(f"jump {c['jump']:.1f}, was {r['jump']:.1f}")
        for key, factor in LIMITS["ratio"].items():
            if not r[key] / factor <= c[key] <= r[key] * factor:
                bad.append(f"{key} {r[key]:.3g} -> {c[key]:.3g}")
        rows.append((not bad, f"clip {name}", "; ".join(bad) or "ok"))
    missing = set(ref["clips"]) - set(new["clips"])
    if missing:
        rows.append((None, "clips not run", ", ".join(sorted(missing))))
    return rows


def blind(ref_dir, new_dir, out_dir, names):
    import av
    import numpy as np

    os.makedirs(out_dir, exist_ok=True)
    key = {}
    for name in names:
        order = ["ref", "new"]
        random.shuffle(order)
        key[name] = {"left": order[0], "right": order[1]}
        dirs = {"ref": ref_dir, "new": new_dir}
        paths = [f"{dirs[o]}/{name}.mp4" for o in order]
        for path, side in zip(paths, ("left", "right")):
            shutil.copyfile(path, f"{out_dir}/{name}-{side}.mp4")
        left, right = map(av.open, paths)
        with av.open(f"{out_dir}/{name}.mp4", "w") as out:
            stream = None
            for x, y in zip(left.decode(video=0), right.decode(video=0)):
                both = np.concatenate(
                    [x.to_ndarray(format="rgb24"), y.to_ndarray(format="rgb24")], 1
                )
                if stream is None:
                    stream = out.add_stream(
                        "libx264",
                        rate=left.streams.video[0].average_rate,
                        options={"crf": "16"},
                    )
                    stream.height, stream.width = both.shape[:2]
                    stream.pix_fmt = "yuv420p"
                out.mux(stream.encode(av.VideoFrame.from_ndarray(both, format="rgb24")))
            out.mux(stream.encode())
    Path(out_dir, "key.json").write_text(json.dumps(key, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ref")
    p.add_argument("new")
    p.add_argument("--lossy", action="store_true")
    p.add_argument("--blind")
    args = p.parse_args()
    ref, new = (
        json.loads(Path(d, "result.json").read_text()) for d in (args.ref, args.new)
    )
    rows = judge(ref, new, args.lossy)
    for ok, name, text in rows:
        print({True: "pass", False: "FAIL", None: "info"}[ok], f"{name:20s}", text)
    if args.blind:
        blind(
            args.ref,
            args.new,
            args.blind,
            [n for n in new["clips"] if n in ref["clips"]],
        )
    failed = [n for ok, n, _ in rows if ok is False]
    print(
        "RESULT:",
        (
            f"FAIL ({', '.join(failed)})"
            if failed
            else "PASS" + (", clips still need people to look" if args.lossy else "")
        ),
    )
    sys.exit(bool(failed))
