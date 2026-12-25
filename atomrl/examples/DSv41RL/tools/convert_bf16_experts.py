# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A DeepSeek-V4.1 checkpoint with BF16 routed experts, as the DSv41RL configs use.

Each routed expert's MXFP4 pair (`...experts.{e}.w{1,2,3}.weight`, int8 packing
two E2M1 values, low nibble first, and `.scale`, E8M0 per 32 input columns) is
decoded to BF16 exactly (`atom.mono.weights.formats.dequantize_mxfp4`) and its
scale dropped; every other tensor is copied as it is (hard-linked when the shard
holds no expert). config.json says `expert_dtype: bf16`; the other files are
copied. Runs on one GPU of the example image; SKIP_DONE=1 keeps shards already
written.

  python3 convert_bf16_experts.py SRC DST
"""

import json
import os
import re
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

EXPERT = re.compile(r"\.experts\.\d+\.w[123]\.weight$")


def _expert_scale(key):
    """Whether `key` is a routed expert's MXFP4 scale, dropped for the BF16 weight."""
    if not key.endswith(".scale"):
        return False
    return bool(EXPERT.search(key[: -len(".scale")] + ".weight"))


def main(src, dst):
    from atom.mono.weights.formats import dequantize_mxfp4

    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(src, "model.safetensors.index.json")) as f:
        index = json.load(f)
    weight_map = index["weight_map"]
    shards = sorted(set(weight_map.values()))
    new_map = {}
    for n, shard in enumerate(shards):
        out = {}
        with safe_open(os.path.join(src, shard), "pt", device="cuda") as f:
            keys = set(f.keys())
            if not any(EXPERT.search(k) for k in keys):
                target = os.path.join(dst, shard)
                if os.path.exists(target):
                    os.remove(target)
                try:
                    os.link(os.path.realpath(os.path.join(src, shard)), target)
                except OSError:
                    shutil.copy(os.path.join(src, shard), target)
                new_map.update({k: shard for k in keys})
                print(
                    f"{n + 1}/{len(shards)} {shard}: linked, {len(keys)} tensors",
                    flush=True,
                )
                continue
            if os.path.exists(os.path.join(dst, shard)) and os.environ.get("SKIP_DONE"):
                new_map.update({k: shard for k in keys if not _expert_scale(k)})
                print(f"{n + 1}/{len(shards)} {shard}: kept", flush=True)
                continue
            for key in sorted(keys):
                if _expert_scale(key) and key[: -len(".scale")] + ".weight" in keys:
                    continue
                t = f.get_tensor(key)
                if EXPERT.search(key) and t.dtype == torch.int8:
                    scale = f.get_tensor(key[: -len(".weight")] + ".scale")
                    t = dequantize_mxfp4(t, scale).to(torch.bfloat16)
                out[key] = t.cpu().contiguous()
        save_file(out, os.path.join(dst, shard), metadata={"format": "pt"})
        for key in out:
            new_map[key] = shard
        print(f"{n + 1}/{len(shards)} {shard}: {len(out)} tensors", flush=True)
    index["weight_map"] = new_map
    index.setdefault("metadata", {})["total_size"] = sum(
        os.path.getsize(os.path.join(dst, s)) for s in shards
    )
    with open(os.path.join(dst, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f, indent=1)
    with open(os.path.join(src, "config.json")) as f:
        config = json.load(f)
    qc = (
        config.get("quantization_config")
        or config["text_config"]["quantization_config"]
    )
    qc["expert_dtype"] = "bf16"
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    for name in os.listdir(src):
        if name.endswith(".safetensors") or name in (
            "config.json",
            "model.safetensors.index.json",
        ):
            continue
        path = os.path.join(src, name)
        if os.path.isfile(path):
            shutil.copy(path, os.path.join(dst, name))
    print("done", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
