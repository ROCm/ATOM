# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Make the all-BF16 DeepSeek-V4.1-Flash checkpoint the Miles runs load (--hf-checkpoint / --ref-load).

Input: the checkpoint AtomRL's full-parameter example trains from, models/DeepSeek-V4.1-Flash-bf16experts
(../../tools/convert_bf16_experts.py: the release with BF16 routed experts). Its dense linears are still FP8 E4M3
with 32 x 32 E8M0 block scales; Miles' BF16 path wants them in BF16, as AtomRL's rollout dequantizes them at load.

Output (a new directory): shard 2 with the embedding only, shards 3-43 and 47-48 with every FP8 matrix except the two
Engram tables dequantized to BF16 in place (the tables keep their raw FP8 bytes and scales), the vision tower and MTP
shards left out, a flat text config, and a fresh index (47,008 tensors). The shards are first copied with
`cp --reflink=auto` (instant on XFS / btrfs) and then rewritten in place: each converted matrix is appended to the
shard and the header repointed, so a shard grows by its matrices' BF16 size. Every matrix is spot-checked against a
CPU dequantization. Needs one GPU, ~1.3 TB of disk beside the input when the copy cannot share blocks.

Usage: python3 convert_miles_bf16.py SRC_DIR OUT_DIR
"""

import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SHARDS = [2, *range(3, 44), 47, 48]


def header(path):
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return n, h


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for i in SHARDS[1:]:
        name = f"model-{i:05d}-of-00048.safetensors"
        if not (out / name).exists():
            subprocess.run(
                ["cp", "--reflink=auto", str(src / name), str(out / name)], check=True
            )
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        if (src / name).exists() and not (out / name).exists():
            shutil.copyfile(src / name, out / name)
    dev = torch.device("cuda", 0)

    cfg = json.loads((src / "config.json").read_text())
    txt = cfg.pop("text_config")
    txt.pop("model_type")
    cfg.pop("vision_config")
    cfg.pop("quantization_config")
    cfg = {**txt, **cfg, "torch_dtype": "bfloat16"}
    assert cfg["num_hidden_layers"] == 40 and cfg["model_type"] == "deepseek_v41"

    index, total, count = {}, 0, 0
    for i in SHARDS:
        name = f"model-{i:05d}-of-00048.safetensors"
        s, p = src / name, out / name
        n, h = header(s)
        if i == 2:
            if not p.exists():
                with safe_open(s, framework="pt", device="cpu") as a:
                    save_file(
                        {"embed.weight": a.get_tensor("embed.weight")},
                        str(p),
                        metadata={"format": "pt"},
                    )
        elif 3 <= i <= 42 or i >= 47:
            assert not s.samefile(p)
            pn, ph = header(p)
            keep = {
                k: v
                for k, v in h.items()
                if v["dtype"] in ("BF16", "F32") or ".engram.embed." in k
            }
            keys = sorted(
                k
                for k, v in h.items()
                if v["dtype"] == "F8_E4M3" and ".engram.embed." not in k
            )
            off = max(m["data_offsets"][1] for m in keep.values())
            new = dict(keep)
            for k in keys:
                size = math.prod(h[k]["shape"]) * 2
                new[k] = {
                    "dtype": "BF16",
                    "shape": h[k]["shape"],
                    "data_offsets": [off, off + size],
                }
                off += size
            assert len(h) == len(new) + len(keys)
            if new == ph and p.stat().st_size == 8 + n + off:
                print("already converted", i)
            else:
                assert n == pn and h == ph
                with s.open("rb") as f, p.open("r+b") as dst:

                    def load(k, dtype, h=h, n=n, f=f):
                        start, end = h[k]["data_offsets"]
                        f.seek(8 + n + start)
                        return torch.frombuffer(
                            bytearray(f.read(end - start)), dtype=dtype
                        ).view(*h[k]["shape"])

                    for k in keys:
                        x = load(k, torch.float8_e4m3fn)
                        sc = load(k.removesuffix(".weight") + ".scale", torch.uint8)
                        assert tuple(sc.shape) == (x.size(0) // 32, x.size(1) // 32)
                        a = (
                            x.to(dev)
                            .float()
                            .view(x.size(0) // 32, 32, x.size(1) // 32, 32)
                        )
                        scale = torch.exp2(sc.to(dev).float() - 127)
                        y = (a * scale[:, None, :, None]).view_as(x).bfloat16()
                        assert torch.isfinite(y).all()
                        buf = y.cpu()
                        ii = torch.arange(0, x.size(0), 31)
                        jj = torch.arange(0, x.size(1), 29)
                        raw = (
                            x.view(torch.uint8)[ii[:, None], jj]
                            .view(torch.float8_e4m3fn)
                            .float()
                        )
                        ref = torch.ldexp(
                            raw, sc[ii[:, None] // 32, jj // 32].int() - 127
                        ).bfloat16()
                        assert torch.equal(ref, buf[ii[:, None], jj]), k
                        dst.seek(8 + n + new[k]["data_offsets"][0])
                        dst.write(memoryview(buf.view(torch.uint8).numpy()))
                        count += 1
                    j = json.dumps(new, separators=(",", ":")).encode()
                    assert len(j) <= n and dst.tell() == p.stat().st_size
                    dst.seek(8)
                    dst.write(j.ljust(n, b" "))
                    dst.flush()
                    os.fsync(dst.fileno())
        _, meta = header(p)
        with safe_open(p, framework="pt", device="cpu") as ck:
            assert set(ck.keys()) == set(meta)
            for k, t in meta.items():
                assert k not in index
                assert t["dtype"] in ("BF16", "F32") or ".engram.embed." in k
                index[k] = name
                total += t["data_offsets"][1] - t["data_offsets"][0]
        print("shard", i, "keys", len(meta), "converted so far", count, flush=True)
    assert len(index) == 47008, len(index)
    for name, obj in [
        (
            "model.safetensors.index.json",
            {"metadata": {"total_size": total}, "weight_map": index},
        ),
        ("config.json", cfg),
    ]:
        with (out / name).open("x") as f:
            json.dump(obj, f, indent=2)
        print(name, hashlib.sha256((out / name).read_bytes()).hexdigest())
    print("PASS", total, len(index), count)


if __name__ == "__main__":
    main()
