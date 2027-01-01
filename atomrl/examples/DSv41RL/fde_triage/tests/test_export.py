# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Full-parameter weights: the rank files a run writes, and the model directory made of them."""

import json
import subprocess
import sys

import pytest
import torch
from conftest import RECIPE
from label_sft.saving import PartWriter

TOOL = RECIPE / "eval" / "export_fullparam.py"
B, F = torch.bfloat16, torch.float32


def tool(*args) -> tuple[int, str]:
    r = subprocess.run(
        [sys.executable, str(TOOL), *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
    )
    return r.returncode, r.stdout + r.stderr


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(-1).view(torch.uint8)


def read(d) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    out = {}
    index = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
    for f in sorted(set(index.values())):
        with safe_open(d / f, "pt") as s:
            out.update({k: s.get_tensor(k) for k in s.keys()})  # noqa: SIM118
    assert out.keys() == index.keys()
    return out


@pytest.fixture
def base(tmp_path):
    """Two layers of the release's kinds of tensors: FP8 dense linears with their scales, BF16
    experts, a router, an indexer and a vision tower that do not train."""
    from safetensors.torch import save_file

    fp8 = torch.randint(0, 100, (32, 64), dtype=torch.uint8)
    shards = {
        "a.safetensors": {"vision.w": torch.randn(8, 8).to(B)},
        "z.safetensors": {"head.weight": torch.randn(64, 32).to(B)},
    }
    for i in range(2):
        shards[f"layer{i}.safetensors"] = {
            f"layers.{i}.attn.wo.weight": fp8.view(torch.float8_e4m3fn).clone(),
            f"layers.{i}.attn.wo.scale": fp8[:1, :2].clone().view(torch.float8_e8m0fnu),
            f"layers.{i}.attn.indexer.w": torch.randn(4, 4).to(B),
            f"layers.{i}.ffn.gate.weight": torch.randn(2, 32).to(B),
            f"layers.{i}.ffn.experts.0.w1.weight": torch.randn(16, 32).to(B),
            f"layers.{i}.ffn.experts.1.w1.weight": torch.randn(16, 32).to(B),
        }
    d = tmp_path / "base"
    d.mkdir()
    for f, t in shards.items():
        save_file(t, d / f, metadata={"format": "pt"})
    index = {"weight_map": {k: f for f, t in shards.items() for k in t}}
    (d / "model.safetensors.index.json").write_text(json.dumps(index))
    (d / "config.json").write_text("{}")
    return d


def trained() -> dict[int, dict[str, torch.Tensor]]:
    """What the ranks of 2 pipeline stages x 2 expert ranks hold, the head in FP32 as it trains."""
    held = {}
    for r in range(4):
        i = r // 2
        held[r] = {f"layers.{i}.ffn.experts.{r % 2}.w1.weight": torch.randn(16, 32)}
        if r % 2 == 0:
            held[r][f"layers.{i}.attn.wo.weight"] = torch.randn(32, 64)
        held[r] = {k: t.to(B) for k, t in held[r].items()}
    held[2]["head.weight"] = torch.randn(64, 32)
    return held


def save(d, held, step=88):
    for r, tensors in held.items():
        w = PartWriter(d, f"rank{r:02d}", step, part_bytes=1000)
        for k, t in tensors.items():
            w.add(k, t)
        w.close()


def test_the_trained_tensors_replace_the_bases(tmp_path, base) -> None:
    held = trained()
    save(tmp_path / "n0", {r: held[r] for r in (0, 1)})
    save(tmp_path / "n1", {r: held[r] for r in (2, 3)})
    assert len(list((tmp_path / "n0").glob("rank00-*.safetensors"))) == 2
    ranks = ("--ranks", tmp_path / "n0", "--ranks", tmp_path / "n1", "--n-ranks", 4)
    out = tmp_path / "out"
    rc, text = tool("export", "--base", base, *ranks, "--out", out, "--jobs", 2)
    assert rc == 0, text
    got, old = read(out), read(base)
    new = {k: t for h in held.values() for k, t in h.items()}
    dense = {k for k in new if ".attn.wo." in k}
    assert got.keys() == old.keys() - {k[:-6] + "scale" for k in dense}
    for k, t in got.items():
        want = new[k].to(B) if k in new else old[k]
        assert t.dtype == want.dtype and torch.equal(bits(t), bits(want)), k
    assert set(json.loads((out / "bf16_dense.json").read_text())["tensors"]) == dense
    assert (out / "config.json").exists() and (out / "EXPORTED").exists()
    assert tool("verify", "--out", out)[0] == 0
    rc, text = tool("export", "--base", base, *ranks, "--out", out)
    assert rc == 1 and "is finished" in text
    # One changed byte.
    path = out / "layer0.safetensors"
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.unlink()
    path.write_bytes(data)
    assert "hashes differ" in tool("verify", "--out", out)[1]


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (lambda h: h[1].clear(), "no rank saved"),
        (lambda h: h.pop(3), "ranks 0..3 wanted"),
        (lambda h: h[1].update(h[0]), "held by ranks"),
        (
            lambda h: h[0].update({"layers.0.ffn.gate.weight": torch.zeros(2, 32)}),
            "should not have trained",
        ),
        (lambda h: h[0].update({"layers.7.w": torch.zeros(2)}), "does not have"),
    ],
)
def test_ranks_that_do_not_make_a_model_are_refused(tmp_path, base, change, why):
    held = trained()
    change(held)
    save(tmp_path / "n", held)
    rc, text = tool("check", "--base", base, "--ranks", tmp_path / "n", "--n-ranks", 4)
    assert rc == 1 and why in text, text


def test_a_tensor_is_saved_once(tmp_path) -> None:
    w = PartWriter(tmp_path, "rank00", 1)
    w.add("x", torch.zeros(1))
    with pytest.raises(ValueError, match="saved twice"):
        w.add("x", torch.zeros(1))
