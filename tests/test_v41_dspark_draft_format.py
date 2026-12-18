# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 DSpark draft takes its linears' format when it is built, on the
GPU-less CI (through `tests/aiter_stub.py`). A config read before the weights
were downloaded does not know it yet (`fp4ptpc_draft` None), so the draft asks
the checkpoint then; a known format asks nothing."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs
from safetensors.torch import save_file
from torch import nn


@pytest.fixture(scope="module")
def dspark():
    with atom_under_stubs() as load:
        yield load("atom.models.deepseek_v41.dspark")


def _build(dspark, monkeypatch, fp4ptpc_draft, **engine):
    """Build the draft with its layers stubbed out; its config, and whether
    the draft it quantizes has per-channel linears."""
    from atom.config import DSparkConfig

    args = SimpleNamespace(
        num_nextn_predict_layers=1,
        dspark_block_size=5,
        sliding_window=128,
        vocab_size=128,
        dspark_n_routed_experts=2,
        dspark_num_experts_per_tok=1,
        num_hidden_layers=0,
        max_position_embeddings=512,
        qk_rope_head_dim=64,
        rope_theta=10000,
        fp4ptpc=True,
        fp4ptpc_draft=fp4ptpc_draft,
    )
    seen = []
    monkeypatch.setattr(
        dspark, "make_v4_quant_config", lambda draft, *a, **kw: seen.append(draft)
    )
    monkeypatch.setattr(
        dspark, "build_attention_topology", lambda *a: [SimpleNamespace(layer_id=40)]
    )
    # An FP4PTPC draft is refused unless its routed experts are converted.
    monkeypatch.setattr(dspark, "routed_experts_are_ptpc", lambda *a: True)
    monkeypatch.setattr(dspark, "DraftBlock", lambda *a, **kw: nn.Identity())
    monkeypatch.setattr(dspark, "RotaryEmbedding", lambda *a, **kw: nn.Identity())
    config = SimpleNamespace(
        hf_config=args, dspark=DSparkConfig(), max_num_seqs=4, **engine
    )
    dspark.DeepseekV41DSpark(config)
    return args, seen[0].fp4ptpc


@pytest.mark.parametrize("known", [False, True])
def test_a_known_format_asks_no_checkpoint(dspark, monkeypatch, known):
    # This engine config names no checkpoint (`model`), as test builds do.
    _, fp4ptpc = _build(dspark, monkeypatch, known)
    assert fp4ptpc is known


@pytest.mark.parametrize("scale, converted", [("scale", False), ("weight_scale", True)])
def test_a_deferred_format_is_read_from_the_downloaded_checkpoint(
    dspark, monkeypatch, tmp_path, scale, converted
):
    save_file(
        {f"mtp.0.attn.wkv.{scale}": torch.ones(1, 1)}, tmp_path / "shard0.safetensors"
    )
    args, fp4ptpc = _build(dspark, monkeypatch, None, model=str(tmp_path))
    assert fp4ptpc is converted
    # Recorded, so later readers of the config need not ask again.
    assert args.fp4ptpc_draft is converted
