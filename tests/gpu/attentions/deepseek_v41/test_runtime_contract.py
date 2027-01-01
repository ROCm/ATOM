# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Empty ranks, staging widths and per-forward state of the runtime model.

The paged cache, the runtime model and the plugin's attention buffer reach
AITER through their ops; the admission and geometry checks beside them are in
tests/attentions/deepseek_v41/test_runtime_contract.py.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
from tests.attentions.deepseek_v41.helpers import (
    PagedRequest,
    attach_uncompiled_backbone,
    begin_step,
)


def _runtime_pieces():
    """The cache and the runtime model, which reach AITER through their ops
    (and need a GPU at import, so they come in here rather than at module
    scope)."""
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.models.deepseek_v41.runtime import DeepseekV41RuntimeModel

    return PagedAttentionCache, DeepseekV41RuntimeModel


def test_empty_rank_padding_has_no_cache_writes(monkeypatch):
    PagedAttentionCache, DeepseekV41RuntimeModel = _runtime_pieces()
    from atom.models.deepseek_v41 import runtime

    geo = V41PoolGeometry(2, ((1, 2),), 32, 4, 512, 32)
    cache = PagedAttentionCache(geo, 4, 2, "cpu")
    cache.backing.fill_(57)
    before = cache.backing.clone()
    step = begin_step(cache, [])
    metadata = SimpleNamespace(
        step=step,
        cache=cache,
        next_histories=np.empty((0, 3), dtype=np.int64),
        image_mask=None,
    )
    monkeypatch.setattr(
        runtime, "get_forward_context", lambda: SimpleNamespace(attn_metadata=metadata)
    )
    model = DeepseekV41RuntimeModel.__new__(DeepseekV41RuntimeModel)
    torch.nn.Module.__init__(model)
    model.do_not_compile = True
    model.config = SimpleNamespace(hidden_size=64, hc_mult=4)
    model.topology = []
    model.layers = torch.nn.ModuleList()
    model.embed = torch.nn.Embedding(16, 64)
    attach_uncompiled_backbone(model)
    # No layers are constructed: a step with no requests must not reach one.
    output = model(torch.zeros(8, dtype=torch.int32), torch.zeros(8, dtype=torch.int32))
    assert output.shape == (8, 64) and output.count_nonzero() == 0
    torch.testing.assert_close(cache.backing, before, rtol=0, atol=0)


@pytest.mark.parametrize("staged_outside_forward", [False, True])
def test_width_invariant_is_checked_on_both_staging_paths(
    monkeypatch, staged_outside_forward
):
    """The plugin stages outside the forward; it is not exempt from the check.

    The early return for a staged step used to come first, so the width
    invariant covered only the native path. What the width governs is how
    every later index into the batch is computed, which is not something
    staging owns: skipping it left a mismatch to surface as a reshape error
    inside a layer, or as padding rows read as real ones.
    """
    PagedAttentionCache, _ = _runtime_pieces()
    from atom.models.deepseek_v41 import runtime

    geo = V41PoolGeometry(2, ((1, 2),), 32, 4, 512, 32)
    cache = PagedAttentionCache(geo, 4, 2, "cpu")
    step = begin_step(cache, [PagedRequest(0, 0, 0, 1, 0, (0,))], plans={})
    metadata = SimpleNamespace(
        step=step,
        cache=cache,
        engram_embeddings=None,
        image_mask=None,
        staged_outside_forward=staged_outside_forward,
    )
    monkeypatch.setattr(
        runtime, "get_forward_context", lambda: SimpleNamespace(attn_metadata=metadata)
    )

    # The width this step declared is accepted on both paths ...
    runtime.v41_begin_forward(torch.zeros(1, step.running_tokens, 64))
    # ... and one row short is refused on both, staged or not.
    with pytest.raises(ValueError, match="width this step declared"):
        runtime.v41_begin_forward(torch.zeros(1, step.running_tokens + 1, 64))


def test_a_forward_reads_nothing_the_forward_before_it_selected(monkeypatch):
    """Graph capture runs the model twice over one step.

    Anything a layer fills on a miss is a kernel the recorded pass skips, so
    the graph does not contain it; its replay then reads the capture batch's
    answer while every kernel that did get recorded reads the live step. The
    two disagree by exactly the padding a `has_invalid=False` attention kernel
    dereferences, so this is a fault, not a drift. `tiles` and `indptrs` are
    not in here because no layer fills them -- `begin_step` does, once.
    """
    PagedAttentionCache, DeepseekV41RuntimeModel = _runtime_pieces()
    from atom.models.deepseek_v41 import runtime

    geo = V41PoolGeometry(2, ((1, 2),), 32, 4, 512, 32)
    cache = PagedAttentionCache(geo, 4, 2, "cpu")
    step = begin_step(cache, [PagedRequest(0, 0, 0, 1, 0, (0,))], plans={})
    memos = {name: getattr(step, name) for name in ("selected", "candidates")}
    for name, memo in memos.items():
        memo["what the last forward worked out"] = name
    metadata = SimpleNamespace(
        step=step,
        cache=cache,
        engram_embeddings=None,
        image_mask=None,
    )
    monkeypatch.setattr(
        runtime, "get_forward_context", lambda: SimpleNamespace(attn_metadata=metadata)
    )
    seen = {}
    original_begin = runtime.v41_begin_forward

    def observe_begin(hidden):
        original_begin(hidden)
        seen.update({name: dict(memo) for name, memo in memos.items()})

    monkeypatch.setattr(runtime, "v41_begin_forward", observe_begin)
    model = DeepseekV41RuntimeModel.__new__(DeepseekV41RuntimeModel)
    torch.nn.Module.__init__(model)
    model.do_not_compile = True
    model.config = SimpleNamespace(hidden_size=64, hc_mult=4)
    model.topology = []
    model.layers = torch.nn.ModuleList()
    model.embed = torch.nn.Embedding(16, 64)
    attach_uncompiled_backbone(model)
    model(torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int32))
    assert seen == {name: {} for name in memos}


def test_the_attention_output_buffer_is_one_row_per_token_not_per_sequence():
    """Sized from every leading dim of `hidden`, not from `shape[0]`.

    ATOM hands this layer `[batch, tokens, dim]`; upstream's native V4.1 gets
    `[tokens, dim]`, and its `_alloc_attn_out(hidden_states.shape[0], ...)`
    is correct only for that shape. Copying the form without the premise
    allocates one row per sequence, and the 518 tests here all passed on it --
    only a kernel's own `out=` check caught it, at server startup.
    """
    from atom.plugin.vllm.v41_core_overrides import _attn_out_buffer

    heads, head_dim = 16, 512
    stub = SimpleNamespace(heads=heads, head_dim=head_dim)

    # Core allocates nothing at all: the buffer lives entirely in the plugin's
    # copy of the forward, so `attention.py` has no hook for it to be wrong in.
    import atom.models.deepseek_v41.attention as core_attention

    assert not hasattr(core_attention.Attention, "_attn_out_buffer")

    for shape, tokens in (((8192, 7168), 8192), ((1, 8192, 7168), 8192)):
        hidden = torch.empty(shape, dtype=torch.bfloat16, device="cpu")
        out = _attn_out_buffer(stub, hidden)
        assert out.shape[-2:] == (heads, head_dim)
        # The leading dims are whatever `hidden` had, so the flatten this
        # path performs next yields one row per token under either layout.
        assert (
            out.shape[:-2].numel() == tokens
        ), f"{shape} gave {out.shape[:-2].numel()} rows, expected {tokens}"
