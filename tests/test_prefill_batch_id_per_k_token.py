# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A prefill's `batch_id_per_k_token`, an entry a token of the step's whole context, for
the gather of a cached prefix into dense K/V. The AITER attention builder makes it for a
cached prefix unless the model and its drafter both declare that they do not read it
(`reads_dense_metadata`). CPU."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def m():
    with atom_without_aiter() as load:
        attention = load("atom.model_ops.attentions.aiter_attention")
        yield SimpleNamespace(
            attention=attention,
            Builder=attention.AiterAttentionMetadataBuilder,
            Common=load("atom.model_ops.attentions.backends").CommonAttentionBuilder,
            Metadata=load("atom.utils.forward_context").AttentionMetaData,
            m3=load("atom.models.minimax_m3.model"),
            dspark=load("atom.spec_decode.dspark_proposer").DSparkProposer,
            eagle=load("atom.spec_decode.eagle_proposer").EagleProposer,
        )


@pytest.mark.parametrize(
    "model,drafter,read",
    [
        (False, None, False),  # no layer gathers a prefix, no drafter
        (False, False, False),  # nor does its drafter (DSpark)
        (False, True, True),  # a draft that prefills by attention (EAGLE)
        (True, None, True),
        (True, False, True),
        ("silent", None, True),  # a model that does not say reads it
    ],
)
def test_the_builder_asks_the_model_and_its_drafter(
    m, monkeypatch, model, drafter, read
):
    class Asked(Exception):
        pass

    def stop(self, model_runner):
        raise Asked

    def says(answer):
        if answer == "silent":
            return SimpleNamespace()
        return SimpleNamespace(reads_dense_metadata=answer)

    monkeypatch.setattr(m.Common, "__init__", stop)
    runner = SimpleNamespace(
        config=SimpleNamespace(hf_config=SimpleNamespace()),
        block_size=128,
        kv_cache_dtype="bf16",
        model=says(model),
    )
    if drafter is not None:
        runner.drafter = says(drafter)
    builder = object.__new__(m.Builder)
    with pytest.raises(Asked):
        builder.__init__(model_runner=runner)
    assert builder._dense_metadata_read is read


@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize("read", [True, False, None])
def test_a_prefill_and_its_micro_batches_make_it_for_a_reader(
    m, monkeypatch, read, cached
):
    monkeypatch.setattr(
        m.attention, "make_sparse_prefill_metadata", lambda **kw: "sparse"
    )
    builder = object.__new__(m.Builder)
    if read is not None:  # else as any other builder has it
        builder._dense_metadata_read = read
    builder._has_sparse_attention = True
    builder._num_idx_heads, builder._index_scorers = 1, {}
    builder._get_sparse_attention_block_tables = lambda *a: None
    builder.model_runner = SimpleNamespace(
        config=SimpleNamespace(kv_cache_dtype="nvfp4")
    )

    def metadata(*context_lens):
        lens = torch.tensor(context_lens, dtype=torch.int32)
        return m.Metadata(
            cu_seqlens_q=torch.arange(len(lens) + 1, dtype=torch.int32),
            context_lens=lens,
            block_tables=torch.zeros(len(lens), 4, dtype=torch.int32),
            has_cached=cached,
            total_kv=int(lens.sum()),
        )

    def batch(requests):
        return SimpleNamespace(scheduled_bs=requests, scheduled_tokens=requests)

    step = metadata(3, 2, 0)  # two requests, padded to three
    step.ubatches = [metadata(3), metadata(2)]
    builder.prefill_batch = lambda *a: batch(2)
    builder.finish_prefill(None, step, 3, 2)
    builder.finish_ubatch_prefill(
        None, step, [(None, batch(1)), (None, batch(1))], None
    )
    made = cached and read is not False
    for md, ids in zip(
        (step, *step.ubatches), ([0, 0, 0, 1, 1], [0, 0, 0], [0, 0]), strict=True
    ):
        got = md.batch_id_per_k_token
        assert got.tolist() == ids if made else got is None
        assert md.sparse_attention_metadata == "sparse"


@pytest.mark.parametrize("text_only_view", [False, True])
@pytest.mark.parametrize(
    "freq,reads",
    [
        ([1, 1, 1], False),  # M3.1
        ([0, 1, 1], True),  # M3's original checkpoints: a dense layer
        ([1, 1, 2], True),  # nothing known to be sparse
    ],
)
def test_minimax_m3_reads_it_in_a_dense_layer(
    m, monkeypatch, freq, reads, text_only_view
):
    class Part(torch.nn.Module):
        make_empty_intermediate_tensors = None

        def __init__(self, *args, **kwargs):
            super().__init__()

    monkeypatch.setattr(m.m3, "MiniMaxM3Model", Part)
    monkeypatch.setattr(m.m3, "ParallelLMHead", Part)
    monkeypatch.setattr(m.m3, "MonoDecode", lambda *args: None)
    monkeypatch.setattr(
        m.m3, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
    )
    config = SimpleNamespace(
        num_hidden_layers=len(freq),
        vocab_size=8,
        hidden_size=4,
        sparse_attention_config={
            "use_sparse_attention": True,
            "sparse_attention_freq": freq,
        },
    )
    cls = (
        m.m3.MiniMaxM3SparseForConditionalGenerationTextOnly
        if text_only_view
        else m.m3.MiniMaxM3SparseForCausalLM
    )
    assert cls(SimpleNamespace(hf_config=config)).reads_dense_metadata is reads


def test_which_drafts_prefill_by_attention(m):
    """EAGLE's and MTP's run under the target's metadata. DSpark's rows are written to
    its K/V without attention."""
    assert m.eagle.reads_dense_metadata is True
    assert m.dspark.reads_dense_metadata is False
