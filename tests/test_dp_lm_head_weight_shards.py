# SPDX-License-Identifier: MIT
"""Physical DP head shards use the same exchanges as the replicated head."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.config import Config


@pytest.fixture(scope="module")
def head_module():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.embed_head")


@pytest.mark.parametrize(
    "sharded,dp,local_dp,rank,mode,captured",
    [
        (False, 8, 4, 4, "allgather", True),
        (True, 2, 2, 0, "all2all", True),
        (True, 2, 2, 1, "all2all", True),
        (True, 4, 4, 3, "allgather", True),
        (True, 8, 8, 0, "all2all", True),
        (True, 2, 1, 1, "all2all", False),
        (True, 16, 4, 0, "allgather", False),
    ],
)
def test_draft_head_graph_admission(
    monkeypatch, sharded, dp, local_dp, rank, mode, captured
):
    with atom_without_aiter() as load:
        proposer_module = load("atom.spec_decode.dspark_proposer")
        parallel = load("atom.config").ParallelConfig(
            data_parallel_size=dp, data_parallel_size_local=local_dp
        )
        # CoreManager sets the worker's rank after resolving the node's slice.
        parallel.data_parallel_rank = rank
        proposer = proposer_module.DSparkProposer.__new__(
            proposer_module.DSparkProposer
        )
        proposer.config = SimpleNamespace(parallel_config=parallel)
        proposer.runner = SimpleNamespace(lm_head_shards_dp_weights=sharded)
        proposer.model = SimpleNamespace(supports_block_graph=True)
        monkeypatch.setenv("ATOM_DP_LM_HEAD_MODE", mode)
        assert (
            proposer._declare_block(proposer._block_head).capture_epilogue is captured
        )


def _config(model_type, dp_attention, tp, dp, plugin=False):
    config = Config.__new__(Config)
    config.enable_dp_attention = dp_attention
    config.hf_config = SimpleNamespace(model_type=model_type, vocab_size=24)
    config.tensor_parallel_size = tp
    config.parallel_config = SimpleNamespace(data_parallel_size=dp)
    config.plugin_config = object() if plugin else None
    config.resolve_lm_head_layout()
    return config


@pytest.mark.parametrize(
    "mode,model_type,dp_attention,plugin,tp,dp,weight_rows",
    [
        ("all2all", "deepseek_v41_text", True, False, 1, 4, 6),
        ("allgather", "deepseek_v41_text", True, False, 1, 4, 6),
        ("default", "deepseek_v41_text", True, False, 1, 4, 24),
        ("argmax", "deepseek_v41_text", True, False, 1, 4, 24),
        ("all2all", "deepseek_v41_text", False, False, 1, 4, 24),
        ("all2all", "deepseek_v4", True, False, 1, 4, 24),
        ("all2all", "qwen3", True, False, 1, 4, 24),
        ("all2all", "deepseek_v41_text", True, True, 1, 4, 24),
        ("all2all", "deepseek_v41_text", True, False, 1, 1, 24),
        ("all2all", "deepseek_v41_text", True, False, 2, 4, 12),
    ],
)
def test_dp_weight_storage_selection(
    head_module,
    monkeypatch,
    mode,
    model_type,
    dp_attention,
    plugin,
    tp,
    dp,
    weight_rows,
):
    eh = head_module
    monkeypatch.setenv("ATOM_DP_LM_HEAD_MODE", mode)
    monkeypatch.setattr(eh, "is_plugin_mode", lambda: plugin)
    config = _config(model_type, dp_attention, tp, dp, plugin)
    monkeypatch.setattr(eh, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(
        eh, "get_tp_group", lambda: SimpleNamespace(world_size=tp, rank_in_group=0)
    )
    monkeypatch.setattr(
        eh, "get_dp_group", lambda: SimpleNamespace(world_size=dp, rank_in_group=0)
    )
    head = eh.ParallelLMHead(24, 3)
    assert head.weight.shape == (weight_rows, 3)
    assert head.stores_dp_vocab_shard == (weight_rows == 6)


@pytest.mark.parametrize("dp", [2, 8])
@pytest.mark.parametrize("mono_enabled", ["0", "1"])
def test_dp_head_storage_is_independent_of_mono(
    head_module, monkeypatch, dp, mono_enabled
):
    eh = head_module
    monkeypatch.delenv("ATOM_DP_LM_HEAD_MODE", raising=False)
    monkeypatch.setenv("ATOM_MONO_ENABLE", mono_enabled)
    monkeypatch.setattr(eh, "is_plugin_mode", lambda: False)
    config = _config("deepseek_v41_text", True, 1, dp)
    monkeypatch.setattr(eh, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(
        eh, "get_tp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0)
    )
    monkeypatch.setattr(
        eh, "get_dp_group", lambda: SimpleNamespace(world_size=dp, rank_in_group=0)
    )
    head = eh.ParallelLMHead(24, 3)
    assert head.stores_dp_vocab_shard
    assert head.weight.shape == (24 // dp, 3)


@pytest.mark.parametrize("mode", ["allgather", "all2all"])
@pytest.mark.parametrize(
    "phase",
    [
        "decode",
        "ragged_decode",
        "prefill",
        "mixed",
        "draft",
        "ragged_draft",
        "idle_decode",
        "idle_prefill",
    ],
)
@pytest.mark.parametrize("rank", range(4))
def test_dp_weight_shard_forward(head_module, monkeypatch, mode, phase, rank):
    eh = head_module
    world, vocab, hidden = 4, 24, 3
    monkeypatch.setenv("ATOM_DP_LM_HEAD_MODE", mode)
    shard_width = vocab // world
    local_inputs = [
        torch.arange(rows * hidden, dtype=torch.float32).view(rows, hidden) + rank
        for rank, rows in enumerate((1, 3, 2, 1))
    ]
    weight = torch.arange(vocab * hidden, dtype=torch.float32).view(vocab, hidden)
    bias = torch.arange(vocab, dtype=torch.float32)
    prefill = phase in ("prefill", "mixed", "idle_prefill")
    has_idle_rank = phase.startswith("idle_")
    idle = has_idle_rank and rank == 0
    max_head_rows = max(len(x) for x in local_inputs)
    max_running_tokens = 8192
    max_rows = max_running_tokens if phase == "ragged_draft" else max_head_rows
    padded = [
        torch.nn.functional.pad(x, (0, 0, 0, max_rows - len(x))) for x in local_inputs
    ]
    gathered_input = torch.cat(padded)
    gathered_logits = gathered_input @ weight.T + bias
    monkeypatch.setattr(
        eh,
        "envs",
        SimpleNamespace(
            ATOM_DP_LM_HEAD_MODE=mode, ATOM_USE_CUSTOM_ALL_GATHER=has_idle_rank
        ),
    )
    monkeypatch.setattr(eh, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(
        eh,
        "get_current_atom_config",
        lambda: SimpleNamespace(lm_head_dp_vocab_shard=True),
    )
    monkeypatch.setattr(
        eh, "get_tp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0)
    )
    monkeypatch.setattr(eh, "sp_gather_rows", lambda x, indices: x[indices])
    monkeypatch.setattr(eh, "tgemm", SimpleNamespace(mm=lambda x, w, b: x @ w.T + b))

    x = local_inputs[rank]
    cols = slice(rank * shard_width, (rank + 1) * shard_width)
    own_logits = gathered_logits[rank * max_rows : (rank + 1) * max_rows]
    group = SimpleNamespace(world_size=world, rank_in_group=rank, device_group=object())
    if phase == "idle_prefill":
        # The hidden rows fit, but the wider vocab shard would exceed the
        # custom all-gather's input limit. Every rank sees the same sizes.
        group.device_communicator = SimpleNamespace(
            ca_comm=SimpleNamespace(
                disabled=False,
                should_custom_ag=lambda tensor: tensor.shape[1] == hidden,
            )
        )

    def gather(tensor, dim, use_custom):
        # In idle_decode the DP group has no custom communicator. AITER's
        # custom path would assert before entering the collective.
        assert use_custom == (phase == "idle_prefill" and dim == 0)
        if dim == 0:
            torch.testing.assert_close(tensor, padded[rank])
            return gathered_input
        assert mode == "allgather" and dim == 1
        torch.testing.assert_close(tensor, gathered_logits[:, cols])
        return gathered_logits

    def all_to_all(recv, send, *, group):
        assert mode == "all2all"
        torch.testing.assert_close(send, gathered_logits[:, cols].flatten())
        recv.copy_(torch.cat(own_logits.split(shard_width, dim=1), dim=0).flatten())

    group.all_gather = gather
    monkeypatch.setattr(eh, "get_dp_group", lambda: group)
    monkeypatch.setattr(torch.distributed, "all_to_all_single", all_to_all)
    unified = phase in ("decode", "draft", "idle_decode")
    scheduled_bs = 0 if idle else len(x)
    prefill_span = 2048
    input_rows = x
    cu_seqlens_q = torch.arange(scheduled_bs + 1) * prefill_span
    sampled_token_indices = None
    if prefill and not idle:
        if phase == "mixed":
            sampled_token_indices = torch.cat(
                (
                    torch.tensor([prefill_span - 1]),
                    torch.arange(prefill_span, prefill_span + len(x) - 1),
                )
            )
            input_rows = x.new_full((prefill_span + len(x) - 1, hidden), -100)
            input_rows[sampled_token_indices] = x
        else:
            input_rows = x.new_full((scheduled_bs, prefill_span, hidden), -100)
            input_rows[:, -1] = x
            input_rows = input_rows.flatten(0, 1)
    elif phase == "ragged_decode":
        # A peer's prefill token graph can pad a decode far beyond its rows.
        input_rows = torch.nn.functional.pad(x, (0, 0, 0, max_running_tokens - len(x)))
    context = SimpleNamespace(
        is_prefill=prefill,
        is_draft=phase in ("draft", "ragged_draft"),
        is_dummy_run=False,
        scheduled_bs=scheduled_bs,
        scheduled_tokens=0 if idle else (len(input_rows) if prefill else len(x)),
        running_tokens=max_rows if unified else len(input_rows),
        running_tokens_are_unified=unified,
        forward_mode=SimpleNamespace(
            sync=SimpleNamespace(max_lm_head_rows_across_dp=max_head_rows)
        ),
    )
    monkeypatch.setattr(
        eh,
        "get_forward_context",
        lambda: SimpleNamespace(
            context=context,
            dp_metadata=SimpleNamespace(max_tokens_across_dp=max_running_tokens),
            attn_metadata=SimpleNamespace(
                is_mixed=sampled_token_indices is not None,
                cu_seqlens_q=cu_seqlens_q,
                sampled_token_indices=sampled_token_indices,
            ),
        ),
    )
    lm_head = eh.ParallelLMHead(vocab, hidden, bias=True)
    lm_head.weight.weight_loader(lm_head.weight, weight)
    lm_head.bias.weight_loader(lm_head.bias, bias)
    assert lm_head.tp_size == 1
    assert lm_head.weight.untyped_storage().nbytes() == (
        shard_width * hidden * weight.element_size()
    )
    torch.testing.assert_close(lm_head.weight, weight[cols])
    torch.testing.assert_close(lm_head.bias, bias[cols])
    with pytest.raises(RuntimeError, match="requires the DP logits exchange"):
        lm_head.local_logits(x)
    torch.testing.assert_close(lm_head(input_rows), x @ weight.T + bias)
