# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""PLE midstep contracts run on CPU CI as well as hosts with the GPU stack."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def qwen_modules():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            attn=load("atom.model_ops.attentions.qwen4_exp_attn"),
            gdn=load("atom.model_ops.attentions.gdn_attn"),
            ple=load("atom.model_ops.qwen4_exp.ple_layer"),
            layout=load("atom.model_ops.attentions.pool_layout.entry_arena"),
        )


@pytest.fixture
def one_tp_rank(monkeypatch, qwen_modules):
    monkeypatch.setattr(
        qwen_modules.gdn, "get_tp_group", lambda: SimpleNamespace(world_size=1)
    )


def _builder(qwen_modules):
    Qwen4ExpMetadataBuilder = qwen_modules.attn.Qwen4ExpMetadataBuilder
    EntryField = qwen_modules.layout.EntryField
    builder = object.__new__(Qwen4ExpMetadataBuilder)
    builder.num_spec = 1
    builder.replayssm = False
    builder.ngram_context_len = 2
    builder.eos_token_id = 7
    builder._ssm_storage = "kv"
    builder._qsa_fields = lambda: [
        EntryField(name, 2, (4, 2, 8), torch.bfloat16) for name in ("k", "v")
    ]
    builder.num_state_layers = lambda: 2
    builder._state_shape_for_runner = lambda: ((3, 4), (2, 2))
    builder._state_dtypes = lambda: (torch.bfloat16, torch.float32)
    builder._replayssm_bytes_per_slot = lambda: 0
    builder.model_runner = SimpleNamespace(
        config=SimpleNamespace(
            torch_dtype=torch.bfloat16,
            pipeline_parallel_size=1,
            enable_rapidserve=False,
            kv_cache_dtype="bf16",
            index_cache_dtype=None,
            kv_cache_block_size=64,
            enable_dp_attention=False,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_tbo=False,
            enable_tbo_decode=False,
            enable_prefix_caching=True,
            state_checkpoint_interval_tokens=8192,
            speculative_config=SimpleNamespace(method="mtp"),
            kv_transfer_config={
                "kv_connector": "lmcache_offload",
                "kv_role": "offload",
            },
            hf_config=SimpleNamespace(
                model_type="qwen4_exp_text",
                num_attention_heads=2,
                ple_layer_ids=[2],
                linear_conv_kernel_dim=4,
                ngram_size=3,
                ple_conv_kernel_size=4,
                hidden_size=8,
                hc_count=2,
                indexer_compress_ratio=4,
            ),
        )
    )
    return builder, Qwen4ExpMetadataBuilder


@pytest.mark.parametrize("num_spec", [0, 1, 3])
@pytest.mark.parametrize("midstep", [True, False])
@pytest.mark.parametrize("ple", [True, False])
@pytest.mark.parametrize("pages", [True, False])
def test_ple_widens_the_midstep_offset_on_the_page_and_the_fork_path(
    monkeypatch, one_tp_rank, qwen_modules, pages, ple, midstep, num_spec
):
    """Under `ATOM_GDN_STATE_MIDSTEP=1` a PLE build stays midstep-readable on
    both paths, PAGE images (an offload tier) and forked slots (none, the
    default): the PLE layer writes the windows of every checkpoint its GDN
    layers write, out of the forward's own tokens. So a position needs the
    dilated convolution's `(4 - 1) * 3 = 9` tokens before it, where the GDN
    conv window alone needs `4 - 1 = 3`."""
    monkeypatch.setenv("ATOM_GDN_STATE_MIDSTEP", "1" if midstep else "0")
    builder, cls = _builder(qwen_modules)
    builder.num_spec = num_spec
    config = builder.model_runner.config
    if not pages:
        config.kv_transfer_config = None
    if not ple:
        config.hf_config.ple_layer_ids = []
    transfer = cls.state_transfer(builder)
    assert transfer.copies == pages
    assert transfer.readable_midstep == midstep
    assert (transfer.midstep_grid, transfer.midstep_min_offset) == (
        ((64, 9) if ple else (64, 3)) if midstep else (0, 0)
    )
    if pages:
        assert (":ple_conv=" in transfer.paged_layout_id) == ple


@pytest.mark.parametrize("ple", [True, False])
def test_the_runner_asserts_the_offset_the_scheduler_reserved_with(
    one_tp_rank, qwen_modules, ple
):
    """`_midstep_targets` checks each reservation against the same offset the
    transfer handed the scheduler: a target 8 tokens into its forward has a
    whole GDN conv window behind it but not a whole PLE one."""
    builder, cls = _builder(qwen_modules)
    if not ple:
        builder.model_runner.config.hf_config.ple_layer_ids = []
    builder.model_runner.mamba_k_cache = torch.zeros(2, 8, 3, 4)

    def batch(scheduled):
        return SimpleNamespace(
            state_rows=[0],
            num_cached_tokens=[0],
            num_scheduled_tokens=[scheduled],
            state_slots_committed=[1],
            state_save_all=[[(5, scheduled)]],
        )

    if ple:
        with pytest.raises(RuntimeError, match="min offset 9"):
            cls._midstep_targets(builder, batch(8), 64)
    else:
        assert cls._midstep_targets(builder, batch(8), 64) == [(0, 5, 8, 1, 1)]
    assert cls._midstep_targets(builder, batch(9), 64) == [(0, 5, 9, 1, 1)]


def test_a_prefill_step_hands_its_checkpoints_to_the_ple_layer(qwen_modules):
    builder, cls = _builder(qwen_modules)
    targets = {"rows": torch.tensor([0]), "slots": torch.tensor([5])}
    ple = SimpleNamespace(checkpoint_targets=None)
    metadata = SimpleNamespace(
        gdn_metadata=SimpleNamespace(ssm_checkpoints=targets), ple_metadata=ple
    )
    cls._attach_ple_checkpoints(builder, metadata)
    assert ple.checkpoint_targets is targets

    # A step that reaches no checkpoint leaves the PLE layer nothing to write.
    ple.checkpoint_targets = None
    metadata.gdn_metadata.ssm_checkpoints = None
    cls._attach_ple_checkpoints(builder, metadata)
    assert ple.checkpoint_targets is None

    # Checkpoints with no PLE metadata to carry them would be published
    # without their PLE windows: refuse rather than publish them.
    metadata.gdn_metadata.ssm_checkpoints = targets
    metadata.ple_metadata = None
    with pytest.raises(RuntimeError, match="without PLE metadata"):
        cls._attach_ple_checkpoints(builder, metadata)

    # A build without PLE has no windows to write.
    builder, cls = _builder(qwen_modules)
    builder.model_runner.config.hf_config.ple_layer_ids = []
    cls._attach_ple_checkpoints(builder, metadata)


@pytest.mark.parametrize("checkpoints", [False, True])
def test_native_finish_prefill_attaches_ple_checkpoints(
    monkeypatch, qwen_modules, checkpoints
):
    """Exercise the native builder's handoff, not only its shared helper."""
    builder, cls = _builder(qwen_modules)
    monkeypatch.setattr(cls.__mro__[1], "finish_prefill", lambda *args: None)
    monkeypatch.setattr(cls, "_flydsl_prefill_enabled", False)
    qsa = object()
    ple = qwen_modules.attn.Qwen4ExpPLEMetadata(
        query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
        ngram_state=torch.zeros((6, 2), dtype=torch.int64),
        state_indices_in=torch.tensor([1], dtype=torch.int32),
        state_indices_out=torch.tensor([1], dtype=torch.int32),
        has_initial_state=torch.tensor([True]),
        conv_state=torch.zeros((6, 2, 9)),
    )
    monkeypatch.setattr(builder, "_finish_qsa", lambda *args: qsa)
    monkeypatch.setattr(builder, "_finish_ple", lambda *args: ple)
    targets = {"rows": torch.tensor([0]), "slots": torch.tensor([5])}
    metadata = SimpleNamespace(
        gdn_metadata=SimpleNamespace(ssm_checkpoints=targets if checkpoints else None)
    )
    batch = SimpleNamespace(
        block_tables=[[0]],
        total_seqs_num_prefill=1,
        total_tokens_num_prefill=8,
        num_scheduled_tokens=[8],
    )

    builder.finish_prefill(batch, metadata, running_bs=1, running_tokens=8)

    assert metadata.qsa_metadata is qsa
    assert metadata.ple_metadata is ple
    assert ple.checkpoint_targets is metadata.gdn_metadata.ssm_checkpoints


@pytest.mark.parametrize("checkpoints", [True, False])
def test_the_ple_layer_writes_the_windows_of_the_step_checkpoints(
    monkeypatch, qwen_modules, checkpoints
):
    """`forward_with_state` writes both windows for exactly the targets the
    metadata carries, from the step's token ids and convolution input."""
    ple_layer = qwen_modules.ple

    writes = []
    monkeypatch.setattr(ple_layer, "advance_ngram_state", lambda *a, **k: None)
    monkeypatch.setattr(
        ple_layer,
        "write_ple_checkpoint_windows",
        lambda *args, **kwargs: writes.append((args, kwargs)),
    )
    layer = object.__new__(ple_layer.Qwen4ExpPLELayer)
    torch.nn.Module.__init__(layer)
    layer.conv_state_len = 9
    layer.ple_embedding = SimpleNamespace(eos_token_id=7, ngram_size=3)
    layer.norm_conv = None
    layer.gated_memory = lambda hidden, ids, starts, context: hidden.unsqueeze(1)
    layer._apply_norm = lambda norm, value: value
    layer._short_conv = lambda normalized, *args: torch.zeros_like(normalized)

    hidden = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    ids = torch.arange(3)
    targets = {
        "rows": torch.tensor([0]),
        "slots": torch.tensor([5]),
        "offs": torch.tensor([3]),
    }
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 3]),
        ngram_state="ngram",
        conv_state="conv",
        state_indices_in=None,
        state_indices_out=None,
        has_initial_state=None,
        num_accepted_tokens=None,
        checkpoint_targets=targets if checkpoints else None,
    )
    layer.forward_with_state(hidden, ids, metadata)
    if not checkpoints:
        assert writes == []
        return
    ((args, kwargs),) = writes
    assert torch.equal(args[0], ids)
    assert torch.equal(args[1], hidden)
    assert args[2:5] == ("ngram", "conv", metadata.query_start_loc)
    assert args[5:] == (targets["rows"], targets["slots"], targets["offs"])
    assert kwargs == {"history_width": 2, "conv_state_len": 9}

    # A speculative step never reserves checkpoints; one that claims to raises.
    metadata.num_accepted_tokens = torch.ones(1)
    with pytest.raises(RuntimeError, match="speculative step"):
        layer.forward_with_state(hidden, ids, metadata)


@pytest.mark.parametrize("checkpoints", [False, True])
@pytest.mark.parametrize("has_ple", [False, True])
@pytest.mark.parametrize("ple_metadata", [False, True])
def test_rtp_bind_hands_checkpoints_to_ple_or_rejects_missing_windows(
    monkeypatch, qwen_modules, checkpoints, has_ple, ple_metadata
):
    """Execute RTP's actual bind method without importing its optional runtime.

    The CPU stand-ins cover unrelated QSA/cache operations. The source method
    and shared handoff are real: deleting RTP's attach call breaks this test.
    """
    import ast
    from contextlib import contextmanager
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1]
        / "atom/plugin/rtpllm/utils/qwen4_exp_context.py"
    )
    module = ast.parse(source.read_text())
    context = next(
        node
        for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == "RTPQwen4ExpContext"
    )
    bind = next(
        node
        for node in context.body
        if isinstance(node, ast.FunctionDef) and node.name == "bind"
    )
    context.bases = [ast.Name(id="BaseContext", ctx=ast.Load())]
    context.body = [bind]
    isolated = ast.parse("from __future__ import annotations")
    isolated.body.append(context)
    ast.fix_missing_locations(isolated)

    class BaseContext:
        @classmethod
        @contextmanager
        def bind(cls, **kwargs):
            yield

    class QSA:
        indexer = SimpleNamespace(compress_ratio=4)

    targets = {"rows": torch.tensor([0]), "slots": torch.tensor([5])}
    gdn = SimpleNamespace(num_prefills=1, ssm_checkpoints=None)
    ple = SimpleNamespace(checkpoint_targets=None) if ple_metadata else None
    metadata = SimpleNamespace(
        gdn_metadata=gdn,
        plugin_metadata=SimpleNamespace(rtp_cu_seqlens_q=torch.tensor([0, 1])),
        context_lens=torch.tensor([1]),
        max_seqlen_k=1,
    )
    namespace = {
        "BaseContext": BaseContext,
        "contextmanager": contextmanager,
        "torch": torch,
        "get_forward_context": lambda: SimpleNamespace(
            attn_metadata=metadata, kv_cache_data=None
        ),
        "Qwen4ExpAttention": QSA,
        "Qwen4ExpQSAMetadata": qwen_modules.attn.Qwen4ExpQSAMetadata,
        "qsa_compressed_slots": lambda slots, logical, ratio, compressed: compressed.fill_(
            -1
        ),
        "attach_ple_checkpoints": qwen_modules.attn.attach_ple_checkpoints,
    }
    # This executes trusted repository code, isolated from the optional RTP runtime.
    exec(compile(isolated, str(source), "exec"), namespace)  # noqa: S102
    cls = namespace["RTPQwen4ExpContext"]
    cls._prefill_state_checkpoints = lambda *args: targets if checkpoints else None
    cls._configure_gdn_backends = lambda *args: None
    cls._bind_qsa_caches = lambda *args: None
    cls._resolve_qsa_block_table = lambda *args: torch.tensor([[0]])
    cls._build_slot_mapping = lambda **kwargs: torch.tensor([0])
    cls._build_batch_id_per_q_token = lambda **kwargs: torch.tensor([0])
    cls._ple_metadata = lambda *args: ple
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    runtime = SimpleNamespace(
        _rtp_model_config=SimpleNamespace(atom_qwen4_exp_prefix_cache_enabled=True),
        kv_cache=SimpleNamespace(
            get_seq_size_per_block=lambda tag: 64,
            get_kernel_seq_size_per_block=lambda tag: 64,
        ),
    )
    ple_lookups = []

    class Layer:
        @property
        def ple(self):
            ple_lookups.append(True)
            return object() if has_ple else None

    model = SimpleNamespace(
        config=SimpleNamespace(linear_conv_kernel_dim=4),
        model=SimpleNamespace(layers=[Layer()]),
    )
    inputs = SimpleNamespace(
        attention_inputs=None, attention_inputs_by_tag={"full": object()}
    )
    bound = cls.bind(
        model=model,
        runtime=runtime,
        inputs=inputs,
        positions=torch.tensor([0]),
        layer_maps=({}, {0: QSA()}),
    )
    if checkpoints and has_ple and not ple_metadata:
        with pytest.raises(RuntimeError, match="without PLE metadata"), bound:
            pytest.fail("RTP published checkpoints without their required PLE windows")
    else:
        with bound:
            if ple is not None:
                assert ple.checkpoint_targets is (
                    targets if checkpoints and has_ple else None
                )
    assert gdn.ssm_checkpoints is (targets if checkpoints else None)
    # A step without checkpoints must not repeat the model-wide PLE scan.
    assert len(ple_lookups) == int(checkpoints)
