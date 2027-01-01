# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors
"""The shared DSpark draft base, `atom/models/dspark_draft.py`, on CPU.

- `AllocationCap`, the allocation staging the paged block drafts share
  (Kimi-K3 DSpark GQA, MiniMax-M3.1 DSpark)
- MiniMax-M3.1 DSpark's block-row tables, with one or several KV heads a
  rank, and the KV heads a rank holds at each TP
- `DSparkDraftModel`'s default target sharing, block sampling, block
  backbone and context-KV fan-out, and the draft layers' slot hand-off
- `draft_rope_kwargs`, the drafts' shared rope arguments, and the Kimi-K3 MLA
  draft's

Kept apart from `tests/gpu/test_dspark.py`, which needs aiter, so these run on
the CPU-only CI job; the drafts that import aiter at load are checked against
the same base in tests/gpu/test_dspark_draft.py.
"""

import types

import pytest
from aiter_stub import atom_without_aiter


@pytest.fixture
def host_staging(monkeypatch):
    """`AllocationCap`'s pinned staging and CUDA event, on a host without a
    GPU: unpinned buffers and an event that has nothing to wait for."""
    import torch

    zeros = torch.zeros

    def unpinned(*args, pin_memory=False, **kwargs):
        return zeros(*args, **kwargs)

    class _Event:
        def synchronize(self):
            pass

        def record(self):
            pass

    monkeypatch.setattr(torch, "zeros", unpinned)
    monkeypatch.setattr(torch.cuda, "Event", _Event)


@pytest.mark.parametrize("unit", [128, 128 * 8])
def test_allocation_cap_masks_writes_past_each_rows_allocation(host_staging, unit):
    """Rows past `scheduled_bs` and rows holding no page read one page; slots
    at or past the allocation (in tokens, `unit` per page) are dropped."""
    import torch

    from atom.models.dspark_draft import AllocationCap

    cap = AllocationCap(4, "cpu")
    # Row 0 holds one page and its block crosses into a second; row 1 holds
    # two and stays inside; row 2 is a pad row.
    pos = torch.tensor([[unit - 2, unit - 1, unit], [5, 6, 7], [1, 2, 3]])
    slots = torch.tensor([[10, 11, 12], [20, 21, 22], [-1, -1, -1]])
    alloc = cap.apply([1, 2, 9], 2, pos, slots, unit)
    assert alloc.tolist() == [unit, 2 * unit, unit]
    assert slots.tolist() == [[10, 11, -1], [20, 21, 22], [-1, -1, -1]]
    # The staging is reused: a later, smaller step sees its own pages.
    slots = torch.tensor([[30, 31, 32]])
    alloc = cap.apply([0], 1, pos[:1], slots, unit)
    assert alloc.tolist() == [unit]
    assert slots.tolist() == [[30, 31, -1]]


@pytest.mark.parametrize("heads", [1, 2, 4])
def test_minimax_m31_dspark_caps_the_rows_but_not_ctx_lens(host_staging, heads):
    """MiniMax-M3.1's block rows read at most the allocation; the proposer's
    `ctx_lens` (`attn_metadata.context_lens`) is left as it built it. A rank
    holding `heads` KV heads gets a row per (block position, KV head),
    position-major, whose page-16 ids are `phys16 * heads + head`."""
    import torch
    from aiter_stub import atom_without_aiter

    T = 3
    pos = torch.tensor([[126, 127, 128], [5, 6, 7], [1, 2, 3]])
    slots = torch.tensor([[10, 11, 12], [20, 21, 22], [-1, -1, -1]])
    ctx = torch.tensor([129, 8, 1 + T], dtype=torch.int32)
    md = types.SimpleNamespace()
    block_tables = torch.tensor([[3, 0], [4, 5], [0, 0]], dtype=torch.int32)
    with atom_without_aiter() as load:
        MiniMaxM3DSpark = load("atom.models.minimax_m3.dspark").MiniMaxM3DSpark
        draft = MiniMaxM3DSpark.__new__(MiniMaxM3DSpark)
        draft.max_num_seqs, draft._bt16 = 4, None
        draft.sliding_window = 0
        draft.kv_heads_per_rank = heads
        draft.prepare_paged_block(md, block_tables, pos, slots, ctx, [1, 2], 2, 128)
    assert slots.tolist() == [[10, 11, -1], [20, 21, 22], [-1, -1, -1]]
    assert ctx.tolist() == [129, 8, 1 + T]
    # Each request's page-128 ids as page-16 ids, one table per block position.
    phys16 = [
        [page * 8 + sub for page in pages for sub in range(8)]
        for pages in block_tables.tolist()
        for _ in range(T)
    ]
    lens = [128] * T + [8] * T + [1 + T] * T
    assert md.dspark_bt16_rows.tolist() == [
        [p * heads + h for p in row] for row in phys16 for h in range(heads)
    ]
    assert md.dspark_ctx_rows.tolist() == [n for n in lens for _ in range(heads)]


@pytest.mark.parametrize("tp, kv_heads", [(1, 4), (2, 2), (4, 1), (8, 1)])
def test_minimax_m31_dspark_kv_heads_a_rank(monkeypatch, tp, kv_heads):
    """The M3.1 draft's 64 / 4 heads at TP1 build all 4 KV heads a rank, TP2 two,
    TP4 and TP8 one (the block tables for each: above)."""
    import torch
    from aiter_stub import atom_without_aiter

    config = types.SimpleNamespace(
        num_attention_heads=64,
        num_key_value_heads=4,
        head_dim=128,
        hidden_size=6144,
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
        rope_theta=5e6,
    )
    with atom_without_aiter() as load:
        m3_dspark = load("atom.models.minimax_m3.dspark")
        monkeypatch.setattr(
            m3_dspark, "get_tensor_model_parallel_world_size", lambda: tp
        )
        for name in ("QKVParallelLinear", "RowParallelLinear", "GemmaRMSNorm"):
            monkeypatch.setattr(m3_dspark, name, lambda *a, **k: torch.nn.Identity())
        monkeypatch.setattr(m3_dspark, "get_rope", lambda *a, **k: torch.nn.Identity())
        attn = m3_dspark.M3DSparkAttention(
            types.SimpleNamespace(kv_cache_dtype="fp8"), config, None, layer_num=60
        )
    assert attn.num_kv_heads == kv_heads


@pytest.mark.parametrize("heads", [2, 4])
@pytest.mark.parametrize("window", [0, 64])
def test_minimax_m31_dspark_rows_per_kv_head(host_staging, window, heads):
    """A rank holding H KV heads (2 at -tp 2, 4 at attention TP1) gets one
    table row per (block row, KV head): the one-head row's pages KV-head
    encoded (page * H + head), its length repeated -- what
    `sparse_pa_per_row` reads over its collapsed cache view."""
    import torch
    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load:
        m3_dspark = load("atom.models.minimax_m3.dspark")

    def run(heads):
        draft = m3_dspark.MiniMaxM3DSpark.__new__(m3_dspark.MiniMaxM3DSpark)
        draft.max_num_seqs, draft._bt16 = 4, None
        draft.sliding_window = window
        draft.kv_heads_per_rank = heads
        pos = torch.tensor([[126, 127, 128], [5, 6, 7], [1, 2, 3]])
        slots = torch.tensor([[10, 11, 12], [20, 21, 22], [-1, -1, -1]])
        ctx = torch.tensor([129, 8, 4], dtype=torch.int32)
        block_tables = torch.tensor([[3, 0], [4, 5], [0, 0]], dtype=torch.int32)
        md = types.SimpleNamespace()
        draft.prepare_paged_block(md, block_tables, pos, slots, ctx, [1, 2], 2, 128)
        return md.dspark_bt16_rows.clone(), md.dspark_ctx_rows.clone()

    tables, lens = run(1)
    kv_tables, kv_lens = run(heads)
    rows, P = tables.shape
    H = heads
    assert kv_tables.shape == (rows * H, P) and kv_lens.shape == (rows * H,)
    head_ids = torch.arange(H, dtype=torch.int32).view(1, H, 1)
    assert torch.equal(kv_tables.view(rows, H, P), tables.unsqueeze(1) * H + head_ids)
    assert kv_lens.tolist() == [n for n in lens.tolist() for _ in range(H)]


# ---- the base draft's defaults --------------------------------------------


def _stub_draft(vocab_size=None):
    """A bare `DSparkDraftModel`, to run its default methods on."""
    from atom.models.dspark_draft import DSparkDraftModel

    draft = type("StubDraft", (DSparkDraftModel,), {})()
    draft.vocab_size = vocab_size
    draft.embed_tokens = None
    draft.lm_head = None
    return draft


def _target_base(vocab):
    import torch

    model = types.SimpleNamespace(embed_tokens=torch.nn.Embedding(vocab, 4))
    return types.SimpleNamespace(model=model, lm_head=torch.nn.Embedding(vocab, 4))


def test_default_share_with_target_binds_the_targets_embedding_and_head():
    draft = _stub_draft(163840)
    target = _target_base(163840)
    draft.share_with_target(target, set())
    assert draft.embed_tokens is target.model.embed_tokens
    assert draft.lm_head is target.lm_head


def test_default_share_with_target_refuses_a_vocab_mismatch():
    draft = _stub_draft(163840)
    with pytest.raises(ValueError, match="StubDraft draft vocab 163840"):
        draft.share_with_target(_target_base(200064), set())
    assert draft.embed_tokens is None and draft.lm_head is None


def test_default_share_with_target_reads_the_vocab_off_the_head_under_pp():
    """Under PP the drafter's stage holds a PPMissingLayer for the target's
    embedding; the vocab check reads the head the draft scores with."""
    from atom.models.utils import PPMissingLayer

    draft = _stub_draft(163840)
    target = _target_base(163840)
    target.model.embed_tokens = PPMissingLayer()
    draft.share_with_target(target, set())
    assert draft.embed_tokens is target.model.embed_tokens
    assert draft.lm_head is target.lm_head
    with pytest.raises(ValueError, match="target vocab 200064"):
        _stub_draft(163840).share_with_target(_target_base(200064), set())


def test_default_sample_block_passes_the_drafts_sampling_unless_greedy():
    """The block goes through the head's `sample_block` with the model's
    `draft_sampling` (None keeps it greedy), or with none when `greedy`."""
    import torch

    seen = []

    class _Head:
        def sample_block(self, base_logits, anchor_ids, sampling):
            seen.append(sampling)
            return anchor_ids

    draft = _stub_draft()
    draft.markov_head = _Head()
    logits, ids = torch.zeros(2, 3, 5), torch.tensor([10, 20])
    draft._sample_block(logits, ids)
    draft.draft_sampling = sampling = object()
    draft._sample_block(logits, ids)
    draft._sample_block(logits, ids, greedy=True)
    assert seen == [None, sampling, None]


def test_default_forward_spec_is_the_backbone_then_the_head():
    """The whole block is the captured backbone with the head as its
    epilogue, and the default head scores with the LM head and samples."""
    import torch

    draft = _stub_draft()
    draft.block_backbone = lambda ids, pos, t: torch.ones(ids.shape[0] * t, 4)
    draft.lm_head = lambda out: out.sum(-1, keepdim=True).expand(-1, 5)
    draft._sample_block = lambda logits, ids, greedy: (logits.shape, ids.tolist())
    ids, confidence = draft.forward_spec(torch.tensor([7, 8]), None, 3)
    assert ids == (torch.Size([2, 3, 5]), [7, 8])
    assert confidence is None


def test_the_draft_fans_its_slots_out_to_every_context_layer(monkeypatch):
    """`DSparkDraftModel.write_context_kv` passes the slots to each layer."""
    import torch

    import atom.utils.forward_context as fc
    from atom.models.dspark_draft import DSparkDraftModel

    calls = []

    class _Layer:
        def write_context_kv(self, ctx_hidden, positions, slot_mapping):
            calls.append(slot_mapping)

    layers = [_Layer(), _Layer()]

    class _Draft(DSparkDraftModel):
        def project_context(self, taps):
            return self.concat_taps(taps)

        @property
        def context_layers(self):
            return layers

    monkeypatch.setattr(
        fc,
        "get_forward_context",
        lambda: types.SimpleNamespace(
            context=types.SimpleNamespace(is_dummy_run=False)
        ),
    )
    slots = torch.arange(4)
    DSparkDraftModel.write_context_kv(_Draft(), [torch.zeros(4, 2)], None, slots)
    assert len(calls) == 2 and all(c is slots for c in calls)


def check_the_layer_writes_at_the_slots_it_is_handed(layer_cls):
    """No read of the target's `slot_mapping` on the way down: the slots come
    from `compute_draft_kv` alone."""
    import torch

    seen = {}
    stub = types.SimpleNamespace(
        self_attn=types.SimpleNamespace(
            write_context_kv=lambda h, p, s: seen.update(slots=s)
        )
    )
    slots = torch.arange(4)
    layer_cls.write_context_kv(stub, torch.zeros(4, 8), torch.arange(4), slots)
    assert seen["slots"] is slots


@pytest.mark.parametrize(
    "module, layer",
    [("atom.models.dspark_draft", "DSparkGQADecoderLayer")],
)
def test_the_draft_layer_writes_at_the_slots_it_is_handed(module, layer):
    """The shared GQA layer; Kimi-K3 DSpark's is tests/gpu/test_dspark_draft.py's."""
    import importlib

    check_the_layer_writes_at_the_slots_it_is_handed(
        getattr(importlib.import_module(module), layer)
    )


# ---- the default block backbone ---------------------------------------------


def _old_k3_mla_and_m3_block_backbone(self, input_ids, positions, num_draft):
    """`KimiK3DSpark.block_backbone` and `MiniMaxM3DSpark.block_backbone` as
    they were before the base took them over (the two bodies were the same)."""
    bs = input_ids.shape[0]
    draft_ids = input_ids.new_full((bs, num_draft), self.noise_token_id)
    draft_ids[:, 0] = input_ids
    hidden = self.embed_tokens(draft_ids.view(-1))
    residual = None
    for layer in self.layers:
        hidden, residual = layer(positions, hidden, residual)
    hidden, _ = self.final_norm(hidden, residual)
    return hidden


def _old_gqa_block_backbone(self, input_ids, positions, num_draft):
    """`KimiK3DSparkGQA.block_backbone` as it was, its final norm under the
    name it now loads into."""
    bs = input_ids.shape[0]
    draft_ids = input_ids.new_full((bs, num_draft), self.noise_token_id)
    draft_ids[:, 0] = input_ids
    hidden = self.embed_tokens(draft_ids.view(-1))
    positions = positions.clamp(max=self._rope_max_row)
    residual = None
    for layer in self.layers:
        hidden, residual = layer(positions, hidden, residual)
    hidden, _ = self.final_norm(hidden, residual)
    return hidden


def _backbone_stub(rope_positions, ops, hidden=8, vocab=13, n_layers=3):
    """A `DSparkDraftModel` on small random modules that log every call, in
    order, with copies of what each was handed."""
    import torch

    from atom.models.dspark_draft import DSparkDraftModel

    def snap(t):
        return None if t is None else t.clone()

    class _Embed(torch.nn.Embedding):
        def forward(self, ids):
            ops.append(("embed", snap(ids)))
            return super().forward(ids)

    class _Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(hidden, hidden)

        def forward(self, positions, hidden_states, residual):
            ops.append(("layer", snap(positions), snap(hidden_states), snap(residual)))
            residual = hidden_states if residual is None else hidden_states + residual
            rope = positions[:, None].float().cos()
            return self.proj(residual) * rope, residual

    class _Norm(torch.nn.Module):
        def forward(self, hidden_states, residual):
            ops.append(("final_norm", snap(hidden_states), snap(residual)))
            x = hidden_states + residual
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6), x

    attrs = {} if rope_positions is None else {"rope_positions": rope_positions}
    draft = type("StubDraft", (DSparkDraftModel,), attrs)()
    draft.noise_token_id = vocab - 1
    draft._rope_max_row = 29
    draft.embed_tokens = _Embed(vocab, hidden)
    draft.layers = torch.nn.ModuleList(_Layer() for _ in range(n_layers))
    draft.final_norm = _Norm()
    return draft


def _clamp_at_the_rope_row(self, positions):
    return positions.clamp(max=self._rope_max_row)


def check_the_default_block_backbone(rope_positions, old_body):
    """Op for op and bit for bit: the same calls on the same inputs in the same
    order, and the same output, as the per-draft body it replaces. The draft
    is `_backbone_stub` with `rope_positions` as its hook (None: no hook)."""
    import torch

    torch.manual_seed(0)
    ops = []
    draft = _backbone_stub(rope_positions, ops)
    bs, T = 3, 4
    input_ids = torch.randint(0, 12, (bs,))
    positions = torch.randint(0, 40, (bs * T,))
    given = positions.clone()

    with torch.no_grad():
        out = draft.block_backbone(input_ids, positions, T)
        new_ops, ops[:] = list(ops), []
        expected = old_body(draft, input_ids, positions, T)

    assert torch.equal(out, expected)
    assert [op[0] for op in new_ops] == [op[0] for op in ops]
    for new, old in zip(new_ops, ops):
        for a, b in zip(new[1:], old[1:]):
            assert (a is None and b is None) or torch.equal(a, b), new[0]
    assert torch.equal(positions, given)


@pytest.mark.parametrize(
    "hook, old_body",
    [
        pytest.param(
            lambda: None, _old_k3_mla_and_m3_block_backbone, id="k3_mla_and_m3"
        ),
        pytest.param(
            lambda: _clamp_at_the_rope_row, _old_gqa_block_backbone, id="clamp_hook"
        ),
    ],
)
def test_the_default_block_backbone_is_each_drafts_old_body(hook, old_body):
    """The default backbone against each draft's old body; Kimi-K3 DSpark
    GQA's own rope hook is tests/gpu/test_dspark_draft.py's."""
    check_the_default_block_backbone(hook(), old_body)


def test_init_block_fields_reads_the_shared_fields_off_the_config():
    """The tapped layers are a tuple whatever the config holds, and the Markov
    head spans the vocabulary at the configured rank."""
    draft = _stub_draft()
    config = types.SimpleNamespace(
        dspark_noise_token_id=163824,
        dspark_target_layer_ids=[7, 23, 51],
        dspark_markov_rank=4,
        vocab_size=16,
    )
    draft.init_block_fields(config)
    assert draft.noise_token_id == 163824
    assert draft.target_layer_ids == (7, 23, 51)
    head = draft.markov_head
    assert (head.vocab_size, head.rank) == (16, 4)
    assert tuple(head.markov_w1.weight.shape) == (16, 4)


# ---- the shared rope parser -------------------------------------------------


def _rope_cfg(**overrides):
    """The rope fields of the RadixArk Kimi-K3 DSpark GQA checkpoint's config."""
    cfg = types.SimpleNamespace(
        max_position_embeddings=1048576,
        rope_parameters={
            "rope_type": "yarn",
            "factor": 16.0,
            "original_max_position_embeddings": 65536,
            "rope_theta": 10000.0,
        },
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def test_draft_rope_kwargs_leave_the_config_untouched():
    """The YaRN dict is a copy: a caller's rope type never reaches the
    config. Without YaRN fields the rope is plain."""
    from atom.models.dspark_draft import draft_rope_kwargs

    cfg = _rope_cfg()
    kw = draft_rope_kwargs(cfg, rope_type="deepseek_yarn", is_neox_style=True)
    assert kw["base"] == 10000.0
    assert kw["rope_scaling"]["rope_type"] == "deepseek_yarn"
    assert cfg.rope_parameters["rope_type"] == "yarn"

    plain = _rope_cfg(rope_parameters={"rope_theta": 10000.0})
    assert draft_rope_kwargs(plain, is_neox_style=True)["rope_scaling"] is None


def _inferact_rope_cfg(**overrides):
    """The rope fields of the Inferact MLA K3-DSpark checkpoint's config.json."""
    cfg = types.SimpleNamespace(
        max_position_embeddings=1048576,
        rope_theta=50000.0,
        rope_parameters={
            "rope_type": "yarn",
            "factor": 32.0,
            "original_max_position_embeddings": 32768,
            "rope_theta": 50000.0,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def test_k3_dspark_mla_rope_kwargs_are_unchanged():
    """The MLA draft's `get_rope` arguments, key order included (it is part of
    aiter's rope cache key): DeepSeek YaRN, interleaved, the draft's own theta.
    """
    from atom.models.dspark_draft import draft_rope_kwargs
    from atom.models.utils import is_neox_rope_style

    def kwargs_fn(cfg):
        # What `K3DSparkMLAAttention` passes.
        neox = is_neox_rope_style(cfg, "rope_interleave", default_is_neox=False)
        return draft_rope_kwargs(cfg, rope_type="deepseek_yarn", is_neox_style=neox)

    kw = kwargs_fn(_inferact_rope_cfg())
    assert kw == {
        "max_position": 1048576,
        "base": 50000.0,
        "rope_scaling": {
            "rope_type": "deepseek_yarn",
            "factor": 32.0,
            "original_max_position_embeddings": 32768,
            "rope_theta": 50000.0,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
        "is_neox_style": False,
    }
    assert list(kw["rope_scaling"]) == [
        "rope_type",
        "factor",
        "original_max_position_embeddings",
        "rope_theta",
        "beta_fast",
        "beta_slow",
        "mscale",
        "mscale_all_dim",
    ]

    # `rope_interleave=true` is the same interleaved rope (K3.1 sets it); only
    # an explicit false selects neox. A factor alone is YaRN and a missing
    # original length falls back to the max position.
    cfg = _inferact_rope_cfg(
        rope_interleave=True,
        rope_parameters={"factor": 4.0, "rope_theta": 20000.0},
    )
    kw = kwargs_fn(cfg)
    assert kw["is_neox_style"] is False
    assert kwargs_fn(_inferact_rope_cfg(rope_interleave=False))["is_neox_style"]
    assert kwargs_fn(_inferact_rope_cfg(rope_interleave=None))["is_neox_style"] is False
    assert kw["base"] == 20000.0
    assert kw["rope_scaling"] == {
        "factor": 4.0,
        "rope_theta": 20000.0,
        "rope_type": "deepseek_yarn",
        "original_max_position_embeddings": 1048576,
    }

    # No rope_parameters: the top-level theta, plain rope.
    kw = kwargs_fn(_inferact_rope_cfg(rope_parameters=None))
    assert kw["base"] == 50000.0
    assert kw["rope_scaling"] is None


def test_a_cache_binding_is_bound_once_a_pool_is():
    """Warmup runs before the pool is allocated, with the empty init tensor."""
    import torch

    from atom.models.dspark_draft import KVCacheBinding

    kv = KVCacheBinding(0)
    assert not kv.bound
    kv.k_cache = torch.zeros(2, 4)
    assert kv.bound


def _spec_of(cfg):
    from atom.config import QuantizationConfig

    spec = QuantizationConfig(cfg).global_spec
    return spec.quant_type, spec.quant_dtype


def test_a_draft_ignores_the_targets_quantization():
    """The draft atom config is a copy of the target's; its quant config, and
    the online re-quantization it carries, must not reach the draft. Only the
    draft's own `quantization_config` counts, and only a pair it accepts."""
    # A quant config reads AITER's `QuantType`.
    with atom_without_aiter() as load:
        draft_quant_config = load("atom.models.dspark_draft").draft_quant_config

        bf16 = types.SimpleNamespace(quantization_config=None)
        qc = draft_quant_config(bf16, draft="test")
        assert qc.quant_method == "" and qc.online_quant is False

        fp8 = types.SimpleNamespace(quantization_config={"quant_method": "fp8"})
        with pytest.raises(ValueError, match="test draft does not support"):
            draft_quant_config(fp8, draft="test")
        accepted = draft_quant_config(fp8, draft="test", accepted={_spec_of(fp8)})
        assert accepted.quant_method == "fp8"


@pytest.mark.parametrize("custom", [True, False])
def test_context_fc_out_gathers_each_ranks_columns(custom):
    """With ``fc``'s output columns split over TP (`build_context_fc`),
    `context_fc_out` gathers every rank's along the last dim -- the whole
    projection -- through aiter's custom all-gather only where it takes the
    size (``should_custom_ag``)."""
    import torch
    from torch import nn

    from atom.models.dspark_draft import DSparkDraftModel

    torch.manual_seed(0)
    tp, rank, rows, hidden = 4, 1, 3, 16
    taps = [torch.randn(rows, hidden) for _ in "ab"]
    full = nn.Linear(2 * hidden, hidden, bias=False)
    shards = full.weight.detach().chunk(tp, dim=0)
    calls = []

    class _Group:
        device_communicator = types.SimpleNamespace(
            ca_comm=types.SimpleNamespace(should_custom_ag=lambda out: custom)
        )

        def all_gather(self, out, use_custom, dim):
            calls.append((use_custom, dim))
            x = torch.cat(taps, dim=-1)
            parts = [x @ w.t() for w in shards]
            assert torch.equal(out, parts[rank])
            return torch.cat(parts, dim=dim)

    draft = DSparkDraftModel()
    draft.fc = nn.Linear(2 * hidden, hidden // tp, bias=False)
    draft.fc.weight.data = shards[rank].clone()
    draft._fc_group, draft._fc_custom_ag = _Group(), True
    torch.testing.assert_close(draft.context_fc_out(taps), full(torch.cat(taps, -1)))
    assert calls == [(custom, -1)]
    # the env opt-out keeps NCCL whatever the size
    draft._fc_custom_ag = False
    draft.context_fc_out(taps)
    assert calls[-1] == (False, -1)
    # a replicated fc (the class default) gathers nothing
    del draft._fc_group
    draft.fc = full
    assert torch.equal(draft.context_fc_out(taps), full(torch.cat(taps, -1)))
    assert len(calls) == 2


def _ctx_pool(L=3, H=2, D=32, P16=4, fp8=True):
    """One draft pool's per-layer page-16 SHUFFLE views, as `_bound_cache`
    gives them; ``fp8`` adds the per-token scales."""
    import torch

    X = 16
    k = torch.zeros(L, P16, H, D // X, 16, X, dtype=torch.float8_e4m3fn)
    v = torch.zeros(L, P16, H, 1, D, X, dtype=torch.float8_e4m3fn)
    ks = torch.zeros(L, P16, H, 16) if fp8 else None
    vs = torch.zeros(L, P16, H, 16) if fp8 else None
    return [
        (k[i], v[i], None if ks is None else ks[i], None if vs is None else vs[i])
        for i in range(L)
    ]


def test_multi_layer_kv_write_refuses_uneven_or_missing_views():
    """The one-launch K/V write takes the layers of one pool, in order: views
    out of order, of separate tensors, or missing (an fp8 cache with no scales)
    give no launch."""
    import torch

    with atom_without_aiter() as load:
        mod = load("atom.model_ops.triton_fused_qkv_norm_rope_cache")
    kw, cs = torch.zeros(3, 32), torch.zeros(64, 8)

    def plan(caches, dtype="fp8"):
        return mod.multi_layer_kv_write(caches, kw, cs, cs, 16, 1e-6, dtype)

    pool = _ctx_pool()
    got = plan(pool)
    assert got is not None and got.num_layers == 3 and got.num_kv_heads == 2
    assert got.caches[4] == pool[0][0].numel()  # layer step of k, in elements
    assert plan([pool[0], pool[2], pool[1]]) is None  # out of order
    assert plan([pool[0], pool[1], _ctx_pool()[2]]) is None  # another tensor
    # two layers, each its own allocation: one distance apart, but no pool
    kw2 = kw[:2]
    two = [_ctx_pool(L=1)[0], _ctx_pool(L=1)[0]]
    assert mod.multi_layer_kv_write(two, kw2, cs, cs, 16, 1e-6, "fp8") is None
    assert mod.multi_layer_kv_write(pool[:2], kw2, cs, cs, 16, 1e-6, "fp8")
    no_scales = [(k, v, None, None) for k, v, _, _ in pool]
    assert plan(no_scales) is None
    assert plan(no_scales, "auto") is not None  # a bf16 cache has no scales


@pytest.mark.parametrize("fp8", [False, True])
def test_multi_layer_kv_write_plans_a_bound_m3_draft_pool(fp8):
    """The MiniMax-M3 draft's caches as its layers bind them (`MhaKvPool`
    rows, page-16 SHUFFLE as `_bound_cache` views them) still get the
    one-launch plan under `uniform_layer_step`'s shape check: every layer's
    views share one shape, and the step is the pool's layer stride."""
    import torch

    with atom_without_aiter() as load:
        mod = load("atom.model_ops.triton_fused_qkv_norm_rope_cache")
        sparse = load("atom.model_ops.minimax_m3.sparse_attn")
        pools = load("atom.model_ops.attentions.mha_kv_pool")
    L, H, D = 3, 2, 128
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    pool = pools.MhaKvPool(
        layers=L, block_size=128, num_kv_heads=H, head_dim=D, kv_dtype=dtype
    )
    pool.allocate(2, "cpu")
    scales = pool.scale_views if fp8 else lambda row: (None, None)
    caches = [
        sparse.to_page16_shuffle(*pool.kv_views(row), *scales(row)) for row in range(L)
    ]
    kw, cs = torch.zeros(L, D), torch.zeros(64, 32)
    plan = mod.multi_layer_kv_write(
        caches, kw, cs, cs, 64, 1e-6, "fp8" if fp8 else "auto"
    )
    assert plan is not None and plan.num_layers == L and plan.num_kv_heads == H
    for field, step in enumerate(plan.caches[4:8] if fp8 else plan.caches[4:6]):
        views = [c[field] for c in caches]
        size = views[0].element_size()
        assert step * size == views[1].data_ptr() - views[0].data_ptr()


def test_uniform_layer_step_needs_one_pool_and_one_fixed_step():
    """`uniform_layer_step`, the layer stride the MiniMax-M3 and DFlash2
    multi-layer K/V writes both plan with: one storage, one dtype, shape and
    stride set, one distance; a single layer is step 0."""
    import torch

    with atom_without_aiter() as load:
        step = load("atom.model_ops.triton_fused_qkv_norm_rope_cache")
    step = step.uniform_layer_step
    pool = torch.zeros(4, 3, 5)
    assert step([pool[i] for i in range(4)]) == 15
    assert step([pool[0]]) == 0
    assert step([pool[3], pool[2]]) == -15  # bound last first: the kernels take it
    assert step([pool[0], pool[1], pool[3]]) is None  # uneven
    assert step([pool[0], pool[1, :2]]) is None  # another shape
    assert step([pool[0], pool[1].view(torch.int32)]) is None  # another dtype
    assert step([pool[0], pool.view(4, 5, 3).transpose(1, 2)[1]]) is None  # strides
    assert step([pool[0], torch.zeros(3, 5)]) is None  # another storage
    assert step([pool[0], None]) is None  # unset


def test_m3_fused_ctx_rope_launches_once_planned_or_declines(monkeypatch):
    """`MiniMaxM3DSpark._fused_ctx_rope`: built alike over one pool, the
    layers' K/V go out in one launch whose plan is built once per bound pool;
    layers with another q_norm eps (the eps both writers normalise K with)
    decline to the per-layer writes, launching nothing."""
    import torch

    with atom_without_aiter() as load:
        m3 = load("atom.models.minimax_m3.dspark")
    launches = []
    monkeypatch.setattr(
        m3,
        "triton_multi_layer_kv_norm_rope_cache",
        lambda kv, pos, slots, plan: launches.append(plan),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    cos = torch.zeros(64, 1, 1, 8)

    def attns(pool, q_eps):
        return [
            types.SimpleNamespace(
                num_kv_heads=2, head_dim=32, kv_cache_dtype="fp8",
                q_norm=types.SimpleNamespace(variance_epsilon=e),
                k_norm=types.SimpleNamespace(weight=torch.zeros(32)),
                rotary_emb=types.SimpleNamespace(rotary_dim=16, cos_cache=cos, sin_cache=cos),
                kv=types.SimpleNamespace(k_cache=pool[0][0]),
                _bound_cache=lambda c=c: c,
            )
            for e, c in zip(q_eps, pool)
        ]  # fmt: skip

    m = m3.MiniMaxM3DSpark.__new__(m3.MiniMaxM3DSpark)
    torch.nn.Module.__init__(m)
    m._ctx_rope = None
    alike = attns(_ctx_pool(), (1e-6,) * 3)
    kv, pos, slots = torch.zeros(4, 3 * 2 * 2 * 32), torch.zeros(4), torch.zeros(4)
    assert m._fused_ctx_rope(kv, pos, slots, alike)
    assert m._fused_ctx_rope(kv, pos, slots, alike)
    assert len(launches) == 2 and launches[0] is launches[1]
    torch.testing.assert_close(launches[0].rope[0], torch.zeros(3, 32))

    m._ctx_rope = None
    differ = attns(_ctx_pool(), (1e-6, 1e-6, 1e-5))
    assert not m._fused_ctx_rope(kv, pos, slots, differ)
    assert m._ctx_rope[1] is None and len(launches) == 2


def test_m3_sleep_frees_the_pool_the_ctx_rope_plan_holds(monkeypatch):
    """A sleep (`MemoryManagerMixin._release_kv_cache`) drops the M3 draft's
    one-launch plan, which holds views of the KV pool: else the old pool stays
    allocated through sleep and wake allocates a second one. The first context
    write after wake plans on the new pool."""
    import gc
    import weakref

    import torch

    from atom.rollout import memory_manager

    with atom_without_aiter() as load:
        m3 = load("atom.models.minimax_m3.dspark")
    monkeypatch.setattr(
        m3, "triton_multi_layer_kv_norm_rope_cache", lambda *a, **k: None
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(memory_manager, "set_kv_cache_data", lambda _value: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    cos = torch.zeros(64, 1, 1, 8)

    def attns(pool):
        return [
            types.SimpleNamespace(
                num_kv_heads=2, head_dim=32, kv_cache_dtype="fp8",
                q_norm=types.SimpleNamespace(variance_epsilon=1e-6),
                k_norm=types.SimpleNamespace(weight=torch.zeros(32)),
                rotary_emb=types.SimpleNamespace(rotary_dim=16, cos_cache=cos, sin_cache=cos),
                kv=types.SimpleNamespace(k_cache=pool[0][0]),
                _bound_cache=lambda c=c: c,
            )
            for c in pool
        ]  # fmt: skip

    draft = m3.MiniMaxM3DSpark.__new__(m3.MiniMaxM3DSpark)
    torch.nn.Module.__init__(draft)
    draft._ctx_rope = None
    kv, pos, slots = torch.zeros(4, 3 * 2 * 2 * 32), torch.zeros(4), torch.zeros(4)
    pool = _ctx_pool()
    alive = weakref.ref(pool[0][0]._base)
    assert draft._fused_ctx_rope(kv, pos, slots, attns(pool))
    del pool
    gc.collect()
    assert alive() is not None  # the plan holds the pool while awake

    class Runner(memory_manager.MemoryManagerMixin, types.SimpleNamespace):
        pass

    runner = Runner(
        kv_cache=torch.empty(1),
        attn_metadata_builder=types.SimpleNamespace(release_kv_pools=lambda: None),
        config=types.SimpleNamespace(num_kvcache_blocks=7),
        model=torch.nn.Sequential(),
        drafter=types.SimpleNamespace(model=draft),
        label="test",
    )
    runner._release_kv_cache()
    gc.collect()
    assert alive() is None  # sleep freed it
    assert draft._ctx_rope is None

    woken = _ctx_pool()
    assert draft._fused_ctx_rope(kv, pos, slots, attns(woken))
    assert draft._ctx_rope[0] is woken[0][0]


@pytest.mark.parametrize("hidden, split", [(16, True), (18, False)])
def test_build_context_fc_splits_over_linears_tp_group(monkeypatch, hidden, split):
    """`build_context_fc` reads the TP group through `atom.model_ops.linear`,
    the lookup `ColumnParallelLinear` splits over, so a stand-in group there
    (the constructor fixtures' TP) drives both: column-parallel with a gather
    group where ``hidden`` splits evenly, replicated and no gather else."""
    from atom.models.dspark_draft import DSparkDraftModel

    group = types.SimpleNamespace(rank_in_group=0, world_size=4)
    with atom_without_aiter() as load:
        linear = load("atom.model_ops.linear")
        monkeypatch.setattr(linear, "get_tp_group", lambda: group)
        draft = DSparkDraftModel()
        fc = draft.build_context_fc(2 * hidden, hidden)
        col = linear.ColumnParallelLinear
    assert isinstance(fc, col) is split
    assert draft._fc_group is (group if split else None)
    assert fc.weight.shape[0] == (hidden // 4 if split else hidden)


def test_m3_context_write_feeds_the_gathered_fc_output(monkeypatch):
    """`MiniMaxM3DSpark.write_context_kv` hands `_write_context_tail` the fc
    output gathered over TP (`context_fc_out`), the whole ``[N, hidden]``,
    not this rank's ``[N, hidden / tp]`` columns."""
    import torch
    from torch import nn

    with atom_without_aiter() as load:
        m3 = load("atom.models.minimax_m3.dspark")
    monkeypatch.setattr(
        m3,
        "get_forward_context",
        lambda: types.SimpleNamespace(
            context=types.SimpleNamespace(is_dummy_run=False)
        ),
    )
    torch.manual_seed(0)
    tp, rank, rows, hidden = 2, 0, 3, 8
    taps = [torch.randn(rows, hidden) for _ in "ab"]
    full = nn.Linear(2 * hidden, hidden, bias=False)
    shards = full.weight.detach().chunk(tp, dim=0)

    class _Group:
        world_size = tp
        device_communicator = None

        def all_gather(self, out, use_custom, dim):
            x = torch.cat(taps, dim=-1)
            return torch.cat([x @ w.t() for w in shards], dim=dim)

    draft = m3.MiniMaxM3DSpark.__new__(m3.MiniMaxM3DSpark)
    nn.Module.__init__(draft)
    draft.fc = nn.Linear(2 * hidden, hidden // tp, bias=False)
    draft.fc.weight.data = shards[rank].clone()
    draft._fc_group, draft._fc_custom_ag = _Group(), False
    attn = types.SimpleNamespace(kv=types.SimpleNamespace(bound=True))
    draft.layers = [types.SimpleNamespace(self_attn=attn)]
    monkeypatch.setattr(draft, "_context_kv_weight", lambda: "kv_weight")
    seen = []
    monkeypatch.setattr(
        draft, "_write_context_tail", lambda full_, w, p, s: seen.append((full_, w))
    )
    draft.write_context_kv(taps, torch.arange(rows), torch.arange(rows))
    ((got, w),) = seen
    assert w == "kv_weight" and got.shape == (rows, hidden)
    torch.testing.assert_close(got, full(torch.cat(taps, -1)))
