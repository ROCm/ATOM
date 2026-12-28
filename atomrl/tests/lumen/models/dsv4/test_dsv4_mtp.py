# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DSV4 MTP layer in Megatron's MTP block, against the official inference ``MTPBlock`` (CPU).

The DSV4 block inside the MTP layer is a stub (attention and mHC kernels need a GPU); the HC
head kernel is replaced by the official formula. Megatron's ``MultiTokenPredictionBlock`` and
``process_mtp_loss`` run as is, in a one-process gloo group.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
mtp_mod = pytest.importorskip("megatron.core.transformer.multi_token_prediction")
F = torch.nn.functional

REPO_ROOT = Path(__file__).parents[4]
HIDDEN, HC, SEQ, BSZ, VOCAB, NUM_LAYERS, EPS, HC_EPS = 16, 4, 8, 2, 40, 2, 1e-6, 1e-6


def _official_hc_head(x, fn, scale, base, rms_eps, hc_eps):
    """``hc_head`` of the official DSV4 inference code; ``x`` is ``[M, hc, d]``."""
    flat = x.flatten(1).float()
    mixes = F.linear(flat, fn) * torch.rsqrt(
        flat.square().mean(-1, keepdim=True) + rms_eps
    )
    pre = torch.sigmoid(mixes * scale + base) + hc_eps
    return (pre.unsqueeze(-1) * x.float()).sum(1).to(x.dtype)


def _rms(x, weight):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * weight


class _Norm(torch.nn.Module):
    def __init__(self, config, hidden_size, eps=1e-6, **kwargs):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))

    def forward(self, x):
        return _rms(x, self.weight)


class _Linear(torch.nn.Module):
    def __init__(self, input_size, output_size, *, config, init_method, **kwargs):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(output_size, input_size))
        init_method(self.weight)

    def forward(self, x):
        return F.linear(x, self.weight), None


@dataclasses.dataclass
class _LayerSubmodules:
    self_attention: object = None


class _Attention(torch.nn.Module):
    def __init__(self, config, layer_number, is_mtp_layer=False):
        super().__init__()
        self.is_mtp_layer = is_mtp_layer


class _Block(torch.nn.Module):
    """Stand-in for the DSV4 transformer layer: mixes the mHC streams, keeps the shape."""

    def __init__(
        self, config, submodules, layer_number=1, vp_stage=None, is_mtp_layer=False
    ):
        super().__init__()
        from megatron.core.transformer.spec_utils import build_module

        self.is_mtp_layer = is_mtp_layer
        self.self_attention = build_module(
            submodules.self_attention, config=config, layer_number=layer_number
        )
        self.mix = torch.nn.Parameter(torch.eye(HC) + 0.1 * torch.randn(HC, HC))
        self.proj = torch.nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        mixed = torch.einsum("sbhd,hk->sbkd", hidden_states, self.mix)
        return hidden_states + torch.tanh(self.proj(mixed)), None


class _Embedding(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.word_embeddings = torch.nn.Embedding(VOCAB, HIDDEN)

    def forward(self, input_ids, position_ids):
        return self.word_embeddings(input_ids).transpose(0, 1)


@pytest.fixture(scope="module")
def mtp():
    """Lumen's ``mtp.py`` with CPU stand-ins for the Lumen linear/norm and the AIter HC kernel."""
    with pytest.MonkeyPatch.context() as mp:
        layers = types.ModuleType("atomrl.lumen.models.dsv4.megatron.layers")
        layers.LumenNorm, layers.LumenDuplicatedLinear = _Norm, _Linear
        mp.setitem(sys.modules, layers.__name__, layers)

        mhc = types.ModuleType("aiter.ops.triton.fusions.mhc")
        mhc.mhc_head_dsv4 = (
            lambda residual, fn, scale, base, rms_eps, hc_pre_eps: _official_hc_head(
                residual, fn, scale, base, rms_eps, hc_pre_eps
            )
        )
        mhc.mhc_pre_dsv4 = mhc.mhc_post_dsv4 = None
        mp.setitem(sys.modules, mhc.__name__, mhc)
        hc = _load(
            "atomrl.lumen.models.dsv4.ops.hyper_connection",
            "atomrl/lumen/models/dsv4/ops/hyper_connection.py",
        )
        mp.setitem(sys.modules, hc.__name__, hc)
        yield _load("_dsv4_mtp", "atomrl/lumen/models/dsv4/megatron/mtp.py")


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pg_collection():
    import torch.distributed as dist
    from megatron.core import parallel_state
    from megatron.core.process_groups_config import ProcessGroupCollection

    created = not dist.is_initialized()
    if created:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29542")
        dist.init_process_group("gloo", rank=0, world_size=1)
    parallel_state.initialize_model_parallel(1, 1)
    yield ProcessGroupCollection.use_mpu_process_groups()
    parallel_state.destroy_model_parallel()
    if created:
        dist.destroy_process_group()


def _config(**overrides):
    from megatron.core.transformer.transformer_config import TransformerConfig

    kwargs = {
        "num_layers": NUM_LAYERS,
        "hidden_size": HIDDEN,
        "num_attention_heads": 2,
        "mtp_num_layers": 1,
        "mtp_loss_scaling_factor": 0.3,
        "layernorm_epsilon": EPS,
        "normalization": "RMSNorm",
        "use_cpu_initialization": True,
    }
    kwargs.update(overrides)
    config = TransformerConfig(**kwargs)
    config.dsv4_mode = True
    config.dsv4_hc_mult = HC
    config.dsv4_hc_sinkhorn_iters = 20
    config.dsv4_hc_eps = HC_EPS
    config.dsv4_compress_ratios = [0] * (NUM_LAYERS + 1)
    return config


def _decoder_spec():
    from megatron.core.transformer.spec_utils import ModuleSpec
    from megatron.core.transformer.transformer_block import TransformerBlockSubmodules

    layer = ModuleSpec(
        module=_Block,
        submodules=_LayerSubmodules(self_attention=ModuleSpec(module=_Attention)),
    )
    return TransformerBlockSubmodules(layer_specs=[layer, layer])


def _official_mtp(layer, embedding, input_ids, hc_state):
    """Official ``MTPBlock`` forward, then ``hc_head`` + ``norm``; returns ``[s, b, d]``."""
    next_ids = torch.roll(input_ids, -1, dims=-1)
    next_ids[:, -1] = 0
    e = _rms(embedding.word_embeddings(next_ids).transpose(0, 1), layer.enorm.weight)
    h = F.linear(_rms(hc_state, layer.hnorm.weight), layer.h_proj.weight)
    x = F.linear(e, layer.e_proj.weight).unsqueeze(-2) + h
    x, _ = layer.mtp_model_layer(x)
    p = layer.hc_head_params
    # The mHC kernels take the residual in BF16.
    y = _official_hc_head(
        x.flatten(0, 1).bfloat16(),
        p.hc_head_fn,
        p.hc_head_scale,
        p.hc_head_base,
        EPS,
        HC_EPS,
    )
    return _rms(y.float().view(SEQ, BSZ, HIDDEN), layer.final_layernorm.weight)


def _token_loss(labels, logits):
    return F.cross_entropy(
        logits.transpose(0, 1).reshape(-1, VOCAB), labels.reshape(-1), reduction="none"
    ).view(labels.shape)


def test_mtp_matches_official_block(mtp, pg_collection):
    torch.manual_seed(0)
    config = _config()
    block = mtp_mod.MultiTokenPredictionBlock(
        config=config,
        spec=mtp.get_dsv4_mtp_block_spec(config, _decoder_spec()),
        pg_collection=pg_collection,
    )
    layer = block.layers[0]
    assert isinstance(layer, mtp.DeepSeekV4MTPLayer)
    assert (
        layer.mtp_model_layer.is_mtp_layer
        and layer.mtp_model_layer.self_attention.is_mtp_layer
    )
    with torch.no_grad():
        for p in layer.parameters():
            p.add_(0.1 * torch.randn_like(p))
    embedding = _Embedding()
    head = torch.randn(VOCAB, HIDDEN)

    input_ids = torch.randint(0, VOCAB, (BSZ, SEQ))
    labels = torch.randint(0, VOCAB, (BSZ, SEQ))
    loss_mask = torch.ones(BSZ, SEQ)
    loss_mask[0, 2] = 0
    decoder_out = torch.randn(SEQ, BSZ, HIDDEN, requires_grad=True)
    hc_state = torch.randn(SEQ, BSZ, HC, HIDDEN, requires_grad=True)

    # Reference: MTP labels are the main labels shifted once more; the last position has none.
    params = [p for p in layer.parameters()] + [
        embedding.word_embeddings.weight,
        hc_state,
    ]
    reference_out = _official_mtp(layer, embedding, input_ids, hc_state)
    mtp_labels = torch.roll(labels, -1, dims=-1)
    mtp_mask = torch.roll(loss_mask, -1, dims=-1)
    mtp_mask[:, -1] = 0
    reference_loss = (
        mtp_mask * _token_loss(mtp_labels, reference_out @ head.T)
    ).sum() / mtp_mask.sum()
    reference_grads = torch.autograd.grad(0.3 * reference_loss, params)

    mtp_mod.MTPLossLoggingHelper.tracker.clear()
    mtp_mod.MTPLossLoggingHelper.tracker["values"] = torch.zeros(1)
    out = block(
        input_ids=input_ids,
        position_ids=None,
        hidden_states=decoder_out,
        attention_mask=None,
        embedding=embedding,
        extra_block_kwargs={"dsv4_hc_state": hc_state},
    )
    assert out.shape == (2 * SEQ, BSZ, HIDDEN)
    torch.testing.assert_close(out[SEQ:], reference_out.detach(), rtol=1e-5, atol=1e-6)
    hidden = mtp_mod.process_mtp_loss(
        hidden_states=out,
        labels=labels,
        loss_mask=loss_mask,
        output_layer=lambda x, weight=None, runtime_gather_output=None: (
            x @ head.T,
            None,
        ),
        output_weight=None,
        runtime_gather_output=None,
        is_training=True,
        compute_language_model_loss=_token_loss,
        config=config,
    )
    torch.testing.assert_close(hidden, decoder_out)
    torch.testing.assert_close(
        mtp_mod.MTPLossLoggingHelper.tracker["values"][0], reference_loss.detach()
    )

    # The MTP loss rides on the main hidden state's backward; a zero main loss leaves only it.
    (hidden * 0).sum().backward()
    for p, reference in zip(params, reference_grads):
        torch.testing.assert_close(p.grad, reference, rtol=1e-4, atol=1e-7)
    for name, p in layer.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name
    assert decoder_out.grad.abs().sum() == 0
    mtp_mod.MTPLossLoggingHelper.tracker.clear()


def test_mtp_shifts_within_packed_samples(mtp, pg_collection):
    """Packed samples: inputs, labels and loss mask shift within each sample, so a sample's
    last tokens predict nothing of the next one."""
    from megatron.core.packed_seq_params import PackedSeqParams

    torch.manual_seed(0)
    config = _config()
    block = mtp_mod.MultiTokenPredictionBlock(
        config=config,
        spec=mtp.get_dsv4_mtp_block_spec(config, _decoder_spec()),
        pg_collection=pg_collection,
    )
    layer = block.layers[0]
    embedding = _Embedding()
    head = torch.randn(VOCAB, HIDDEN)
    cu = torch.tensor([0, 3, SEQ], dtype=torch.int32)
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        max_seqlen_q=5,
        max_seqlen_kv=5,
    )

    input_ids = torch.randint(1, VOCAB, (1, SEQ))
    labels = torch.randint(0, VOCAB, (1, SEQ))
    loss_mask = torch.ones(1, SEQ)
    hc_state = torch.randn(SEQ, 1, HC, HIDDEN)

    # Reference: each sample on its own, as test_mtp_matches_official_block shifts a sequence.
    next_ids, mtp_labels, mtp_mask = (
        torch.zeros_like(t) for t in (input_ids, labels, loss_mask)
    )
    for a, b in zip(cu.tolist(), cu[1:].tolist()):
        next_ids[:, a : b - 1], mtp_labels[:, a : b - 1] = (
            input_ids[:, a + 1 : b],
            labels[:, a + 1 : b],
        )
        mtp_mask[:, a : b - 1] = loss_mask[:, a + 1 : b]
    e = _rms(embedding.word_embeddings(next_ids).transpose(0, 1), layer.enorm.weight)
    h = F.linear(_rms(hc_state, layer.hnorm.weight), layer.h_proj.weight)
    x, _ = layer.mtp_model_layer(F.linear(e, layer.e_proj.weight).unsqueeze(-2) + h)
    p = layer.hc_head_params
    y = _official_hc_head(
        x.flatten(0, 1).bfloat16(),
        p.hc_head_fn,
        p.hc_head_scale,
        p.hc_head_base,
        EPS,
        HC_EPS,
    )
    reference_out = _rms(y.float().view(SEQ, 1, HIDDEN), layer.final_layernorm.weight)
    reference_loss = (
        mtp_mask * _token_loss(mtp_labels, reference_out @ head.T)
    ).sum() / mtp_mask.sum()

    mtp_mod.MTPLossLoggingHelper.tracker.clear()
    mtp_mod.MTPLossLoggingHelper.tracker["values"] = torch.zeros(1)
    out = block(
        input_ids=input_ids,
        position_ids=None,
        hidden_states=torch.randn(SEQ, 1, HIDDEN),
        attention_mask=None,
        packed_seq_params=packed,
        embedding=embedding,
        extra_block_kwargs={"dsv4_hc_state": hc_state},
    )
    torch.testing.assert_close(out[SEQ:], reference_out.detach(), rtol=1e-5, atol=1e-6)
    mtp_mod.process_mtp_loss(
        hidden_states=out,
        labels=labels,
        loss_mask=loss_mask,
        output_layer=lambda x, weight=None, runtime_gather_output=None: (
            x @ head.T,
            None,
        ),
        output_weight=None,
        runtime_gather_output=None,
        is_training=True,
        compute_language_model_loss=_token_loss,
        config=config,
        packed_seq_params=packed,
    )
    torch.testing.assert_close(
        mtp_mod.MTPLossLoggingHelper.tracker["values"][0], reference_loss.detach()
    )
    mtp_mod.MTPLossLoggingHelper.tracker.clear()


@pytest.fixture
def mtp_router(tmp_path, monkeypatch):
    """Run the source-patched router without modifying the installed Megatron tree."""
    from atomrl.lumen.patches.source.dsv4 import (
        patch_dsv4_hash_routing,
        patch_moe_sqrtsoftplus,
    )
    from megatron.core import jit
    from megatron.core.transformer.moe import moe_utils

    core = tmp_path / "megatron/core"
    for name in (
        "models/gpt/gpt_model.py",
        "transformer/transformer_config.py",
        "transformer/transformer_block.py",
        "transformer/transformer_layer.py",
        "transformer/moe/moe_layer.py",
        "transformer/moe/moe_utils.py",
        "transformer/moe/router.py",
    ):
        path = core / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((Path(mtp_mod.__file__).parents[1] / name).read_bytes())
    patch_moe_sqrtsoftplus(str(tmp_path))
    patch_dsv4_hash_routing(str(tmp_path))
    assert not patch_dsv4_hash_routing(str(tmp_path))

    monkeypatch.setattr(jit, "jit_fuser", lambda f: f)
    moe = core / "transformer/moe"
    utils = _load(moe_utils.__name__, moe / "moe_utils.py")
    monkeypatch.setitem(sys.modules, moe_utils.__name__, utils)
    router = _load("_mtp_router", moe / "router.py")
    return router.TopKRouter, utils.get_moe_layer_wise_logging_tracker()


@pytest.mark.parametrize(
    ("ends", "recompute"),
    [
        (None, False),
        (None, True),
        ([3, 4, SEQ], False),
        ([3, 4, SEQ], True),
        (list(range(1, SEQ + 1)), False),
    ],
)
def test_mtp_router_ignores_shift_padding(
    mtp, mtp_router, pg_collection, monkeypatch, ends, recompute
):
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.tensor_parallel import random as rng

    torch.manual_seed(7)
    config = _config(
        num_moe_experts=4,
        moe_ffn_hidden_size=HIDDEN,
        moe_router_topk=2,
        moe_router_load_balancing_type="seq_aux_loss",
        moe_aux_loss_coeff=0.01,
    )
    config.dsv4_n_hash_layers = 1
    config.moe_router_score_function = "sqrtsoftplus"
    config.moe_router_enable_expert_bias = True
    config.moe_router_freeze_gate = False
    if recompute:
        monkeypatch.setattr(
            rng, "_get_all_rng_states", lambda: (torch.get_rng_state(),)
        )
        monkeypatch.setattr(rng, "_set_all_rng_states", torch.set_rng_state)
        config.recompute_granularity = "full"
        config.recompute_method = "uniform"
        config.recompute_num_layers = 1

    b, packed = BSZ, None
    valid = torch.ones(SEQ, dtype=torch.bool)
    if ends is not None:
        b = 1
        cu = torch.tensor([0, *ends], dtype=torch.int32)
        packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu)
    valid[torch.tensor(ends or [SEQ]) - 1] = False
    block = mtp_mod.MultiTokenPredictionBlock(
        config=config,
        spec=mtp.get_dsv4_mtp_block_spec(config, _decoder_spec()),
        pg_collection=pg_collection,
    )
    router_cls, tracker = mtp_router
    router = router_cls(config, pg_collection, is_mtp_layer=True, layer_number=1)
    routed = []

    def route(hidden_states, *, padding_mask, **kwargs):
        # MoELayer transposes [b, s] before routing. Take logits from one mHC stream.
        logits = hidden_states[:, :, 0, :4].contiguous()
        probs, assignments = router.routing(logits, padding_mask=padding_mask.T)
        assert (assignments.sum(-1) == 2).all()  # Dropless dispatch stays fixed-size.
        if torch.is_grad_enabled():
            logits.retain_grad()
            routed.append(logits)
        return hidden_states + 0 * probs.sum(), None

    monkeypatch.setattr(block.layers[0].mtp_model_layer, "forward", route)
    out = block(
        input_ids=torch.zeros(b, SEQ, dtype=torch.long),  # Real zeros must count.
        position_ids=None,
        hidden_states=torch.randn(SEQ, b, HIDDEN),
        attention_mask=None,
        packed_seq_params=packed,
        embedding=_Embedding(),
        extra_block_kwargs={"dsv4_hc_state": torch.randn(SEQ, b, HC, HIDDEN)},
    )
    (out * 0).sum().backward()  # Only the router's auxiliary loss contributes.

    # Reference: remove the shifted-out rows before counting and normalizing.
    (logits,) = routed
    ref = logits.detach().requires_grad_()
    scores = F.softplus(ref[valid]).sqrt()
    chosen = torch.zeros_like(scores).scatter(-1, scores.topk(2).indices, 1.0)
    counts = chosen.sum(0)
    probs = scores / scores.sum(-1, keepdim=True)
    loss = (counts * probs.sum(0)).sum() * 4 / (2 * b * max(1, len(scores)) ** 2)
    (config.moe_aux_loss_coeff * loss).backward()
    torch.testing.assert_close(router.local_tokens_per_expert, counts.sum(0))
    torch.testing.assert_close(tracker["seq_load_balancing_loss"]["values"][-1], loss)
    torch.testing.assert_close(logits.grad, ref.grad, rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize(("dsv4_mode", "is_mtp"), [(False, True), (True, False)])
def test_other_routers_still_exclude_padding_from_dispatch(
    mtp_router, pg_collection, dsv4_mode, is_mtp
):
    config = _config(num_moe_experts=4, moe_ffn_hidden_size=HIDDEN, moe_router_topk=2)
    config.dsv4_mode = dsv4_mode
    config.dsv4_n_hash_layers = 0
    config.moe_router_freeze_gate = False
    router_cls, _ = mtp_router
    router = router_cls(config, pg_collection, is_mtp_layer=is_mtp, layer_number=1)
    logits = torch.randn(SEQ, BSZ, 4)
    padding = torch.zeros(SEQ, BSZ, dtype=torch.bool)
    padding[-1] = True
    _, full = router.routing(logits, padding_mask=None)
    _, masked = router.routing(logits, padding_mask=padding)
    assert torch.equal(masked, full & ~padding.reshape(-1, 1))


def test_mtp_recompute_preserves_packed_boundaries_per_microbatch(
    mtp, pg_collection, monkeypatch
):
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.tensor_parallel import random as rng

    # Run Megatron's checkpoint and backward with just the CPU RNG state.
    monkeypatch.setattr(rng, "_get_all_rng_states", lambda: (torch.get_rng_state(),))
    monkeypatch.setattr(rng, "_set_all_rng_states", torch.set_rng_state)
    config = _config(
        recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1
    )
    layer = mtp_mod.MultiTokenPredictionBlock(
        config=config,
        spec=mtp.get_dsv4_mtp_block_spec(config, _decoder_spec()),
        pg_collection=pg_collection,
    ).layers[0]
    seen = []

    def forward(hidden_states, *, attention_mask, packed_seq_params):
        assert attention_mask is None
        boundary = packed_seq_params.cu_seqlens_q[1].item()
        seen.append((torch.is_grad_enabled(), boundary))
        return hidden_states * boundary

    def run(x, boundary):
        cu = torch.tensor([0, boundary, SEQ], dtype=torch.int32)
        packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu)
        return layer._checkpointed_forward(
            forward, hidden_states=x, attention_mask=None, packed_seq_params=packed
        )

    x, y = torch.ones((), requires_grad=True), torch.ones((), requires_grad=True)
    first, second = run(x, 3), run(y, 5)
    second.backward()
    first.backward()
    assert seen == [(False, 3), (False, 5), (True, 5), (True, 3)]
    assert (x.grad.item(), y.grad.item()) == (3, 5)


def test_mtp_layer_needs_the_decoder_hc_state(mtp, pg_collection):
    config = _config()
    block = mtp_mod.MultiTokenPredictionBlock(
        config=config,
        spec=mtp.get_dsv4_mtp_block_spec(config, _decoder_spec()),
        pg_collection=pg_collection,
    )
    with pytest.raises(RuntimeError, match="dsv4_hc_state"):
        block(
            input_ids=torch.zeros(BSZ, SEQ, dtype=torch.long),
            position_ids=None,
            hidden_states=torch.zeros(SEQ, BSZ, HIDDEN),
            attention_mask=None,
            embedding=_Embedding(),
        )


def test_mtp_spec_checks(mtp, pg_collection):
    with pytest.raises(ValueError, match="one MTP layer"):
        mtp.get_dsv4_mtp_block_spec(_config(mtp_num_layers=2), _decoder_spec())
    config = _config()
    config.dsv4_compress_ratios = [0] * NUM_LAYERS
    with pytest.raises(ValueError, match="plus the MTP layer"):
        mtp.get_dsv4_mtp_block_spec(config, _decoder_spec())
    assert (
        mtp.get_dsv4_mtp_block_spec(_config(mtp_num_layers=None), _decoder_spec())
        is None
    )


def _schedule_args(**overrides):
    args = {
        "lr_decay_style": "cosine",
        "train_iters": 100,
        "train_samples": None,
        "global_batch_size": 256,
        "lr_decay_iters": 100,
        "lr_wsd_decay_iters": None,
        "lr_warmup_iters": 10,
        "lr_warmup_fraction": None,
        "mtp_loss_scaling_factor": 0.3,
        "dsv4_mtp_loss_scaling_factor_after_lr_decay": 0.1,
        "consumed_train_samples": 0,
    }
    args.update(overrides)
    return SimpleNamespace(**args)


@pytest.mark.parametrize(
    ("overrides", "step_weights"),
    [
        # Megatron's lr peaks at the 11th step (num_steps == warmup) and decays from there.
        ({}, {1: 0.3, 10: 0.3, 11: 0.1, 100: 0.1}),
        ({"lr_warmup_fraction": 0.2}, {20: 0.3, 21: 0.1}),
        ({"lr_decay_style": "WSD", "lr_wsd_decay_iters": 30}, {70: 0.3, 71: 0.1}),
        ({"lr_decay_style": "constant"}, {1: 0.3, 100: 0.3}),
        ({"dsv4_mtp_loss_scaling_factor_after_lr_decay": None}, {1: 0.3, 100: 0.3}),
        # update_train_iters has already populated train_iters from train_samples.
        (
            {
                "train_samples": 25600,
                "lr_warmup_iters": 0,
                "lr_decay_samples": None,
                "lr_wsd_decay_samples": None,
                "lr_warmup_samples": 2560,
            },
            {10: 0.3, 11: 0.1},
        ),
        (
            {
                "lr_decay_style": "WSD",
                "train_samples": 25600,
                "lr_decay_samples": 23040,
                "lr_wsd_decay_samples": 5120,
                "lr_warmup_samples": 2560,
            },
            {70: 0.3, 71: 0.1},
        ),
    ],
)
def test_mtp_loss_weight_follows_the_lr_schedule(mtp, overrides, step_weights):
    for step, weight in step_weights.items():
        args = _schedule_args(**overrides, consumed_train_samples=(step - 1) * 256)
        assert mtp.dsv4_mtp_loss_scaling_factor(args) == weight, step


@pytest.mark.parametrize(
    ("train_samples", "flag"),
    [(None, "--lr-wsd-decay-iters"), (25600, "--lr-wsd-decay-samples")],
)
def test_mtp_wsd_requires_decay_window(mtp, train_samples, flag):
    args = _schedule_args(
        lr_decay_style="WSD",
        train_samples=train_samples,
        lr_decay_samples=None,
        lr_wsd_decay_samples=None,
        lr_warmup_samples=2560,
    )
    with pytest.raises(ValueError, match=flag):
        mtp.dsv4_mtp_loss_scaling_factor(args)


class _MTPStage(torch.nn.Module):
    """A pipeline stage's GPTModel as far as its checkpoint goes: the word embedding, tied as
    Megatron ties the MTP stage's copy, and a parameter of its own."""

    def __init__(self, pre_process=False):
        super().__init__()
        self.pre_process, self.mtp_process = pre_process, True
        self.embedding = torch.nn.Module()
        self.embedding.word_embeddings = torch.nn.Embedding(VOCAB, HIDDEN)
        self.output_layer = torch.nn.Linear(HIDDEN, VOCAB, bias=False)

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        from megatron.core import parallel_state
        from megatron.core.utils import make_tp_sharded_tensor_for_checkpoint

        groups = {
            "tp_group": parallel_state.get_tensor_model_parallel_group(),
            "dp_cp_group": parallel_state.get_data_parallel_group(
                with_context_parallel=True
            ),
        }
        emb, out = (
            f"{prefix}embedding.word_embeddings.weight",
            f"{prefix}output_layer.weight",
        )
        state = {
            emb: make_tp_sharded_tensor_for_checkpoint(
                self.embedding.word_embeddings.weight, emb, **groups
            ),
            out: make_tp_sharded_tensor_for_checkpoint(
                self.output_layer.weight, out, **groups
            ),
        }
        if not self.pre_process:
            mtp_mod.tie_word_embeddings_state_dict(
                state, self.embedding.word_embeddings.weight, emb, **groups
            )
        return state


def test_the_mtp_stage_writes_and_reads_its_embedding_copy_itself(
    mtp, pg_collection, tmp_path, monkeypatch
):
    """Megatron checkpoints the copy as a replica of the first stage's embedding, which the MTP
    stage then reads from the first stage's files; each stage's checkpoint is on its own node.
    """
    from megatron.core import dist_checkpointing

    pytest.importorskip("psutil")  # Megatron's checkpoint writers need it
    # The writer's CUDA calls, on CPU.
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    stage = _MTPStage()
    mtp.checkpoint_dsv4_mtp_embedding_on_its_stage(stage)
    copy = stage.sharded_state_dict()["embedding.word_embeddings.weight"]
    assert copy.key == mtp.DSV4_MTP_EMBEDDING_KEY and copy.replica_id == (0, 0, 0)
    assert copy.allow_shape_mismatch

    dist_checkpointing.save(stage.sharded_state_dict(), str(tmp_path))
    saved = stage.embedding.word_embeddings.weight.detach().clone()
    with torch.no_grad():
        stage.embedding.word_embeddings.weight.zero_()
    loaded = dist_checkpointing.load(stage.sharded_state_dict(), str(tmp_path))
    assert torch.equal(loaded["embedding.word_embeddings.weight"], saved)

    first = _MTPStage(pre_process=True)
    own = first.sharded_state_dict
    mtp.checkpoint_dsv4_mtp_embedding_on_its_stage(first)
    assert first.sharded_state_dict == own
