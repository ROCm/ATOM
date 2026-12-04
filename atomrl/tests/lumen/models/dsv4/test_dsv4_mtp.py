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
        (
            {
                "train_iters": None,
                "train_samples": 25600,
                "lr_decay_samples": None,
                "lr_wsd_decay_samples": None,
                "lr_warmup_samples": 2560,
            },
            {10: 0.3, 11: 0.1},
        ),
    ],
)
def test_mtp_loss_weight_follows_the_lr_schedule(mtp, overrides, step_weights):
    for step, weight in step_weights.items():
        args = _schedule_args(**overrides, consumed_train_samples=(step - 1) * 256)
        assert mtp.dsv4_mtp_loss_scaling_factor(args) == weight, step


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
