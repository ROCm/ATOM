# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Pinned model math, isolated per differential test."""

import os
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from conftest import atom_config_double

from atom.config import use_custom_atom_config

from .reference import load_reference


@pytest.fixture
def reference():
    directory = os.environ.get("ATOM_DSV41_REFERENCE")
    if not directory:
        pytest.skip("Set ATOM_DSV41_REFERENCE for pinned model methods")
    with load_reference(directory) as module:
        yield module


@pytest.fixture
def linear_modules(monkeypatch):
    """ATOM's real linear module (AITER-backed: GPU suite only), on a fake
    4-rank TP group a test resizes."""
    from atom.model_ops import linear

    group = SimpleNamespace(rank_in_group=0, world_size=4)
    monkeypatch.setattr(linear, "get_tp_group", lambda: group)
    return linear, group


@pytest.fixture
def per_channel_config(linear_modules):
    """The quant config of FP4PTPC's converted linears, through the
    production spec (`layers.converted_linear_config`)."""
    from atom.models.deepseek_v41.layers import converted_linear_config

    return converted_linear_config(SimpleNamespace(fp4ptpc=True))


@pytest.fixture
def single_rank(monkeypatch):
    # Every module patched here reaches AITER: only a GPU-suite test asks for
    # this fixture.
    from atom.model_ops import embed_head, layernorm, linear
    from atom.model_ops import moe as fused_moe
    from atom.models.deepseek_v41 import attention, model

    group = SimpleNamespace(rank_in_group=0, world_size=1)
    # `fused_moe`, not the V4.1 `moe` module: the routed experts are V4's
    # `FusedMoE`, which reads the group where it lives. `layers` is absent
    # because the output projection reduces through `RowParallelLinear` now,
    # which reads the group in `linear`.
    for module in (linear, attention, model, fused_moe, embed_head):
        monkeypatch.setattr(module, "get_tp_group", lambda: group)
    monkeypatch.setattr(
        layernorm, "get_tensor_model_parallel_world_size", lambda: group.world_size
    )
    # A biased `LinearBase` reads the engine-wide config for the dtype to
    # allocate its bias in, which is the one thing a layer built outside an
    # engine cannot supply. Same role as the group stub above: make ATOM's
    # layers constructible on their own.
    monkeypatch.setattr(
        linear,
        "get_current_atom_config",
        lambda: SimpleNamespace(torch_dtype=torch.bfloat16),
    )
    return group


@pytest.fixture
def engine_config():
    """The engine-wide config the model's constructors read
    (`get_current_atom_config`: the draft's EPLB slots, the indexer's cache
    layout), for builds made outside an engine: a `Config` stand-in at its
    defaults, current for this test only."""
    with use_custom_atom_config(atom_config_double()) as config:
        yield config


@pytest.fixture
def unallocated_moe(monkeypatch, engine_config):
    """Build the real model, Block, DraftBlock and V4.1 MoE constructors.

    Stubbed out is only what needs a GPU or a checkpoint: weight allocation,
    attention, and V4's `MoE.__init__` -- the last replaced by a recorder, so
    what the V4.1 layer passes down to V4 is readable as plain attributes.
    A test that wants a constructor exercised for real must not find it here.
    The engine config they read is `engine_config`'s.
    """
    from torch import nn

    from atom.config import get_hf_config
    from atom.model_ops.deepseek_v41.fused_route import FusedRoute, PlacedTopk
    from atom.models.deepseek_v4 import MoE as V4MoE
    from atom.models.deepseek_v41 import dspark, model, multimodal

    from .reference import FIXTURES

    class UnallocatedModule(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    for module, names in (
        (model, ("VocabParallelEmbedding", "ParallelHead", "RMSNorm")),
        (dspark, ("ReplicatedLinear", "DSparkMarkovHead", "DSparkConfidenceHead")),
        (multimodal, ("ViT", "Aligner")),
    ):
        for name in names:
            monkeypatch.setattr(module, name, UnallocatedModule)
    monkeypatch.setattr(model.Block, "attention_cls", UnallocatedModule)
    monkeypatch.setattr(dspark.DraftBlock, "attention_cls", UnallocatedModule)

    def capture_v4(
        self, layer_id, args, prefix="", alt_stream=None, *, enable_eplb=True
    ):
        nn.Module.__init__(self)
        self.enable_eplb = enable_eplb
        self.quant_config = args.quant_config
        # V4's own fields, as its constructor sets them from ``args``
        self.layer_id = layer_id
        self.prefix = prefix
        self.dim = args.dim
        self.n_routed_experts = args.n_routed_experts
        self.n_activated_experts = args.n_activated_experts
        self.is_hash_layer = layer_id < args.n_hash_layers
        self.routed_scaling_factor = args.route_scale
        self.swiglu_limit = args.swiglu_limit
        self.alt_stream = alt_stream
        # its gate, unallocated, with the routing bias of every layer it does
        # not hash-route
        self.gate = nn.Module()
        if not self.is_hash_layer:
            self.gate.e_score_correction_bias = nn.Parameter(
                torch.empty(args.n_routed_experts, dtype=torch.float32),
                requires_grad=False,
            )
        self.experts = nn.Module()
        self.experts.custom_routing_function = None
        self._fuse_shared_into_routed = True

    monkeypatch.setattr(V4MoE, "__init__", capture_v4)
    # the one-launch routing kernel reads the experts' FusedMoE layout, which
    # the recorder's unallocated experts do not have: no layer routes by it
    monkeypatch.setattr(FusedRoute, "for_layer", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(PlacedTopk, "for_layer", staticmethod(lambda *a, **k: None))

    hf = get_hf_config(str(FIXTURES))
    hf.engram_layer_ids = ()
    return hf


@pytest.fixture
def build_v41(unallocated_moe):
    """Build one V4.1 entry point by name, on the meta device.

    All three are here because the model is reachable three ways and each
    reaches its layers by its own path: what one hands them is not evidence
    about what another does.
    """
    import torch

    from atom.config import DSparkConfig
    from atom.models.deepseek_v41 import dspark, model, runtime

    hf = unallocated_moe

    def build(entrypoint, online=None, alt_stream=None):
        engine = SimpleNamespace(
            hf_config=hf,
            max_model_len=32,
            enforce_eager=True,
            compilation_config=SimpleNamespace(level=0, static_forward_context={}),
            online_quant_config=online,
            lora_config=None,
            max_num_seqs=4,
            dspark=DSparkConfig(),
        )
        with torch.device("meta"):
            if entrypoint == "runtime":
                return runtime.DeepseekV41RuntimeModel(engine)
            if entrypoint == "offline":
                return model.DeepseekV41ForCausalLM(
                    hf, max_length=32, online_quant_config=online
                )
            # The draft takes the backbone's stream; serving hands it down
            # from `DSparkProposer`, which is where the backbone is.
            if entrypoint == "draft":
                return dspark.DeepseekV41DSpark(engine, alt_stream=alt_stream)
            raise ValueError(f"No V4.1 entry point named {entrypoint!r}")

    return build


@pytest.fixture
def small_config():
    """Small model graph retaining D=512 and eight local attention heads."""
    from atom.models.deepseek_v41.config import DeepseekV41TextConfig

    return DeepseekV41TextConfig(
        hidden_size=64,
        head_dim=512,
        num_attention_heads=8,
        q_lora_rank=32,
        o_groups=1,
        o_lora_rank=32,
        rms_norm_eps=1e-20,
        sliding_window=4,
        index_n_heads=32,
        index_head_dim=32,
        index_topk=4,
        candidate_block_size=2,
        candidate_topk_blocks=4,
        max_position_embeddings=32,
        num_hidden_layers=5,
        num_nextn_predict_layers=0,
        compress_ratios=(0, 2, 2, 1, 1),
        kv_source_layer_ids=(1, 3),
        index_source_layer_ids=(1, 3, 4),
        candidate_source_layer_id=3,
    )


@pytest.fixture
def attention_contract(monkeypatch, reference):
    """Check the real backend before controlling its rounding for graph tests.

    FP8 projection quantization is discontinuous at bin boundaries. Validate
    each actual BF16 attention output against upstream independently, then feed
    the upstream output to the remaining graph so its assertions isolate model
    composition. This is not an end-to-end numerical acceptance test.
    """
    import torch

    from atom.models.deepseek_v41 import attention

    captured = []
    original = reference.sparse_attn

    def capture(*args):
        output = original(*args)
        captured.append(output.detach().clone())
        return output

    monkeypatch.setattr(reference, "sparse_attn", capture)

    @contextmanager
    def check(outputs):
        remaining = iter(outputs)

        def checked(function):
            def call(*args, **kwargs):
                actual = function(*args, **kwargs)
                expected = next(remaining).flatten(0, 1).to(actual.device)
                assert torch.isfinite(actual).all()
                error = (actual.float() - expected.float()).norm()
                assert error <= 3e-3 * expected.float().norm().clamp_min(1e-30)
                return expected.clone()

            return call

        with pytest.MonkeyPatch.context() as patch:
            name = "sparse_attn_v4_paged_2src"
            patch.setattr(attention, name, checked(getattr(attention, name)))
            yield
        assert next(remaining, None) is None

    return captured, check
