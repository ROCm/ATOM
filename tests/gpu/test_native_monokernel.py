# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""GLM-5.2's mono dispatch and runner on the host: ``mono.runner`` imports
``model_ops.attention_mla`` (Triton kernels that probe the GPU arch at import)
and FlyDSL's code objects, so these need the GPU stack; each test imports
them itself so the module collects without a GPU. The rest of the native mono
tests are in ``tests/test_native_monokernel.py``."""

import sys
import types
from types import SimpleNamespace

import torch

from atom.models.glm52.mono import config as glm_mono_config
from atom.models.glm52.mono.kernels.geometry_config import (
    EPS,
    GLM5_CONFIG,
    glm5_tp_config,
)


def test_glm_announces_samples_once_on_rank_zero(monkeypatch):
    from atom.models.glm52.mono import runner as module

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    rank = [0]
    messages = []
    layers = [SimpleNamespace(layer_idx=layer_idx) for layer_idx in (1, 2)]

    class FakeOwned:
        op = SimpleNamespace(launch="glm5_mono_s5_tp4")

        def close(self):
            pass

    op_module = types.ModuleType("atom.models.glm52.mono.kernels.op")
    op_module.prepare_glm5_weights = lambda *_args: {}
    monkeypatch.setitem(sys.modules, op_module.__name__, op_module)
    monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: rank[0])
    monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(
        module, "get_tp_group", lambda: SimpleNamespace(cpu_group=object())
    )
    monkeypatch.setattr(module, "bf16_vector", lambda tensor, *_args: tensor)
    monkeypatch.setattr(module, "layer_weights", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(module, "_GlmLayerOp", lambda *_args, **_kwargs: FakeOwned())
    # `_build` reads the indexer-q quant decision from each layer before it
    # makes the op; these layers carry only `layer_idx`, so that decision is
    # stubbed rather than derived from attention fields they do not have.
    monkeypatch.setattr(module, "_refresh_quantizes_q", lambda _layer: False)
    monkeypatch.setattr(
        module, "tp_uniform_local_validation", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(module.logger, "info", lambda *args: messages.append(args))
    # a compiled launcher's kernel names: here the fake launcher is its name
    monkeypatch.setattr(module, "kernel_names", lambda launch: [launch])

    def runner():
        value = object.__new__(module.Glm52MonoRunner)
        value._lm = SimpleNamespace(
            model=SimpleNamespace(norm=SimpleNamespace(weight=object()))
        )
        value._atom_config = SimpleNamespace(
            hf_config=SimpleNamespace(index_topk=2048),
            tensor_parallel_size=4,
            kv_cache_dtype="fp8",
            speculative_config=SimpleNamespace(method="mtp"),
        )
        value._shard = glm5_tp_config(4)
        value._query_length = 5
        # This runner bypasses `__init__`, so every container that `prepare`
        # or `close` touches has to be created here -- including the fused
        # ones, which both methods touch unconditionally even with the fused
        # indexer off (`prepare` counts the fused layers of the width it is
        # announcing, `close` clears all of them).
        for attribute in (
            "_ops",
            "_weights",
            "_prepared",
            "_runtimes",
            "_fused_ops",
            "_fused_weights",
            "_fused_prepared",
            "_fused_runtimes",
            # the per-chunk launch counts the one-epoch-per-step scheme needs:
            # each runtime numbers its own launches 0 .. N-1, so `prepare`
            # records 18 (full) and 57 (shared) rather than 75 and 75
            "_base_launches",
            "_fused_launches",
            # one launcher a build, shared by its layers' ops (`_gate_shared`)
            "_gated",
        ):
            setattr(value, attribute, {})
        value._refused, value._announced = set(), set()
        value._attention = module.AttentionWeight.FP8_PTPC
        value._cur_pos = None
        value._fused_indexer_on = False
        value._indexer_cp = False
        value.layers = lambda: layers
        return value

    rank_zero = runner()
    assert rank_zero.prepare(5)
    assert rank_zero.prepare(5)
    assert rank_zero.prepare(10)
    # a width's first forward announces it, once: its kernels by name (a name
    # carries the build, the fused indexer included), so an arm is verifiable
    # from its log alone
    assert messages == []
    for chunk in (5, 5, 10):
        rank_zero._announce(chunk)
    rank[0] = 1
    other = runner()
    assert other.prepare(5)
    other._announce(5)
    assert messages == [
        ("GLM-5.2 MonoKernel on: %s", "glm5_mono_s5_tp4"),
        ("GLM-5.2 MonoKernel on: %s", "glm5_mono_s5_tp4"),
    ]
    rank_zero.close()
    assert rank_zero._announced == set()


def test_glm_default_page_size_accepted_and_segmented_refused(monkeypatch):
    from atom.models.glm52.mono import dispatch as module

    # ``config_refusal`` is where ``is_plugin_mode`` and these two env vars are
    # read, so that is the module the patches must land on; patching them on
    # ``dispatch`` would leave the refusal under test unexercised.
    config = glm_mono_config
    cfg = GLM5_CONFIG
    hf_config = SimpleNamespace(
        model_type="glm_moe_dsa",
        hidden_size=cfg.hidden,
        num_attention_heads=cfg.local_heads * 8,
        q_lora_rank=cfg.q_lora,
        kv_lora_rank=cfg.kv_lora,
        qk_rope_head_dim=cfg.pe_dim,
        qk_nope_head_dim=cfg.nope_dim,
        v_head_dim=cfg.v_dim,
        n_routed_experts=cfg.n_experts,
        num_experts_per_tok=cfg.top_k,
        n_shared_experts=cfg.num_shared_experts,
        index_topk=2048,
        routed_scaling_factor=cfg.route_scale,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        norm_topk_prob=True,
        rms_norm_eps=EPS,
        moe_intermediate_size=cfg.inter * 8,
        # as `amd/GLM-5.2-MXFP4` sets it: the flag's default is NeoX, which
        # the fused indexer kernel cannot serve, so omitting it here would
        # make this test refuse for a reason it is not about.
        indexer_rope_interleave=True,
    )
    atom_config = SimpleNamespace(
        hf_config=hf_config,
        tensor_parallel_size=4,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        enable_dp_attention=False,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        pipeline_parallel_size=1,
        is_multinode_tp=False,
        enable_expert_parallel=False,
        enable_tbo=False,
        enable_tbo_decode=False,
        enable_return_routed_experts=False,
        speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=4),
        kv_cache_dtype="fp8",
    )
    layer = SimpleNamespace(
        mlp=SimpleNamespace(experts=object()),
        self_attn=SimpleNamespace(indexer=object(), skip_topk=False),
    )
    causal_lm = SimpleNamespace(
        model=SimpleNamespace(layers=[layer], start_layer=0, end_layer=1)
    )
    monkeypatch.setattr(config, "is_plugin_mode", lambda: False)

    monkeypatch.setattr(
        config,
        "envs",
        SimpleNamespace(
            ATOM_MONO_ENABLE=True,
            ATOM_USE_TRITON_MLA_SHUFFLE_KV=False,
            ATOM_MLA_PAGE_SIZE=1,
        ),
    )
    assert module.MonoDecode(causal_lm, atom_config)._mono.enabled

    config.envs.ATOM_MLA_PAGE_SIZE = 2
    assert not module.MonoDecode(causal_lm, atom_config)._mono.enabled

    config.envs.ATOM_MLA_PAGE_SIZE = 1
    config.envs.ATOM_USE_TRITON_MLA_SHUFFLE_KV = True
    assert not module.MonoDecode(causal_lm, atom_config)._mono.enabled

    config.envs.ATOM_USE_TRITON_MLA_SHUFFLE_KV = False
    monkeypatch.setattr(config, "is_plugin_mode", lambda: True)
    assert not module.MonoDecode(causal_lm, atom_config)._mono.enabled


def test_glm_c1_c2_padded_graph_dispatches_q5(monkeypatch):
    from atom.models.glm52.mono import dispatch as module

    samples, active = 16 * 5, 2 * 5
    decode = object.__new__(module.MonoDecode)
    decode._atom_config = SimpleNamespace(
        tensor_parallel_size=4,
        kv_cache_dtype="fp8",
        speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=4),
        enable_dp_attention=False,
        decode_context_parallel_size=1,
    )
    decode._lm = SimpleNamespace(
        model=SimpleNamespace(
            aux_hidden_state_layers=[], layers=[], start_layer=0, end_layer=0
        )
    )
    seen = []
    decode._mono = SimpleNamespace(
        enabled=True, ready=lambda rows: seen.append(rows) or True
    )
    metadata = SimpleNamespace(
        max_seqlen_q=5,
        slot_mapping=torch.cat(
            (
                torch.arange(active, dtype=torch.int64),
                torch.full((samples - active,), -1, dtype=torch.int64),
            )
        ),
        sparse_kv_indptr=torch.cat(
            (
                torch.arange(active + 1, dtype=torch.int32),
                torch.full((samples - active,), active, dtype=torch.int32),
            )
        ),
    )
    context = SimpleNamespace(is_prefill=False, scheduled_bs=2, running_tokens=samples)
    monkeypatch.setattr(
        module,
        "get_forward_context",
        lambda: SimpleNamespace(
            context=context,
            attn_metadata=metadata,
            ubatch_slices=None,
            kv_cache_data={},
        ),
    )
    monkeypatch.setattr(
        module,
        "shared_sparse_buffer",
        lambda _layers: torch.arange(samples, dtype=torch.int32),
    )
    assert decode.supports(
        torch.arange(samples), torch.arange(samples, dtype=torch.int64), None, None
    )
    assert seen == [samples]

    context.scheduled_bs = 1
    assert decode.supports(
        torch.arange(samples), torch.arange(samples, dtype=torch.int64), None, None
    )
    assert seen == [samples, samples]

    context.scheduled_bs = 4
    assert not decode.supports(
        torch.arange(samples), torch.arange(samples, dtype=torch.int64), None, None
    )
    assert seen == [samples, samples]

    # q2 (MTP1) is not one of GLM5_QUERY_LENGTHS == (1, 4, 5, 6) the kernels
    # are built for -- unlike q4, which the widened gate now admits
    context.scheduled_bs = 2
    metadata.max_seqlen_q = 2
    assert not decode.supports(
        torch.arange(samples), torch.arange(samples, dtype=torch.int64), None, None
    )
    assert seen == [samples, samples]
