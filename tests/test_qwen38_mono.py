# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen3.8-Flash-Next mono: which deployments and steps it serves and its host-side contracts. The step prep
launches, the programs' launches, the fallback draft attention's wiring and the PLE n-gram host table are
tests/gpu/test_qwen38_mono.py."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch
from qwen38_mono_helpers import _config_json, _fwd, _qsa

from atom.models.qwen38.mono import config as mono_config
from atom.models.qwen38.mono import dispatch, step_meta
from atom.models.qwen38.mono.kernels.weights import aiter_moe
from atom.models.qwen38.mono.kernels.weights.source import (
    LayoutError,
    WeightSpec,
    check,
)
from atom.mono.runtime import deployment
from atom.mono.runtime.consensus import MonoUnsupported

_HF = {
    "num_hidden_layers": 48,
    "hidden_size": 2560,
    "vocab_size": 248320,
    "hc_count": 4,
    "hc_lowrank": 320,
    "num_experts": 512,
    "num_experts_per_tok": 10,
    "moe_intermediate_size": 640,
    "shared_expert_intermediate_size": 640,
    "layer_types": [
        "qwen_sparse_attention" if i % 4 == 3 else "linear_attention" for i in range(48)
    ],
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 48,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "num_attention_heads": 24,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "ple_layer_ids": [2],
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "rms_norm_eps": 1e-6,
    "hidden_act": "silu",
    "mamba_ssm_dtype": "float32",
    "output_gate_type": "sigmoid",
}
_QUANT = {
    "quant_method": "quark",
    "global_quant_config": {
        "weight": {"dtype": "fp4"},
        "input_tensors": {"dtype": "fp4"},
    },
    "layer_quant_config": {},
}


def _atom_config(**overrides):
    """Configuration F as a worker sees it."""
    fields = {
        "tensor_parallel_size": 1,
        "enable_expert_parallel": False,
        "enable_dp_attention": False,
        "parallel_config": SimpleNamespace(data_parallel_size=1),
        "pipeline_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "is_multinode_tp": False,
        "enable_tbo": False,
        "enable_tbo_decode": False,
        "enable_return_routed_experts": False,
        "compilation_config": SimpleNamespace(level=3, cudagraph_mode=None),
        "kv_cache_dtype": "fp8",
        "index_cache_dtype": "bf16",
        "kv_cache_block_size": 64,
        "speculative_config": SimpleNamespace(method="mtp", num_speculative_tokens=3),
        "quant_config": SimpleNamespace(quant_method="quark", hf_quant_config=_QUANT),
        "torch_dtype": torch.bfloat16,
        "hf_config": SimpleNamespace(**_HF),
        "max_model_len": 262144,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setattr(deployment, "_gfx", lambda: "gfx950")
    monkeypatch.setattr(deployment, "is_vllm", lambda: False)
    monkeypatch.setattr(deployment, "is_sglang", lambda: False)
    monkeypatch.setenv("ATOM_MONO_ENABLE", "1")
    monkeypatch.setenv("ATOM_ENABLE_REPLAYSSM", "0")
    monkeypatch.setenv("ATOM_GDN_SSM_DTYPE", "fp32")
    monkeypatch.delenv("ATOM_QSA_DRAFT_KV_BF16", raising=False)


@pytest.mark.parametrize("replayssm", ["0", "1", None])
def test_configuration_f_is_served_on_either_verify(native, monkeypatch, replayssm):
    """ReplaySSM (ATOM's default under MTP, unset) and the classic verify alike."""
    if replayssm is None:
        monkeypatch.delenv("ATOM_ENABLE_REPLAYSSM")
    else:
        monkeypatch.setenv("ATOM_ENABLE_REPLAYSSM", replayssm)
    assert mono_config.config_refusal(_atom_config()) is None
    offload = {"kv_connector": "lmcache_offload", "kv_role": "offload"}
    assert mono_config.config_refusal(_atom_config(kv_transfer_config=offload)) is None


@pytest.mark.parametrize("value", ["fp16", "bf16"])
def test_the_kda_state_switch_leaves_mono_on(native, monkeypatch, value):
    """ATOM_GDN_SSM_DTYPE sets the Kimi / GLM KDA state pool; Qwen3.8's pool (and
    Mono's state loads / stores) follow mamba_ssm_dtype, so the switch refuses nothing.
    """
    monkeypatch.setenv("ATOM_GDN_SSM_DTYPE", value)
    assert mono_config.config_refusal(_atom_config()) is None


@pytest.mark.parametrize(
    "name", ["LMCache_Offload", "LMCacheOffloadConnector", "LMCacheConnectorV1"]
)
def test_the_offload_connector_is_served_under_any_name_the_factory_builds(
    native, name
):
    offload = {"kv_connector": name, "kv_role": "offload"}
    assert mono_config.config_refusal(_atom_config(kv_transfer_config=offload)) is None


@pytest.mark.parametrize(
    "overrides,reason",
    [
        ({"tensor_parallel_size": 8}, "TP 8"),
        ({"speculative_config": None}, "MTP3"),
        ({"kv_cache_dtype": "bf16"}, "KV / index caches"),
        ({"kv_cache_block_size": 16}, "KV block 16"),
        (
            {"quant_config": SimpleNamespace(quant_method="fp8", hf_quant_config={})},
            "Quark MXFP4",
        ),
        (
            {"hf_config": SimpleNamespace(**(_HF | {"ple_layer_ids": [3]}))},
            "PLE layers",
        ),
        # the draft heads are built for the one vocabulary
        (
            {"hf_config": SimpleNamespace(**(_HF | {"vocab_size": 151936}))},
            "vocabulary",
        ),
        # a connector whose kernels can hold the CUs the resident programs wait on
        ({"kv_transfer_config": {"kv_connector": "moriio"}}, "KV connector moriio"),
        ({"enable_return_routed_experts": True}, "routed-expert capture"),
    ],
)
def test_other_deployments_are_refused(native, overrides, reason):
    config = _atom_config(**overrides)
    assert reason in mono_config.config_refusal(config)
    assert not mono_config.refused_by_switch_only(config)


@pytest.mark.parametrize("family", ["qwen_fp8block", None])
def test_the_block_fp8_checkpoint_is_refused_under_the_weight_cache(
    native, monkeypatch, family
):
    """The block-FP8 experts are extended in place: under ATOM_PRELOAD the daemon would keep every mapped original as
    well. The Quark checkpoint is served there."""
    monkeypatch.setenv("ATOM_PRELOAD", "1")
    if family:
        monkeypatch.setattr(mono_config, "checkpoint_family", lambda c: family)
        assert "ATOM_PRELOAD" in mono_config.config_refusal(_atom_config())
    else:
        assert mono_config.config_refusal(_atom_config()) is None


def test_a_compute_partition_is_refused(native, monkeypatch):
    monkeypatch.setattr(deployment, "_cu_count", lambda: 128)
    assert "128 CUs" in mono_config.config_refusal(_atom_config())


@pytest.mark.parametrize(
    "env,value,reason",
    [
        ("ATOM_MONO_ENABLE", "0", "ATOM_MONO_ENABLE"),
        ("ATOM_REPLAYSSM_CACHE_LEN", "128", "ATOM_REPLAYSSM_CACHE_LEN"),
        ("ATOM_QSA_DRAFT_KV_BF16", "0", "draft caches"),
    ],
)
def test_engine_switches_are_checked(native, monkeypatch, env, value, reason):
    monkeypatch.setenv(env, value)
    if env == "ATOM_REPLAYSSM_CACHE_LEN":
        monkeypatch.delenv(
            "ATOM_ENABLE_REPLAYSSM"
        )  # (the capacity matters under ReplaySSM only)
    assert reason in mono_config.config_refusal(_atom_config())
    # a served deployment missing only an engine switch is warned about at install
    assert mono_config.refused_by_switch_only(_atom_config()) == (
        env != "ATOM_MONO_ENABLE"
    )


@pytest.mark.parametrize("ssm", ["float32", "bfloat16"])
def test_install_reads_a_hub_id_checkpoint_from_its_local_directory(
    native, monkeypatch, tmp_path, ssm
):
    """``--model`` may be a hub id: the installer resolves the directory once and hands it to every reader (the
    geometry, the drafter's layer, the target's layers), and wraps the target and the drafter. The geometry gets
    the GDN state dtype ATOM's pool stores (``hf_config``'s, an --hf-overrides one included).
    """

    hub_id, seen, served, families = "amd/Qwen3.8-Flash-Next-Quark-MXFP4", [], [], []
    monkeypatch.setattr(
        dispatch, "local_model_dir", lambda m: str(tmp_path) if m == hub_id else m
    )

    def load_geometry(checkpoint, mamba_ssm_dtype):
        seen.append(checkpoint)
        served.append(mamba_ssm_dtype)
        return "geo"

    monkeypatch.setattr(dispatch, "load_geometry", load_geometry)
    # the target's programs and weights follow the checkpoint family the configuration names
    monkeypatch.setattr(dispatch, "checkpoint_family", lambda c: "family-of-config")

    class Runner:
        def __init__(self, *args, **kwargs):
            seen.append(args[-1])

    class Target(Runner):
        def __init__(self, *args, family, **kwargs):
            super().__init__(*args, **kwargs)
            families.append(family)

    class Wrapped:
        def __init__(self, draft, runner):
            self.draft, self.runner = draft, runner

    # (the runners, the drafter and ATOM's MTP model need a GPU: stand-ins record what they are given)
    def module(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)

    mtp = type("Qwen4ExpMTP", (), {})
    module("atom.models.qwen38.mono.runner", TargetRunner=Target)
    module("atom.models.qwen38.mono.draft_runner", DraftRunner=Runner)
    module("atom.models.qwen38.mono.draft_model", MonoDraftModel=Wrapped)
    module("atom.models.qwen4_exp_mtp", Qwen4ExpMTP=mtp)
    draft = mtp()
    draft.model = SimpleNamespace()
    drafter = SimpleNamespace(model=draft)
    hf = SimpleNamespace(**{**_HF, "mamba_ssm_dtype": ssm})
    out = dispatch.install_mono_decode(
        torch.nn.Module(), _atom_config(model=hub_id, hf_config=hf), drafter
    )
    assert isinstance(out, dispatch.MonoTargetModel)
    assert isinstance(drafter.model, Wrapped) and drafter.model.draft is draft
    assert seen == [str(tmp_path)] * 3
    assert served == [ssm]
    assert families == ["family-of-config"]


def test_install_refused_by_what_the_loaded_parts_show_leaves_both_models(
    native, monkeypatch
):
    """A refusal only the loaded weights, aiter's configuration or the compiled heads show (``MonoUnsupported`` from
    a runner) leaves the target and the drafter as loaded: nothing is installed before every part is built.
    """

    monkeypatch.setattr(dispatch, "local_model_dir", lambda m: m)
    monkeypatch.setattr(dispatch, "load_geometry", lambda d, *_: "geo")

    class Runner:
        def __init__(self, *args, **kwargs):
            pass

    class Refused:
        def __init__(self, *args, **kwargs):
            raise MonoUnsupported("draft expert stages")

    def module(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)

    mtp = type("Qwen4ExpMTP", (), {})
    module("atom.models.qwen38.mono.runner", TargetRunner=Refused)
    module("atom.models.qwen38.mono.draft_runner", DraftRunner=Runner)
    module("atom.models.qwen38.mono.draft_model", MonoDraftModel=lambda d, r: (d, r))
    module("atom.models.qwen4_exp_mtp", Qwen4ExpMTP=mtp)
    draft = mtp()
    draft.model = SimpleNamespace()
    drafter = SimpleNamespace(model=draft)
    target = torch.nn.Module()
    config = _atom_config(model="/data/qwen38")
    assert dispatch.install_mono_decode(target, config, drafter) is target
    assert drafter.model is draft


@pytest.mark.parametrize(
    "fwd,rows,replayssm,served",
    [
        (_fwd(1), 4, False, 1),
        (_fwd(4, idx_rows=8), 16, False, 4),  # a wider slot table
        (_fwd(2, replayssm=True), 8, True, 2),
        (_fwd(5), 20, False, None),  # concurrency > 4: Native
        (_fwd(2), 6, False, None),  # not SPEC rows a request
        (_fwd(2, prefill=True), 8, False, None),
        (_fwd(2, decodes=1), 8, False, None),  # a mixed decode
        (_fwd(2, spec=2), 8, False, None),  # another slot table
        # not the verify the kernels were built for
        (_fwd(2, replayssm=True), 8, False, None),
        (_fwd(2), 8, True, None),
    ],
)
def test_verify_steps_served(fwd, rows, replayssm, served):
    assert (
        step_meta.verify_step(fwd, rows, mono_config.BATCHES, replayssm=replayssm)
        == served
    )


def test_target_puts_fill_every_metadata_arg_but_the_selection():
    batch, width = 2, 8
    m = step_meta.meta_buffers(batch, 4, width, 16, "cpu")
    table = torch.arange(batch * (width + 3), dtype=torch.int32).view(batch, width + 3)[
        :, :width
    ]
    meta = step_meta.StepMeta(
        batch,
        torch.tensor([True, False]),
        table,
        torch.tensor([9, 9], dtype=torch.int32),
        torch.tensor([3, 4], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([5, 6], dtype=torch.int32),
        torch.arange(8, dtype=torch.int32).view(2, 4),
        rope_off=torch.tensor([0, -900], dtype=torch.int32),
    )
    puts = {id(p.dst): p for p in step_meta.target_puts(m, meta)}
    assert set(puts) == {
        id(v) for k, v in m.items() if k not in ("sel", "h1_mem", "stage")
    }
    assert puts[id(m["seq_lens"])].sub == 4 and puts[id(m["seq_lens"])].fill == 0
    assert not puts[id(m["gdn.conv_off"])].masked
    bt = puts[id(m["block_table"])]
    assert (bt.group, bt.inner, bt.stride) == (width, width, width + 3)
    assert puts[id(m["gdn.ssm_write"])].group == 4
    assert puts[id(m["rope_off"])].fill == 0


def test_draft_rows_must_be_consecutive_block_table_slots():
    table = [[7, 3], [2, 5]]  # two requests, block 4
    positions = [1, 2, 3, 4, 2, 3, 4, 5]
    slots = [
        7 * 4 + 1,
        7 * 4 + 2,
        7 * 4 + 3,
        3 * 4 + 0,
        2 * 4 + 2,
        2 * 4 + 3,
        5 * 4 + 0,
        5 * 4 + 1,
    ]
    assert step_meta.draft_rows_error(positions, slots, table, 4, 2, 4) is None
    assert (
        step_meta.draft_rows_error(positions, slots[:-1] + [0], table, 4, 2, 4)
        is not None
    )
    assert (
        step_meta.draft_rows_error([1, 2, 4, 5, 2, 3, 4, 5], slots, table, 4, 2, 4)
        is not None
    )


def test_pools_refuse_another_layout_or_dtype():
    from atom.models.qwen38.mono.kernels.geometry import G

    blocks, bs, raw_rows_per_page = 3, 64, 16
    kv = torch.zeros(blocks, bs, 2, 256, dtype=torch.bfloat16)
    raw = torch.zeros(blocks, raw_rows_per_page, 1, 128, dtype=torch.bfloat16)
    cmp = torch.zeros(blocks, bs // 4, 1, 128, dtype=torch.bfloat16)
    step_meta.QSAPools(G, kv, kv.clone(), raw, cmp, raw_rows_per_page=raw_rows_per_page)
    # The rows the kernels address (``Kernels.raw_rows_per_page``), not the environment: a raw cache of whole pages is not the
    # windowed one they address, and the other way round.
    whole = torch.zeros(blocks, bs, 1, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="index_raw"):
        step_meta.QSAPools(
            G, kv, kv.clone(), whole, cmp, raw_rows_per_page=raw_rows_per_page
        )
    with pytest.raises(ValueError, match="index_raw"):
        step_meta.QSAPools(G, kv, kv.clone(), raw, cmp, raw_rows_per_page=bs)
    step_meta.QSAPools(G, kv, kv.clone(), whole, cmp, raw_rows_per_page=bs)
    fp8 = kv.to(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="fp32 k_scale"):
        step_meta.QSAPools(
            G, fp8, fp8.clone(), raw, cmp, raw_rows_per_page=raw_rows_per_page
        )
    scale = torch.ones(blocks, bs, 2)
    step_meta.QSAPools(
        G,
        fp8,
        fp8.clone(),
        raw,
        cmp,
        scale,
        scale.clone(),
        raw_rows_per_page=raw_rows_per_page,
    )
    with pytest.raises(ValueError, match="index_cmp"):
        step_meta.QSAPools(
            G,
            kv,
            kv.clone(),
            raw,
            cmp[:, :8].contiguous(),
            raw_rows_per_page=raw_rows_per_page,
        )
    rope = torch.zeros(blocks, bs, 1, 3, dtype=torch.int64)
    step_meta.QSAPools(
        G,
        kv,
        kv.clone(),
        raw,
        cmp,
        rope_positions=rope,
        raw_rows_per_page=raw_rows_per_page,
    )
    with pytest.raises(ValueError, match="rope_positions"):
        step_meta.QSAPools(
            G,
            kv,
            kv.clone(),
            raw,
            cmp,
            rope_positions=rope.int(),
            raw_rows_per_page=raw_rows_per_page,
        )
    conv = torch.zeros(5, 6, G.conv_dim, dtype=torch.bfloat16)
    pools = step_meta.GDNPools(G.gdn, conv, torch.zeros(5, 48, 128, 128))
    pools.check_window(4)
    # a channel-major pool, or a view of the token-major one, is not what the kernels read
    for other in (conv.transpose(1, 2).contiguous(), conv.transpose(1, 2)):
        with pytest.raises(ValueError, match="unsupported conv pool"):
            step_meta.GDNPools(G.gdn, other, torch.zeros(5, 48, 128, 128))
    with pytest.raises(ValueError, match="dense"):  # every other slot of a wider pool
        step_meta.GDNPools(
            G.gdn, conv.repeat(2, 1, 1)[::2], torch.zeros(5, 48, 128, 128)
        )
    with pytest.raises(ValueError, match="conv rows"):
        pools.check_window(1)
    with pytest.raises(ValueError, match="state pool is torch.bfloat16"):
        step_meta.GDNPools(
            G.gdn, conv, torch.zeros(5, 48, 128, 128, dtype=torch.bfloat16)
        )
    # ReplaySSM: ATOM's record buffers of the layer and the cursor
    rec = (
        torch.zeros(5, 48, 16, 128, dtype=torch.bfloat16),
        torch.zeros(5, 48, 16, 128, dtype=torch.bfloat16),
        torch.zeros(5, 48, 16),
    )
    cursor = torch.zeros(5, dtype=torch.int32)
    ssm = torch.zeros(5, 48, 128, 128)
    assert step_meta.GDNPools(G.gdn, conv, ssm, rec, cursor).replay == 16
    assert step_meta.GDNPools(G.gdn, conv, ssm).replay == 0
    with pytest.raises(ValueError, match="ReplaySSM records"):
        step_meta.GDNPools(
            G.gdn, conv, ssm, (rec[0], rec[1], rec[2].bfloat16()), cursor
        )
    with pytest.raises(ValueError, match="cursor"):
        step_meta.GDNPools(G.gdn, conv, ssm, rec, None)


@pytest.mark.parametrize("gate_up", [False, True])
def test_expert_layout_checks_reject_dirty_padding(gate_up):
    """Bind-time checks of ATOM's shuffled, padded A8W4 experts reach the padding lanes."""
    experts, stored_n, stored_k, used_n, used_k = 3, 128, 256, 64, 128
    weights = torch.zeros(experts, stored_n, stored_k // 2, dtype=torch.uint8)
    scales = torch.zeros(experts, stored_n, stored_k // 32, dtype=torch.uint8)
    for expert in range(experts):
        ranges = (
            [(0, used_n)]
            if not gate_up
            else [(0, used_n // 2), (stored_n // 2, stored_n // 2 + used_n // 2)]
        )
        for lo, hi in ranges:
            weights[expert, lo:hi, : used_k // 2] = 17 + expert
            scales[expert, lo:hi, : used_k // 32] = (
                torch.arange(1, used_k // 32 + 1) + expert * 11
            )
    weights = aiter_moe.shuffle_weight(weights, gate_up)
    scales = aiter_moe.shuffle_scale(
        scales.reshape(-1, stored_k // 32), experts, gate_up
    )
    params = (("gate_up", gate_up), ("n", used_n), ("k", used_k), ("experts", experts))
    weight_spec = WeightSpec(
        "weights", "aiter.a8w4.moe", tuple(weights.shape), (torch.uint8,), params=params
    )
    scale_spec = WeightSpec(
        "scales", "aiter.e8m0.moe", tuple(scales.shape), (torch.uint8,), params=params
    )
    check(weights, weight_spec)
    check(scales, scale_spec)
    weights[-1].view(-1)[-1] = 1
    with pytest.raises(LayoutError, match="padding"):
        check(weights, weight_spec)
    scales[-1, -1] = 1
    with pytest.raises(LayoutError, match="padding"):
        check(scales, scale_spec)


# ------------------------------------------------------------------ the fallback draft's QSA attention path


@pytest.mark.parametrize("requests", [1, 6])
@pytest.mark.parametrize("query_length", [1, 4])
def test_fallback_draft_attention_path(requests, query_length):
    """Decode rows of one or SPEC a request take the fused path only with the three-axis RoPE position cache: a
    text-only pool has none (the fused index preparation reads it), so ATOM's module serves it; six requests are
    past the draft program, where serving reached this path."""
    rows, fused = requests * query_length, step_meta.draft_attention_fused
    qsa, module = _qsa(requests), _qsa_module()
    assert fused(qsa, False, True, rows, module)
    assert not fused(qsa, False, True, rows, _qsa_module(rope_position_cache=None))
    assert not fused(qsa, True, True, rows, module)
    assert not fused(None, False, True, rows, module)
    assert not fused(qsa, False, True, rows + 1, module)


def _qsa_module(**fields):
    """ATOM's QSA module as the fused path reads it: BF16 draft caches, a ratio-4 indexer over 128-dim heads."""
    module = {
        "rope_position_cache": object(),
        "compressed_key_scale": None,
        "k_scale_cache": None,
        "indexer": SimpleNamespace(compress_ratio=4, index_head_dim=128),
    }
    module.update(fields)
    return SimpleNamespace(**module)


@pytest.mark.parametrize(
    "is_draft, fields",
    [
        (False, {}),
        (True, {"compressed_key_scale": object()}),
        (True, {"k_scale_cache": object()}),
        (True, {"indexer": SimpleNamespace(compress_ratio=2, index_head_dim=128)}),
        (True, {"indexer": SimpleNamespace(compress_ratio=4, index_head_dim=64)}),
    ],
)
def test_fallback_draft_attention_keeps_the_module_outside_its_arithmetic(
    is_draft, fields
):
    """A target pass, an FP8 draft cache (its key scales) or another indexer is a step the fused path is not written
    for: ATOM's module serves it, not an assertion."""
    module = _qsa_module(**fields)
    assert not step_meta.draft_attention_fused(_qsa(1), False, is_draft, 4, module)


@pytest.mark.parametrize(
    "ssm,refused", [("float32", False), ("bfloat16", False), ("float16", True)]
)
def test_the_gdn_state_dtypes_mono_serves(native, ssm, refused):
    """The checkpoint's fp32 state, and a bf16 one (``--hf-overrides
    '{"mamba_ssm_dtype": "bfloat16"}'``, as SGLang and TokenSpeed serve it)."""
    hf = SimpleNamespace(**{**_HF, "mamba_ssm_dtype": ssm})
    why = mono_config.config_refusal(_atom_config(hf_config=hf))
    if refused:
        assert why is not None and "GDN state dtype" in why
    else:
        assert why is None


@pytest.mark.parametrize(
    "in_file,served,want",
    [
        ("float32", "float32", torch.float32),
        ("float32", "bfloat16", torch.bfloat16),
        ("bfloat16", "bfloat16", torch.bfloat16),
        ("bfloat16", "float32", torch.float32),
    ],
)
def test_geometry_takes_the_served_gdn_state_dtype(in_file, served, want):
    """The served ``mamba_ssm_dtype`` (``hf_config``'s: the file's, or an
    --hf-overrides one), not the file's, is the GDN geometry's state dtype: the
    state pool ATOM allocates (the GDN core's slot size and state loads / stores
    follow it: tests/compile_only/test_qwen38_mono_gdn_plan.py)."""
    from atom.models.qwen38.mono.kernels.geometry import geometry

    geo = geometry(_config_json(in_file), served)
    assert geo.gdn.state_dtype == want


def test_geometry_refuses_another_gdn_state_dtype():
    from atom.models.qwen38.mono.kernels.geometry import geometry

    with pytest.raises(ValueError, match="mamba_ssm_dtype"):
        geometry(_config_json("float32"), "float16")


def test_mono_reads_the_state_pools_dtype_table():
    """One table decides the served GDN state dtypes: the state pool's builder
    allocates from it, and Mono's refusal and geometry read the same object."""
    from atom.model_ops.qwen4_exp import qsa_cache_rules
    from atom.models.qwen38.mono.kernels import geometry

    assert geometry.GDN_STATE_DTYPES is qsa_cache_rules.GDN_STATE_DTYPES
    assert mono_config.GDN_STATE_DTYPES is qsa_cache_rules.GDN_STATE_DTYPES
