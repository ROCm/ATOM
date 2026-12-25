# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import json
import os
from types import SimpleNamespace

from atom.process_env import (
    dsv41_gfx1250_default_env,
    scoped_env,
    setup_dsv41_gfx1250_process,
)


def _write_hf_config(
    tmp_path, *, model_type="deepseek_v41", arch="DeepseekV41ForCausalLM"
):
    model_dir = tmp_path / model_type
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": model_type, "architectures": [arch]}),
        encoding="utf-8",
    )
    return str(model_dir)


def test_dep4_single_node_defaults_and_prefill_iod_off(tmp_path):
    model_dir = _write_hf_config(tmp_path)

    env_c128 = dsv41_gfx1250_default_env(
        model=model_dir,
        gfx_arch="gfx1250",
        tp_size=4,
        enable_expert_parallel=True,
        enable_dp_attention=True,
        kv_cache_dtype="fp4",
        max_num_seqs=64,
        speculative_method="dspark",
        num_speculative_tokens=5,
        dp_load_balance="least_requests",
        environ={"ATOM_FRONTEND_PREFIX_HASH": "1"},
    )
    assert env_c128["AITER_DEP4_PHASE2"] == "1"
    assert env_c128["ATOM_SHM_DP_COLLECTIVES"] == "1"
    assert env_c128["AITER_PREFILL_IOD"] == "0"
    assert env_c128["ATOM_DSV41_ATTN_MONO"] == "1"
    assert env_c128["ATOM_DSV41_ATTN_SANDWICH_IOD"] == "1"
    assert env_c128["ATOM_DSV41_MOE_PRE_MONO"] == "1"
    assert env_c128["ATOM_DP_LM_HEAD_MODE"] == "allgather"
    assert env_c128["ATOM_MORI_V2"] == "1"
    assert env_c128["MEGA_DISPATCH_WIRE"] == "fp4"
    assert env_c128["ATOM_SPEC_LOSSLESS_SAMPLING"] == "1"
    assert env_c128["ATOM_DP_SESSION_AFFINITY"] == "1"
    assert env_c128["HSA_ENABLE_SCRATCH_ASYNC_RECLAIM"] == "0"
    for incompatible_lb in ("share_cache", "prefix_spread"):
        env_lb = dsv41_gfx1250_default_env(
            model=model_dir,
            gfx_arch="gfx1250",
            tp_size=4,
            enable_expert_parallel=True,
            enable_dp_attention=True,
            kv_cache_dtype="fp4",
            max_num_seqs=64,
            dp_load_balance=incompatible_lb,
            environ={},
        )
        assert "ATOM_DP_SESSION_AFFINITY" not in env_lb
    for untouched_or_dead in (
        "ATOM_PREFILL_ADMIT",
        "ATOM_PREFILL_ADMIT_VERSION",
        "ATOM_PREFILL_DECODE_INTERVAL",
        "ATOM_DECODER_GRAPH_SIZES",
        "ATOM_TOKEN_GRAPH_SIZES",
        "ATOM_DP_LOGITS_PEER_EXCHANGE",
        "ATOM_DSPARK_Q_SKIP_B48",
        "ATOM_DSPARK_Q_POLICY",
        "AITER_S1F_FAST_POLL",
        "AITER_COMPACT_VEC_QUANT",
        "AITER_S1F_BLOCK_RUNS",
        "AITER_S1F_ANY_TILE",
        "AITER_TDM_COMPACT_ROUTE_UPTO",
        "AITER_TDM_COMPACT_ROUTE_SPEC",
        "ATOM_ENGRAM_UVA_COPY",
        "ATOM_DSV41_ROPE_HEAD_BLOCK",
        "AITER_MOE_LOC_PW",
        "AITER_S1F_MAX_RECV",
        "AITER_CUSTOM_AR_MIN_SIZE",
        "AITER_CUSTOM_AR_MAX_SIZE",
    ):
        assert untouched_or_dead not in env_c128

    env_c256 = dsv41_gfx1250_default_env(
        model=model_dir,
        gfx_arch="gfx1250-strict",
        tp_size=4,
        enable_expert_parallel=True,
        enable_dp_attention=True,
        kv_cache_dtype="fp4",
        max_num_seqs=128,
        speculative_method="dspark",
        num_speculative_tokens=5,
        environ={},
    )
    assert env_c256["AITER_PREFILL_IOD"] == "0"
    assert env_c256["ATOM_SHM_DP_COLLECTIVES"] == "1"


def test_dep4_multinode_disables_shm_collectives(tmp_path):
    model_dir = _write_hf_config(tmp_path)
    env = dsv41_gfx1250_default_env(
        model=model_dir,
        gfx_arch="gfx1250",
        tp_size=1,
        dp_size=8,
        dp_size_local=4,
        enable_expert_parallel=True,
        enable_dp_attention=True,
        kv_cache_dtype="fp4",
        max_num_seqs=128,
        environ={},
    )
    assert env["ATOM_SHM_DP_COLLECTIVES"] == "0"
    assert env["AITER_DEP4_PHASE2"] == "1"


def test_tp4_fp4kv_defaults_to_c16_stack_while_bf16_or_explicit_mono_keeps_pr4622(
    tmp_path,
):
    model_dir = _write_hf_config(tmp_path)

    c16_fp4 = dsv41_gfx1250_default_env(
        model=model_dir,
        gfx_arch="gfx1250",
        tp_size=4,
        kv_cache_dtype="fp4",
        max_num_seqs=64,
        speculative_method="dspark",
        num_speculative_tokens=5,
        environ={},
    )
    assert c16_fp4["ATOM_MONO_ENABLE"] == "0"
    assert c16_fp4["ATOM_C16_COMPACT"] == "1"
    assert c16_fp4["AITER_C16_PHASE2"] == "1"
    assert c16_fp4["AITER_PREFER_LAMPORT_PLAIN_AR"] == "1"
    assert c16_fp4["AITER_C16_FUSED_H16_INV_ROPE"] == "1"
    assert c16_fp4["AITER_PREFILL_IOD"] == "1"
    assert c16_fp4["HSA_ENABLE_SCRATCH_ASYNC_RECLAIM"] == "1"
    assert "ATOM_SPEC_LOSSLESS_SAMPLING" not in c16_fp4
    for dep4_only in (
        "HSA_USE_SVM",
        "HIP_FORCE_DEV_KERNARG",
        "HSA_ENABLE_SDMA",
        "ATOM_TOKEN_GRAPH_SIZES",
        "ATOM_ENGRAM_UVA",
        "ATOM_PREFILL_DECODE_INTERVAL",
    ):
        assert dep4_only not in c16_fp4

    # KV=bf16 keeps PR #4622 untouched
    assert (
        dsv41_gfx1250_default_env(
            model=model_dir,
            gfx_arch="gfx1250",
            tp_size=4,
            kv_cache_dtype="bf16",
            environ={},
        )
        == {}
    )

    # Explicit ATOM_MONO_ENABLE=1 keeps PR #4622 untouched even with KV=fp4
    assert (
        dsv41_gfx1250_default_env(
            model=model_dir,
            gfx_arch="gfx1250",
            tp_size=4,
            kv_cache_dtype="fp4",
            environ={"ATOM_MONO_ENABLE": "1"},
        )
        == {}
    )

    # Explicit ATOM_DSV41_TP4_MODE=pr4622 keeps PR #4622 untouched
    assert (
        dsv41_gfx1250_default_env(
            model=model_dir,
            gfx_arch="gfx1250",
            tp_size=4,
            kv_cache_dtype="fp4",
            environ={"ATOM_DSV41_TP4_MODE": "pr4622"},
        )
        == {}
    )

    # Explicit ATOM_C16_COMPACT=0 or AITER_C16_PHASE2=0 skips the whole TP4 block
    for opt_out_key in ("ATOM_C16_COMPACT", "AITER_C16_PHASE2"):
        assert (
            dsv41_gfx1250_default_env(
                model=model_dir,
                gfx_arch="gfx1250",
                tp_size=4,
                kv_cache_dtype="fp4",
                environ={opt_out_key: "0"},
            )
            == {}
        )

    # max_num_batched_tokens > 16384 skips compact TP4 defaults so PR #4622
    # stays enabled above compact_tp4's token ceiling.
    assert (
        dsv41_gfx1250_default_env(
            model=model_dir,
            gfx_arch="gfx1250",
            tp_size=4,
            kv_cache_dtype="fp4",
            max_num_batched_tokens=32768,
            environ={},
        )
        == {}
    )


def test_escape_hatches_and_non_gfx1250_or_non_dsv41_zero_change(tmp_path):
    dsv41_dir = _write_hf_config(tmp_path)
    other_dir = _write_hf_config(
        tmp_path, model_type="deepseek_v3", arch="DeepseekV3ForCausalLM"
    )

    # Individual =0 escape hatches are never overwritten
    escaped = dsv41_gfx1250_default_env(
        model=dsv41_dir,
        gfx_arch="gfx1250",
        tp_size=4,
        enable_expert_parallel=True,
        enable_dp_attention=True,
        max_num_seqs=128,
        environ={
            "ATOM_SHM_DP_COLLECTIVES": "0",
            "AITER_PREFILL_IOD": "0",
            "ATOM_DP_LOGITS_PEER_EXCHANGE": "0",
        },
    )
    assert "ATOM_SHM_DP_COLLECTIVES" not in escaped
    assert "AITER_PREFILL_IOD" not in escaped
    assert "ATOM_DP_LOGITS_PEER_EXCHANGE" not in escaped
    assert escaped["AITER_DEP4_PHASE2"] == "1"

    # Global kill-switch ATOM_DSV41_OPT=0
    assert (
        dsv41_gfx1250_default_env(
            model=dsv41_dir,
            gfx_arch="gfx1250",
            tp_size=4,
            enable_expert_parallel=True,
            environ={"ATOM_DSV41_OPT": "0"},
        )
        == {}
    )

    # Non-gfx1250 (gfx942 / gfx950) -> 100% zero change
    for arch in ("gfx942", "gfx950"):
        assert (
            dsv41_gfx1250_default_env(
                model=dsv41_dir,
                gfx_arch=arch,
                tp_size=4,
                enable_expert_parallel=True,
                enable_dp_attention=True,
                kv_cache_dtype="fp4",
                environ={},
            )
            == {}
        )

    # Non-DSV4.1 model on gfx1250 -> 100% zero change
    assert (
        dsv41_gfx1250_default_env(
            model=other_dir,
            gfx_arch="gfx1250",
            tp_size=4,
            enable_expert_parallel=True,
            enable_dp_attention=True,
            kv_cache_dtype="fp4",
            environ={},
        )
        == {}
    )


def test_setup_dsv41_gfx1250_process_skips_in_pytest_unless_opted_in():
    hf_cfg = SimpleNamespace(
        model_type="deepseek_v41", architectures=["DeepseekV41ForCausalLM"]
    )
    with scoped_env(ATOM_DSV41_OPT_IN_TESTS=None, AITER_DEP4_PHASE2=None):
        applied = setup_dsv41_gfx1250_process(
            hf_config=hf_cfg,
            gfx_arch="gfx1250",
            tp_size=4,
            enable_expert_parallel=True,
        )
        assert applied == {}
        assert "AITER_DEP4_PHASE2" not in os.environ

    with scoped_env(AITER_DEP4_PHASE2=None, ATOM_SHM_DP_COLLECTIVES=None):
        applied = setup_dsv41_gfx1250_process(
            hf_config=hf_cfg,
            gfx_arch="gfx1250",
            tp_size=4,
            enable_expert_parallel=True,
            _allow_in_pytest=True,
        )
        assert applied["AITER_DEP4_PHASE2"] == "1"
        assert os.environ["AITER_DEP4_PHASE2"] == "1"
        # Restore any other keys written inside this scoped test
        for key in applied:
            os.environ.pop(key, None)


def test_shared_expert_gate_up_silu_fallback_when_aiter_symbol_absent(monkeypatch):
    from aiter_stub import atom_without_aiter, importable

    ctx = atom_without_aiter() if not importable("aiter") else scoped_env()
    with ctx:
        import aiter.ops.triton.activation as act_mod

        from atom.models.deepseek_v4 import Expert

        monkeypatch.delattr(act_mod, "gate_up_silu_mxfp8_32", raising=False)
        fake_self = SimpleNamespace(
            quant_config=SimpleNamespace(quant_type=None),
            activation="silu",
            gate_up_proj=SimpleNamespace(
                weight=SimpleNamespace(shape=(2048, 5120), dtype="fp8")
            ),
        )
        assert Expert._gate_up_silu_applies(fake_self) is False


def test_moe_iod_relayout_gated_on_dsv41_and_disabled_for_preload_or_rapidserve(
    monkeypatch,
):
    from aiter_stub import atom_without_aiter, importable

    ctx = atom_without_aiter() if not importable("aiter") else scoped_env()
    with ctx:
        import torch

        from atom.model_ops import moe as moe_mod

        calls: list[bool] = []

        def fake_shuffle_ws(w, s, **_kwargs):
            calls.append(bool(_kwargs["allow_relayout"]))
            return w, s

        monkeypatch.setattr(
            moe_mod, "moe_shuffle_weight_scale", fake_shuffle_ws, raising=False
        )
        monkeypatch.setattr(
            moe_mod,
            "aiter_shuffle",
            SimpleNamespace(moe_shuffle_weight_scale=fake_shuffle_ws),
            raising=False,
        )
        monkeypatch.setattr(moe_mod, "atom_parameter", lambda t: t)

        def run_case(*, arch="DeepseekV41ForCausalLM", preload="off", rapidserve=False):
            calls.clear()
            atom_cfg = SimpleNamespace(
                hf_config=SimpleNamespace(architectures=[arch]),
                enable_rapidserve=rapidserve,
                eplb_enable=False,
                dp_logical_size=4,
                tensor_parallel_size=1,
            )
            monkeypatch.setattr(moe_mod, "get_current_atom_config", lambda: atom_cfg)
            with scoped_env(ATOM_PRELOAD=preload, ATOM_MONO_ENABLE="0"):
                method = object.__new__(moe_mod.Mxfp4MoEMethod)
                method.is_gfx1250 = True
                method.use_triton = False
                method.use_triton_ep = False
                method.use_triton_decode = False
                method.use_flydsl_herd = False
                method.fp8_activations = True
                method.fused_experts = None
                method.quant_type = None
                method.intermediate_size = 64
                method.num_experts = 2
                method.is_guinterleave = False
                method.moe = SimpleNamespace(
                    _compact_tp4=False,
                    moe_parallel_config=SimpleNamespace(
                        use_ep=True, tp_size=1, dp_size=4, pcp_merge=False
                    ),
                )
                layer = SimpleNamespace(
                    w13_weight=torch.zeros((2, 32, 32), dtype=torch.uint8),
                    w2_weight=torch.zeros((2, 32, 32), dtype=torch.uint8),
                    w13_weight_scale=torch.zeros((2, 2, 2), dtype=torch.uint8),
                    w2_weight_scale=torch.zeros((2, 2, 2), dtype=torch.uint8),
                    w13_bias=None,
                    w2_bias=None,
                    expert_mask=None,
                    hidden_size=64,
                    intermediate_size_per_partition=64,
                    top_k=1,
                    num_fused_shared_experts=0,
                    apply_router_weight_on_input=False,
                )
                method._process_weight_layout_after_loading(layer)
            return calls[:]

        assert run_case(
            arch="DeepseekV41ForCausalLM", preload="off", rapidserve=False
        ) == [True, True]
        assert run_case(
            arch="DeepseekV4ForCausalLM", preload="off", rapidserve=False
        ) == [False, False]
        assert run_case(
            arch="DeepseekV41ForCausalLM", preload="1", rapidserve=False
        ) == [False, False]
        assert run_case(
            arch="DeepseekV41ForCausalLM", preload="off", rapidserve=True
        ) == [False, False]
        with scoped_env(ATOM_DSV41_OPT="0"):
            assert run_case(
                arch="DeepseekV41ForCausalLM", preload="off", rapidserve=False
            ) == [False, False]
        monkeypatch.setattr("atom.plugin.prepare.is_plugin_mode", lambda: True)
        assert run_case(
            arch="DeepseekV41ForCausalLM", preload="off", rapidserve=False
        ) == [False, False]


def test_tp4_c16_gate_requires_unset_or_literal_one(tmp_path):
    model_dir = _write_hf_config(tmp_path)
    for bad_val in ("", "0", "true", "2"):
        for key in ("ATOM_C16_COMPACT", "AITER_C16_PHASE2"):
            env_out = dsv41_gfx1250_default_env(
                model=model_dir,
                gfx_arch="gfx1250",
                tp_size=4,
                pp_size=1,
                kv_cache_dtype="fp4",
                environ={key: bad_val},
            )
            assert "ATOM_MONO_ENABLE" not in env_out

    for good_env in ({}, {"ATOM_C16_COMPACT": "1", "AITER_C16_PHASE2": "1"}):
        env_ok = dsv41_gfx1250_default_env(
            model=model_dir,
            gfx_arch="gfx1250",
            tp_size=4,
            pp_size=1,
            kv_cache_dtype="fp4",
            environ=good_env,
        )
        assert env_ok.get("ATOM_MONO_ENABLE") == "0"


def test_opt_master_plugin_and_arch_gates_across_epilogue_postw4_and_draft_rtk(
    monkeypatch,
):
    from aiter_stub import atom_without_aiter, importable

    ctx = atom_without_aiter() if not importable("aiter") else scoped_env()
    with ctx:
        import torch

        from atom.models.deepseek_v41 import attention as attn_mod
        from atom.models.deepseek_v41 import dspark as dspark_mod
        from atom.models.deepseek_v41 import model as model_mod
        from atom.models.deepseek_v41 import moe as v41_moe_mod
        from atom.models.deepseek_v41 import runtime as rt_mod
        from atom.utils import envs

        with scoped_env(ATOM_DSV41_OPT=""):
            assert attn_mod.dsv41_opt_master_enabled() is True
            assert envs.ATOM_DSV41_OPT is True
        with scoped_env(ATOM_DSV41_OPT="0"):
            assert attn_mod.dsv41_opt_master_enabled() is False
            assert envs.ATOM_DSV41_OPT is False

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _d: SimpleNamespace(gcnArchName="gfx950:sramecc+:xnack-"),
        )
        assert attn_mod.dsv41_gfx1250_opt_active() is False
        assert dspark_mod.DeepseekV41DSpark._post_w4_active() is False

        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _d: SimpleNamespace(gcnArchName="gfx1250:sramecc+:xnack-"),
        )
        assert attn_mod.dsv41_gfx1250_opt_active() is True
        assert dspark_mod.DeepseekV41DSpark._post_w4_active() is True

        with scoped_env(ATOM_DSV41_OPT="0"):
            assert attn_mod.dsv41_gfx1250_opt_active() is False
            assert dspark_mod.DeepseekV41DSpark._post_w4_active() is False

        monkeypatch.setattr(attn_mod, "is_plugin_mode", lambda: True)
        assert attn_mod.dsv41_gfx1250_opt_active() is False
        assert dspark_mod.DeepseekV41DSpark._post_w4_active() is False
        monkeypatch.setattr(attn_mod, "is_plugin_mode", lambda: False)

        # Block._can_arm_combine_epilogue honors OPT=0, plugin mode, and non-gfx1250
        monkeypatch.setattr(model_mod, "arm_combine_mhc_epilogue", lambda *a, **k: None)
        monkeypatch.setattr(model_mod, "mhc_post_supported", lambda *a, **k: True)
        fake_blk = object.__new__(model_mod.Block)
        fake_blk.ffn = SimpleNamespace(tp_size=1)
        x = SimpleNamespace(is_contiguous=lambda: True)
        res = SimpleNamespace(
            device=0,
            is_cuda=True,
            is_contiguous=lambda: True,
            shape=(4, 4, 5120),
            dtype=torch.bfloat16,
        )
        assert fake_blk._can_arm_combine_epilogue(x, res, 1) is True
        with scoped_env(ATOM_DSV41_OPT="0"):
            assert fake_blk._can_arm_combine_epilogue(x, res, 1) is False
        monkeypatch.setattr(attn_mod, "is_plugin_mode", lambda: True)
        assert fake_blk._can_arm_combine_epilogue(x, res, 1) is False
        monkeypatch.setattr(attn_mod, "is_plugin_mode", lambda: False)

        # RuntimeBlock.ffn_forward bypasses _ffn_forward_fused_epilogue on plugin or OPT=0
        called = []
        monkeypatch.setattr(
            model_mod.Block,
            "ffn_forward",
            lambda self, *args: called.append("super") or "super_ret",
        )
        rt_blk = object.__new__(rt_mod.RuntimeBlock)
        rt_blk._fuse_combine_ep_mode = 1
        rt_blk._is_non_gfx1250 = False
        rt_blk._ffn_forward_fused_epilogue = (
            lambda *args: called.append("ep") or "ep_ret"
        )
        with scoped_env(ATOM_DSV41_OPT="0"):
            assert rt_blk.ffn_forward(1, 2, 3, 4, 5) == "super_ret"
        monkeypatch.setattr(rt_mod, "is_plugin_mode", lambda: True)
        assert rt_blk.ffn_forward(1, 2, 3, 4, 5) == "super_ret"
        monkeypatch.setattr(rt_mod, "is_plugin_mode", lambda: False)

        # _draft_rtk_eligible_for rejects plugin mode even when all other checks pass
        monkeypatch.setattr(v41_moe_mod, "try_dspark_rtk_gfx1250", lambda **k: None)
        monkeypatch.setattr(v41_moe_mod, "_text_only_step", lambda: True)
        monkeypatch.setattr(
            v41_moe_mod,
            "get_forward_context",
            lambda: SimpleNamespace(context=SimpleNamespace(is_prefill=False)),
        )
        fake_layer = SimpleNamespace(
            _is_draft_layer=True,
            gate=SimpleNamespace(weight=torch.empty((128, 5120))),
            experts=SimpleNamespace(_shared_in_expert=None, balance_router_logits=None),
            _c16=False,
            _use_comm_fused_dispatch=False,
        )
        monkeypatch.setattr(v41_moe_mod, "is_plugin_mode", lambda: True)
        assert v41_moe_mod._draft_rtk_eligible_for(fake_layer, 8) is False
