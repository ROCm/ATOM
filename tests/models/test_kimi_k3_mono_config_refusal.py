# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""K3 mono refuses a checkpoint whose MoE router is not the one it bakes.

`kernels/stages/moe.py`'s route stage does not read `moe_router_activation_func`
or `moe_renormalize`: it scores with sigmoid and renormalizes the pre-bias
sigmoids by an IEEE `1 / sum`, full stop. The production path reads both off
the config and hands them to `FusedMoE` (`kimi_k3/model.py`). Today's shipped
`moonshotai/Kimi-K3` is sigmoid + renormalize, so these refusals are latent --
they fix no live miscomputation. They exist because the failure they prevent is
silent: a softmax checkpoint scored as sigmoid, or unnormalized routing weights
normalized anyway, is a different model with no error raised anywhere.
"""

from types import SimpleNamespace

import pytest

from atom.models.kimi_k3.mono import config as k3_config
from atom.models.kimi_k3.mono.config import (
    ATTN_RES_BLOCK,
    CONV_WIDTH,
    EXPERTS,
    HEAD_DIM,
    HIDDEN,
    KDA_HEADS,
    LATENT,
    MOE_INTER,
    SHARED_EXPERTS,
    SITU_BETA,
    SITU_LINEAR_BETA,
    TOPK,
    config_refusal,
)
from atom.mono.plan.execution import BLOCKS
from atom.mono.runtime import deployment
from atom.spec_decode.block_drafter import (
    DFLASH2_BLOCK_DRAFTER,
    DSPARK_BLOCK_DRAFTER,
)


def _block_profile(method):
    return (
        DSPARK_BLOCK_DRAFTER
        if method == "dspark"
        else DFLASH2_BLOCK_DRAFTER if method == "dflash" else None
    )


def _hf_config(**overrides):
    fields = {
        "hidden_size": HIDDEN,
        "linear_num_key_heads": KDA_HEADS,
        "linear_key_head_dim": HEAD_DIM,
        "linear_attn_config": {
            "short_conv_kernel_size": CONV_WIDTH,
            "use_full_rank_gate": True,
            "gate_lower_bound": 0.0,
        },
        "attn_res_block_size": ATTN_RES_BLOCK,
        "num_experts": EXPERTS,
        "num_experts_per_token": TOPK,
        "moe_intermediate_size": MOE_INTER,
        "num_shared_experts": SHARED_EXPERTS,
        "routed_expert_hidden_size": LATENT,
        "latent_moe_use_norm": True,
        "routed_scaling_factor": 1.0,
        "num_expert_group": 1,
        # what moonshotai/Kimi-K3 actually ships
        "moe_router_activation_func": "sigmoid",
        "moe_renormalize": True,
        "activation_situ_beta": SITU_BETA,
        "activation_situ_linear_beta": SITU_LINEAR_BETA,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _atom_config(**hf_overrides):
    return SimpleNamespace(
        hf_config=_hf_config(**hf_overrides),
        tensor_parallel_size=8,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        pipeline_parallel_size=1,
        enable_expert_parallel=False,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        is_multinode_tp=False,
        enable_tbo=False,
        enable_tbo_decode=False,
        kv_transfer_config=None,
        compilation_config=SimpleNamespace(
            level=3,
            cudagraph_mode=SimpleNamespace(uses_tr_hybrid=lambda: False),
        ),
        speculative_config=SimpleNamespace(
            method="dspark",
            num_speculative_tokens=3,
            block_drafter_profile=DSPARK_BLOCK_DRAFTER,
        ),
    )


@pytest.fixture
def servable(monkeypatch):
    """Everything outside the model config already satisfied, so
    `config_refusal` is reporting on the checkpoint and nothing else."""
    monkeypatch.setattr(deployment, "is_vllm", lambda: False)
    monkeypatch.setattr(deployment, "is_sglang", lambda: False)
    monkeypatch.setattr(deployment, "_cu_count", lambda: BLOCKS)
    monkeypatch.setattr(k3_config.envs, "ATOM_MONO_ENABLE", True)
    monkeypatch.setattr(k3_config.envs, "ATOM_GDN_SSM_DTYPE", "fp32")
    monkeypatch.setattr(k3_config.envs, "ATOM_ENABLE_REPLAYSSM", False)


def test_the_shipped_k3_router_is_served(servable):
    # sigmoid + renormalize -- so the two refusals below are latent today, and
    # this is the assertion that keeps them latent.
    assert config_refusal(_atom_config()) is None


def test_a_deployment_without_a_drafter_is_served_as_plain_decode(
    servable, monkeypatch
):
    # ReplaySSM only matters to a verify step's slot table; left at its
    # default it must not turn a drafter-less deployment away
    monkeypatch.setattr(k3_config.envs, "ATOM_ENABLE_REPLAYSSM", None)
    atom_config = _atom_config()
    atom_config.speculative_config = None
    assert config_refusal(atom_config) is None


def test_a_replayssm_deployment_is_served(servable, monkeypatch):
    # K1 rebuilds a request's state from its checkpoint and records
    # (``KdaPreBuild.replay_cap``) rather than reading per-token snapshots
    monkeypatch.setattr(k3_config.envs, "ATOM_ENABLE_REPLAYSSM", True)
    assert config_refusal(_atom_config()) is None


def test_decode_context_parallelism_is_served(servable):
    # the kernels run no attention: the MLA layers keep the KV split
    atom_config = _atom_config()
    atom_config.decode_context_parallel_size = 8
    assert config_refusal(atom_config) is None


@pytest.mark.parametrize("connector", ["lmcache_mp", "lmcache_offload", "multi"])
def test_lmcache_mp_can_run_beside_k3_and_shared_dsa_mono(servable, connector):
    from atom.mono.dsa_indexer.dispatch import config_refusal as dsa_refusal

    atom_config = _atom_config()
    atom_config.kv_transfer_config = {"kv_connector": connector}
    expected = None if connector == "lmcache_mp" else f"KV connector {connector}"
    assert config_refusal(atom_config) == expected
    assert dsa_refusal(atom_config) == expected


def test_other_mono_models_still_refuse_decode_context_parallelism(servable):
    from atom.models.kimi_k3.mono.config import SUPPORTED_TP, Dims

    atom_config = _atom_config()
    atom_config.decode_context_parallel_size = 8
    checks = deployment.common_refusals(atom_config, Dims, SUPPORTED_TP)
    assert deployment.first_refusal(checks) == "decode CP"


@pytest.mark.parametrize(
    "tbo, tbo_decode, refuse_prefill_tbo, refusal",
    [
        (False, False, True, None),
        (True, False, True, "prefill TBO"),
        # a model whose mono routes under UBatchWrapper (MiniMax-M3) opts out
        (True, False, False, None),
        # decode TBO splits decode steps, with or without the opt-out
        (True, True, True, "decode TBO"),
        (True, True, False, "decode TBO"),
    ],
    ids=[
        "no TBO",
        "prefill-only TBO",
        "prefill-only TBO, opted out",
        "decode TBO",
        "decode TBO, opted out",
    ],
)
def test_prefill_tbo_is_refused_unless_the_model_opts_out(
    servable, tbo, tbo_decode, refuse_prefill_tbo, refusal
):
    from atom.models.kimi_k3.mono.config import SUPPORTED_TP, Dims

    atom_config = _atom_config()
    atom_config.enable_tbo = tbo
    atom_config.enable_tbo_decode = tbo_decode
    checks = deployment.common_refusals(
        atom_config, Dims, SUPPORTED_TP, refuse_prefill_tbo=refuse_prefill_tbo
    )
    assert deployment.first_refusal(checks) == refusal
    # K3 keeps the default: its dispatcher passes UBatchWrapper four arguments.
    expected = "decode TBO" if tbo_decode else "prefill TBO" if tbo else None
    assert config_refusal(atom_config) == expected


_MOONCAKE_DECODE = {"kv_role": "kv_consumer", "kv_connector": "mooncake"}


def _with_transport(kv_transfer_config):
    cfg = _atom_config()
    cfg.kv_transfer_config = kv_transfer_config
    return cfg


@pytest.mark.parametrize("name", ["mooncake", "Mooncake", " mooncake "])
def test_a_mooncake_pd_decode_is_served(servable, name):
    # its receives are NIC writes; it queues no copy kernel beside mono's
    decode = dict(_MOONCAKE_DECODE, kv_connector=name)
    assert config_refusal(_with_transport(decode)) is None


@pytest.mark.parametrize(
    "kv_transfer_config",
    [
        {"kv_role": "kv_producer", "kv_connector": "mooncake"},
        {"kv_role": "kv_consumer", "kv_connector": "moriio"},
        {"kv_connector": "lmcache_offload"},
        {
            "kv_role": "kv_consumer",
            "kv_connector": "multi",
            "connectors": [dict(_MOONCAKE_DECODE), {"kv_connector": "lmcache_offload"}],
        },
    ],
    ids=["mooncake-producer", "moriio-consumer", "offload", "mooncake-plus-offload"],
)
def test_a_transport_that_may_copy_on_its_own_stream_is_refused(
    servable, kv_transfer_config
):
    assert (
        config_refusal(_with_transport(kv_transfer_config))
        == f"KV connector {kv_transfer_config['kv_connector']}"
    )


def test_a_mooncake_pd_decode_with_decode_context_parallelism_is_refused(servable):
    # mono serves decode CP on its own, but never behind a connector
    atom_config = _with_transport(dict(_MOONCAKE_DECODE))
    atom_config.decode_context_parallel_size = 8
    assert config_refusal(atom_config) == "KV connector mooncake"


def test_other_mono_models_still_refuse_a_mooncake_pd_decode(servable):
    checks = deployment.resident_grid_refusals(_with_transport(dict(_MOONCAKE_DECODE)))
    assert deployment.first_refusal(checks) == "KV connector mooncake"


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        ({"moe_router_activation_func": "softmax"}, "router activation"),
        ({"moe_renormalize": False}, "does not renormalize"),
    ],
)
def test_a_router_the_route_stage_does_not_implement_is_refused(
    servable, override, reason
):
    assert reason in config_refusal(_atom_config(**override))


@pytest.mark.parametrize(
    ("draft_tokens", "refused"),
    [
        (7, False),  # 8 tokens a request
        (15, False),  # 16 tokens a request: the widest query K1 tiles for
        (16, True),  # 17 tokens a request
    ],
)
def test_the_query_cap_bounds_the_speculative_width(servable, draft_tokens, refused):
    assert k3_config.MAX_QLEN == 16
    atom_config = _atom_config()
    atom_config.speculative_config = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=draft_tokens,
        block_drafter_profile=DSPARK_BLOCK_DRAFTER,
    )
    assert (config_refusal(atom_config) is not None) is refused


@pytest.mark.parametrize("arch", ["K3DSparkGQAModel", "K3DSparkModel"])
def test_both_k3_drafts_are_served(servable, arch):
    # Mono hands the drafter's own extract the step's bank, so the DSpark GQA
    # draft's aggregate tap is formed on a mono step as on the regular path.
    atom_config = _atom_config()
    atom_config.speculative_config = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=5,
        block_drafter_profile=DSPARK_BLOCK_DRAFTER,
        draft_model_hf_config=SimpleNamespace(architectures=[arch]),
    )
    assert config_refusal(atom_config) is None


@pytest.mark.parametrize(
    ("method", "refusal"),
    [("dspark", None), ("dflash", None), ("mtp", "not DSpark/DFlash2")],
)
def test_dspark_and_dflash2_drafters_are_served(servable, method, refusal):
    # DFlash2 verifies the same uniform k + 1 rows a request as DSpark, and
    # its Kimi taps go through the runner's `_write_aux` like DSpark's
    atom_config = _atom_config()
    atom_config.speculative_config = SimpleNamespace(
        method=method,
        num_speculative_tokens=7,
        block_drafter_profile=_block_profile(method),
    )
    assert config_refusal(atom_config) == refusal


def test_installer_keeps_a_model_without_a_layer_stack_on_native(monkeypatch, caplog):
    import logging
    import sys

    from torch import nn

    from atom.models.kimi_k3.mono import dispatch

    def unexpected(*args, **kwargs):
        pytest.fail("a model without a layer stack must not prepare or route indexers")

    monkeypatch.setattr(dispatch, "config_refusal", lambda config: None)
    monkeypatch.setitem(
        sys.modules,
        "atom.mono.dsa_indexer.bind",
        SimpleNamespace(
            indexer_modules=unexpected,
            prepare_weights=unexpected,
            routing_refusal=unexpected,
        ),
    )
    model = nn.Module()
    with caplog.at_level(logging.INFO, logger="atom"):
        assert dispatch.install_mono_decode(model, _atom_config(), None) is model
    assert "model has no layer stack" in caplog.text
    assert "armed" not in caplog.text


@pytest.mark.parametrize(
    ("ssm", "refused"), [("fp32", False), ("fp16", False), ("bf16", True)]
)
def test_the_recurrent_state_dtype_gate(servable, monkeypatch, ssm, refused):
    # K1 reads the pool in place as fp32 or fp16; a bf16 one would be
    # reinterpreted rather than converted
    monkeypatch.setattr(k3_config.envs, "ATOM_GDN_SSM_DTYPE", ssm)
    reason = config_refusal(_atom_config())
    assert (reason is not None) is refused
    if refused:
        assert f"ATOM_GDN_SSM_DTYPE={ssm}" in reason
