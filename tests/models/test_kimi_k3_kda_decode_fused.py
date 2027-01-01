# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Construct native KDA layers and reach the real fused API on CPU tensors."""

from types import SimpleNamespace as NS

import pytest
import torch
import torch.nn.functional as F
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def modules():
    with atom_without_aiter() as load:
        yield NS(
            kimi=load("atom.models.kimi_k3.model"),
            glm=load("atom.models.glm5_next"),
            linear=load("atom.model_ops.linear"),
            replay=load("atom.model_ops.fla_ops.replayssm"),
            gdn=load("atom.model_ops.attentions.gdn_attn"),
            ops=load("atom.model_ops.kimi_k3"),
        )


def layer_case(modules, monkeypatch, verify=False, glm=False, hd=128):
    kimi, replay = modules.kimi, modules.replay
    monkeypatch.setattr(kimi, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(kimi, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        modules.linear, "get_tp_group", lambda: NS(rank_in_group=0, world_size=1)
    )
    monkeypatch.setattr(kimi, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(kimi, "get_cu_num", lambda: 6)
    config = NS(
        hf_config=NS(
            hidden_size=16,
            linear_num_key_heads=2,
            linear_key_head_dim=hd,
            linear_conv_kernel_dim=4,
            rms_norm_eps=1e-6,
            linear_attn_config={"gate_lower_bound": -5.0},
        ),
        compilation_config=NS(static_forward_context={}),
        load_dummy=True,
    )
    monkeypatch.setattr(kimi, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(modules.glm, "get_current_atom_config", lambda: config)
    cls = modules.glm.Glm5NextKDAAttention if glm else kimi.KimiKDAAttention
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        attn = cls(config, None, prefix="layers.0.self_attn")
    finally:
        torch.set_default_dtype(dtype)
    torch.manual_seed(694)
    for weight in attn.parameters():
        weight.data.normal_(std=0.125)
    tail = torch.cat([attn.b_proj.weight, attn.f_a_proj.weight])
    attn.process_weights_after_loading()
    torch.testing.assert_close(attn.in_proj.weight[8 * hd :], tail)
    assert attn.in_proj.weight.shape == (9 * hd + 2, 16)
    assert attn.conv_weight.dtype == torch.float32
    assert config.compilation_config.static_forward_context[attn.layer_name] is attn
    # Build the production graph metadata: three padded requests, two live.
    rows = 8 if verify else 1
    cu = torch.tensor([0, rows, 2 * rows, 2 * rows], dtype=torch.int32)
    slots = torch.tensor([5, 1, -1], dtype=torch.int32)
    conv = torch.tensor([[0, 3], [2, 7], [-1, -1]], dtype=torch.int32)
    read = torch.tensor([[4, 7], [6, 3], [-1, -1]], dtype=torch.int32)
    builder = NS(
        use_spec_decode=verify,
        num_spec=rows - 1,
        replayssm=True,
        replayssm_cache_len=16,
        replayssm_route="auto",
        replayssm_max_query_len=rows,
        non_spec_state_indices_tensor=NS(gpu=slots),
        non_spec_state_indices_in_tensor=NS(gpu=read[:, 0]),
        spec_state_indices_tensor=NS(gpu=conv),
        spec_query_start_loc=cu,
        non_spec_query_start_loc=cu,
        spec_sequence_masks=torch.ones(3, dtype=torch.bool),
        spec_token_indx=torch.arange(3 * rows),
        non_spec_token_indx=torch.arange(3 * rows),
        num_accepted_tokens=torch.tensor([1, rows, 1], dtype=torch.int32),
        model_runner=NS(
            replayssm_write_pos=torch.tensor(
                [-1, -1, 0, 0, 0, 9, 0, 0], dtype=torch.int32
            )
        ),
    )
    meta = modules.gdn.GDNAttentionMetadataBuilder._build_gdn_capture_metadata(
        builder, 3
    )
    meta.non_spec_state_indices_tensor = conv[:, 0]
    meta.spec_state_indices_in_tensor = read
    meta.replayssm_fork_slots = torch.tensor([[5], [7]])
    cache = NS(
        k_cache=torch.zeros(8, rows + 2, 6 * hd, dtype=torch.bfloat16),
        v_cache=torch.zeros(8, 2, hd, hd),
        replay_buf_k=torch.zeros(8, 2, 16, hd, dtype=torch.bfloat16),
        replay_buf_u=torch.zeros(8, 2, 16, hd, dtype=torch.bfloat16),
        replay_buf_g=torch.zeros(8, 2, 16, hd),
        replay_flush_arrivals=torch.zeros(8, 2, dtype=torch.int32),
        replay_flush_wait="s_waitcnt vmcnt(0)",
    )
    ctx = NS(attn_metadata=NS(kda_metadata=meta), kv_cache_data={"layer_0": cache})
    monkeypatch.setattr(kimi, "get_forward_context", lambda: ctx)
    calls = NS(gemms=[], fused=[], conv=[], split=[], forks=[], outputs=[])

    def mm(x, w, *args, **kwargs):
        out = F.linear(x.to(w.dtype), w)
        calls.gemms.append((w, out))
        return out

    class Kernel:
        def __getitem__(self, grid):
            def launch(**kw):
                calls.fused.append((grid, kw))
                kw["o"].fill_(2)

            return launch

    def conv_update(x, *args, **kwargs):
        calls.conv.append(kwargs)
        return x.split(2 * hd, -1)

    def recurrence(*args, o, **kwargs):
        calls.split.append(kwargs)
        return o.fill_(3)

    def norm(out, gate, is_prefill):
        calls.outputs.append(out)
        return out

    monkeypatch.setattr(modules.linear.tgemm, "mm", mm, raising=False)
    monkeypatch.setattr(replay, "_replayssm_kda_fused_kernel", Kernel())
    monkeypatch.setattr(
        replay, "seed_forked_slots", lambda s, f: calls.forks.append((s, f))
    )
    monkeypatch.setattr(kimi, "causal_conv1d_update", conv_update)
    monkeypatch.setattr(kimi, "causal_conv1d_fn", lambda x, *a, **k: conv_update(x.T))
    monkeypatch.setattr(kimi, "replayssm_sigmoid_gating_delta_rule", recurrence)
    monkeypatch.setattr(kimi, "fused_sigmoid_gating_delta_rule_update", recurrence)
    monkeypatch.setattr(attn.o_norm, "forward", norm)
    monkeypatch.setattr(attn.o_proj, "forward", lambda x: x)
    return NS(
        attn=attn,
        meta=meta,
        cache=cache,
        calls=calls,
        hidden=torch.ones(3 * rows, 16, dtype=torch.bfloat16),
        read=read,
        conv=conv,
    )


def test_conv_weight_rank_is_rejected_before_kernel_launch(modules, monkeypatch):
    c = layer_case(modules, monkeypatch)
    c.attn.conv_weight = c.attn.conv_weight.unsqueeze(1)
    assert c.attn.conv_weight.shape == (768, 1, 4)
    with pytest.raises(AssertionError, match="conv weight must be two-dimensional"):
        c.attn._forward_impl(c.hidden)
    assert not c.calls.fused and not c.calls.conv and not c.calls.split
    assert not c.calls.forks


@pytest.mark.parametrize("verify", [False, True], ids=["decode", "verify"])
def test_wave_fallback_skips_capacity_and_passes_flush_resources(
    modules, monkeypatch, verify
):
    c = layer_case(modules, monkeypatch, verify=verify)
    # 3 padded requests x 2 local heads exceed two waves of 2 CUs.
    monkeypatch.setattr(modules.kimi, "get_cu_num", lambda: 2)
    c.attn.fused_kda_lean_measured = (2, 2, 16, 8, torch.float32, torch.bfloat16)
    c.attn._init_fused_kda_decode(16, 8, torch.float32, torch.bfloat16)

    def no_capacity_check(cache):
        pytest.fail("wave-rejected steps must skip pool qualification")

    monkeypatch.setattr(c.attn, "_fused_kda_query_capacity", no_capacity_check)
    for _ in range(2):
        c.attn._forward_impl(c.hidden)
    assert len(c.calls.split) == 2 and not c.calls.fused
    for call in c.calls.split:
        assert call["flush_arrivals"] is c.cache.replay_flush_arrivals
        assert call["flush_wait"] == c.cache.replay_flush_wait


@pytest.mark.parametrize("static", ["quant", "bias"])
def test_a_static_f_b_miss_never_reaches_the_pool_memo(modules, monkeypatch, static):
    c = layer_case(modules, monkeypatch, verify=True)
    if static == "quant":
        c.attn.f_b_proj.quant_type = modules.kimi.QuantType.per_Token
    else:
        c.attn.f_b_proj.bias = torch.nn.Parameter(torch.zeros(256))
    monkeypatch.setattr(
        c.attn.f_b_proj, "forward", lambda x: F.linear(x, c.attn.f_b_proj.weight)
    )

    def no_capacity_check(cache):
        pytest.fail("a static f_b_proj miss must skip pool qualification")

    monkeypatch.setattr(c.attn, "_fused_kda_query_capacity", no_capacity_check)
    for _ in range(2):
        c.attn._forward_impl(c.hidden)
    assert c.attn._fused_kda_max_seqs == 0
    assert len(c.calls.split) == 2 and not c.calls.fused


@pytest.mark.parametrize("verify", [False, True], ids=["decode", "verify"])
@pytest.mark.parametrize("glm", [False, True], ids=["kimi", "glm"])
def test_constructed_layer_routes_views_and_slots_to_real_api(
    modules, monkeypatch, verify, glm
):
    c = layer_case(modules, monkeypatch, verify, glm)
    cursor = c.meta.write_pos.clone()
    out = c.attn._forward_impl(c.hidden)
    assert len(c.calls.fused) == 1
    ((grid, kw),) = c.calls.fused
    assert grid == (6,) and not c.calls.conv and not c.calls.split
    assert len(c.calls.gemms) == 1
    projected = c.calls.gemms[0][1]
    for name, columns in (
        ("x", slice(0, 768)),
        ("b", slice(1024, 1026)),
        ("f_a", slice(1026, None)),
    ):
        view = kw[name].squeeze(0) if name == "b" else kw[name]
        assert (
            view.untyped_storage().data_ptr() == projected.untyped_storage().data_ptr()
        )
        torch.testing.assert_close(view, projected[:, columns])
    for name, tensor in (
        ("ckpt", c.cache.v_cache),
        ("buf_k", c.cache.replay_buf_k),
        ("buf_u", c.cache.replay_buf_u),
        ("buf_g", c.cache.replay_buf_g),
        ("write_pos", c.meta.write_pos),
        ("f_b_weight", c.attn.f_b_proj.weight),
        ("conv_weight", c.attn.conv_weight),
    ):
        assert kw[name] is tensor
    torch.testing.assert_close(kw["slot_idx"], c.meta.slot_idx)
    cu = c.meta.spec_query_start_loc if verify else c.meta.non_spec_query_start_loc
    torch.testing.assert_close(kw["cu_seqlens"], cu)
    torch.testing.assert_close(kw["conv_idx"], c.conv[:, 0])
    torch.testing.assert_close(kw["conv_idx_in"], c.read[:, 0])
    assert kw["conv_idx"].stride(0) == 2
    assert kw["num_accepted"] is c.meta.num_accepted_tokens
    assert kw["LOWER_BOUND"] == -5 and kw["T_MAX"] == (8 if verify else 1)
    assert c.calls.forks[0][0] is c.cache.v_cache
    assert c.calls.forks[0][1] is c.meta.replayssm_fork_slots
    assert kw["o"] is c.calls.outputs[0]
    torch.testing.assert_close(out, torch.full_like(out, 2))
    c.attn._forward_impl(c.hidden)
    torch.testing.assert_close(c.meta.write_pos, cursor)


@pytest.mark.parametrize("capacity,history_tile", [(24, 16), (25, 32)])
def test_fused_launch_sizes_tiles_without_triton_host_helper(
    modules, monkeypatch, capacity, history_tile
):
    c = layer_case(modules, monkeypatch, verify=True)
    for name in ("replay_buf_k", "replay_buf_u", "replay_buf_g"):
        tensor = getattr(c.cache, name)
        setattr(c.cache, name, tensor.new_zeros(8, 2, capacity, 128))
    c.meta.replayssm_cache_len = capacity

    def no_triton_round_up(n):
        pytest.fail("fused tile sizes must use integer arithmetic")

    monkeypatch.setattr(modules.replay.triton, "next_power_of_2", no_triton_round_up)
    c.attn._forward_impl(c.hidden)
    ((_, kw),) = c.calls.fused
    assert (kw["BT"], kw["BH"]) == (16, history_tile)


@pytest.mark.parametrize(
    "reason",
    [
        "wave",
        "arch",
        "classic",
        "plugin",
        "head",
        "conv",
        "window",
        "state_len",
        "records",
        "layout",
        "input",
        "conv_dtype",
        "weight_dtype",
        "quant",
        "weight_stride",
        "bias",
        "activation",
    ],
)
def test_unsupported_steps_execute_existing_path(modules, monkeypatch, reason):
    c = layer_case(
        modules, monkeypatch, verify=True, hd=64 if reason == "head" else 128
    )
    if reason == "wave":
        monkeypatch.setattr(modules.kimi, "get_cu_num", lambda: 2)
    elif reason == "arch":
        monkeypatch.setattr(modules.kimi, "get_gfx_runtime", lambda: "gfx1250")
    elif reason in ("classic", "plugin"):
        c.meta.replayssm = False
        for name in ("replay_buf_k", "replay_buf_u", "replay_buf_g"):
            delattr(c.cache, name)
    elif reason == "conv":
        c.attn.conv_kernel_size = 3
    elif reason == "window":
        c.meta.replayssm_max_query_len = 9
    elif reason == "state_len":
        c.cache.k_cache = c.cache.k_cache[:, :3]
    elif reason == "records":
        c.cache.replay_buf_k = c.cache.replay_buf_k[:, :, :8]
    elif reason == "layout":
        c.cache.v_cache = c.cache.v_cache.transpose(-1, -2)
    elif reason == "input":
        c.attn.in_proj.weight.data = c.attn.in_proj.weight.data.float()
    elif reason == "conv_dtype":
        c.cache.k_cache = c.cache.k_cache.float()
    elif reason == "weight_dtype":
        c.attn.f_b_proj.weight.data = c.attn.f_b_proj.weight.data.float()
    elif reason == "quant":
        c.attn.f_b_proj.quant_type = modules.kimi.QuantType.per_Token
        monkeypatch.setattr(
            c.attn.f_b_proj, "forward", lambda x: F.linear(x, c.attn.f_b_proj.weight)
        )
    elif reason == "weight_stride":
        c.attn.f_b_proj.weight.data = c.attn.f_b_proj.weight.data.T.contiguous().T
    elif reason == "bias":
        c.attn.f_b_proj.bias = torch.nn.Parameter(torch.zeros(256))
    elif reason == "activation":
        c.attn.activation = "relu"
    # These mutations represent loaded configuration, before serving starts.
    c.attn._init_fused_kda_decode(16, 8, torch.float32, torch.bfloat16)
    out = c.attn._forward_impl(c.hidden)
    assert not c.calls.fused and len(c.calls.conv) == len(c.calls.split) == 1
    torch.testing.assert_close(out, torch.full_like(out, 3))


@pytest.mark.parametrize(
    "cus,lean",
    [
        (6, False),  # 6 programs: one round of one a CU
        (3, True),  # two programs a CU: past the second wave's floor, lean
    ],
)
def test_fused_launch_is_lean_past_one_program_a_cu(modules, monkeypatch, cus, lean):
    c = layer_case(modules, monkeypatch, verify=True)
    monkeypatch.setattr(modules.kimi, "get_cu_num", lambda: cus)
    c.attn.fused_kda_lean_measured = (2, cus, 16, 8, torch.float32, torch.bfloat16)
    c.attn._init_fused_kda_decode(16, 8, torch.float32, torch.bfloat16)
    c.attn._forward_impl(c.hidden)
    ((_, kw),) = c.calls.fused
    assert kw["LEAN"] is lean
    assert kw.get("waves_per_eu") == (2 if lean else None)


@pytest.mark.parametrize("cus", [5, 4])  # 1.2 and 1.5 programs a CU
def test_a_second_wave_below_the_lean_floor_keeps_the_split_path(
    modules, monkeypatch, cus
):
    c = layer_case(modules, monkeypatch, verify=True)
    # 6 programs: past one wave, below fused_kda_lean_from
    monkeypatch.setattr(modules.kimi, "get_cu_num", lambda: cus)
    c.attn.fused_kda_lean_measured = (2, cus, 16, 8, torch.float32, torch.bfloat16)
    c.attn._init_fused_kda_decode(16, 8, torch.float32, torch.bfloat16)
    c.attn._forward_impl(c.hidden)
    assert not c.calls.fused and len(c.calls.split) == 1


def test_glm_keeps_the_one_wave_guard(modules, monkeypatch):
    c = layer_case(modules, monkeypatch, verify=True, glm=True)
    # 6 programs on 3 CUs: a second wave Kimi takes lean (2 a CU) in its
    # measured setup; GLM has none.
    monkeypatch.setattr(modules.kimi, "get_cu_num", lambda: 3)
    assert c.attn.fused_kda_lean_measured is None
    c.attn._init_fused_kda_decode(16, 8, torch.float32, torch.bfloat16)
    c.attn._forward_impl(c.hidden)
    assert not c.calls.fused and len(c.calls.split) == 1


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("case", ["fused", "wave", "quant"])
def test_route_is_logged_once_after_pool_qualification(
    modules, monkeypatch, caplog, rank, case
):
    c = layer_case(modules, monkeypatch, verify=True)
    c.attn.tp_size, c.attn.tp_rank = 2, rank
    c.attn.fused_kda_lean_measured = (2, 6, 16, 8, torch.float32, torch.bfloat16)
    if case == "wave":
        # 3 padded requests x 2 local heads exceed two waves of 2 CUs: never
        # qualified.
        monkeypatch.setattr(modules.kimi, "get_cu_num", lambda: 2)
        c.attn.fused_kda_lean_measured = (2, 2, 16, 8, torch.float32, torch.bfloat16)
    elif case == "quant":
        # An FP8 f_b_proj (TP4 x PP2 DSpark) never takes the fused kernel.
        c.attn.f_b_proj.quant_type = modules.kimi.QuantType.per_Token
        monkeypatch.setattr(
            c.attn.f_b_proj, "forward", lambda x: F.linear(x, c.attn.f_b_proj.weight)
        )
    report = modules.kimi._log_fused_kda_route
    report.cache_clear()
    try:
        with caplog.at_level("INFO", logger="atom"):
            # A second layer with the same geometry does not log again.
            for _ in range(2):
                c.attn._init_fused_kda_decode(16, 8, torch.float32, torch.bfloat16)
                out = c.attn._forward_impl(c.hidden)
        fused = case == "fused"
        assert len(c.calls.fused) == (2 if fused else 0)
        assert len(c.calls.split) == (0 if fused else 2)
        torch.testing.assert_close(out, torch.full_like(out, 2 if fused else 3))
        messages = [
            r.getMessage() for r in caplog.records if "Fused KDA" in r.getMessage()
        ]
        expected = {
            "fused": [
                (
                    "Fused KDA wave guard: up to 3 padded requests per step, then "
                    "from 5 to 6 (lean launch), and 8 rows per verify window (tp=2, "
                    "local_heads=2); other steps use the split fallback."
                )
            ],
            "wave": [],
            "quant": [
                (
                    "Fused KDA off: f_b_proj or the ReplaySSM pool does not qualify "
                    "(tp=2, local_heads=2); decode and verify use the split path."
                )
            ],
        }[case]
        assert messages == (expected if rank == 0 else [])
    finally:
        report.cache_clear()


def test_one_wave_route_log_names_no_lean_range(modules, caplog):
    # GLM's floor (212 at 256 CUs, 2 heads) lies past its one-wave max (128).
    report = modules.kimi._log_fused_kda_route
    report.cache_clear()
    try:
        with caplog.at_level("INFO", logger="atom"):
            report(8, 128, 2, 8, 128, 212)
        assert [r.getMessage() for r in caplog.records] == [
            (
                "Fused KDA wave guard: up to 128 padded requests per step, and 8 "
                "rows per verify window (tp=8, local_heads=2); other steps use "
                "the split fallback."
            )
        ]
    finally:
        report.cache_clear()


def test_static_checks_are_not_repeated_after_pool_qualification(modules, monkeypatch):
    c = layer_case(modules, monkeypatch, verify=True)
    c.attn._forward_impl(c.hidden)
    checks = NS(weight=0, layout=0)
    contiguous, stride = torch.Tensor.is_contiguous, torch.Tensor.stride

    def count_contiguous(tensor, *args, **kwargs):
        if tensor is c.attn.f_b_proj.weight:
            checks.weight += 1
        return contiguous(tensor, *args, **kwargs)

    def count_stride(tensor, *args):
        if tensor is c.cache.v_cache and not args:
            checks.layout += 1
        return stride(tensor, *args)

    def no_device_query():
        raise AssertionError("device constants must be cached before serving")

    def no_route_log(*args):
        raise AssertionError("the route is logged on qualification, not per step")

    monkeypatch.setattr(torch.Tensor, "is_contiguous", count_contiguous)
    monkeypatch.setattr(torch.Tensor, "stride", count_stride)
    monkeypatch.setattr(modules.kimi, "get_gfx_runtime", no_device_query)
    monkeypatch.setattr(modules.kimi, "get_cu_num", no_device_query)
    monkeypatch.setattr(modules.kimi, "_log_fused_kda_route", no_route_log)
    c.attn._forward_impl(c.hidden)
    assert len(c.calls.fused) == 2
    # One validation remains at the public fused-kernel API boundary.
    assert checks.weight == 1 and checks.layout == 0


def test_child_online_quantization_is_seen_on_first_use(modules, monkeypatch):
    c = layer_case(modules, monkeypatch, verify=True)
    # The loader calls the parent's hook before the f_b child's quantization.
    c.attn.f_b_proj.quant_type = modules.kimi.QuantType.per_Token
    monkeypatch.setattr(
        c.attn.f_b_proj, "forward", lambda x: F.linear(x, c.attn.f_b_proj.weight)
    )
    out = c.attn._forward_impl(c.hidden)
    assert not c.calls.fused and len(c.calls.split) == 1
    torch.testing.assert_close(out, torch.full_like(out, 3))


def test_cached_weights_do_not_require_repeating_post_load(modules, monkeypatch):
    c = layer_case(modules, monkeypatch, verify=True)
    # A cached model already has fused weights, while new runtime caches start empty.
    assert c.attn._in_proj_fused
    assert c.attn._fused_kda_max_seqs is None
    c.attn.process_weights_after_loading()
    out = c.attn._forward_impl(c.hidden)
    assert len(c.calls.fused) == 1 and not c.calls.split
    torch.testing.assert_close(out, torch.full_like(out, 2))


@pytest.mark.parametrize("replacement", ["state", "conv", "records", "weight"])
def test_pool_or_weight_rebinding_rechecks_eligibility(
    modules, monkeypatch, replacement
):
    c = layer_case(modules, monkeypatch, verify=True)
    c.attn._forward_impl(c.hidden)
    assert len(c.calls.fused) == 1
    if replacement == "state":
        c.cache.v_cache = c.cache.v_cache.transpose(-1, -2)
    elif replacement == "conv":
        c.cache.k_cache = c.cache.k_cache[:, :3]
    elif replacement == "records":
        c.cache.replay_buf_k = c.cache.replay_buf_k[:, :, :8]
    else:
        c.attn.f_b_proj.weight = torch.nn.Parameter(
            c.attn.f_b_proj.weight.T.contiguous().T
        )
    out = c.attn._forward_impl(c.hidden)
    assert len(c.calls.fused) == 1 and len(c.calls.split) == 1
    torch.testing.assert_close(out, torch.full_like(out, 3))


@pytest.mark.parametrize("prefill", [False, True])
def test_prefill_and_empty_steps_keep_existing_behavior(modules, monkeypatch, prefill):
    c = layer_case(modules, monkeypatch)
    c.meta.num_prefills, c.meta.num_decodes = int(prefill), 0
    monkeypatch.setattr(
        modules.ops, "gather_kda_initial_state", lambda s, *args: s[:3].clone()
    )
    monkeypatch.setattr(
        c.attn, "_run_kda", lambda q, k, v, g, b, s, *args: (torch.full_like(q, 3), s)
    )
    out = c.attn._forward_impl(c.hidden)
    assert not c.calls.fused and len(c.calls.conv) == int(prefill)
    torch.testing.assert_close(out, torch.full_like(out, 3 if prefill else 0))


def test_tp8_on_mi355x_admits_36_to_42_requests_to_the_second_wave(
    modules, monkeypatch
):
    c = layer_case(modules, monkeypatch, verify=True)
    c.attn.num_local_heads = 12  # 96 KDA heads / TP8
    monkeypatch.setattr(modules.kimi, "get_cu_num", lambda: 256)
    c.attn._init_fused_kda_decode(
        16, 6, torch.float32, torch.bfloat16
    )  # the default record cache, K5
    # one wave up to 21; 22-35 split; 36-42 lean
    assert c.attn._fused_kda_one_wave == 21
    assert c.attn._fused_kda_max_seqs == 42
    assert c.attn._fused_kda_lean_min_seqs == 36


BF16, FP16, FP32 = torch.bfloat16, torch.float16, torch.float32


@pytest.mark.parametrize(
    "heads, cus, records, rows, pool, record, max_seqs",
    [
        (12, 256, 16, 6, FP32, BF16, 42),  # TP8 on MI355X, 16 records, K5
        (24, 256, 16, 6, FP32, BF16, 10),  # TP4: one wave
        (12, 304, 16, 6, FP32, BF16, 25),  # another CU count: one wave
        (12, 256, 32, 6, FP32, BF16, 21),  # a longer record cache: one wave
        (12, 256, 16, 5, FP32, BF16, 21),  # a K4 verify window: one wave
        (12, 256, 16, 6, FP16, BF16, 21),  # an fp16 state pool: one wave
        (12, 256, 16, 6, FP32, FP32, 21),  # fp32 records: one wave
    ],
)
def test_the_second_wave_takes_only_the_measured_setup(
    modules, monkeypatch, heads, cus, records, rows, pool, record, max_seqs
):
    c = layer_case(modules, monkeypatch, verify=True)
    c.attn.num_local_heads = heads
    monkeypatch.setattr(modules.kimi, "get_cu_num", lambda: cus)
    c.attn._init_fused_kda_decode(records, rows, pool, record)
    assert c.attn._fused_kda_max_seqs == max_seqs


@pytest.mark.parametrize(
    "records, rows, pool, record, measured, max_seqs",
    [
        (16, 8, FP32, BF16, (8, FP32, BF16), 3),  # the measured setup: two waves
        (16, 7, FP16, BF16, (7, FP16, BF16), 3),
        (32, 8, FP32, BF16, (8, FP32, BF16), 1),  # a longer record cache
        (16, 8, FP32, BF16, (7, FP32, BF16), 1),  # a wider verify window
        (16, 8, FP32, BF16, (8, FP16, BF16), 1),  # another state pool dtype
        (16, 8, FP32, FP32, (8, FP32, BF16), 1),  # another record dtype
    ],
)
def test_the_forward_hands_the_gate_its_setup(
    modules, monkeypatch, records, rows, pool, record, measured, max_seqs
):
    c = layer_case(modules, monkeypatch, verify=True)
    c.meta.replayssm_max_query_len = rows
    c.cache.v_cache = c.cache.v_cache.to(pool)
    # 2 heads on 3 CUs
    c.attn.fused_kda_lean_measured = (2, 3, 16, *measured)
    monkeypatch.setattr(modules.kimi, "get_cu_num", lambda: 3)
    for name in ("replay_buf_k", "replay_buf_u", "replay_buf_g"):
        buf = getattr(c.cache, name)
        shape = (*buf.shape[:2], records, *buf.shape[3:])
        dtype = buf.dtype if name == "replay_buf_g" else record
        setattr(c.cache, name, torch.zeros(shape, dtype=dtype))
    c.attn._forward_impl(c.hidden)
    assert c.attn._fused_kda_max_seqs == max_seqs
