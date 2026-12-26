# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Gating of the fused MLA decode kernel (ATOM_MLA_FUSED_KUP_QPE): default off,
# and every unsupported case falls back to the existing two-kernel path.

import ast
import builtins
import functools
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import stubbed_aiter

from atom.model_ops.mla_fused import kup_qpe_static_reason, kup_qpe_step_reason
from atom.utils import envs

with stubbed_aiter(
    "aiter.ops",
    "aiter.ops.triton",
    "aiter.ops.triton.fusions",
    "aiter.ops.triton.fusions.fused_kv_cache",
    "aiter.ops.triton.utils",
    "aiter.ops.triton.utils._triton",
):
    from atom.model_ops.mla_fused import q_out_writer as W

FP8 = torch.float8_e4m3fn
H, L, P, R, BS, M = 128, 512, 128, 64, 64, 96


def _reason(*, use_qrep, q_out, positions, **static):
    return kup_qpe_static_reason(q_dtype=q_out.dtype, **static) or kup_qpe_step_reason(
        use_qrep=use_qrep,
        positions=positions,
        num_tokens=q_out.shape[0],
        q_out_row=q_out.stride(0),
    )


def _eligible(**kwargs):
    return _reason(**kwargs) is None


def test_flag_default_off(monkeypatch):
    monkeypatch.delenv("ATOM_MLA_FUSED_KUP_QPE", raising=False)
    assert envs.ATOM_MLA_FUSED_KUP_QPE is False
    monkeypatch.setenv("ATOM_MLA_FUSED_KUP_QPE", "1")
    assert envs.ATOM_MLA_FUSED_KUP_QPE is True
    monkeypatch.setenv("ATOM_MLA_FUSED_KUP_QPE", "0")
    assert envs.ATOM_MLA_FUSED_KUP_QPE is False


@pytest.mark.parametrize("value", ["true", "TRUE", "on", "yes"])
def test_flag_uses_standard_bool_parser(monkeypatch, value):
    monkeypatch.setenv("ATOM_MLA_FUSED_KUP_QPE", value)
    assert envs.ATOM_MLA_FUSED_KUP_QPE is True


def _kup_args(**over):
    args = {
        "use_qrep": False,
        "q_out": torch.empty(M, H, L + R, dtype=FP8),
        "w_k": torch.empty(H, L, P, dtype=torch.bfloat16),
        "cos_cache": torch.empty(4096, 1, 1, R // 2, dtype=torch.bfloat16),
        "sin_cache": torch.empty(4096, 1, 1, R // 2, dtype=torch.bfloat16),
        "positions": torch.zeros(M, dtype=torch.int64),
        "rope_dim": R,
        "kv_cache": torch.empty(16, 1, BS, L + R, dtype=FP8),
        "k_scale": torch.ones(1),
    }
    args.update(over)
    if "cos_cache" in over and "sin_cache" not in over:
        args["sin_cache"] = args["cos_cache"]
    return args


def test_kup_qpe_eligible():
    assert _eligible(**_kup_args())
    assert _eligible(**_kup_args(k_scale=None))


@pytest.mark.parametrize(
    "over",
    [
        {"use_qrep": True},
        {"q_out": torch.empty(M, H, L + R, dtype=torch.bfloat16)},
        {"kv_cache": torch.empty(16, 1, BS, L + R, dtype=torch.bfloat16)},
        {"kv_cache": torch.empty(16, 1, 8, L + R, dtype=FP8)},
        {"w_k": torch.empty(H, L, P, dtype=torch.float8_e4m3fn)},
        {"cos_cache": torch.empty(4096, R, dtype=torch.bfloat16)},
        {"k_scale": 1.0},
        {"k_scale": torch.ones(2)},
        {"sin_cache": torch.empty(4096, R // 2, dtype=torch.float32)},
        {"sin_cache": torch.empty(4096, R, dtype=torch.bfloat16)},
        {"sin_cache": torch.empty_strided((4096, R // 2), (R, 1), dtype=torch.bfloat16)},
        {"positions": torch.zeros(3, M, dtype=torch.int64)},
        {"positions": torch.zeros(M, dtype=torch.float32)},
    ],
)  # fmt: skip
def test_kup_qpe_falls_back(over):
    assert not _eligible(**_kup_args(**over))


def _cpu_mla_method(name, **globals_):
    # Execute the actual dependency-free production method without importing
    # attention_mla's GPU kernels. No stand-in copy of its branching logic.
    path = Path(__file__).parents[1] / "atom/model_ops/attention_mla.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MLAAttention"
    )
    method = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    method.decorator_list = []
    namespace = globals_
    exec(  # noqa: S102 - executes only the trusted production method above
        compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    return namespace[name]


@pytest.mark.parametrize(
    "qrep,group", [(False, False), (False, True), (True, False), (True, True)]
)
def test_inline_q_proj_matches_independent_projection(qrep, group):
    # Distinct weights for every head expose a wrong split or the wrong qrep
    # projection. Local heads are the second rank's columns of the group weight.
    m, h, group_h, d, k = 3, 2, 4, 5, 7
    x = torch.arange(m * k, dtype=torch.float32).reshape(m, k) / 10
    weight = (
        torch.arange(k * group_h * d, dtype=torch.float32).reshape(k, group_h * d) / 50
    )
    local_weight = weight[:, h * d :]
    scale = torch.tensor(0.37)
    calls = []

    def project(w, label):
        def run(a, s):
            calls.append(label)
            assert s is scale
            return (a * s) @ w

        return run

    fake = SimpleNamespace(
        qrep_enabled=qrep,
        num_heads=h,
        qrep_num_heads=group_h,
        qk_head_dim=d,
        qk_nope_head_dim=3,
        qk_rope_head_dim=2,
        W_K=torch.arange(h * 8 * 3, dtype=torch.float32).view(h, 8, 3) / 20,
        W_K_scale=None,
        W_K_qrep=torch.arange(group_h * 8 * 3, dtype=torch.float32).view(group_h, 8, 3)
        / 30,
        W_K_qrep_scale=None,
        q_proj=project(weight if qrep else local_weight, "group"),
        _local_q_proj=lambda: project(local_weight, "local"),
    )

    def bmm(a, w, *, YQ=None):
        out = torch.bmm(a, w.transpose(1, 2)).to(torch.bfloat16)
        return out if YQ is None else YQ.copy_(out)

    nope, pe = _cpu_mla_method(
        "_q_proj_and_k_up_proj",
        torch=torch,
        is_rocm_aiter_fp4bmm_enabled=lambda: False,
        _aiter_triton_bf16_bmm=bmm,
    )(fake, x, scale, group=group)
    full = ((x * scale) @ weight).reshape(m, group_h, d)
    expected = full if qrep and group else full[:, h:, :]
    weights = fake.W_K_qrep if qrep and group else fake.W_K
    expected_nope = torch.einsum("mhp,hlp->mhl", expected[..., :3], weights).to(
        torch.bfloat16
    )
    torch.testing.assert_close(nope, expected_nope.to(nope.dtype))
    torch.testing.assert_close(pe, expected[..., 3:])
    assert calls == (["local"] if qrep and not group else ["group"])


@pytest.mark.parametrize("rank", [0, 768, 1280, 1536, 2048])
def test_non_supported_rank_falls_back(rank):
    assert not _eligible(
        **_kup_args(
            w_k=torch.empty(H, rank, P, dtype=torch.bfloat16),
            q_out=torch.empty(M, H, rank + R, dtype=FP8),
            kv_cache=torch.empty(16, 1, BS, rank + R, dtype=FP8),
        )
    )


@pytest.mark.parametrize("nope", [0, 16, 96, 160])
def test_non_supported_nope_falls_back(nope):
    assert not _eligible(**_kup_args(w_k=torch.empty(H, L, nope, dtype=torch.bfloat16)))


def test_lds_over_budget_falls_back():
    assert not _eligible(
        **_kup_args(
            w_k=torch.empty(H, 256, 128, dtype=torch.bfloat16),
            q_out=torch.empty(M, H, 512, dtype=FP8),
            rope_dim=256,
            cos_cache=torch.empty(4096, 128, dtype=torch.bfloat16),
            kv_cache=torch.empty(16, 1, BS, 512, dtype=FP8),
        )
    )


@pytest.mark.parametrize(
    "rank,nope,rope", [(256, 128, 128), (512, 128, 256), (1024, 32, 32)]
)
def test_supported_partition_bounds(rank, nope, rope):
    assert _eligible(
        **_kup_args(
            w_k=torch.empty(H, rank, nope, dtype=torch.bfloat16),
            q_out=torch.empty(M, H, rank + rope, dtype=FP8),
            rope_dim=rope,
            cos_cache=torch.empty(4096, rope // 2, dtype=torch.bfloat16),
            kv_cache=torch.empty(16, 1, BS, rank + rope, dtype=FP8),
        )
    )


@pytest.mark.parametrize(
    "cos",
    [
        torch.empty(()),
        torch.empty(0, R // 2),
        torch.empty(16, 2, R // 2),
        torch.empty(16, R // 2),
    ],
)
def test_invalid_freq_cache_falls_back(cos):
    assert not _eligible(**_kup_args(cos_cache=cos))


def test_q_out_int32_limit_falls_back():
    # Meta tensors exercise the byte-offset bound without a multi-GB allocation.
    args = _kup_args()
    args.update(
        {k: v.to("meta") for k, v in args.items() if isinstance(v, torch.Tensor)}
    )
    args["q_out"] = torch.empty_strided(
        (M, H, L + R), (2**31 // M + 1, L + R, 1), dtype=FP8, device="meta"
    )
    assert not _eligible(**args)


@pytest.mark.parametrize("m", [64, 65, 128, 512])
def test_empty_partition_descriptor_bounds(m):
    path = Path(__file__).parents[1] / "atom/model_ops/mla_fused/fused_kup_qpe.py"
    kernel = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "_kup_qpe_persistent_kernel"
    )
    names = {
        "num_m_tiles",
        "chunk",
        "t0",
        "t1",
        "n_local",
        "r0",
        "r_end",
        "r_base",
        "desc_rows",
    }
    code = [
        n
        for n in kernel.body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in names
    ]
    compiled = compile(ast.Module(body=code, type_ignores=[]), str(path), "exec")
    for ms in (0, 1):
        values = {
            "M": m,
            "BLOCK_M": 64,
            "M_SPLIT": 2,
            "ms": ms,
            "gl": SimpleNamespace(
                cdiv=lambda a, b: (a + b - 1) // b, minimum=min, maximum=max
            ),
        }
        exec(compiled, values)  # noqa: S102 - trusted production descriptor arithmetic
        assert 0 <= values["r_base"] < m
        assert values["desc_rows"] >= 1
        if m == 64 and ms == 1:
            assert values["n_local"] == 0 and values["desc_rows"] == 1


def test_fallback_reasons_distinguish_failures():
    assert "matching FP8" in _reason(
        **_kup_args(q_out=torch.empty(M, H, L + R, dtype=torch.bfloat16))
    )
    assert "sin/cos" in _reason(
        **_kup_args(sin_cache=torch.empty(4096, R, dtype=torch.bfloat16))
    )


def _layer(**over):
    layer = SimpleNamespace(
        qrep_enabled=False,
        _absorb_q_pack_enabled=False,
        num_heads=H,
        num_kv_heads=1,
        kv_lora_rank=L,
        qk_nope_head_dim=P,
        qk_rope_head_dim=R,
        qk_head_dim=P + R,
        W_K=torch.empty(H, L, P, dtype=torch.bfloat16),
        W_K_scale=None,
        rotary_emb=SimpleNamespace(
            cos_cache=torch.empty(4096, R // 2, dtype=torch.bfloat16),
            sin_cache=torch.empty(4096, R // 2, dtype=torch.bfloat16),
            is_neox_style=True,
        ),
        _k_scale=torch.ones(1),
        kv_shuffled=True,
        _shuffled_kv_view=lambda cache: cache,
    )
    vars(layer).update(over)
    return layer


def _step(**over):
    args = {
        "q": torch.zeros(M, H * (P + R)),
        "q_scale": torch.ones(M, 1),
        "k_nope": torch.zeros(M, L),
        "k_rope": torch.zeros(M, R),
        "positions": torch.zeros(M, dtype=torch.int64),
        "kv_cache": torch.empty(16, 1, BS, L + R, dtype=FP8),
        "attn_metadata": SimpleNamespace(dtype_q=FP8, slot_mapping=torch.arange(M)),
        "use_qrep": False,
    }
    args.update(over)
    return args


@pytest.fixture
def no_launch(monkeypatch):
    launches = []
    monkeypatch.setattr(
        W.FusedKupQpe, "launch", staticmethod(lambda layer, **kw: launches.append(kw))
    )
    return launches


def test_eligible_decode_hands_each_step_tensor_to_the_launch(no_launch):
    step = _step()
    view = step["kv_cache"][:]  # the shuffled block view, a distinct tensor
    pre = W.FusedKupQpe().prepare(_layer(_shuffled_kv_view=lambda c: view), **step)
    assert pre.rope_cache_done and pre.q_nope is None and pre.q_rope is None
    assert pre.q_out.shape == (M, H, L + R) and pre.q_out.dtype == FP8
    (launch,) = no_launch
    expected = {
        "x": step["q"],
        "x_scale": step["q_scale"],
        "k_nope": step["k_nope"],
        "k_rope": step["k_rope"],
        "positions": step["positions"],
        "kv_view": view,
        "slot_mapping": step["attn_metadata"].slot_mapping,
        "q_out": pre.q_out,
    }
    assert launch.keys() == expected.keys()
    for name, tensor in expected.items():
        assert launch[name] is tensor, name


def test_an_ineligible_step_keeps_the_default_path(no_launch, monkeypatch):
    # #3496 tests each per-step rejection; here only that the fused writer
    # applies them before its own checks and launch.
    static = []
    monkeypatch.setattr(W, "kup_qpe_static_reason", lambda **kw: static.append(kw))
    m = 63
    step = _step(
        q=torch.zeros(m, H * (P + R)),
        positions=torch.zeros(m, dtype=torch.int64),
        attn_metadata=SimpleNamespace(dtype_q=FP8, slot_mapping=torch.arange(m)),
    )
    assert W.FusedKupQpe().prepare(_layer(), **step) is None
    assert not no_launch and not static


@pytest.mark.parametrize("cause", ["static", "positions"])
def test_a_declined_fusion_takes_the_prestored_path(no_launch, cause):
    seen = []

    def project(x, **kwargs):
        seen.append(kwargs)
        return kwargs["q_nope_out"], torch.zeros(M, H, R)

    layer = _layer(_q_proj_and_k_up_proj=project)
    if cause == "static":
        layer._k_scale = torch.ones(2)
    step = _step(positions=torch.zeros(M + (cause == "positions"), dtype=torch.int64))
    pre = W.FusedKupQpe().prepare(layer, **step)
    assert not no_launch and not pre.rope_cache_done
    (kwargs,) = seen
    assert kwargs["q_nope_out"].data_ptr() == pre.q_out.data_ptr()
    assert kwargs["group"] is step["use_qrep"]
    assert kwargs["x_scale"] is step["q_scale"]


def test_step_contracts_get_the_steps_rows_and_q_out_row(no_launch, monkeypatch):
    calls = []
    monkeypatch.setattr(W, "kup_qpe_step_reason", lambda **kw: calls.append(kw))
    step = _step(use_qrep=True)
    W.FusedKupQpe().prepare(_layer(), **step)
    (kwargs,) = calls
    assert kwargs["q_out_row"] == H * (L + R) and kwargs["num_tokens"] == M
    assert kwargs["positions"] is step["positions"] and kwargs["use_qrep"] is True


def test_static_contracts_are_checked_once_on_the_shuffled_view(no_launch, monkeypatch):
    calls = []
    monkeypatch.setattr(W, "kup_qpe_static_reason", lambda **kw: calls.append(kw))
    step = _step()
    view = step["kv_cache"][:]
    writer, layer = W.FusedKupQpe(), _layer(_shuffled_kv_view=lambda c: view)
    writer.prepare(layer, **step)
    writer.prepare(layer, **_step(q=torch.zeros(M + 1, H * (P + R)),
                                  positions=torch.zeros(M + 1, dtype=torch.int64),
                                  attn_metadata=SimpleNamespace(
                                      dtype_q=FP8, slot_mapping=torch.arange(M + 1))))  # fmt: skip
    assert len(calls) == 1 and len(no_launch) == 2
    assert calls[0]["kv_cache"] is view and calls[0]["k_scale"] is layer._k_scale
    assert calls[0]["w_k"] is layer.W_K and calls[0]["q_dtype"] is FP8


def test_launch_passes_each_tensor_to_its_kernel_argument(monkeypatch):
    seen, scales = {}, []
    fake = types.ModuleType("atom.model_ops.mla_fused.fused_kup_qpe")
    fake.kup_qpe_fused = lambda **kwargs: seen.update(kwargs)
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    neox = object()
    layer = _layer(q_proj=lambda x, scale: scales.append(scale) or x)
    layer.rotary_emb.is_neox_style = neox
    x, x_scale = torch.randn(M, H * (P + R)), torch.ones(M, 1)
    k_nope, k_rope = torch.randn(M, L), torch.randn(M, R)
    positions, slots = torch.arange(M), torch.arange(M) + 7
    kv_view, q_out = torch.empty(16, 1, BS, L + R), torch.empty(M, H, L + R)
    W.FusedKupQpe.launch(
        layer,
        x=x,
        x_scale=x_scale,
        k_nope=k_nope,
        k_rope=k_rope,
        positions=positions,
        kv_view=kv_view,
        slot_mapping=slots,
        q_out=q_out,
    )
    assert scales == [x_scale]
    q = x.view(M, H, P + R)
    assert torch.equal(seen["q_nope"], q[..., :P].transpose(0, 1))
    assert torch.equal(seen["q_pe"], q[..., P:])
    assert seen["w_k"] is layer.W_K
    assert seen["k_nope"].shape == (M, 1, L) and torch.equal(
        seen["k_nope"][:, 0], k_nope
    )
    assert seen["k_pe"].shape == (M, 1, R) and torch.equal(seen["k_pe"][:, 0], k_rope)
    assert seen["kv_cache"] is kv_view and seen["slot_mapping"] is slots
    assert seen["positions"] is positions and seen["q_out"] is q_out
    assert seen["cos"] is layer.rotary_emb.cos_cache
    assert seen["sin"] is layer.rotary_emb.sin_cache
    assert seen["k_scale"] is layer._k_scale and seen["is_neox"] is neox


def test_diagnostics_log_each_reason_once(monkeypatch):
    rows = []
    monkeypatch.setattr(W, "_kup_qpe_logged", set())
    monkeypatch.setattr(W, "logger", SimpleNamespace(info=lambda *a: rows.append(a)))
    for reason in (
        "query/cache dtype must be matching FP8",
        "query replication",
        "eligible",
    ):
        W._log_kup_qpe(reason, 64)
        W._log_kup_qpe(reason, 128)
    assert [row[-1] for row in rows] == [
        "query/cache dtype must be matching FP8",
        "query replication",
        "eligible",
    ]


@pytest.mark.parametrize(
    "cause", ["absorb", "shuffled", "qout", "fp4", "tdm", "aiter", "waiting", "off"]
)
def test_selection_names_prerequisites(monkeypatch, cause):
    for name in (
        "ATOM_MLA_FUSED_KUP_QPE",
        "ATOM_MLA_ABSORB_BF16",
        "ATOM_MLA_ABSORB_BF16_FUSE_QOUT",
    ):
        monkeypatch.setenv(name, "1")
    if cause == "absorb":
        monkeypatch.setenv("ATOM_MLA_ABSORB_BF16", "0")
    if cause == "qout":
        monkeypatch.setenv("ATOM_MLA_ABSORB_BF16_FUSE_QOUT", "0")
    if cause == "off":
        monkeypatch.delenv("ATOM_MLA_FUSED_KUP_QPE")
    if cause == "fp4":
        monkeypatch.setenv("ATOM_USE_TRITON_MXFP4_BMM", "1")
    else:
        monkeypatch.delenv("ATOM_USE_TRITON_MXFP4_BMM", raising=False)
    reasons = []
    monkeypatch.setattr(W, "_log_kup_qpe", lambda reason, *a: reasons.append(reason))

    def tdm():
        assert cause != "off", "default initialization queried the architecture"
        return cause != "tdm"

    monkeypatch.setattr(
        W, "arch_info", SimpleNamespace(is_tdm_avail=tdm, get_arch=lambda: "gfx950")
    )
    monkeypatch.setattr(W, "q_nope_prestored_supported", lambda: cause != "aiter")
    writer = W.select_decode_q_writer(_layer(kv_shuffled=cause != "shuffled"))
    expected_writer = {
        "waiting": W.FusedKupQpe,
        "tdm": W.PrestoredQOut,
        "off": W.PrestoredQOut,
    }.get(cause)
    assert (type(writer) if writer else None) is expected_writer
    if cause == "off":
        assert not reasons
    else:
        expected = {
            "absorb": "ATOM_MLA_ABSORB_BF16=0",
            "shuffled": "ATOM_MLA_KV_SHUFFLED=0",
            "qout": "ATOM_MLA_ABSORB_BF16_FUSE_QOUT=0",
            "tdm": "no TDM on gfx950",
            "fp4": "ATOM_USE_TRITON_MXFP4_BMM=1",
            "aiter": "aiter q_nope_prestored_supported() is False",
            "waiting": "M>=64",
        }
        assert expected[cause] in reasons[0]
        assert ("aiter" in reasons[0]) == (cause == "aiter")


def test_layout_builder_caches_each_shape():
    path = Path(__file__).parents[1] / "atom/model_ops/mla_fused/fused_kup_qpe.py"
    method = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "_layouts"
    )
    calls = []

    def wmma(warps):
        calls.append(("wmma", warps))
        return object(), object(), object()

    def shared(*args):
        calls.append(("shared", args))
        return object(), object()

    def imports(name, *args, **kwargs):
        if name == "aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_a16w16":
            return SimpleNamespace(
                create_wmma_layouts=wmma, create_shared_layouts=shared
            )
        return builtins.__import__(name, *args, **kwargs)

    namespace = {
        "functools": functools,
        "__builtins__": {**vars(builtins), "__import__": imports},
    }
    exec(  # noqa: S102 - trusted layout builder with local import stand-ins
        compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    layout = namespace["_layouts"]
    first = layout(64, 256, 128, 4)
    assert layout(64, 256, 128, 4) is first
    assert layout(64, 256, 32, 4) is not first
    assert len(calls) == 4
