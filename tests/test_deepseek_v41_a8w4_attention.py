# SPDX-License-Identifier: MIT
"""A8W4 host contracts without importing AITER or initializing a device."""

import ast
import functools
import sys
from dataclasses import replace
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from aiter_stub import atom_under_stubs

ROOT = Path(__file__).resolve().parents[1]
OPS = "atom/model_ops/attentions/deepseek_v41/"


def functions(path, names, scope=None, *, class_name=None, keep_decorators=False):
    """Load the host boundary, as the vLLM copy tests do, without GPU imports."""
    tree = ast.parse((ROOT / path).read_text())
    body = tree.body
    if class_name:
        body = next(
            n.body for n in body if isinstance(n, ast.ClassDef) and n.name == class_name
        )
    selected = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in selected} == set(names)
    if not keep_decorators:
        for node in selected:
            node.decorator_list = []
    namespace = {"torch": torch, **(scope or {})}
    exec(  # noqa: S102 - only host functions from this repository.
        compile(ast.Module(body=selected, type_ignores=[]), str(ROOT / path), "exec"),
        namespace,
    )
    return namespace


@pytest.fixture
def api():
    scope = functions(
        OPS + "a8w4_attention.py",
        [
            "_a8w4_backend",
            "_fused_a8w4_supported",
            "supports_a8w4_attention",
            "supports_fused_a8w4_attention",
        ],
        {
            "functools": functools,
            "envs": SimpleNamespace(ATOM_DSV41_A8W4_ATTN="auto"),
            "get_mla_sparse_prefill_v41_backend": Mock(return_value="opus"),
            "mla_sparse_prefill_v41": Mock(side_effect=lambda *a, **kw: kw["out"]),
        },
        keep_decorators=True,
    )

    return functions(
        OPS + "fp8_attention.py",
        ["_split", "sparse_attn_v41_paged_2src"],
        {**scope, "FP8_DTYPE": torch.float8_e4m3fn},
    )


@pytest.mark.parametrize(
    "backend,rows", [("opus", 0), ("opus", 4), ("asm", 65536), (None, 65537)]
)
def test_support_query_uses_current_shape_and_intended_dtypes(api, backend, rows):
    query = SimpleNamespace(
        shape=torch.Size((2, rows, 64, 512)),
        device=torch.device("cuda:3"),
        dtype=torch.bfloat16,
    )
    probe = api["get_mla_sparse_prefill_v41_backend"]
    probe.return_value = backend
    assert api["supports_a8w4_attention"](query, 0.125) is (backend is not None)
    probe.assert_called_once_with(
        query.device,
        (2 * rows, 64, 512),
        unified_kv_dtype=torch.uint8,
        softmax_scale=0.125,
        q_dtype=torch.float8_e4m3fn,
        q_scale_dtype=torch.float8_e8m0fnu,
        unified_kv_scale_dtype=torch.float8_e4m3fn,
        kv_dtype=torch.float8_e4m3fn,
        kv_scale_dtype=torch.float8_e8m0fnu,
        layout="contiguous",
    )


def test_off_needs_no_device_probe(api):
    api["envs"].ATOM_DSV41_A8W4_ATTN = "off"
    assert api["supports_a8w4_attention"](object(), 512**-0.5) is False
    api["get_mla_sparse_prefill_v41_backend"].assert_not_called()


def test_query_errors_are_not_silently_treated_as_fallback(api):
    api["get_mla_sparse_prefill_v41_backend"].side_effect = ValueError("bad metadata")
    query = SimpleNamespace(shape=torch.Size((1, 2, 64, 512)), device="cuda")
    with pytest.raises(ValueError, match="bad metadata"):
        api["supports_a8w4_attention"](query, 512**-0.5)


def test_fused_attention_probes_raw_bf16_q(api):
    rope = SimpleNamespace(
        rope_dim=64,
        cos_cache=torch.empty((0, 32), dtype=torch.bfloat16),
        sin_cache=torch.empty((0, 32), dtype=torch.bfloat16),
    )
    query = torch.empty((1, 2, 64, 512), dtype=torch.bfloat16)
    probe = api["get_mla_sparse_prefill_v41_backend"]
    probe.return_value = "asm"
    assert api["supports_fused_a8w4_attention"](
        query.device, (2, 64, 512), 512**-0.5, rope
    )
    assert probe.call_args.args == (query.device, (2, 64, 512))
    assert probe.call_args.kwargs["q_dtype"] == torch.bfloat16
    assert probe.call_args.kwargs["rope_dim"] == 64
    assert probe.call_args.kwargs["cos_dtype"] == torch.bfloat16
    assert probe.call_args.kwargs["sin_dtype"] == torch.bfloat16


def test_fused_probe_reuses_identical_metadata_but_rechecks_row_limit(api):
    probe = api["get_mla_sparse_prefill_v41_backend"]
    probe.side_effect = lambda device, shape, **kwargs: (
        "asm"
        if shape[0] <= 65535
        and kwargs.get("cos_dtype", torch.bfloat16) == torch.bfloat16
        else None
    )
    supports = api["supports_fused_a8w4_attention"]
    device = torch.device("cuda:0")
    rope = SimpleNamespace(
        rope_dim=64,
        cos_cache=torch.empty((0, 32), dtype=torch.bfloat16),
        sin_cache=torch.empty((0, 32), dtype=torch.bfloat16),
    )
    scale = 512**-0.5
    assert supports(device, (65535, 64, 512), scale, rope)
    assert supports(device, (65535, 64, 512), scale, rope)
    assert probe.call_count == 2
    assert not supports(device, (65536, 64, 512), scale, rope)
    assert not supports(device, (65536, 64, 512), scale, rope)
    assert probe.call_count == 3
    rope.cos_cache = rope.cos_cache.float()
    assert not supports(device, (65535, 64, 512), scale, rope)
    assert probe.call_count == 5
    rope.cos_cache = rope.cos_cache.bfloat16()
    assert supports(device, (65535, 64, 512), scale, rope)
    assert probe.call_count == 5


@pytest.mark.parametrize(
    "a8w4_mode,norm_rope,expected",
    [
        ("auto", None, (True, True)),
        ("auto", "0", (True, False)),
        ("off", None, (False, False)),
    ],
)
def test_attention_binds_fused_a8w4_flags_at_construction(
    monkeypatch, a8w4_mode, norm_rope, expected
):
    monkeypatch.setenv("ATOM_DSV41_A8W4_ATTN", a8w4_mode)
    if norm_rope is None:
        monkeypatch.delenv("ATOM_DSV41_A8W4_NORM_ROPE", raising=False)
    else:
        monkeypatch.setenv("ATOM_DSV41_A8W4_NORM_ROPE", norm_rope)
    with atom_under_stubs() as load, monkeypatch.context() as patch:
        attention = load("atom.models.deepseek_v41.attention")
        config_module = load("atom.models.deepseek_v41.config")
        linear = load("atom.model_ops.linear")
        layernorm = load("atom.model_ops.layernorm")
        group = SimpleNamespace(rank_in_group=0, world_size=1)
        for module in (attention, linear):
            patch.setattr(module, "get_tp_group", lambda: group)
        patch.setattr(layernorm, "get_tensor_model_parallel_world_size", lambda: 1)
        patch.setattr(attention, "fused_attention_available", lambda *args: True)
        probe = Mock(return_value=True)
        patch.setattr(attention, "supports_fused_a8w4_attention", probe)
        config = SimpleNamespace(
            head_dim=512,
            o_lora_rank=32,
            num_attention_heads=64,
            o_groups=8,
            hidden_size=32,
            q_lora_rank=32,
            rms_norm_eps=1e-6,
            fp4ptpc=False,
        )
        spec = config_module.LayerAttentionSpec(
            layer_id=0, ratio=0, mode=config_module.AttentionMode.WINDOW
        )
        layer = attention.Attention(config, spec)
        assert layer.fused_attn
        # Fusion policy belongs to the constructed layer, even if a later
        # environment read would see the opposite mode.
        patch.setenv("ATOM_DSV41_A8W4_ATTN", "off" if a8w4_mode == "auto" else "auto")
        hidden = torch.empty(1, 2, config.hidden_size)
        cache = SimpleNamespace(packed=True, window_fp8=True)
        rope = object()
        assert layer._a8w4_fusions(hidden, cache, rope, None) == expected
        if expected[0]:
            probe.assert_called_once_with(
                hidden.device, (2, 64, 512), layer.softmax_scale, rope
            )
        else:
            probe.assert_not_called()


def test_non_asm_a8w4_keeps_working_with_the_legacy_probe_signature(api):
    def legacy_backend(
        device,
        q_shape,
        *,
        unified_kv_dtype,
        softmax_scale,
        q_dtype,
        q_scale_dtype,
        unified_kv_scale_dtype,
        kv_dtype,
        kv_scale_dtype,
        layout,
    ):
        return "opus" if q_dtype == torch.float8_e4m3fn else None

    probe = api["get_mla_sparse_prefill_v41_backend"]
    probe.side_effect = legacy_backend
    query = SimpleNamespace(
        shape=torch.Size((1, 4, 64, 512)), device=torch.device("cuda:0")
    )
    rope = SimpleNamespace(
        rope_dim=64,
        cos_cache=torch.empty((0, 32), dtype=torch.bfloat16),
        sin_cache=torch.empty((0, 32), dtype=torch.bfloat16),
    )
    scale = 512**-0.5
    assert not api["supports_fused_a8w4_attention"](
        query.device, (4, 64, 512), scale, rope
    )
    assert api["supports_a8w4_attention"](query, scale)
    assert [call.kwargs["q_dtype"] for call in probe.call_args_list] == [
        torch.bfloat16,
        torch.float8_e4m3fn,
    ]


def test_legacy_aiter_imports_succeed_until_fused_entry_is_requested(monkeypatch):
    path = ROOT / (OPS + "fp8_attention.py")
    module_name = "aiter.ops.mla_sparse_prefill"
    legacy = ModuleType(module_name)
    legacy.get_mla_sparse_prefill_v41_backend = Mock()
    legacy.mla_sparse_prefill_v41 = Mock()
    monkeypatch.setitem(sys.modules, module_name, legacy)

    imports = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ImportFrom) and node.module == module_name
    ]
    scope = {}
    exec(  # noqa: S102 - the real module-level AITER imports without the GPU stack.
        compile(ast.Module(body=imports, type_ignores=[]), str(path), "exec"),
        scope,
    )
    assert scope["mla_sparse_prefill_v41"] is legacy.mla_sparse_prefill_v41
    entry = functions(
        OPS + "fp8_attention.py",
        ["_fused_a8w4_entry"],
        {"functools": functools},
        keep_decorators=True,
    )["_fused_a8w4_entry"]
    with pytest.raises(ImportError, match="mla_sparse_prefill_v41_fused"):
        entry()
    legacy.mla_sparse_prefill_v41_fused = Mock()
    assert entry() is legacy.mla_sparse_prefill_v41_fused


@pytest.mark.parametrize("rows,splits", [(0, None), (5, 1), (5, 4)])
@pytest.mark.parametrize("fp4", [False, True])
def test_adapter_preserves_source_storage_and_csr(api, rows, splits, fp4):
    width, groups = (256, 32) if fp4 else (512, 16)
    scale_dtype = torch.float8_e4m3fn if fp4 else torch.float8_e8m0fnu
    owner = torch.empty(rows * (width + groups), dtype=torch.uint8)
    pool = (
        owner[: rows * width].view(rows, width),
        owner[rows * width :].view(rows, groups),
    )
    window = torch.empty(7 * 528, dtype=torch.uint8)
    swa = (window[: 7 * 512].view(7, 512), window[7 * 512 :].view(7, 16))
    q = torch.empty(2, 64, 512, dtype=torch.float8_e4m3fn)
    qs = torch.empty(2, 64, 16, dtype=torch.float8_e8m0fnu)
    pi, pp = torch.empty(0, dtype=torch.int32), torch.zeros(3, dtype=torch.int32)
    wi, wp = (
        torch.tensor([0, 2, 6], dtype=torch.int32),
        torch.tensor([0, 1, 3], dtype=torch.int32),
    )
    sink, out = torch.zeros(64), torch.empty(2, 64, 512, dtype=torch.bfloat16)
    result = api["sparse_attn_v41_paged_2src"](
        (q, qs),
        pool,
        pi,
        pp,
        swa,
        wi,
        wp,
        sink,
        512**-0.5,
        out=out,
        num_kv_splits=splits,
        pool_scale_dtype=scale_dtype,
    )
    assert result is out
    args, kwargs = api["mla_sparse_prefill_v41"].call_args
    assert args[0] is q and args[1] is qs
    for at, source, dtype in (
        (2, pool[0], torch.uint8 if fp4 else torch.float8_e4m3fn),
        (3, pool[1], scale_dtype),
        (6, swa[0], torch.float8_e4m3fn),
        (7, swa[1], torch.float8_e8m0fnu),
    ):
        assert args[at].data_ptr() == source.data_ptr()
        assert args[at].dtype == dtype and args[at].is_contiguous()
    assert all(args[i] is value for i, value in ((4, pi), (5, pp), (8, wi), (9, wp)))
    assert kwargs == {"out": out, "num_kv_splits": splits}


@pytest.mark.parametrize(
    "packed,supported", [(False, True), (True, False), (True, True)]
)
def test_only_packed_cache_queries_a8w4_support(supported, packed):
    probe = Mock(return_value=supported)
    scope = functions(
        "atom/models/deepseek_v41/attention.py",
        ["_use_a8w4_attention"],
        {"supports_a8w4_attention": probe},
        class_name="Attention",
    )
    query = object()
    assert scope["_use_a8w4_attention"](
        SimpleNamespace(softmax_scale=512**-0.5), query, SimpleNamespace(packed=packed)
    ) is (packed and supported)
    if packed:
        probe.assert_called_once_with(query, 512**-0.5)
    else:
        probe.assert_not_called()


@pytest.mark.parametrize("bounded", [False, True])
def test_support_is_requeried_before_each_q_producer(api, bounded):
    events = []

    def probe(device, shape, **kwargs):
        events.append(("probe", shape[0]))
        return "asm" if shape[0] <= 65536 else None

    api["get_mla_sparse_prefill_v41_backend"].side_effect = probe
    scope = functions(
        "atom/models/deepseek_v41/attention.py",
        [
            "_use_a8w4_attention",
            "_prepare_attention",
            "_prepare_attention_live",
            "_attention_inputs",
        ],
        {
            "supports_a8w4_attention": api["supports_a8w4_attention"],
            "envs": api["envs"],
        },
        class_name="Attention",
    )
    q8 = object()

    def prepare(query, *, a8w4):
        events.append(("Q8" if a8w4 else "BF16", query.shape[1]))
        return q8 if a8w4 else None

    cache = SimpleNamespace(
        packed=True,
        kv_fp8=False,
        query_fp8=prepare,
        rope_quant_window=Mock(return_value=(object(), object())),
        rotate_query=Mock(),
    )
    owner = SimpleNamespace(softmax_scale=512**-0.5, spec=SimpleNamespace(layer_id=0))
    for name in ("_use_a8w4_attention", "_prepare_attention_live", "_attention_inputs"):
        setattr(owner, name, MethodType(scope[name], owner))
    queries = SimpleNamespace(positions=object()) if bounded else None
    for rows, supported in ((65536, True), (65537, False), (4, True)):
        query = SimpleNamespace(shape=torch.Size((1, rows, 64, 512)), device="cuda:1")
        step = SimpleNamespace(decode=False, requests=(object(),))
        assert (
            scope["_prepare_attention"](
                owner, query, object(), cache, step, object(), queries
            )
            is None
        )
        prepared = step.attention_inputs
        assert prepared[0] is supported
        assert prepared[1] is (q8 if supported else None)
        assert cache.rope_quant_window.call_args.kwargs["a8w4"] is supported
        if bounded:
            assert cache.rotate_query.call_args.args[-1] is prepared[1]
        else:
            assert cache.rope_quant_window.call_args.args[-1] is prepared[1]
    assert events == [
        ("probe", 65536),
        ("Q8", 65536),
        ("probe", 65537),
        ("BF16", 65537),
        ("probe", 4),
        ("Q8", 4),
    ]


@pytest.mark.parametrize("plugin", [False, True])
@pytest.mark.parametrize("a8w4", [False, True])
@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("bounded", [False, True])
def test_native_and_plugin_use_same_sources_and_commit_order(
    plugin, a8w4, decode, bounded
):
    events, calls = [], []

    def attend(*args, **kwargs):
        events.append("attention")
        calls.append((args, kwargs))
        return kwargs["out"].fill_(3)

    scope = {
        "envs": SimpleNamespace(ATOM_DSV41_A8W4_ATTN="auto" if a8w4 else "off"),
        "sparse_attn_v41_paged_2src": attend,
        "packed_prefill": attend,
        "packed_decode": lambda *args: attend(*args, out=args[0]),
        "join_stream": lambda *args: events.append("join"),
    }
    if plugin:
        scope = functions(
            "atom/plugin/vllm/v41_core_overrides.py", ["_attend_block"], scope
        )
    else:
        scope = functions(
            "atom/models/deepseek_v41/attention.py",
            [
                "forward",
                "_prepare_attention",
                "_prepare_attention_live",
                "_attention_inputs",
                "_attend",
            ],
            scope,
            class_name="Attention",
        )
    query = torch.zeros(1, 2, 64, 512, dtype=torch.bfloat16)
    q8 = (
        torch.empty_like(query, dtype=torch.float8_e4m3fn),
        torch.empty(1, 2, 64, 16, dtype=torch.uint8),
    )
    csa = (
        torch.empty(3, 256, dtype=torch.uint8),
        torch.empty(3, 32, dtype=torch.uint8),
    )
    ring = (
        torch.empty(8, 512, dtype=torch.uint8),
        torch.empty(8, 16, dtype=torch.uint8),
    )
    staged = (
        torch.empty(10, 512, dtype=torch.uint8),
        torch.empty(10, 16, dtype=torch.uint8),
    )
    csr = tuple(torch.zeros(3, dtype=torch.int32) for _ in range(4))
    step = SimpleNamespace(decode=decode, requests=(object(),))
    cache = SimpleNamespace(
        packed=True,
        kv_fp8=False,
        current_step=step,
        query_fp8=Mock(return_value=q8 if a8w4 else None),
        rope_quant_window=Mock(
            side_effect=lambda *a, **k: (
                events.append("prepare") or (staged if a8w4 else query),
                object(),
            )
        ),
        rotate_query=Mock(),
        attention_indices=Mock(return_value=csr),
        main_view=Mock(return_value=csa),
        ring_view=Mock(return_value=ring),
        write_window=Mock(side_effect=lambda *args: events.append("commit")),
        rope_positions=Mock(return_value=object()),
    )
    model = SimpleNamespace(
        heads=64,
        head_dim=512,
        groups=8,
        wo_a=SimpleNamespace(runs_bf16=False),
        spec=SimpleNamespace(layer_id=0, kv_owner=0),
        index_stream=None,
        compress_stream=None,
        attn_sink=torch.zeros(64),
        softmax_scale=512**-0.5,
        _fork_compress=Mock(return_value=False),
        project_qkv=Mock(return_value=(None, None)),
        qk_norm=Mock(return_value=(None, None, None)),
        _fork_select=Mock(),
        wq_b=Mock(return_value=query.flatten(-2)),
        _use_a8w4_attention=Mock(return_value=a8w4),
        _use_fused_attention=Mock(return_value=False),
        _a8w4_fusions=Mock(return_value=(False, False)),
        _project_out=Mock(side_effect=lambda value, *args: value),
    )
    queries = (
        SimpleNamespace(
            take=Mock(return_value=(None, None)),
            indices=Mock(return_value=csr),
            positions=object(),
        )
        if bounded
        else None
    )
    if plugin:
        result = torch.empty_like(query)
        scope["_attend_block"](model, result, None, None, cache, step, None, queries)
    else:
        for name in (
            "_prepare_attention",
            "_prepare_attention_live",
            "_attention_inputs",
            "_attend",
        ):
            setattr(model, name, MethodType(scope[name], model))
        result = scope["forward"](model, None, None, cache, step, None, queries)
    assert events == ["prepare", "join"] + (
        ["commit", "attention"] if decode else ["attention", "commit"]
    )
    ((args, kwargs),) = calls
    if a8w4:
        assert args[1] is csa and args[4] is (ring if decode else staged)
        assert args[0][0].data_ptr() == q8[0].data_ptr()
        assert kwargs["pool_scale_dtype"] == torch.float8_e4m3fn
    else:
        assert args[1] == (csa, ring)
        assert args[0].dtype == torch.bfloat16
    model._use_a8w4_attention.assert_called_once()
    probed_query, probed_cache = model._use_a8w4_attention.call_args.args
    assert (
        probed_query.data_ptr() == query.data_ptr()
        and probed_query.shape == query.shape
    )
    assert probed_cache is cache
    assert "backend" not in kwargs
    assert cache.query_fp8.call_args.kwargs == {"a8w4": a8w4}
    assert cache.rope_quant_window.call_args.kwargs == {"a8w4": a8w4}
    index_call = queries.indices if bounded else cache.attention_indices
    assert index_call.call_args.kwargs == {"a8w4": a8w4}
    assert torch.all(result == 3)


def test_native_fused_a8w4_consumes_norm_rope_kv_for_selected_queries():
    fused_op, fp8_op = Mock(), Mock()
    probe = Mock(return_value=True)
    scope = functions(
        "atom/models/deepseek_v41/attention.py",
        [
            "forward",
            "_a8w4_fusions",
            "_prepare_fused_attention",
            "_prepare_fused_attention_live",
            "_fused_output_buffers",
            "_attend",
        ],
        {
            "FP8_DTYPE": torch.float8_e4m3fn,
            "join_stream": Mock(),
            "fused_a8w4_attention": fused_op,
            "fused_sparse_attn_v41_paged_2src": fp8_op,
            "supports_fused_a8w4_attention": probe,
        },
        class_name="Attention",
    )
    hidden = torch.empty(1, 4, 32, dtype=torch.bfloat16)
    kv = torch.empty(1, 4, 512, dtype=torch.bfloat16)
    query = torch.empty(1, 2, 64 * 512, dtype=torch.bfloat16)
    source, window = object(), object()
    step = SimpleNamespace(requests=(object(),), decode=False)
    cache = SimpleNamespace(
        packed=True,
        window_fp8=True,
        kv_fp8=False,
        norm_rope_quant_window=Mock(return_value=(None, None, source, window)),
        main_view=Mock(),
        write_window=Mock(),
    )
    queries = SimpleNamespace(
        rows=torch.tensor([1, 3]),
        positions=object(),
        take=Mock(side_effect=lambda q, scale: (q[:, 1::2], scale[:, 1::2])),
        indices=Mock(return_value=tuple(object() for _ in range(4))),
    )
    model = SimpleNamespace(
        heads=64,
        head_dim=512,
        groups=8,
        spec=SimpleNamespace(layer_id=0, kv_owner=0),
        attn_sink=None,
        softmax_scale=512**-0.5,
        compress_stream=None,
        index_stream=None,
        _fused_a8w4=True,
        _norm_rope_a8w4=True,
        _use_fused_attention=Mock(return_value=False),
        _fork_compress=Mock(return_value=False),
        project_qkv=Mock(return_value=(hidden, kv)),
        qk_norm=Mock(),
        _fork_select=Mock(),
        wq_b=Mock(return_value=query),
        _project_quantized_out=Mock(),
    )
    for name in (
        "_a8w4_fusions",
        "_prepare_fused_attention_live",
        "_fused_output_buffers",
    ):
        setattr(model, name, MethodType(scope[name], model))
    model._prepare_fused_attention = Mock(
        wraps=MethodType(scope["_prepare_fused_attention"], model)
    )

    def attend(*args, **kwargs):
        assert step.attention_inputs == (True, None, source, window)
        return scope["_attend"](model, *args, **kwargs)

    model._attend = Mock(side_effect=attend)
    rope = object()
    scope["forward"](model, hidden, None, cache, step, rope, queries)

    probe.assert_called_once_with(
        hidden.device, (2, 64, 512), model.softmax_scale, rope
    )
    model._prepare_fused_attention.assert_called_once_with(
        hidden, kv, cache, step, rope, a8w4=True
    )
    assert model._attend.call_args.kwargs["fused"] is True
    queries.indices.assert_called_once_with(cache, model.spec, a8w4=True)
    assert step.attention_inputs is None
    fused_op.assert_called_once()
    assert fused_op.call_args.args[4] is source
    fp8_op.assert_not_called()
    cache.write_window.assert_called_once_with(0, window, step)


def test_bounded_queries_do_not_reuse_full_step_a8w4_indptrs():
    from dataclasses import dataclass, field

    @dataclass
    class Step:
        group_indices: dict = field(default_factory=dict)
        a8w4_indptrs: dict = field(default_factory=dict)
        window_rows: object = None

    gather = Mock(
        side_effect=lambda rows, *tables: tuple(t.index_select(0, rows) for t in tables)
    )

    scope = functions(
        "atom/models/deepseek_v41/bounded_replay.py",
        ["indices"],
        {"replace": replace, "_gather_rows": gather},
        class_name="QueryRows",
    )
    original = Step({0: object()}, {2: object()}, object())
    query = SimpleNamespace(index=original, ptr_rows=torch.tensor([1, 3, 4]))
    pptr, eptr = torch.tensor([0, 0, 2, 2, 5]), torch.tensor([0, 0, 3, 3, 7])
    cache = SimpleNamespace(
        attention_indices=Mock(return_value=(object(), pptr, object(), eptr))
    )
    _, pp, _, wp = scope["indices"](query, cache, object(), a8w4=True)
    gather.assert_called_once_with(query.ptr_rows, pptr, eptr)
    child = cache.attention_indices.call_args.args[1]
    assert (
        child.group_indices == {}
        and child.a8w4_indptrs == {}
        and child.window_rows is None
    )
    assert (
        original.a8w4_indptrs
        and original.group_indices
        and original.window_rows is not None
    )
    assert pp.tolist() == [0, 2, 5] and wp.tolist() == [0, 3, 7]


@pytest.mark.parametrize("row_ids", [[5, 0, 4, 3, 5, 1], []])
def test_mono_reference_gathers_before_packing_sources(row_ids, monkeypatch):
    pack = functions(OPS + "packed_rows.py", ["pack_rows"])["pack_rows"]
    gather = functions(
        "atom/models/deepseek_v41/mono/check.py",
        ["_gather_key_rows"],
        {"pack_rows": pack},
    )["_gather_key_rows"]
    data = torch.arange(7 * 32).view(7, 32).to(torch.uint8)
    scales = torch.arange(7, dtype=torch.uint8).view(7, 1)
    main, window = (data[:4], scales[:4]), (data[4:], scales[4:])
    ids = torch.tensor(row_ids, dtype=torch.int32)
    expected = pack(data[ids.long()], scales[ids.long()])
    cat = torch.cat
    calls = []

    def selected_only(parts, dim=0):
        assert dim == -1
        assert all(p.shape[0] == ids.numel() for p in parts)
        calls.append(tuple(p.shape for p in parts))
        return cat(parts, dim=dim)

    monkeypatch.setattr(torch, "cat", selected_only)
    torch.testing.assert_close(gather(main, window, ids), expected)
    assert len(calls) == 1
