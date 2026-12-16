# SPDX-License-Identifier: MIT
"""A8W4 host contracts without importing AITER or initializing a device."""

import ast
from dataclasses import replace
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
OPS = "atom/model_ops/attentions/deepseek_v41/"


def functions(path, names, scope=None, *, class_name=None):
    """Load the host boundary, as the vLLM copy tests do, without GPU imports."""
    tree = ast.parse((ROOT / path).read_text())
    body = tree.body
    if class_name:
        body = next(
            n.body for n in body if isinstance(n, ast.ClassDef) and n.name == class_name
        )
    selected = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in selected} == set(names)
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
        ["a8w4_attention_backend", "configured_a8w4_attention"],
        {
            "envs": SimpleNamespace(ATOM_DSV41_A8W4_ATTN="auto"),
            "get_mla_sparse_prefill_v41_backend": Mock(return_value="opus"),
            "native_group32_runs_bf16": Mock(return_value=False),
            "mla_sparse_prefill_v41": Mock(side_effect=lambda *a, **kw: kw["out"]),
            "mla_sparse_prefill_v41_fused": Mock(),
        },
    )

    return functions(
        OPS + "fp8_attention.py",
        ["_split", "sparse_attn_v41_paged_2src", "sparse_attn_v41_a8w4_qo"],
        {**scope, "FP8_DTYPE": torch.float8_e4m3fn},
    )


@pytest.mark.parametrize(
    "asm,opus,expected",
    [
        # gfx1250: the fused Q/O ASM entry, raw BF16 Q in, MXFP8 O out.
        ("asm", None, "asm"),
        # gfx950: OPUS reads MXFP8 Q and returns BF16 attention.
        (None, "opus", "opus"),
        ("asm", "opus", "asm"),
        (None, None, None),
    ],
)
@pytest.mark.parametrize("wo_a_runs_bf16", [False, True])
@pytest.mark.parametrize("rows", [0, 4, 65536])
def test_backend_describes_each_contract_with_its_own_q(
    api, asm, opus, expected, rows, wo_a_runs_bf16
):
    query = SimpleNamespace(
        shape=torch.Size((2, rows, 64, 512)),
        device=torch.device("cuda:3"),
        dtype=torch.bfloat16,
    )
    probe = api["get_mla_sparse_prefill_v41_backend"]
    probe.side_effect = lambda *args, q_dtype, **kwargs: (
        asm if q_dtype == torch.bfloat16 else opus
    )
    # "asm" hands its MXFP8 output to the group32 FP8 `wo_a`: not where it is BF16.
    if wo_a_runs_bf16 and expected == "asm":
        expected = opus
    assert api["a8w4_attention_backend"](query, 0.125, wo_a_runs_bf16) == expected
    planes = {
        "unified_kv_dtype": torch.uint8,
        "softmax_scale": 0.125,
        "unified_kv_scale_dtype": torch.float8_e4m3fn,
        "kv_dtype": torch.float8_e4m3fn,
        "kv_scale_dtype": torch.float8_e8m0fnu,
        "layout": "contiguous",
    }
    shape = (2 * rows, 64, 512)
    calls = []
    if not wo_a_runs_bf16:
        calls.append(call(query.device, shape, q_dtype=torch.bfloat16, **planes))
    if wo_a_runs_bf16 or asm is None:
        calls.append(
            call(
                query.device,
                shape,
                q_dtype=torch.float8_e4m3fn,
                q_scale_dtype=torch.float8_e8m0fnu,
                **planes,
            )
        )
    assert probe.call_args_list == calls


def test_off_needs_no_device_probe(api):
    api["envs"].ATOM_DSV41_A8W4_ATTN = "off"
    assert api["a8w4_attention_backend"](object(), 512**-0.5, False) is None
    api["get_mla_sparse_prefill_v41_backend"].assert_not_called()


def test_query_errors_are_not_silently_treated_as_fallback(api):
    api["get_mla_sparse_prefill_v41_backend"].side_effect = ValueError("bad metadata")
    query = SimpleNamespace(shape=torch.Size((1, 2, 64, 512)), device="cuda")
    with pytest.raises(ValueError, match="bad metadata"):
        api["a8w4_attention_backend"](query, 512**-0.5, False)


@pytest.mark.parametrize(
    "asm,opus,wo_a_runs_bf16,expected",
    [
        ("asm", None, False, True),
        # Calibration records A8W4 only where the layers will run it: the fused
        # Q/O contract needs the group32 FP8 `wo_a`.
        ("asm", None, True, False),
        ("asm", "opus", True, True),
        (None, "opus", False, True),
        (None, "opus", True, True),
        (None, None, False, False),
    ],
)
def test_calibration_probe_asks_the_layers_backend_decision(
    api, asm, opus, wo_a_runs_bf16, expected
):
    probe = api["get_mla_sparse_prefill_v41_backend"]
    probe.side_effect = lambda *args, q_dtype, **kwargs: (
        asm if q_dtype == torch.bfloat16 else opus
    )
    api["native_group32_runs_bf16"].return_value = wo_a_runs_bf16
    config = SimpleNamespace(
        kv_cache_dtype="fp4",
        hf_config=SimpleNamespace(num_attention_heads=64, head_dim=512),
        tensor_parallel_size=1,
        enable_dp_attention=False,
    )
    assert api["configured_a8w4_attention"](config, "cpu") is expected
    probed = [args[1] for args, _ in probe.call_args_list]
    assert probed and all(shape == (1, 64, 512) for shape in probed)
    config.kv_cache_dtype = "fp8"
    probe.reset_mock()
    assert api["configured_a8w4_attention"](config, "cpu") is False
    probe.assert_not_called()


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


@pytest.mark.parametrize("runs_bf16", [False, True])
@pytest.mark.parametrize(
    "packed,backend",
    [(False, "asm"), (False, "opus"), (True, None), (True, "asm"), (True, "opus")],
)
def test_only_packed_cache_queries_a8w4_backend(backend, packed, runs_bf16):
    probe = Mock(return_value=backend)
    scope = functions(
        "atom/models/deepseek_v41/attention.py",
        ["_use_a8w4_attention"],
        {"a8w4_attention_backend": probe},
        class_name="Attention",
    )
    query = object()
    owner = SimpleNamespace(
        softmax_scale=512**-0.5, wo_a=SimpleNamespace(runs_bf16=runs_bf16)
    )
    got = scope["_use_a8w4_attention"](owner, query, SimpleNamespace(packed=packed))
    assert got == (backend if packed else None)
    if packed:
        # The `wo_a` condition is part of the one backend decision.
        probe.assert_called_once_with(query, 512**-0.5, runs_bf16)
    else:
        probe.assert_not_called()


@pytest.mark.parametrize("backend", [None, "opus", "asm"])
@pytest.mark.parametrize("bounded", [False, True])
def test_every_q_producer_follows_the_backend_it_is_given(backend, bounded):
    scope = functions(
        "atom/models/deepseek_v41/attention.py",
        ["_prepare_attention", "_prepare_attention_live", "_attention_inputs"],
        {"envs": SimpleNamespace(ATOM_DSV41_A8W4_ATTN="auto")},
        class_name="Attention",
    )
    q8 = object()
    a8w4 = backend is not None
    cache = SimpleNamespace(
        packed=True,
        kv_fp8=False,
        query_fp8=Mock(return_value=q8 if a8w4 else None),
        rope_quant_window=Mock(return_value=(object(), object())),
        rotate_query=Mock(),
    )
    owner = SimpleNamespace(
        spec=SimpleNamespace(layer_id=0),
        # The decision is `forward`'s alone: nothing below asks again.
        _use_a8w4_attention=Mock(side_effect=AssertionError("asked again")),
    )
    for name in ("_prepare_attention_live", "_attention_inputs"):
        setattr(owner, name, MethodType(scope[name], owner))
    queries = SimpleNamespace(positions=object()) if bounded else None
    query = SimpleNamespace(shape=torch.Size((1, 4, 64, 512)), device="cuda:1")
    step = SimpleNamespace(decode=False, requests=(object(),))
    kv, rope = object(), object()
    assert (
        scope["_prepare_attention"](
            owner, query, kv, cache, step, rope, queries, backend
        )
        is None
    )
    prepared = step.attention_inputs
    assert prepared[0] is a8w4
    assert cache.rope_quant_window.call_args.kwargs["a8w4"] is a8w4
    if backend == "asm":
        # BF16 Q goes to the fused Q/O kernel: no Q8 and no Q rotation.
        assert prepared[1] is None
        assert cache.rope_quant_window.call_args.args[1] is None
        cache.query_fp8.assert_not_called()
        cache.rotate_query.assert_not_called()
    else:
        assert prepared[1] is (q8 if a8w4 else None)
        cache.query_fp8.assert_called_once_with(query, a8w4=a8w4)
        if bounded:
            assert cache.rotate_query.call_args.args[-1] is prepared[1]
        else:
            assert cache.rope_quant_window.call_args.args[-1] is prepared[1]
    owner._use_a8w4_attention.assert_not_called()


def test_the_asm_entry_gets_every_source_in_its_own_order(api):
    """`sparse_attn_v41_a8w4_qo` hands AITER's fused Q/O entry the planes,
    the CSRs (indptr before indices) and the output pair in the order that
    entry takes them."""
    rows, heads, dim, groups = 3, 64, 512, 8
    owner = torch.empty(5 * (256 + 32), dtype=torch.uint8)
    pool = (owner[: 5 * 256].view(5, 256), owner[5 * 256 :].view(5, 32))
    window = torch.empty(7 * 528, dtype=torch.uint8)
    swa = (window[: 7 * 512].view(7, 512), window[7 * 512 :].view(7, 16))
    query = torch.empty(rows, heads, dim, dtype=torch.bfloat16)
    rope = SimpleNamespace(cos_cache=object(), sin_cache=object())
    # Longer than the rows, and not flat: the first `rows` of the flattened ids.
    positions = torch.arange(10, dtype=torch.int64).view(2, 5)
    csr = [torch.zeros(4, dtype=torch.int32) for _ in range(4)]
    sink = torch.zeros(heads)
    out = torch.empty(rows, groups, heads * dim // groups, dtype=torch.float8_e4m3fn)
    out_scale = torch.empty(
        rows, groups, heads * dim // groups // 32, dtype=torch.float8_e8m0fnu
    )
    asm = api["mla_sparse_prefill_v41_fused"]
    result = api["sparse_attn_v41_a8w4_qo"](
        query,
        pool,
        csr[0],
        csr[1],
        swa,
        csr[2],
        csr[3],
        sink,
        512**-0.5,
        rope=rope,
        positions=positions,
        out=out,
        out_scale=out_scale,
    )
    assert result == (out, out_scale)
    ((args, kwargs),) = asm.call_args_list
    assert args[0] is query
    assert args[1] is rope.cos_cache and args[2] is rope.sin_cache
    assert args[3].tolist() == list(range(rows))
    for at, source, dtype in (
        (4, pool[0], torch.uint8),
        (5, pool[1], torch.float8_e4m3fn),
        (6, swa[0], torch.float8_e4m3fn),
        (7, swa[1], torch.float8_e8m0fnu),
    ):
        assert args[at].data_ptr() == source.data_ptr() and args[at].dtype == dtype
    # AITER takes each CSR as indptr, then indices; ATOM's sources as indices,
    # then indptr, prefix before extend.
    assert args[8] is csr[1] and args[9] is csr[0]
    assert args[10] is csr[3] and args[11] is csr[2]
    assert args[12] is sink and args[13] == 512**-0.5
    assert len(args) == 14
    assert set(kwargs) == {"out", "out_scale"}
    assert kwargs["out"].data_ptr() == out.data_ptr()
    assert kwargs["out"].shape == (rows, heads, dim)
    assert kwargs["out"].dtype == torch.float8_e4m3fn
    assert kwargs["out_scale"].data_ptr() == out_scale.data_ptr()
    assert kwargs["out_scale"].shape == (rows, heads, dim // 32)
    assert kwargs["out_scale"].dtype == torch.uint8


@pytest.mark.parametrize("plugin", [False, True])
@pytest.mark.parametrize("backend", [None, "opus", "asm"])
@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("bounded", [False, True])
def test_native_and_plugin_use_same_sources_and_commit_order(
    plugin, backend, decode, bounded
):
    a8w4 = backend is not None
    asm = backend == "asm"
    events, calls = [], []

    def attend(*args, **kwargs):
        events.append("attention")
        calls.append((args, kwargs))
        return kwargs["out"].fill_(3)

    def attend_qo(*args, **kwargs):
        events.append("attention")
        calls.append((args, kwargs))
        kwargs["out"].fill_(3)
        return kwargs["out"], kwargs["out_scale"]

    scope = {
        "envs": SimpleNamespace(ATOM_DSV41_A8W4_ATTN="auto" if backend else "off"),
        "sparse_attn_v41_paged_2src": attend,
        "sparse_attn_v41_a8w4_qo": attend_qo,
        "packed_prefill": attend,
        "packed_decode": lambda *args: attend(*args, out=args[0]),
        "join_stream": lambda *args: events.append("join"),
        "FP8_DTYPE": torch.float8_e4m3fn,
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
                "_fused_output_buffers",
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
        query_fp8=Mock(return_value=q8 if a8w4 and not asm else None),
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
        tail_plan=Mock(),
    )
    model = SimpleNamespace(
        heads=64,
        head_dim=512,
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
        _use_a8w4_attention=Mock(return_value=backend),
        _use_fused_attention=Mock(return_value=False),
        groups=8,
        _project_out=Mock(side_effect=lambda value, *args: value),
        # The MXFP8 planes go to wo_a as they are: [rows, G, H * D // G] views.
        _project_quantized_out=Mock(side_effect=lambda x_fp8, *args: x_fp8),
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
    rope = SimpleNamespace(cos_cache=object(), sin_cache=object())
    if plugin:
        result = torch.empty_like(query)
        extra = {"backend": backend}
        if asm:
            planes = (
                torch.empty(2, 8, 4096, dtype=torch.float8_e4m3fn),
                torch.empty(2, 8, 128, dtype=torch.uint8),
            )
            result = planes[0]
            extra["attn_out_scale"] = planes[1]
        scope["_attend_block"](
            model, result, None, None, cache, step, rope, queries, **extra
        )
    else:
        for name in (
            "_fused_output_buffers",
            "_prepare_attention",
            "_prepare_attention_live",
            "_attention_inputs",
            "_attend",
        ):
            setattr(model, name, MethodType(scope[name], model))
        result = scope["forward"](model, None, None, cache, step, rope, queries)
    assert events == ["prepare", "join"] + (
        ["commit", "attention"] if decode else ["attention", "commit"]
    )
    ((args, kwargs),) = calls
    if asm:
        # Raw BF16 Q in, MXFP8 O out through the forward's output planes: the
        # fused mode's call, the A8W4 kernel for the fused kernel.
        assert args[0].data_ptr() == query.data_ptr()
        assert args[0].dtype == torch.bfloat16
        assert args[1] is csa
        assert args[2] is csr[0] and args[3] is csr[1]
        assert args[4] is (ring if decode else staged)
        assert args[5] is csr[2] and args[6] is csr[3]
        assert args[7] is model.attn_sink and args[8] == 512**-0.5
        assert len(args) == 9
        assert set(kwargs) == {"rope", "positions", "out", "out_scale"}
        assert kwargs["rope"] is rope
        assert kwargs["positions"] is (
            queries.positions if bounded else cache.rope_positions.return_value
        )
        assert kwargs["out"].dtype == torch.float8_e4m3fn
        assert kwargs["out"].shape == (2, 8, 4096)
        assert kwargs["out_scale"].dtype == torch.float8_e8m0fnu
        assert kwargs["out_scale"].shape == (2, 8, 128)
        assert kwargs["out"].data_ptr() == result.data_ptr()
        # The query rows are not rotated or quantized beforehand.
        cache.query_fp8.assert_not_called()
        cache.rotate_query.assert_not_called()
        # The shared decode tail plan is the fused FP8 kernel's, not this entry's.
        cache.tail_plan.assert_not_called()
    elif a8w4:
        assert args[1] is csa and args[4] is (ring if decode else staged)
        assert args[0][0].data_ptr() == q8[0].data_ptr()
        assert kwargs["pool_scale_dtype"] == torch.float8_e4m3fn
    else:
        assert args[1] == (csa, ring)
        assert args[0].dtype == torch.bfloat16
    if not plugin:
        # Asked once per forward, whatever the backend.
        model._use_a8w4_attention.assert_called_once()
        probed_query, probed_cache = model._use_a8w4_attention.call_args.args
        assert (
            probed_query.data_ptr() == query.data_ptr()
            and probed_query.shape == query.shape
        )
        assert probed_cache is cache
    if not asm:
        assert "backend" not in kwargs
        assert cache.query_fp8.call_args.kwargs == {"a8w4": a8w4}
    assert cache.rope_quant_window.call_args.kwargs == {"a8w4": a8w4}
    index_call = queries.indices if bounded else cache.attention_indices
    assert index_call.call_args.kwargs == {"a8w4": a8w4}
    assert torch.all(result == 3)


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
