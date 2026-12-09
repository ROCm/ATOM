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
        ["a8w4_attention_backend", "supports_a8w4_attention"],
        {
            "envs": SimpleNamespace(ATOM_DSV41_A8W4_ATTN="auto"),
            "get_mla_sparse_prefill_v41_backend": Mock(return_value="opus"),
            "mla_sparse_prefill_v41": Mock(side_effect=lambda *a, **kw: kw["out"]),
        },
    )

    return functions(
        OPS + "fp8_attention.py",
        ["_split", "sparse_attn_v41_paged_2src"],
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
@pytest.mark.parametrize("rows", [0, 4, 65536])
def test_support_query_describes_each_contract_with_its_own_q(
    api, asm, opus, expected, rows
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
    assert api["a8w4_attention_backend"](query, 0.125) == expected
    planes = {
        "unified_kv_dtype": torch.uint8,
        "softmax_scale": 0.125,
        "unified_kv_scale_dtype": torch.float8_e4m3fn,
        "kv_dtype": torch.float8_e4m3fn,
        "kv_scale_dtype": torch.float8_e8m0fnu,
        "layout": "contiguous",
    }
    shape = (2 * rows, 64, 512)
    calls = [call(query.device, shape, q_dtype=torch.bfloat16, **planes)]
    if asm is None:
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
    probe.reset_mock()
    assert api["supports_a8w4_attention"](query, 0.125) is (expected is not None)
    assert probe.call_args_list == calls


def test_off_needs_no_device_probe(api):
    api["envs"].ATOM_DSV41_A8W4_ATTN = "off"
    assert api["a8w4_attention_backend"](object(), 512**-0.5) is None
    assert api["supports_a8w4_attention"](object(), 512**-0.5) is False
    api["get_mla_sparse_prefill_v41_backend"].assert_not_called()


def test_query_errors_are_not_silently_treated_as_fallback(api):
    api["get_mla_sparse_prefill_v41_backend"].side_effect = ValueError("bad metadata")
    query = SimpleNamespace(shape=torch.Size((1, 2, 64, 512)), device="cuda")
    with pytest.raises(ValueError, match="bad metadata"):
        api["supports_a8w4_attention"](query, 512**-0.5)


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
    # Only the ASM contract hands its MXFP8 output straight to the FP8 wo_a.
    expected = None if not packed or (backend == "asm" and runs_bf16) else backend
    assert (
        scope["_use_a8w4_attention"](owner, query, SimpleNamespace(packed=packed))
        == expected
    )
    if packed:
        probe.assert_called_once_with(query, 512**-0.5)
    else:
        probe.assert_not_called()


def test_opus_selection_reads_no_wo_a():
    """gfx950 owners without a `wo_a` still select OPUS A8W4."""
    scope = functions(
        "atom/models/deepseek_v41/attention.py",
        ["_use_a8w4_attention"],
        {"a8w4_attention_backend": Mock(return_value="opus")},
        class_name="Attention",
    )
    owner = SimpleNamespace(softmax_scale=512**-0.5)
    assert (
        scope["_use_a8w4_attention"](owner, object(), SimpleNamespace(packed=True))
        == "opus"
    )


@pytest.mark.parametrize("contract", ["asm", "opus"])
@pytest.mark.parametrize("bounded", [False, True])
def test_support_is_requeried_before_each_q_producer(api, bounded, contract):
    events = []

    def probe(device, shape, *, q_dtype, **kwargs):
        bf16 = q_dtype == torch.bfloat16
        events.append(("probe", shape[0], "bf16" if bf16 else "fp8"))
        if shape[0] > 65536 or bf16 != (contract == "asm"):
            return None
        return contract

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
            "a8w4_attention_backend": api["a8w4_attention_backend"],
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
    owner = SimpleNamespace(
        softmax_scale=512**-0.5,
        spec=SimpleNamespace(layer_id=0),
        wo_a=SimpleNamespace(runs_bf16=False),
    )
    for name in ("_use_a8w4_attention", "_prepare_attention_live", "_attention_inputs"):
        setattr(owner, name, MethodType(scope[name], owner))
    queries = SimpleNamespace(positions=object()) if bounded else None
    rotated = 0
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
        assert cache.rope_quant_window.call_args.kwargs["a8w4"] is supported
        if supported and contract == "asm":
            # BF16 Q goes to the fused Q/O kernel: no Q8 and no Q rotation.
            assert prepared[1] is None
            assert cache.rope_quant_window.call_args.args[1] is None
            assert cache.rotate_query.call_count == rotated
        else:
            assert prepared[1] is (q8 if supported else None)
            if bounded:
                assert cache.rotate_query.call_args.args[-1] is prepared[1]
            else:
                assert cache.rope_quant_window.call_args.args[-1] is prepared[1]
        rotated = cache.rotate_query.call_count
    expected = []
    for rows in (65536, 65537, 4):
        supported = rows <= 65536
        expected.append(("probe", rows, "bf16"))
        if supported and contract == "asm":
            continue
        expected += [("probe", rows, "fp8"), ("Q8" if supported else "BF16", rows)]
    assert events == expected


@pytest.mark.parametrize("plugin", [False, True])
@pytest.mark.parametrize("backend", [None, "opus", "asm"])
@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("bounded", [False, True])
def test_native_and_plugin_use_same_sources_and_commit_order(
    plugin, backend, decode, bounded
):
    # The plugin copy runs A8W4 only on the MXFP8-Q ("opus") contract; a
    # cache served only by "asm" attends through the BF16 packed kernels there.
    a8w4 = backend == "opus" or (backend == "asm" and not plugin)
    events, calls = [], []

    def attend(*args, **kwargs):
        events.append("attention")
        calls.append((args, kwargs))
        return kwargs["out"].fill_(3)

    def attend_qo(*args):
        events.append("attention")
        calls.append((args, {}))
        args[-1][0].fill_(3)
        return args[-1]

    scope = {
        "envs": SimpleNamespace(ATOM_DSV41_A8W4_ATTN="auto" if backend else "off"),
        "sparse_attn_v41_paged_2src": attend,
        "sparse_attn_v41_a8w4_qo": attend_qo,
        "packed_prefill": attend,
        "packed_decode": lambda *args: attend(*args, out=args[0]),
        "join_stream": lambda *args: events.append("join"),
        "_log_asm_a8w4_declined": Mock(),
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
        # A8W4's planes go to wo_a as they are: [rows, G, H * D // G] views.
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
        rope = SimpleNamespace(cos_cache=object(), sin_cache=object())
        result = scope["forward"](model, None, None, cache, step, rope, queries)
    assert events == ["prepare", "join"] + (
        ["commit", "attention"] if decode else ["attention", "commit"]
    )
    ((args, kwargs),) = calls
    fused = backend == "asm" and not plugin
    if fused:
        # Raw BF16 Q in, MXFP8 O out through the forward's own buffers.
        assert args[0].data_ptr() == query.data_ptr()
        assert args[0].dtype == torch.bfloat16
        assert args[1] is rope.cos_cache and args[2] is rope.sin_cache
        assert args[4] is csa and args[7] is (ring if decode else staged)
        assert args[12][0].data_ptr() == q8[0].data_ptr()
        assert args[12][1].data_ptr() == q8[1].data_ptr()
    elif a8w4:
        assert args[1] is csa and args[4] is (ring if decode else staged)
        assert args[0][0].data_ptr() == q8[0].data_ptr()
        assert kwargs["pool_scale_dtype"] == torch.float8_e4m3fn
    else:
        assert args[1] == (csa, ring)
        assert args[0].dtype == torch.bfloat16
    # The native forward also asks once more, outside the eager region, to
    # allocate A8W4's MXFP8 output where a recording's `_project_quantized_out`
    # reads it.
    assert model._use_a8w4_attention.call_count == (1 if plugin else 2)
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
    # The plugin says so when it declines the "asm" contract native ATOM runs.
    declined = scope["_log_asm_a8w4_declined"].call_count
    assert declined == (1 if plugin and backend == "asm" else 0)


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
