# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The plugin's attention forward is a copy, and copies go stale.

`atom.plugin.vllm.v41_core_overrides` carries its own `Attention.forward` --
the compressor fork, the rotations, the decode/prefill dispatch and the ring
write -- so that the attention half can sit inside a capture break writing
into a caller-owned buffer. Core returns its output directly to ATOM's own
engine.

The hazard that buys is specific: if `atom/models/deepseek_v41/attention.py`
changes how it attends and this copy does not, the copy keeps running the
old arithmetic. That is not a crash. The PR that added `queries` for bounded
replay would have been exactly this -- a new branch in core, absent here,
answering with the wrong rows on a path nobody re-measured.

So this pins core's body by digest. When it goes red the message is "core's
forward moved; port the change", not "the copy is wrong" -- the test cannot
know which. Updating the digest without reading the diff is the one way to
defeat it, which is why the failure says so.

Full-line comments and blank lines are excluded: a re-worded comment is not a change
in what the forward computes, and a digest that fired on those would be
retrained into noise within a month.
"""

import ast
import hashlib
import pathlib
import sys
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from aiter_stub import atom_under_stubs

NEWLINE = chr(10)
ROOT = pathlib.Path(__file__).resolve().parents[1]
CORE = ROOT / "atom/models/deepseek_v41/attention.py"
PLUGIN = ROOT / "atom/plugin/vllm/v41_core_overrides.py"

# sha256 of core's attention forward/preparation helpers, comments and blank
# lines stripped. vLLM keeps preparation inside its existing attention break;
# native TokenGraph's fixed/live placement does not change the copied math.
CORE_PREPARE_DIGEST = "be867dc7c7620cf8"
# Native fused FP8 decode can share AITER tail plans on its step. The vLLM
# capture break does not own those CSR buffers and uses ordinary fused dispatch.
# Core's packed prefill takes the step's query tile (`BatchStep.query_tile`);
# not ported on purpose: the plugin keeps the kernel's default tile.
# The plugin uses the same decode query/window gate in _attend_block
# and skips the second ring write when the kernel succeeds.
CORE_FORWARD_DIGEST = "ab88e8f311112d9f"


@pytest.fixture
def plugin_attention():
    """Exercise the copied functions in CPU CI without importing vLLM/AITER."""
    names = {"_attn_out_buffer", "_attend_block", "_forward"}
    functions = [
        node
        for node in ast.parse(PLUGIN.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in functions} == names
    scope = {"torch": torch, "FP8_DTYPE": torch.float8_e4m3fn}
    exec(  # noqa: S102 - execute only AST nodes from this repository's source.
        compile(ast.Module(body=functions, type_ignores=[]), str(PLUGIN), "exec"),
        scope,
    )
    return SimpleNamespace(**{name: scope[name] for name in names})


@pytest.mark.parametrize("fused_quant", [False, True])
@pytest.mark.parametrize("bounded_queries", [False, True])
def test_plugin_forward_passes_fused_quant_into_capture_break(
    plugin_attention, fused_quant, bounded_queries
):
    calls = []

    class Attention:
        _use_fused_attention = staticmethod(lambda *args: False)
        _a8w4_fusions = staticmethod(lambda *args: (False, False))
        heads = 2
        head_dim = 16

        def _atom_v41_attend_block(
            self,
            attn_out,
            hidden,
            scale,
            cache,
            step,
            rope,
            queries,
            hidden_fp8=None,
            *,
            fused=False,
            fused_a8w4=False,
            norm_a8w4=False,
        ):
            calls.append(
                (
                    self,
                    attn_out,
                    hidden,
                    scale,
                    cache,
                    step,
                    rope,
                    queries,
                    hidden_fp8,
                    fused,
                    fused_a8w4,
                    norm_a8w4,
                )
            )

    attention = Attention()
    attention._project_out = Mock(return_value=object())
    hidden = torch.empty(1, 2, 32, dtype=torch.bfloat16)
    hidden_fp8 = (
        torch.empty_like(hidden, dtype=torch.float8_e4m3fn) if fused_quant else None
    )
    scale = torch.empty(1, 2, 1, dtype=torch.uint8) if fused_quant else None
    positions = object()
    cache = SimpleNamespace(packed=False, rope_positions=Mock(return_value=positions))
    queries = SimpleNamespace(positions=object()) if bounded_queries else None
    step, rope = object(), object()
    kwargs = {"hidden_fp8": hidden_fp8} if fused_quant else {}

    output = plugin_attention._forward(
        attention, hidden, scale, cache, step, rope, queries, **kwargs
    )

    assert len(calls) == 1
    call = calls[0]
    assert call[0] is attention
    attn_out = call[1]
    assert attn_out.shape == (1, 2, 2, 16)
    assert attn_out.dtype == torch.bfloat16
    assert call[2] is hidden and call[3] is scale
    assert call[4] is cache and call[5] is step and call[6] is rope
    assert call[7] is queries and call[8] is hidden_fp8
    assert call[9] is False
    assert call[10] is False
    assert call[11] is False
    attention._project_out.assert_called_once_with(
        attn_out, rope, queries.positions if bounded_queries else positions
    )
    assert output is attention._project_out.return_value


def test_plugin_forward_carries_mx_scale_across_the_break_as_bytes(
    plugin_attention,
):
    """vLLM's weak-ref op refuses float8_e8m0fnu (ScalarType 44), so the MX
    scale must reach the break as uint8 over the same storage."""
    calls = []

    class Attention:
        _use_fused_attention = staticmethod(lambda *args: False)
        _a8w4_fusions = staticmethod(lambda *args: (False, False))
        heads = 2
        head_dim = 16

        def _atom_v41_attend_block(self, *args, **kwargs):
            calls.append((args, kwargs))

    attention = Attention()
    attention._project_out = Mock(return_value=object())
    hidden = torch.empty(1, 2, 32, dtype=torch.bfloat16)
    hidden_fp8 = torch.empty_like(hidden, dtype=torch.float8_e4m3fn)
    scale = torch.empty(1, 2, 1, dtype=torch.float8_e8m0fnu)
    cache = SimpleNamespace(packed=False, rope_positions=Mock(return_value=object()))

    plugin_attention._forward(
        attention, hidden, scale, cache, object(), object(), None, hidden_fp8=hidden_fp8
    )

    ((args, kwargs),) = calls
    crossed = args[2]  # self is bound, so args starts at attn_out
    assert crossed.dtype == torch.uint8
    assert crossed.data_ptr() == scale.data_ptr() and crossed.shape == scale.shape
    assert args[7] is hidden_fp8
    assert kwargs == {
        "hidden_scale_dtype": torch.float8_e8m0fnu,
        "fused": False,
        "fused_a8w4": False,
        "norm_a8w4": False,
    }


def test_plugin_attend_block_restores_the_mx_scale(plugin_attention):
    class ReachedSelection(Exception):
        pass

    hidden = torch.empty(1, 2, 32, dtype=torch.bfloat16)
    hidden_fp8 = torch.empty_like(hidden, dtype=torch.float8_e4m3fn)
    scale = torch.empty(1, 2, 1, dtype=torch.float8_e8m0fnu)
    attention = SimpleNamespace(
        _fork_compress=Mock(return_value=True),
        project_qkv=Mock(return_value=(object(), object())),
        qk_norm=Mock(return_value=(object(), object(), object())),
        _fork_select=Mock(side_effect=ReachedSelection),
        _decode_query_window_op=None,
    )
    cache = SimpleNamespace(current_step=object())
    with pytest.raises(ReachedSelection):
        plugin_attention._attend_block(
            attention,
            None,
            hidden,
            scale.view(torch.uint8),
            cache,
            object(),
            object(),
            None,
            hidden_fp8,
            hidden_scale_dtype=torch.float8_e8m0fnu,
        )
    (qkv_input, restored), _ = attention.project_qkv.call_args
    assert qkv_input is hidden_fp8
    assert restored.dtype == torch.float8_e8m0fnu
    assert restored.data_ptr() == scale.data_ptr()


@pytest.mark.parametrize("fused_quant", [False, True])
def test_plugin_quantized_qkv_preserves_bf16_auxiliary_readers(
    plugin_attention, fused_quant
):
    class ReachedSelection(Exception):
        pass

    hidden = torch.empty(1, 2, 32, dtype=torch.bfloat16)
    hidden_fp8 = (
        torch.empty_like(hidden, dtype=torch.float8_e4m3fn) if fused_quant else None
    )
    scale = torch.empty(1, 2, 1, dtype=torch.uint8) if fused_quant else None
    qr, qr_scale, kv = object(), object(), object()
    attention = SimpleNamespace(
        _fork_compress=Mock(return_value=True),
        project_qkv=Mock(return_value=(object(), object())),
        qk_norm=Mock(return_value=(qr, qr_scale, kv)),
        _fork_select=Mock(side_effect=ReachedSelection),
        _decode_query_window_op=None,
    )
    frozen_step, live_step, rope = object(), object(), object()
    cache = SimpleNamespace(current_step=live_step)
    kwargs = {"hidden_fp8": hidden_fp8} if fused_quant else {}
    with pytest.raises(ReachedSelection):
        plugin_attention._attend_block(
            attention,
            None,
            hidden,
            scale,
            cache,
            frozen_step,
            rope,
            None,
            **kwargs,
        )
    attention._fork_compress.assert_called_once_with(hidden, cache, live_step, rope)
    attention.project_qkv.assert_called_once_with(
        hidden_fp8 if fused_quant else hidden, scale
    )
    attention._fork_select.assert_called_once_with(
        hidden, qr, qr_scale, cache, live_step, rope, compressed=True
    )


@pytest.fixture
def core_attention():
    """Exercise native eager-boundary arguments without loading GPU kernels."""
    cls = next(
        node
        for node in ast.parse(CORE.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "Attention"
    )
    names = {
        "forward",
        "_attend",
        "_fused_output_buffers",
        "_zero_mxfp8",
        "_a8w4_fusions",
    }
    functions = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in functions} == names
    for node in functions:
        node.decorator_list = []
    scope = {
        "torch": torch,
        "FP8_DTYPE": torch.float8_e4m3fn,
        "join_stream": lambda *args: None,
        "fused_a8w4_attention": Mock(),
        "fused_sparse_attn_v41_paged_2src": Mock(),
    }
    exec(  # noqa: S102 - execute only AST nodes from this repository's source.
        compile(ast.Module(body=functions, type_ignores=[]), str(CORE), "exec"),
        scope,
    )
    return SimpleNamespace(**scope)


@pytest.mark.parametrize("stage", ["idle", "decode", "prefill"])
@pytest.mark.parametrize("a8w4", [False, True], ids=["fp8", "a8w4"])
def test_core_fused_output_scale_crosses_break_without_copy(
    core_attention, stage, a8w4
):
    """A byte-only weak-ref boundary must preserve the kernel's E8M0 storage."""
    hidden = torch.zeros(1, 2, 32, dtype=torch.bfloat16)
    kv = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
    cache = SimpleNamespace(
        norm_rope_quant_window=Mock(return_value=(hidden, None, kv, None)),
        attention_indices=Mock(return_value=(None, None, None, None)),
        rope_positions=Mock(return_value=torch.zeros(2, dtype=torch.int64)),
        ring_view=Mock(return_value=object()),
        write_window=Mock(),
        tail_plan=Mock(return_value=object()),
        pool=object(),
        main_view=Mock(return_value=object()),
        packed=a8w4,
        kv_fp8=True,
    )
    step = SimpleNamespace(
        requests=() if stage == "idle" else (object(),), decode=stage == "decode"
    )
    attention = SimpleNamespace(
        spec=SimpleNamespace(layer_id=0, kv_owner=0, ratio=1),
        heads=8,
        head_dim=4,
        groups=1,
        attn_sink=None,
        softmax_scale=1.0,
        index_stream=None,
        compress_stream=None,
        qk_norm=object(),
        _fork_compress=Mock(),
        project_qkv=Mock(return_value=(hidden, kv)),
        _use_fused_attention=Mock(return_value=not a8w4),
        _a8w4_fusions=Mock(return_value=(a8w4, a8w4)),
        _decode_query_window_op=None,
        _prepare_fused_attention=Mock(return_value=(hidden, None)),
        _fork_select=Mock(),
        wq_b=Mock(return_value=hidden),
        _project_quantized_out=Mock(),
    )
    step.attention_inputs = (a8w4, None, kv, None)
    attention._fused_output_buffers = MethodType(
        core_attention._fused_output_buffers, attention
    )
    attention._zero_mxfp8 = core_attention._zero_mxfp8
    addresses = []

    def byte_only_boundary(*args, **kwargs):
        scale = kwargs["out_scale"]
        assert scale.dtype == torch.uint8
        addresses.append(scale.data_ptr())
        return core_attention._attend(attention, *args, **kwargs)

    def kernel(*args, out, out_scale, **kwargs):
        if stage == "decode" and not a8w4:
            assert kwargs["tail_plan"] is cache.tail_plan.return_value
        else:
            assert "tail_plan" not in kwargs
        assert out_scale.dtype == torch.float8_e8m0fnu
        assert out_scale.data_ptr() == addresses[-1]
        out.view(torch.uint8).zero_()
        out_scale.view(torch.uint8).fill_(127)

    attention._attend = byte_only_boundary
    if a8w4:
        attend, other = (
            core_attention.fused_a8w4_attention,
            core_attention.fused_sparse_attn_v41_paged_2src,
        )
    else:
        attend, other = (
            core_attention.fused_sparse_attn_v41_paged_2src,
            core_attention.fused_a8w4_attention,
        )
    attend.side_effect = kernel
    core_attention.forward(attention, hidden, None, cache, step, object())

    assert len(addresses) == 1
    output, scale, _, _ = attention._project_quantized_out.call_args.args
    assert scale.dtype == torch.float8_e8m0fnu
    assert scale.data_ptr() == addresses[0]
    assert torch.all(scale.view(torch.uint8) == 127)
    assert torch.count_nonzero(output.view(torch.uint8)) == 0
    assert attend.call_count == (stage != "idle")
    other.assert_not_called()
    assert cache.tail_plan.call_count == (stage == "decode" and not a8w4)


def _core_forward() -> str:
    """The source of the attention half the plugin copies: `Attention.forward`
    and its preparation/attention helpers, by AST rather than text markers.

    A "next def" marker would have nothing to find after the class's last
    method -- and a marker that silently matches to end-of-file would fold
    every later edit into the digest.
    """
    src = CORE.read_text()
    cls = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.ClassDef) and n.name == "Attention"
    )
    lines = src.split("\n")
    return "\n".join(
        line.rstrip()
        for name in (
            "forward",
            "_fused_output_buffers",
            "_zero_mxfp8",
            "_prepare_fused_attention",
            "_prepare_fused_attention_live",
            "_prepare_attention",
            "_prepare_attention_live",
            "_attention_inputs",
            "_attend_fused_a8w4",
            "_attend",
        )
        for fn in cls.body
        if isinstance(fn, ast.FunctionDef) and fn.name == name
        for line in lines[fn.lineno - 1 : fn.end_lineno]
        if line.strip() and not line.strip().startswith("#")
    )


def test_the_markers_still_match_something():
    """A digest over an empty string would pass forever."""
    body = _core_forward()
    assert len(body.split("\n")) > 40, body[:200]
    assert "sparse_attn_v4_paged_2src" in body


def test_core_forward_has_not_moved_under_the_copy():
    digest = hashlib.sha256(_core_forward().encode()).hexdigest()[:16]
    assert digest == CORE_FORWARD_DIGEST, (
        "`Attention.forward` in atom/models/deepseek_v41/attention.py has "
        "changed. The vLLM plugin keeps a copy of it in "
        "atom/plugin/vllm/v41_core_overrides.py (`_attend_block` / "
        "`_forward`) so the attention half can run inside a capture break. "
        "Port the change there, then update CORE_FORWARD_DIGEST to "
        f"{digest!r}. Updating the digest alone leaves the plugin running "
        "the old arithmetic, which produces wrong rows rather than an error."
    )


def _core_prepare() -> str:
    src = (ROOT / "atom/model_ops/attentions/deepseek_v41/backend.py").read_text()
    cls = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.ClassDef) and n.name == "DeepseekV41MetadataBuilder"
    )
    fn = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_prepare"
    )
    return NEWLINE.join(
        line.rstrip()
        for line in src.split(NEWLINE)[fn.lineno - 1 : fn.end_lineno]
        if line.strip() and not line.strip().startswith("#")
    )


def test_core_prepare_has_not_moved_under_its_copy():
    """The second copy, and the one with the worse history.

    `_prepare` reads a batch protocol that main extends: the V4.1 report
    added `is_final_chunk` and `replaying` to it, and the plugin's fabricated
    batches did not carry them -- which cost a four-minute model load and an
    AttributeError in a GPU worker before a single token. A copy of the
    reader makes that class of change silent instead, so it is pinned.
    """
    body = _core_prepare()
    assert len(body.split(NEWLINE)) > 60, "the _prepare marker matched too little"
    digest = hashlib.sha256(body.encode()).hexdigest()[:16]
    assert digest == CORE_PREPARE_DIGEST, (
        "`DeepseekV41MetadataBuilder._prepare` has changed. The vLLM plugin "
        "keeps a copy in atom/plugin/vllm/v41_core_overrides.py so a captured "
        "dummy batch can reuse one scratch cache. Port the change, then set "
        f"CORE_PREPARE_DIGEST to {digest!r}."
    )


def test_the_copy_still_covers_both_dispatch_arms():
    """Cheap structural check beside the digest: the copy must still carry
    the four kernel paths, so a merge that drops one is caught even if the
    digest was refreshed."""
    copy = PLUGIN.read_text()
    for name in (
        "packed_decode",
        "packed_prefill",
        "sparse_attn_v4_paged_2src",
        "sparse_attn_v41_paged_2src_bf16",
        "write_window",
        "rope_quant_window",
        "norm_rope_quant_window",
        "fused_sparse_attn_v41_paged_2src",
        "_attend_fused_a8w4",
        "_project_quantized_out",
    ):
        assert name in copy, f"the attention copy lost {name}"


def _undecorated(path, name, scope, class_name=None):
    """Function `name` of `path` (a method of `class_name`), without its
    decorators, compiled into `scope`."""
    nodes = ast.parse(path.read_text()).body
    if class_name is not None:
        nodes = next(
            n for n in nodes if isinstance(n, ast.ClassDef) and n.name == class_name
        ).body
    fn = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
    fn.decorator_list = []
    exec(  # noqa: S102 - execute only AST nodes from this repository's source.
        compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope
    )
    return scope[name]


@pytest.fixture
def make_decode_query_window_attention(monkeypatch):
    """Build the real layer with controlled device and optional kernel availability."""
    with atom_under_stubs() as load, monkeypatch.context() as patch:
        attention = load("atom.models.deepseek_v41.attention")
        config_module = load("atom.models.deepseek_v41.config")
        linear = load("atom.model_ops.linear")
        layernorm = load("atom.model_ops.layernorm")
        patch.setenv("ATOM_DSV41_A8W4_ATTN", "off")

        class UnavailableBackend:
            def __init__(self, error):
                self.error = error

            @property
            def decode_query_window(self):
                raise self.error

        def make_layer(kernel, case="supported"):
            flag = "ATOM_DSV41_DECODE_WQ_B_Q_KV"
            if case == "flag-unset":
                patch.delenv(flag, raising=False)
            else:
                patch.setenv(flag, "1")
            tp_size = 8 if case == "wrong-tp" else 4
            local_heads = 8 if case == "wrong-local-head-count" else 16
            group = SimpleNamespace(rank_in_group=0, world_size=tp_size)
            for module in (attention, linear):
                patch.setattr(module, "get_tp_group", lambda: group)
            patch.setattr(
                layernorm, "get_tensor_model_parallel_world_size", lambda: tp_size
            )
            props = SimpleNamespace(
                gcnArchName=(
                    "gfx950:sramecc+:xnack-"
                    if case == "wrong-architecture"
                    else "gfx942:sramecc+:xnack-"
                ),
                multi_processor_count=120 if case == "wrong-cu-count" else 80,
            )
            patch.setattr(torch.cuda, "is_available", lambda: case != "no-device")
            patch.setattr(torch.cuda, "current_device", lambda: 3)
            get_properties = Mock(return_value=props)
            patch.setattr(torch.cuda, "get_device_properties", get_properties)
            module_name = "atom.model_ops.deepseek_v41.decode_query_window"
            missing = {
                "missing-flydsl": ModuleNotFoundError(
                    "No module named 'flydsl'", name="flydsl"
                ),
                "missing-stream-helper": ImportError(
                    "cannot import name 'current_stream_arg'",
                    name="aiter.ops.flydsl.kernels.tensor_shim",
                ),
                "broken-provider": ModuleNotFoundError(
                    "No module named 'atom.model_ops.internal_dependency'",
                    name="atom.model_ops.internal_dependency",
                ),
            }.get(case)
            provider = SimpleNamespace(decode_query_window=kernel)
            patch.setitem(
                sys.modules,
                module_name,
                UnavailableBackend(missing) if missing else provider,
            )
            config = SimpleNamespace(
                head_dim=256 if case == "wrong-head-dim" else 512,
                o_lora_rank=32,
                num_attention_heads=local_heads * tp_size,
                o_groups=8,
                hidden_size=32,
                q_lora_rank=1024 if case == "wrong-q-width" else 1280,
                rms_norm_eps=1e-20,
                fp4ptpc=case != "wrong-quantization",
            )
            spec = config_module.LayerAttentionSpec(
                layer_id=0, ratio=0, mode=config_module.AttentionMode.WINDOW
            )
            layer = attention.Attention(config, spec)
            if case in {
                "supported",
                "wrong-architecture",
                "wrong-cu-count",
                "missing-flydsl",
                "missing-stream-helper",
            }:
                get_properties.assert_called_once_with(3)
            else:
                get_properties.assert_not_called()
            return attention, layer

        attention._decode_query_window_backend.cache_clear()
        try:
            yield patch, make_layer
        finally:
            attention._decode_query_window_backend.cache_clear()


@pytest.mark.parametrize(
    "case",
    [
        "supported",
        "flag-unset",
        "wrong-tp",
        "wrong-local-head-count",
        "wrong-head-dim",
        "wrong-q-width",
        "wrong-quantization",
        "no-device",
        "wrong-architecture",
        "wrong-cu-count",
    ],
)
def test_decode_query_window_loads_only_when_supported(
    make_decode_query_window_attention, case
):
    _, make_layer = make_decode_query_window_attention
    kernel = Mock()
    _, layer = make_layer(kernel, case)
    assert layer._decode_query_window_op is (kernel if case == "supported" else None)


@pytest.mark.parametrize(
    "case, symbol",
    [("missing-flydsl", "flydsl"), ("missing-stream-helper", "current_stream_arg")],
)
def test_decode_query_window_warns_once_when_backend_unavailable(
    make_decode_query_window_attention, caplog, case, symbol
):
    _, make_layer = make_decode_query_window_attention
    for _ in range(2):
        _, layer = make_layer(Mock(), case)
        assert layer._decode_query_window_op is None
    warnings = [
        message for message in caplog.messages if "fusion is disabled" in message
    ]
    assert len(warnings) == 1
    assert symbol in warnings[0]


def test_decode_query_window_propagates_unexpected_import_error(
    make_decode_query_window_attention,
):
    _, make_layer = make_decode_query_window_attention
    with pytest.raises(ModuleNotFoundError, match="internal_dependency"):
        make_layer(Mock(), "broken-provider")


def _load_decode_test_weights(layer, patch, case):
    from atom.model_ops import linear, utils

    # Exercise the real layout writer while replacing the AITER permutation.
    patch.setattr(utils, "shuffle_weight", lambda weight, **kwargs: weight)
    patch.setattr(linear, "use_triton_gemm", lambda: case == "unshuffled-weight")
    patch.setattr(linear, "gemm_a8w8_triton", Mock())
    dtype = torch.float8_e4m3fnuz
    layer.weight.data = torch.empty((8192, 1280), dtype=dtype)
    layer.weight.data.view(torch.uint8).zero_()
    layer.weight_scale.data = torch.ones(8192, 1)
    layer.process_weights_after_loading()

    weight_layout = {
        "weight-shape": lambda: layer.weight[:-1],
        "weight-dtype": lambda: layer.weight.view(torch.int8),
        "strided-weight": lambda: torch.empty((1280, 8192), dtype=dtype).T,
        "misaligned-weight": lambda: torch.empty(8192 * 1280 + 1, dtype=dtype)[1:].view(
            8192, 1280
        ),
    }.get(case)
    if weight_layout is not None:
        layer.weight.data = weight_layout()
    scale_layout = {
        "scale-count": lambda: layer.weight_scale[:-1],
        "scale-dtype": lambda: layer.weight_scale.bfloat16(),
        "strided-scale": lambda: torch.ones(8192, 2)[:, :1],
    }.get(case)
    if scale_layout is not None:
        layer.weight_scale.data = scale_layout()


@pytest.mark.parametrize("source", ["core", "plugin"])
@pytest.mark.parametrize(
    "case",
    [
        "decode",
        "disabled",
        "tentative",
        "prefill",
        "multiple-running-tokens",
        "kv-fp8",
        "window-fp8",
        "packed",
        "bounded-queries",
        "misaligned-q",
        "misaligned-kv",
        "strided-q",
        "strided-kv",
        "eps",
        "kv-weight",
        "fp8-format",
        "other-norm",
        "unshuffled-weight",
        "weight-shape",
        "weight-dtype",
        "strided-weight",
        "misaligned-weight",
        "scale-count",
        "scale-dtype",
        "strided-scale",
        "pool-dtype",
        "pool-width",
        "strided-pool",
        "position-dtype",
        "empty-positions",
        "strided-positions",
        "batch-id-dtype",
        "batch-id-count",
        "short-cu-seqlens",
        "strided-cu-seqlens",
        "empty-slots",
        "slot-dtype",
        "rope-dtype",
        "rope-dim",
        "empty-rope-tables",
        "mismatched-rope-tables",
        "wrong-rope-width",
        "ring-slots",
        "ring-stride",
        "ring-run-rows",
    ],
)
def test_decode_query_window_dispatch(make_decode_query_window_attention, source, case):
    """Run both forwards and check which implementation receives the step."""
    patch, make_layer = make_decode_query_window_attention
    hidden = torch.empty(1, 1, 32, dtype=torch.bfloat16)
    latents = torch.zeros(1, 1, 1792, dtype=torch.bfloat16)
    q_lora, kv_pre = latents.split((1280, 512), dim=-1)
    if case == "misaligned-q":
        q_lora = latents[..., 1:1281]
    elif case == "misaligned-kv":
        kv_pre = latents[..., 1279:1791]
    elif case == "strided-q":
        q_lora = torch.empty(1, 1, 2560, dtype=q_lora.dtype)[..., ::2]
    elif case == "strided-kv":
        kv_pre = torch.empty(1, 1, 1024, dtype=kv_pre.dtype)[..., ::2]
    qr = torch.empty_like(q_lora, dtype=torch.float8_e4m3fnuz)
    scale = torch.ones(1, 1, 1)
    kv = torch.ones_like(kv_pre)
    rotated = torch.ones(1, 1, 16, 512, dtype=torch.bfloat16)
    kernel = Mock(return_value=(rotated, qr, scale))
    attention, model = make_layer(
        kernel, "flag-unset" if case == "disabled" else "supported"
    )

    # Keep the real norm weights and mock only the math launches on CPU.
    model.q_norm.weight.data = torch.ones(1280, dtype=torch.bfloat16)
    model.kv_norm.weight.data = torch.ones(
        512, dtype=torch.float32 if case == "kv-weight" else torch.bfloat16
    )
    if case == "other-norm":
        model.qk_norm = attention.DualRMSNormBF16(model.q_norm, model.kv_norm)
    elif case == "fp8-format":
        model.qk_norm.quant_dtype = torch.float8_e4m3fn
    if case == "eps":
        model.q_norm.eps = 1e-6
    model.qk_norm._norm = Mock(return_value=(qr.view(1, 1280), scale.view(1, 1)))
    _load_decode_test_weights(model.wq_b, patch, case)
    model.wq_b.forward = Mock(return_value=torch.zeros_like(rotated).flatten(-2))
    model.project_qkv = Mock(return_value=(q_lora, kv_pre))
    model._fork_select = Mock()
    model._project_out = Mock(side_effect=lambda output, *args: output)
    patch.setattr(
        attention.forward_context,
        "get_forward_context",
        lambda: SimpleNamespace(main_stream=None),
    )

    step = SimpleNamespace(
        requests=[0],
        decode=case != "prefill",
        query_tile=32,
        tentative=case == "tentative",
        running_tokens=2 if case == "multiple-running-tokens" else 1,
        positions=torch.tensor([127]),
        batch_ids=torch.tensor([0], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
        slots=torch.tensor([0], dtype=torch.int32),
    )
    rope = SimpleNamespace(
        rope_dim=64,
        cos_cache=torch.ones(128, 32, dtype=torch.bfloat16),
        sin_cache=torch.zeros(128, 32, dtype=torch.bfloat16),
    )
    if case == "position-dtype":
        step.positions = step.positions.int()
    elif case == "empty-positions":
        step.positions = step.positions[:0]
    elif case == "strided-positions":
        step.positions = torch.arange(4)[::2]
    elif case == "batch-id-dtype":
        step.batch_ids = step.batch_ids.long()
    elif case == "batch-id-count":
        step.batch_ids = step.batch_ids.repeat(2)
    elif case == "short-cu-seqlens":
        step.cu_seqlens_q = step.cu_seqlens_q[:1]
    elif case == "strided-cu-seqlens":
        step.cu_seqlens_q = torch.tensor([0, 0, 1, 0], dtype=torch.int32)[::2]
    elif case == "empty-slots":
        step.slots = step.slots[:0]
    elif case == "slot-dtype":
        step.slots = step.slots.long()
    elif case == "rope-dtype":
        rope.sin_cache = rope.sin_cache.float()
    elif case == "rope-dim":
        rope.rope_dim = 32
    elif case == "empty-rope-tables":
        rope.cos_cache = rope.cos_cache[:0]
        rope.sin_cache = rope.sin_cache[:0]
    elif case == "mismatched-rope-tables":
        rope.sin_cache = rope.sin_cache[:-1]
    elif case == "wrong-rope-width":
        rope.cos_cache = torch.ones(128, 16, dtype=torch.bfloat16)
        rope.sin_cache = torch.zeros_like(rope.cos_cache)
    window = SimpleNamespace(
        ring_start=0,
        slot_rows=128,
        ring_slots=256 if case == "ring-slots" else 128,
        ring_stride=256 if case == "ring-stride" else 128,
        run_rows=256 if case == "ring-run-rows" else 128,
    )
    indices = (0, 1, 2, 3)
    queries = (
        SimpleNamespace(
            rows=torch.tensor([0]),
            positions=step.positions,
            take=lambda qr, scale: (qr, scale),
            indices=Mock(return_value=indices),
        )
        if case == "bounded-queries"
        else None
    )
    deferred = None if step.decode else kv
    if case == "strided-pool":
        pool = torch.empty(512, 128, dtype=torch.bfloat16).T
    else:
        dtype = torch.float32 if case == "pool-dtype" else torch.bfloat16
        pool = torch.empty(128, 256 if case == "pool-width" else 512, dtype=dtype)
    cache = SimpleNamespace(
        current_step=step,
        kv_fp8=case == "kv-fp8",
        window_fp8=case == "window-fp8",
        packed=case == "packed",
        pool=pool,
        geometry=SimpleNamespace(window=Mock(return_value=window)),
        num_pages=1,
        query_fp8=Mock(return_value=None),
        rope_quant_window=Mock(return_value=(deferred, deferred)),
        rotate_query=Mock(),
        rope_positions=Mock(return_value=step.positions),
        attention_indices=Mock(return_value=indices),
        main_view=Mock(),
        ring_view=Mock(),
        write_window=Mock(),
    )
    kernels = {
        name: Mock(side_effect=lambda q, *args, **kwargs: q)
        for name in (
            "sparse_attn_v4_paged_2src",
            "sparse_attn_v41_paged_2src_bf16",
            "packed_decode",
            "packed_prefill",
        )
    }
    if source == "core":
        for name, attend in kernels.items():
            patch.setattr(attention, name, attend)
        model._attend = Mock(wraps=model._attend)
        output = model(hidden, None, cache, step, rope, queries)
        prepared = (False, None, deferred, deferred) if queries is None else None
        assert model._attend.call_args.args[4] == prepared
    else:
        scope = {"torch": torch, "join_stream": attention.join_stream, **kernels}
        patch.setattr(
            type(model),
            "_atom_v41_attend_block",
            _undecorated(PLUGIN, "_attend_block", scope),
            raising=False,
        )
        _undecorated(PLUGIN, "_attn_out_buffer", scope)
        forward = _undecorated(PLUGIN, "_forward", scope)
        output = forward(model, hidden, None, cache, object(), rope, queries)

    expected_kernel = {
        "kv-fp8": "sparse_attn_v41_paged_2src_bf16",
        "packed": "packed_decode",
    }.get(case, "sparse_attn_v4_paged_2src")
    kernels[expected_kernel].assert_called_once()
    # write_window(None) leaves the row previously written by the decode kernel.
    cache.write_window.assert_called_once_with(model.spec.layer_id, deferred, step)
    model._fork_select.assert_called_once()
    actual_hidden, index_q, index_scale, actual_cache, actual_step, actual_rope = (
        model._fork_select.call_args.args
    )
    assert (actual_hidden, actual_cache, actual_step, actual_rope) == (
        hidden,
        cache,
        step,
        rope,
    )
    assert model._fork_select.call_args.kwargs == {"compressed": False}
    assert index_q.data_ptr() == qr.data_ptr()
    assert index_scale.data_ptr() == scale.data_ptr()
    if case == "decode":
        kernel.assert_called_once_with(
            q=q_lora,
            weight=model.wq_b.weight,
            q_norm_weight=model.q_norm.weight,
            kv_norm_weight=model.kv_norm.weight,
            weight_scale=model.wq_b.weight_scale,
            cos=rope.cos_cache,
            sin=rope.sin_cache,
            positions=step.positions,
            kv=kv_pre,
            pool=cache.pool,
            batches=step.batch_ids,
            cu=step.cu_seqlens_q,
            slots=step.slots,
            ring_start=window.ring_start,
            slot_rows=window.slot_rows,
        )
        model.qk_norm._norm.assert_not_called()
        model.wq_b.forward.assert_not_called()
        cache.rope_quant_window.assert_not_called()
        assert torch.equal(output, rotated)
    else:
        kernel.assert_not_called()
        model.qk_norm._norm.assert_called_once()
        model.wq_b.forward.assert_called_once_with(index_q, x_scale=index_scale)
        cache.rope_quant_window.assert_called_once()
        assert torch.equal(
            output, model.wq_b.forward.return_value.unflatten(-1, (16, 512))
        )


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("source", ["core", "plugin"])
def test_fp8_kv_attends_with_a_bf16_query_where_aiter_has_no_mxfp8_attention(
    source, decode, native
):
    """With AITER's MXFP8 sparse attention unavailable (gfx942), the cache
    hands out no MXFP8 query, and core's `_attend` and the plugin's
    `_attend_block` follow it to the BF16-query attention over the FP8
    planes."""
    tokens, heads, dim = 3, 2, 64
    chosen = []

    def recorder(name):
        def attend(attending, *args, out):
            chosen.append((name, attending))
            return torch.zeros_like(out)

        return attend

    def refused(*args, **kwargs):
        pytest.fail("an FP8 KV cache took a BF16-pool attention")

    scope = {
        "torch": torch,
        "FP8_DTYPE": torch.float8_e4m3fn,
        "native_fp8_attention": lambda query: native,
        "join_stream": Mock(),
        "sparse_attn_v41_paged_2src": recorder("mxfp8"),
        "sparse_attn_v41_paged_2src_bf16": recorder("bf16"),
        "sparse_attn_v4_paged_2src": refused,
        "packed_prefill": refused,
        "packed_decode": refused,
    }
    query_fp8 = _undecorated(
        ROOT / "atom/model_ops/attentions/deepseek_v41/cache.py",
        "query_fp8",
        scope,
        "PagedAttentionCache",
    )
    query = torch.randn(1, tokens, heads, dim).bfloat16()
    step = SimpleNamespace(requests=[0], attention_inputs=None, decode=decode)
    indices = tuple(torch.zeros(tokens + 1, dtype=torch.int32) for _ in range(4))
    cache = SimpleNamespace(
        kv_fp8=True,
        mxfp8_query=None,
        packed=False,
        current_step=step,
        attention_indices=Mock(return_value=indices),
        main_view=Mock(return_value=object()),
        ring_view=Mock(return_value=object()),
        write_window=Mock(),
        rope_quant_window=Mock(return_value=(object(), object())),
    )
    handed = []
    cache.query_fp8 = lambda query, a8w4=False: (
        handed.append(query_fp8(cache, query, a8w4=a8w4)) or handed[-1]
    )
    owner = SimpleNamespace(
        spec=SimpleNamespace(layer_id=0, kv_owner=0),
        attn_sink=torch.zeros(heads),
        softmax_scale=dim**-0.5,
    )
    if source == "core":
        attend = _undecorated(CORE, "_attend", scope, "Attention")
        prepared = (False, cache.query_fp8(query), object(), object())
        attend(owner, query, cache, step, None, prepared)
    else:
        owner.__dict__.update(
            heads=heads,
            head_dim=dim,
            _decode_query_window_op=None,
            index_stream=None,
            compress_stream=None,
            _fork_compress=Mock(return_value=False),
            project_qkv=Mock(return_value=(object(), object())),
            qk_norm=Mock(return_value=(object(), object(), object())),
            _fork_select=Mock(),
            wq_b=Mock(return_value=query.flatten(-2)),
            _use_a8w4_attention=Mock(return_value=False),
        )
        attend = _undecorated(PLUGIN, "_attend_block", scope)
        attend(owner, torch.empty_like(query), None, None, cache, step, None, None)
    ((name, attending),) = chosen
    # The cache alone decides: no MXFP8 pair also means the BF16 query is the
    # one rotated in place.
    assert len(handed) == 1 and (handed[0] is None) is not native
    if native:
        assert name == "mxfp8"
        assert [part.dtype for part in attending] == [
            torch.float8_e4m3fn,
            torch.float8_e8m0fnu,
        ]
    else:
        assert name == "bf16"
        assert attending.dtype == torch.bfloat16
        assert attending.shape == (tokens, heads, dim)


@pytest.mark.parametrize(
    "path,class_name,methods,expected",
    [
        (
            "atom/models/deepseek_v41/model.py",
            "DeepseekV41ForCausalLM",
            ("forward_hidden",),
            "e5d8ebd181754862",
        ),
        # Core's `start` / `join` skip the lookup on a step the model's decode
        # round serves (`EngramStep.served_by_round`); not ported: the plugin's
        # runner has no decode round, so its steps are never served by one.
        # The single-stream recording (`graph_records_single_stream`) needs no
        # port either: the plugin calls core's `start` / `join` themselves.
        # Nor core's inline lookup on a decode step (the snapshot looking the
        # rows up itself, `_snapshot(width, rows)`): measured on core's own
        # FULL graphs, where the fork cost the graph's other side streams
        # their overlap; the plugin keeps its fork (its breakable capture).
        (
            "atom/model_ops/engram/device/staging.py",
            "EngramStaging",
            ("start", "consume", "join"),
            # core's prefill fork passes the UVA side-grid cap (#4402); not
            # ported on purpose: the plugin forks on decode too and stays
            # uncapped
            "f692fe9450c1a360",
        ),
    ],
)
def test_copied_model_and_staging_sources_have_not_drifted(
    path, class_name, methods, expected
):
    source = (ROOT / path).read_text()
    cls = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    selected = [
        next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == name
        )
        for name in methods
    ]
    body = "\n".join(
        "\n".join(
            line.rstrip()
            for line in source.split("\n")[node.lineno - 1 : node.end_lineno]
            if line.strip() and not line.strip().startswith("#")
        )
        for node in selected
    )
    digest = hashlib.sha256(body.encode()).hexdigest()[:16]
    assert digest == expected, (
        f"{path} {methods} changed. Audit and port the relevant behavior into "
        "the vLLM plugin copy before updating this source digest. "
        f"Observed digest: {digest}"
    )


@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("fused_a8w4", [False, True])
@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("norm_rope", [False, True])
def test_plugin_fused_forward_owns_both_output_planes(
    plugin_attention,
    core_attention,
    bounded,
    fused_a8w4,
    decode,
    norm_rope,
    monkeypatch,
):
    calls = []

    class Attention:
        heads, head_dim, groups = 16, 64, 2
        _use_fused_attention = staticmethod(lambda *args: not fused_a8w4)
        _fused_output_buffers = core_attention._fused_output_buffers
        _a8w4_fusions = core_attention._a8w4_fusions
        _fused_a8w4 = True
        softmax_scale = 0.5
        _norm_rope_a8w4 = norm_rope

        def _atom_v41_attend_block(self, *args, **kwargs):
            calls.append((args, kwargs))
            args[0].view(torch.uint8).fill_(5)
            kwargs["attn_out_scale"].fill_(127)

    model = Attention()
    model._project_out = Mock()
    model._project_quantized_out = Mock(return_value=object())
    hidden = torch.empty(1, 4, 32, dtype=torch.bfloat16)
    hidden_scale = torch.empty(1, 4, 1, dtype=torch.float8_e8m0fnu)
    queries = (
        SimpleNamespace(rows=torch.tensor([1, 3]), positions=object())
        if bounded
        else None
    )
    probe = Mock(return_value=True)
    monkeypatch.setitem(
        core_attention._a8w4_fusions.__globals__, "supports_fused_a8w4_attention", probe
    )
    cache, step, rope = (
        SimpleNamespace(packed=fused_a8w4, window_fp8=True),
        SimpleNamespace(decode=decode),
        object(),
    )
    result = plugin_attention._forward(
        model, hidden, hidden_scale, cache, step, rope, queries
    )
    ((args, kwargs),) = calls
    values, scales, leading, dtype = model._project_quantized_out.call_args.args
    rows = 2 if bounded else 4
    assert values is args[0]
    assert values.shape == (rows, 2, 8 * model.head_dim)
    assert values.dtype == torch.float8_e4m3fn
    assert scales.shape == (rows, 2, 8 * model.head_dim // 32)
    assert scales.dtype == torch.float8_e8m0fnu
    assert kwargs["fused"] is not fused_a8w4
    assert kwargs["fused_a8w4"] is fused_a8w4
    assert kwargs["norm_a8w4"] is (fused_a8w4 and norm_rope)
    assert kwargs["attn_out_scale"].dtype == torch.uint8
    assert kwargs["attn_out_scale"].data_ptr() == scales.data_ptr()
    assert args[2].dtype == torch.uint8
    assert args[2].data_ptr() == hidden_scale.data_ptr()
    assert kwargs["hidden_scale_dtype"] == hidden_scale.dtype
    assert tuple(leading) == (1, rows) and dtype == hidden.dtype
    assert torch.all(values.view(torch.uint8) == 5)
    assert torch.all(scales.view(torch.uint8) == 127)
    model._project_out.assert_not_called()
    assert result is model._project_quantized_out.return_value
    if fused_a8w4:
        probe.assert_called_once_with(
            hidden.device, (rows, 16, 64), model.softmax_scale, rope
        )
    else:
        probe.assert_not_called()


def test_plugin_fused_a8w4_delegates_with_unrotated_q(plugin_attention, monkeypatch):
    hidden = torch.empty(1, 2, 32, dtype=torch.bfloat16)
    kv = torch.empty(1, 2, 4, dtype=torch.bfloat16)
    live = SimpleNamespace(requests=(object(),))
    cache = SimpleNamespace(current_step=live)
    model = SimpleNamespace(
        heads=8,
        head_dim=4,
        index_stream=None,
        compress_stream=None,
        _fork_compress=Mock(),
        project_qkv=Mock(return_value=(hidden, kv)),
        qk_norm=Mock(return_value=(hidden, None, kv)),
        _fork_select=Mock(),
        wq_b=Mock(return_value=hidden),
        _attend_fused_a8w4=Mock(),
    )
    out = torch.empty((2, 1, 32), dtype=torch.float8_e4m3fn)
    scales = torch.empty((2, 1, 1), dtype=torch.uint8)
    rope = object()
    join = Mock()
    monkeypatch.setitem(plugin_attention._attend_block.__globals__, "join_stream", join)
    plugin_attention._attend_block(
        model,
        out,
        hidden,
        None,
        cache,
        object(),
        rope,
        None,
        attn_out_scale=scales,
        fused_a8w4=True,
    )
    join.assert_called_once_with(None, None)
    query, *rest = model._attend_fused_a8w4.call_args.args
    assert query.shape == (1, 2, 8, 4) and query.data_ptr() == hidden.data_ptr()
    assert rest == [kv, cache, live, rope, None, out, scales]


def test_plugin_norm_rope_a8w4_takes_kv_from_the_norm(plugin_attention, monkeypatch):
    hidden = torch.empty(1, 2, 32, dtype=torch.bfloat16)
    kv_pre = torch.empty(1, 2, 4, dtype=torch.bfloat16)
    qr, qr_scale, kv, window = (object() for _ in range(4))
    live = SimpleNamespace(requests=(object(),))
    cache = SimpleNamespace(
        current_step=live,
        norm_rope_quant_window=Mock(return_value=(qr, qr_scale, kv, window)),
    )
    model = SimpleNamespace(
        heads=8,
        head_dim=4,
        index_stream=None,
        compress_stream=None,
        spec=SimpleNamespace(layer_id=3),
        _fork_compress=Mock(),
        project_qkv=Mock(return_value=(hidden, kv_pre)),
        qk_norm=Mock(),
        _fork_select=Mock(),
        wq_b=Mock(return_value=hidden),
        _attend=Mock(),
        _attend_fused_a8w4=Mock(),
    )
    out = torch.empty((2, 1, 32), dtype=torch.float8_e4m3fn)
    scales = torch.empty((2, 1, 1), dtype=torch.uint8)
    rope = object()
    monkeypatch.setitem(
        plugin_attention._attend_block.__globals__, "join_stream", Mock()
    )
    plugin_attention._attend_block(
        model,
        out,
        hidden,
        None,
        cache,
        object(),
        rope,
        None,
        attn_out_scale=scales,
        fused_a8w4=True,
        norm_a8w4=True,
    )
    cache.norm_rope_quant_window.assert_called_once_with(
        3, model.qk_norm, hidden, kv_pre, rope, live
    )
    model.qk_norm.assert_not_called()
    model._attend_fused_a8w4.assert_not_called()
    assert model.wq_b.call_args.args == (qr,)
    assert model.wq_b.call_args.kwargs == {"x_scale": qr_scale}
    query, *rest = model._attend.call_args.args
    assert query.shape == (1, 2, 8, 4) and query.data_ptr() == hidden.data_ptr()
    assert rest == [cache, live, None, (True, None, kv, window)]
    assert model._attend.call_args.kwargs == {
        "rope": rope,
        "fused": True,
        "out": out,
        "out_scale": scales,
    }


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("bounded", [False, True])
def test_plugin_fused_region_writes_capture_buffers_and_orders_ring(
    plugin_attention, monkeypatch, decode, bounded
):
    events = []
    # Exercise the same H64 decode shape that uses a plan in native ATOM.
    width, heads, dim = (264, 64, 512) if decode and not bounded else (4, 8, 4)
    hidden = torch.empty(1, width, 32, dtype=torch.bfloat16)
    q = torch.empty(1, width, heads * dim, dtype=torch.bfloat16)
    kv = torch.empty(1, width, dim, dtype=torch.bfloat16)
    q_scale = torch.empty(1, width, 1, dtype=torch.uint8)
    window = None if decode else object()
    live = SimpleNamespace(decode=decode, requests=(object(),), width=width)
    frozen = SimpleNamespace(decode=not decode, requests=(), width=8)
    positions, rope = object(), object()

    def norm(*args):
        assert args[-1] is live
        events.append("norm/ring" if decode else "norm")
        return q, q_scale, None if decode else kv, window

    def write(layer, rows, step):
        assert step is live and rows is window
        if rows is not None:
            events.append("write")

    cache = SimpleNamespace(
        current_step=live,
        norm_rope_quant_window=norm,
        query_fp8=Mock(side_effect=AssertionError("fused Q must remain BF16")),
        rope_quant_window=Mock(side_effect=AssertionError("KV is already prepared")),
        attention_indices=Mock(return_value=(0, 1, 2, 3)),
        rope_positions=Mock(return_value=positions),
        write_window=write,
        ring_view=Mock(return_value=object()),
        pool=object(),
        main_view=Mock(return_value=object()),
        packed=False,
        kv_fp8=True,
    )
    model = SimpleNamespace(
        heads=heads,
        head_dim=dim,
        spec=SimpleNamespace(layer_id=0, kv_owner=0),
        attn_sink=object(),
        softmax_scale=0.5,
        _fork_compress=Mock(return_value=True),
        project_qkv=Mock(return_value=(q, kv)),
        _decode_query_window_op=None,
        qk_norm=Mock(side_effect=AssertionError("norm should be fused")),
        _fork_select=lambda *a, **k: events.append("select"),
        wq_b=lambda q, **k: q,
    )
    queries = None
    rows = width
    if bounded:
        rows = 2
        queries = SimpleNamespace(
            positions=object(),
            take=lambda *xs: tuple(x[:, [1, 3]] for x in xs),
            indices=Mock(return_value=(4, 5, 6, 7)),
        )
    values = torch.empty(rows, heads // 8, dim * 8, dtype=torch.float8_e4m3fn)
    scales = torch.empty(rows, heads // 8, dim // 4, dtype=torch.uint8)

    def attend(query, pool, *args, **kwargs):
        events.append("attend")
        assert "tail_plan" not in kwargs
        assert query.shape == (rows, heads, dim) and query.dtype == torch.bfloat16
        assert pool is cache.main_view.return_value
        assert kwargs["out"] is values
        assert kwargs["out_scale"].data_ptr() == scales.data_ptr()
        assert kwargs["out_scale"].dtype == torch.float8_e8m0fnu
        assert kwargs["positions"] is (queries.positions if bounded else positions)
        kwargs["out"].view(torch.uint8).fill_(7)
        kwargs["out_scale"].view(torch.uint8).fill_(127)
        return kwargs["out"], kwargs["out_scale"]

    scope = plugin_attention._attend_block.__globals__
    monkeypatch.setitem(scope, "fused_sparse_attn_v41_paged_2src", attend)
    monkeypatch.setitem(scope, "join_stream", lambda *args: events.append("join"))
    model.index_stream, model.compress_stream = object(), object()
    result = plugin_attention._attend_block(
        model,
        values,
        hidden,
        None,
        cache,
        frozen,
        rope,
        queries,
        attn_out_scale=scales,
        fused=True,
    )
    assert result is None
    assert torch.all(values.view(torch.uint8) == 7) and torch.all(scales == 127)
    model._fork_compress.assert_called_once_with(hidden, cache, live, rope)
    assert events == (
        ["norm/ring", "select", "join", "attend"]
        if decode
        else ["norm", "select", "join", "attend", "write"]
    )
    cache.rope_quant_window.assert_not_called()


@pytest.mark.parametrize("fused,has_scale", [(True, False), (False, True)])
def test_plugin_attend_block_rejects_output_mode_mismatch(
    plugin_attention, fused, has_scale
):
    values = torch.empty(2, 1, 32, dtype=torch.float8_e4m3fn)
    scales = torch.empty(2, 1, 1, dtype=torch.uint8) if has_scale else None
    with pytest.raises(AssertionError):
        plugin_attention._attend_block(
            SimpleNamespace(),
            values,
            None,
            None,
            SimpleNamespace(),
            SimpleNamespace(requests=()),
            None,
            None,
            attn_out_scale=scales,
            fused=fused,
        )


def test_plugin_fused_idle_replay_initializes_both_planes(
    plugin_attention, core_attention
):
    values = torch.full((2, 1, 32), 255, dtype=torch.uint8).view(torch.float8_e4m3fn)
    scales = torch.full((2, 1, 1), 255, dtype=torch.uint8)
    cache = SimpleNamespace(current_step=SimpleNamespace(requests=()))
    plugin_attention._attend_block(
        SimpleNamespace(_zero_mxfp8=core_attention._zero_mxfp8),
        values,
        None,
        None,
        cache,
        object(),
        None,
        None,
        attn_out_scale=scales,
        fused=True,
    )
    assert values.view(torch.uint8).count_nonzero() == 0
    assert torch.all(scales == 127)
