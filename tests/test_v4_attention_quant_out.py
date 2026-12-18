# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The attention kernel writing wo_a's fp8 input (`quant_out`): the gate reads
the kernel's registered op schema, both routes to the ASM kernel hand it the
buffers, other kernels return bf16, the attention returns the buffers as a pair
only when the kernel wrote them, and vLLM's `_sparse_attention` override takes
the native call."""

import ast
import functools
import importlib
import inspect
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "atom/models/deepseek_v4/__init__.py"
VLLM_MODEL = ROOT / "atom/plugin/vllm/models/deepseek_v4.py"
# 3 tokens; DeepSeek-V4-Pro's per-rank 128 heads of 512 in 16 wo_a groups.
T, H, D, G = 3, 128, 512, 16


@pytest.fixture(scope="module")
def kernels():
    """`paged_2src` and `paged_decode` against AITER and Triton stand-ins. The
    stand-ins stay installed for this module's tests: the wrappers import their
    kernels at call time."""
    with atom_under_stubs() as load:
        yield SimpleNamespace(
            paged_2src=load("atom.model_ops.v4_kernels.paged_2src"),
            paged_decode=load("atom.model_ops.v4_kernels.paged_decode"),
            asm=importlib.import_module("aiter.ops.mla_sparse_prefill"),
            opus=importlib.import_module("aiter.ops.pa_sparse_prefill_opus"),
        )


def _quant():
    """What `_sparse_attention` builds for the ASM kernel's fused epilogue."""
    return {
        "out": torch.empty(T, H, D, dtype=torch.float8_e4m3fn),
        "out_scale": torch.empty(T, G, H * D // G // 128, dtype=torch.uint8),
        "positions": torch.arange(T),
        "cos_cache": torch.empty(8, 32, dtype=torch.bfloat16),
        "sin_cache": torch.empty(8, 32, dtype=torch.bfloat16),
    }


def _passed(kwargs, quant):
    """Every buffer of `quant` reached the kernel as the same tensor."""
    return all(kwargs.get(name) is value for name, value in quant.items())


@functools.cache
def _schema_ops():
    """The ASM kernel's op registered as aiter registers it, with and without
    the fused epilogue's keywords, in a namespace of this test's own. Cached:
    the library must stay alive, and an op is defined only once per process."""
    library = torch.library.Library("atom_test_v4_quant_out", "FRAGMENT")
    library.define(
        "with_epilogue(Tensor q_nope, Tensor? out=None, Tensor? out_scale=None, "
        "Tensor? positions=None) -> Tensor"
    )
    library.define("without_epilogue(Tensor q_nope, Tensor? out=None) -> Tensor")
    return library, torch.ops.atom_test_v4_quant_out


@pytest.mark.parametrize(
    "op, takes_quant",
    [("with_epilogue", True), ("without_epilogue", False), ("missing", False)],
)
def test_quant_gate_reads_the_registered_op_schema(kernels, op, takes_quant):
    """`HAS_PREFILL_ASM_QUANT` reads the ASM kernel's registered op schema, as
    blockscale.py does: True only when the op takes `out_scale`; False when it
    lacks the keyword, or when aiter lacks the op."""
    _, ops = _schema_ops()
    gate = kernels.paged_2src._has_out_scale
    assert gate(getattr(ops, op, None)) is takes_quant


@pytest.mark.parametrize("route", ["asm", "asm_raises", "opus_forced"])
def test_prefill_hands_the_asm_kernel_the_buffers(kernels, monkeypatch, route):
    """The prefill ASM route passes `quant` in place of `out` and returns the fp8
    output the kernel wrote. When the ASM kernel raises (a shape or dtype it
    cannot serve) or OPUS is forced, OPUS writes the bf16 `out` and gets none of
    `quant`."""
    paged_2src = kernels.paged_2src
    quant = _quant()
    out = torch.empty(T, H, D, dtype=torch.bfloat16)
    asm_calls, opus_calls = [], []

    def asm(*args, **kwargs):
        asm_calls.append(kwargs)
        if route == "asm_raises":
            raise RuntimeError("unsupported ASM shape")
        return kwargs["out"]

    def opus(*args, **kwargs):
        opus_calls.append(kwargs)
        return kwargs["out"]

    monkeypatch.setattr(paged_2src, "mla_sparse_prefill_fp8_asm", asm)
    monkeypatch.setattr(kernels.opus, "pa_sparse_prefill_fp8_opus", opus)
    monkeypatch.setattr(paged_2src, "_HAS_PREFILL_ASM", True)
    monkeypatch.setattr(paged_2src, "get_gfx_runtime", lambda: "gfx1250")
    monkeypatch.setattr(
        paged_2src.envs, "ATOM_FORCE_V4_PREFILL_OPUS", route == "opus_forced"
    )
    kv = torch.empty(8, D, dtype=torch.float8_e4m3fn)
    indices = torch.zeros(0, dtype=torch.int32)
    indptr = torch.zeros(T + 1, dtype=torch.int32)
    result = paged_2src.sparse_attn_v4_paged_2src(
        torch.empty(T, H, D, dtype=torch.bfloat16),
        kv,
        indices,
        indptr,
        kv,
        indices,
        indptr,
        torch.zeros(H),
        D**-0.5,
        out=out,
        unified_kv_rope=torch.empty(8, 64, dtype=torch.bfloat16),
        q_packed=torch.empty(T, H, D, dtype=torch.float8_e4m3fn),
        q_rope=torch.empty(T, H, 64, dtype=torch.bfloat16),
        k_packed=torch.empty(T, D, dtype=torch.float8_e4m3fn),
        k_rope=torch.empty(T, 64, dtype=torch.bfloat16),
        quant=quant,
    )

    if route == "asm":
        assert len(asm_calls) == 1 and asm_calls[0].keys() == quant.keys()
        assert _passed(asm_calls[0], quant)
        assert result is quant["out"] and not opus_calls
    else:
        assert len(asm_calls) == (route == "asm_raises")
        assert len(opus_calls) == 1 and opus_calls[0].keys() == {"out"}
        assert opus_calls[0]["out"] is out
        assert result is out and result.dtype == torch.bfloat16


@pytest.mark.parametrize("prefill_asm", [True, False])
def test_decode_hands_the_prefill_asm_kernel_the_buffers(
    kernels, monkeypatch, prefill_asm
):
    """With ATOM_USE_V4_PREFILL_ASM_FOR_DECODE, H=128 decode runs the prefill ASM
    kernel, which gets `quant` in place of `out` and returns the fp8 output it
    wrote. The default decode kernel gets no `quant` and returns bf16."""
    paged_decode = kernels.paged_decode
    quant = _quant()
    bf16 = torch.empty(T, H, D, dtype=torch.bfloat16)
    asm_calls, decode_calls = [], []

    def asm(**kwargs):
        asm_calls.append(kwargs)
        return kwargs["out"]

    def decode_asm(*args, **kwargs):
        decode_calls.append(kwargs)
        return bf16

    monkeypatch.setattr(kernels.asm, "mla_sparse_prefill_fp8_asm", asm)
    monkeypatch.setattr(paged_decode, "_sparse_attn_v4_paged_decode_asm", decode_asm)
    monkeypatch.setattr(paged_decode.hca_persist, "wanted", lambda **_: False)
    monkeypatch.setattr(paged_decode, "get_gfx", lambda: "gfx1250")
    monkeypatch.setattr(
        paged_decode.envs, "ATOM_USE_V4_PREFILL_ASM_FOR_DECODE", prefill_asm
    )
    q_packed = torch.empty(T, H, D, dtype=torch.float8_e4m3fn)
    result = paged_decode.sparse_attn_v4_paged_decode(
        None,
        torch.empty(8, D, dtype=torch.float8_e4m3fn),
        torch.zeros(0, dtype=torch.int32),
        torch.zeros(T + 1, dtype=torch.int32),
        torch.zeros(H),
        D**-0.5,
        unified_kv_rope=torch.empty(8, 64, dtype=torch.bfloat16),
        q_packed_in=q_packed,
        q_rope_in=torch.empty(T, H, 64, dtype=torch.bfloat16),
        qo_indptr=torch.arange(T + 1, dtype=torch.int32),
        empty_kv_indptr=torch.zeros(T + 1, dtype=torch.int32),
        quant=quant,
    )

    if prefill_asm:
        assert len(asm_calls) == 1 and _passed(asm_calls[0], quant)
        assert asm_calls[0]["q_nope"] is q_packed
        assert result is quant["out"] and not decode_calls
    else:
        assert not asm_calls
        assert len(decode_calls) == 1 and "quant" not in decode_calls[0]
        assert result is bf16


def _attention_tail():
    """The `if` that ends `DeepseekV4Attention._sparse_attention`, run on its own
    as `tail(self, o, quant, num_tokens)`: what the attention returns for the
    paged kernel's output `o`."""
    cls = next(
        n
        for n in ast.parse(MODEL.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4Attention"
    )
    method = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "_sparse_attention"
    )
    (tail,) = [
        n
        for n in ast.walk(method)
        if isinstance(n, ast.If)
        and "quant is not None" in ast.unparse(n.test)
        and "_wo_a_fp8_dtype" in ast.unparse(n.test)
    ]
    source = "def tail(self, o, quant, num_tokens):\n"
    source += textwrap.indent(ast.unparse(tail), "    ") + "\n    return o\n"
    scope = {}
    exec(compile(source, str(MODEL), "exec"), scope)  # noqa: S102 - see docstring
    return scope["tail"]


@pytest.mark.parametrize("output", ["fp8", "bf16", "no_quant"])
def test_attention_returns_the_pair_only_when_the_kernel_wrote_it(output):
    """The ASM kernel's fp8 output goes on as wo_a's [T, G, H*D/G] input with its
    scales. A bf16 output (the OPUS fallback, any other kernel) goes on as is,
    and `_attn_post` then applies the inverse RoPE + quant itself."""
    model = SimpleNamespace(n_local_groups=G, _wo_a_fp8_dtype=torch.float8_e4m3fn)
    quant = None if output == "no_quant" else _quant()
    if output == "fp8":
        o = quant["out"]
    else:
        o = torch.empty(T, H, D, dtype=torch.bfloat16)
    result = _attention_tail()(model, o, quant, T)

    if output == "fp8":
        x_fp8, x_scale = result
        assert x_fp8.shape == (T, G, H * D // G)
        assert x_fp8.data_ptr() == o.data_ptr()
        assert x_scale is quant["out_scale"]
    else:
        assert result is o


def test_vllm_override_takes_the_native_call():
    """`DeepseekV4Attention.forward_impl` calls `self._sparse_attention(...,
    quant_out=...)`, and vLLM's `DeepseekV4AttentionVllm` overrides
    `_sparse_attention`, so the override must take that call: vLLM's FULL and
    NONE cudagraph forwards and its MTP draft run it. Checked on the source, as
    the plugin needs vLLM to import."""
    calls = [
        n
        for n in ast.walk(ast.parse(MODEL.read_text()))
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "_sparse_attention"
        and any(k.arg == "quant_out" for k in n.keywords)
    ]
    assert len(calls) == 1
    (call,) = calls
    assert not any(isinstance(a, ast.Starred) for a in call.args)
    cls = next(
        n
        for n in ast.parse(VLLM_MODEL.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4AttentionVllm"
    )
    override = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "_sparse_attention"
    )
    # Its signature alone: no body, decorators, annotations or default values.
    override.body = [ast.Pass()]
    override.decorator_list = []
    override.returns = None
    args = override.args
    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
        arg.annotation = None
    for arg in (args.vararg, args.kwarg):
        if arg is not None:
            arg.annotation = None
    args.defaults = [ast.Constant(None) for _ in args.defaults]
    args.kw_defaults = [
        d if d is None else ast.Constant(None) for d in args.kw_defaults
    ]
    module = ast.fix_missing_locations(ast.Module(body=[override], type_ignores=[]))
    scope = {}
    exec(compile(module, str(VLLM_MODEL), "exec"), scope)  # noqa: S102
    inspect.signature(scope["_sparse_attention"]).bind(
        None, *range(len(call.args)), **dict.fromkeys(k.arg for k in call.keywords)
    )
