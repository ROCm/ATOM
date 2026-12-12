# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU coverage of architecture dispatch, active-bank bounds, and close mutation."""

import inspect
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from aiter_stub import atom_under_stubs, atom_without_aiter


@contextmanager
def _runtime(architecture):
    with atom_under_stubs() as load:
        arch = load("aiter.ops.triton.utils._triton.arch_info")
        arch.get_arch = Mock(return_value=architecture)
        gate_module = load("aiter.ops.triton.fusions.attn_res")
        gate_module.attn_res_gate = Mock()
        triton = load("triton")
        triton.next_power_of_2 = lambda value: 1 << (value - 1).bit_length()
        # Exercise import-time selection even when another test imported ATOM.
        # atom_under_stubs restores both sys.modules and package attributes.
        name = "atom.model_ops.kimi_k3.attention_residual"
        sys.modules.pop(name, None)
        module = load(name)
        kernel = MagicMock()
        module._attn_res_fused_kernel = kernel
        yield SimpleNamespace(
            module=module,
            get_arch=arch.get_arch,
            gate=gate_module.attn_res_gate,
            kernel=kernel,
            launch=kernel.__getitem__.return_value,
        )


@pytest.fixture
def runtime():
    with _runtime("gfx1250") as value:
        yield value


def _inputs(rows=3):
    hidden = 32
    bank = torch.empty(rows, 8, hidden, dtype=torch.bfloat16)
    # Preserve both a noncontiguous prefix and an offset bank view at the API.
    prefix = torch.empty(rows, hidden * 2, dtype=torch.bfloat16)[:, ::2]
    return prefix, bank[:, 2:5], torch.empty(hidden, dtype=torch.float32)


@pytest.mark.parametrize(
    "architecture", ["gfx942", "gfx950", "gfx1250", "gfx1250-strict"]
)
def test_architecture_is_resolved_once(architecture):
    with _runtime(architecture) as runtime:
        assert runtime.module._USE_AITER_ATTN_RES == (architecture == "gfx1250")
        # A subsequent call must use the binding established at import time.
        runtime.get_arch.return_value = (
            "gfx950" if architecture == "gfx1250" else "gfx1250"
        )
        for rows in (1, 256, 257, 512):
            prefix, bank, weight = _inputs(rows)
            runtime.gate.return_value = (torch.empty_like(prefix), prefix)
            runtime.module._apply_attn_res_impl(prefix, bank, weight, 1e-5)
        runtime.get_arch.assert_called_once_with()
        if architecture == "gfx1250":
            assert runtime.gate.call_count == 4
            assert all(
                call.kwargs["backend"] == "arch" for call in runtime.gate.call_args_list
            )
            runtime.launch.assert_not_called()
        else:
            runtime.gate.assert_not_called()
            assert runtime.launch.call_count == 4


@pytest.mark.parametrize("add_count", [0, 1, 2])
@pytest.mark.parametrize("quant", [False, True])
def test_aiter_preserves_inputs_and_output_contract(runtime, add_count, quant):
    prefix, bank, weight = _inputs()
    norm = torch.empty(32, dtype=torch.bfloat16)
    adds = [torch.empty_like(prefix) if i < add_count else None for i in range(2)]
    prefix_out = torch.empty_like(prefix) if add_count else prefix
    dtype = torch.float8_e4m3fn if quant else None
    y = torch.empty(prefix.shape, dtype=dtype or prefix.dtype)
    scale = torch.empty((len(prefix), 1), dtype=torch.float32)
    runtime.gate.return_value = ((y, scale) if quant else y, prefix_out)

    output = runtime.module._apply_attn_res_impl(
        prefix,
        bank,
        weight,
        1e-5,
        add_hidden=adds[0],
        out_norm_weight=norm,
        out_eps=1e-4,
        add_hidden2=adds[1],
        quant_dtype=dtype,
    )

    runtime.gate.assert_called_once()
    args, kwargs = runtime.gate.call_args
    for actual, expected in zip(args[:3], (prefix, bank, weight)):
        assert actual is expected
    assert args[1].data_ptr() == bank.data_ptr()
    assert args[1].stride() == bank.stride()
    assert args[3] == 1e-5
    assert args[4] is adds[0] and args[5] is adds[1]
    assert kwargs == {
        "output_rms_weight": norm,
        "output_rms_eps": 1e-4,
        "out_quant_dtype": dtype,
        "backend": "arch",
    }
    expected = (y, scale, prefix_out) if quant else (y, prefix_out)
    assert len(output) == len(expected)
    assert all(actual is wanted for actual, wanted in zip(output, expected))
    runtime.launch.assert_not_called()


def test_aiter_launch_failure_is_not_retried_with_inline_triton(runtime):
    runtime.gate.side_effect = RuntimeError("kernel launch failed")
    with pytest.raises(RuntimeError, match="kernel launch failed"):
        runtime.module._apply_attn_res_impl(*_inputs(), 1e-5)
    runtime.gate.assert_called_once()
    runtime.launch.assert_not_called()


@pytest.mark.parametrize("count", [0, 1, 3])
def test_aiter_uses_active_bank_prefix_without_copy(runtime, count):
    prefix, bank, weight = _inputs()
    runtime.gate.return_value = (torch.empty_like(prefix), prefix)
    runtime.module._apply_attn_res_impl(prefix, bank, weight, 1e-5, num_blocks=count)
    active = runtime.gate.call_args.args[1]
    assert active.shape == (len(prefix), count, prefix.shape[1])
    assert active.untyped_storage().data_ptr() == bank.untyped_storage().data_ptr()
    assert active.storage_offset() == bank.storage_offset()
    assert active.stride() == bank.stride()
    runtime.launch.assert_not_called()


@pytest.mark.parametrize("architecture", ["gfx950", "gfx1250"])
def test_close_keeps_in_place_inline_kernel(architecture):
    with _runtime(architecture) as runtime:
        prefix, bank, weight = _inputs()
        _, _, prefix_out = runtime.module._apply_attn_res_impl(
            prefix, bank, weight, 1e-5, num_blocks=1, close_block=True
        )
        args, kwargs = runtime.launch.call_args
        assert prefix_out is None
        assert args[0] is bank and args[23] is bank
        assert args[9] == 1 and kwargs["CLOSE_BLOCK"]
        runtime.gate.assert_not_called()


@pytest.mark.parametrize("architecture", ["gfx950", "gfx1250"])
@pytest.mark.parametrize("count", [-1, 4])
def test_invalid_active_count_fails_before_architecture_dispatch(architecture, count):
    with _runtime(architecture) as runtime:
        with pytest.raises(ValueError, match="num_blocks"):
            runtime.module._apply_attn_res_impl(*_inputs(), 1e-5, num_blocks=count)
        runtime.gate.assert_not_called()
        runtime.launch.assert_not_called()


@pytest.mark.parametrize("architecture", ["gfx950", "gfx1250"])
def test_hidden_stride_is_rejected_before_architecture_dispatch(architecture):
    with _runtime(architecture) as runtime:
        prefix, _, weight = _inputs()
        bank = torch.empty(3, 3, 64, dtype=prefix.dtype)[:, :, ::2]
        with pytest.raises(ValueError, match="unit stride in the hidden dimension"):
            runtime.module._apply_attn_res_impl(prefix, bank, weight, 1e-5)
        runtime.gate.assert_not_called()
        runtime.launch.assert_not_called()


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"add_hidden2": torch.empty(3, 32)}, "add_hidden2 requires add_hidden"),
        ({"quant_dtype": torch.float8_e4m3fn}, "quant_dtype requires out_norm_weight"),
    ],
)
def test_invalid_fusions_fail_before_dispatch(runtime, kwargs, error):
    with pytest.raises(ValueError, match=error):
        runtime.module._apply_attn_res_impl(*_inputs(), 1e-5, **kwargs)
    runtime.gate.assert_not_called()
    runtime.launch.assert_not_called()


def test_inline_triton_preserves_bank_view_and_bf16_layout(runtime, monkeypatch):
    monkeypatch.setattr(runtime.module, "_USE_AITER_ATTN_RES", False)
    layouts = set()
    for rows in (1, 256, 257, 512, 513):
        prefix, bank, weight = _inputs(rows)
        add = torch.empty_like(prefix)
        output, stored_prefix = runtime.module._apply_attn_res_impl(
            prefix,
            bank,
            weight,
            1e-5,
            add_hidden=add,
            add_hidden2=add,
            out_norm_weight=torch.empty(32, dtype=torch.bfloat16),
        )
        args, kwargs = runtime.launch.call_args
        assert args[0].data_ptr() == bank.data_ptr()
        assert args[0].stride() == bank.stride()
        assert output.shape == prefix.shape and output.dtype == torch.bfloat16
        assert stored_prefix is not prefix and stored_prefix.shape == prefix.shape
        assert kwargs["DO_ADD"] and kwargs["DO_ADD2"] and kwargs["WRITE_PREF"]
        assert kwargs["OUT_NORM"] and not kwargs["QUANT"]
        layouts.add(
            tuple(kwargs[key] for key in ("BL", "BD", "num_warps", "num_stages"))
        )
    assert len(layouts) == 1
    runtime.gate.assert_not_called()


@pytest.fixture(scope="module")
def ops():
    from torch._dynamo.backends.registry import lookup_backend

    lookup_backend("eager")
    with atom_without_aiter() as load:
        yield load("atom.model_ops.kimi_k3.attention_residual")


@pytest.mark.parametrize(
    "add,quant", [(False, False), (True, False), (False, True), (True, True)]
)
@pytest.mark.parametrize("num_blocks", [None, 2])
def test_active_count_reaches_every_op(monkeypatch, ops, add, quant, num_blocks):
    seen = []
    signature = inspect.signature(ops._apply_attn_res_impl)

    def implementation(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        seen.append(bound.arguments)
        x = args[0]
        if quant:
            return x.to(torch.float8_e4m3fn), x.new_ones(x.shape[0], 1).float(), x
        return x, x

    monkeypatch.setattr(ops, "_apply_attn_res_impl", implementation)
    for suffix in ("", "_add", "_quant", "_add_quant"):
        monkeypatch.setattr(
            torch.ops.aiter,
            "kimi_k3_apply_attn_res" + suffix,
            getattr(ops, "_apply_attn_res" + suffix + "_op"),
        )
    x, bank, weight = torch.ones(2, 8), torch.ones(2, 3, 8), torch.ones(8)
    output, prefix = ops.apply_attn_res(
        x,
        bank,
        weight,
        1e-6,
        x if add else None,
        weight,
        1e-6,
        x if add else None,
        torch.float8_e4m3fn if quant else None,
        num_blocks,
    )
    assert prefix is x and seen[0]["block_residual"] is bank
    assert seen[0]["num_blocks"] == num_blocks
    if quant:
        assert output[0].dtype == torch.float8_e4m3fn and output[1].shape == (2, 1)
    else:
        assert output is x


@pytest.mark.parametrize(
    "add,quant", [(False, False), (True, False), (False, True), (True, True)]
)
def test_active_count_preserves_fake_op_metadata(ops, add, quant):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x, bank, weight = torch.empty(2, 8), torch.empty(2, 3, 8), torch.empty(8)
        out, prefix = ops.apply_attn_res(
            x,
            bank,
            weight,
            1e-6,
            x if add else None,
            weight,
            1e-6,
            x if add else None,
            torch.float8_e4m3fn if quant else None,
            2,
        )
        assert prefix.shape == x.shape and prefix.dtype == x.dtype
        if quant:
            assert out[0].shape == x.shape and out[0].dtype == torch.float8_e4m3fn
            assert out[1].shape == (2, 1) and out[1].dtype == torch.float32
        else:
            assert out.shape == x.shape and out.dtype == x.dtype


@pytest.mark.parametrize("count", [0, 1, 3])
def test_launch_uses_active_count_and_full_bank_stride(monkeypatch, ops, count):
    seen = []
    monkeypatch.setattr(ops, "_USE_AITER_ATTN_RES", False)

    class Kernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: seen.append(args)

    monkeypatch.setattr(ops, "_attn_res_fused_kernel", Kernel(), raising=False)
    x, bank = torch.ones(2, 8).bfloat16(), torch.ones(2, 3, 8).bfloat16()
    ops._apply_attn_res_impl(x, bank, torch.ones(8), 1e-6, num_blocks=count)
    assert seen[0][0] is bank
    assert seen[0][9:12] == (count, count + 1, 8)
    assert seen[0][16:18] == bank.stride()[:2]


@pytest.mark.parametrize("count", [-1, 4])
def test_active_count_must_fit_bank(ops, count):
    with pytest.raises(ValueError, match="num_blocks"):
        ops._apply_attn_res_impl(
            torch.ones(2, 8), torch.ones(2, 3, 8), torch.ones(8), 1e-6, num_blocks=count
        )


@pytest.mark.parametrize("add,quant", [(False, False), (True, False), (True, True)])
def test_close_dispatch_and_fake_metadata(monkeypatch, ops, add, quant):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x, bank, weight = torch.empty(2, 8), torch.empty(2, 3, 8), torch.empty(8)
        out, prefix = ops.apply_attn_res(
            x,
            bank,
            weight,
            1e-6,
            x if add else None,
            weight,
            quant_dtype=torch.float8_e4m3fn if quant else None,
            num_blocks=1,
            close_block=True,
        )
        assert prefix is None
        if quant:
            assert out[0].shape == x.shape and out[0].dtype == torch.float8_e4m3fn
            assert out[1].shape == (2, 1) and out[1].dtype == torch.float32
        else:
            assert out.shape == x.shape and out.dtype == x.dtype

    seen = []

    def implementation(*args, **kwargs):
        seen.append((args, kwargs))
        x = args[0]
        return x, x.new_ones(2, 1), None

    monkeypatch.setattr(ops, "_apply_attn_res_impl", implementation)
    monkeypatch.setattr(
        torch.ops.aiter, "kimi_k3_apply_attn_res_close", ops._apply_attn_res_close_op
    )
    x, bank, weight = torch.ones(2, 8), torch.ones(2, 3, 8), torch.ones(8)
    _, prefix = ops.apply_attn_res(
        x,
        bank,
        weight,
        1e-6,
        x if add else None,
        weight,
        quant_dtype=torch.float8_e4m3fn if quant else None,
        num_blocks=1,
        close_block=True,
    )
    assert prefix is None and seen[0][0][1] is bank
    assert seen[0][0][9] == 1 and seen[0][1] == {"close_block": True}


def test_close_launch_writes_original_bank_without_prefix_allocation(monkeypatch, ops):
    seen = []

    class Kernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: seen.append((args, kwargs))

    monkeypatch.setattr(ops, "_attn_res_fused_kernel", Kernel(), raising=False)
    bank = torch.ones(4, 5, 16)[1:3, 1:4]
    x = torch.ones(2, bank.shape[-1])
    _, _, prefix = ops._apply_attn_res_impl(
        x, bank, torch.ones(x.shape[-1]), 1e-6, x, num_blocks=1, close_block=True
    )
    args, kwargs = seen[0]
    assert prefix is None and args[7] is x
    assert args[23] is bank and args[24:27] == bank.stride()
    assert kwargs["CLOSE_BLOCK"] and not kwargs["WRITE_PREF"]


@pytest.mark.parametrize("count", [None, 3])
def test_close_requires_an_unused_slot(ops, count):
    with pytest.raises(ValueError, match="inactive bank slot"):
        ops._apply_attn_res_impl(
            torch.ones(2, 8),
            torch.ones(2, 3, 8),
            torch.ones(8),
            1e-6,
            num_blocks=count,
            close_block=True,
        )


def test_only_close_schema_mutates_bank(ops):
    for suffix in ("", "_add", "_quant", "_add_quant", "_close"):
        schema = getattr(
            torch.ops.aiter, "kimi_k3_apply_attn_res" + suffix
        ).default._schema
        mutated = [
            arg.name
            for arg in schema.arguments
            if arg.alias_info and arg.alias_info.is_write
        ]
        assert mutated == (["block_residual"] if suffix == "_close" else [])
        assert all(result.alias_info is None for result in schema.returns)


def test_close_mutation_survives_compiled_calls_and_bank_views(ops):
    # A CPU implementation exercises the real schema's functionalization and
    # mutation ordering; kernel arithmetic is covered by the GPU parity test.
    def cpu_close(prefix, bank, score, eps, blocks, add=None, *unused):
        value = prefix if add is None else prefix + add
        bank[:, blocks].copy_(value)
        return value.clone(), value.new_empty(1)

    library = torch.library.Library("aiter", "IMPL")
    library.impl("kimi_k3_apply_attn_res_close", cpu_close, "CPU")

    def run(prefix, bank, add):
        mixed, remainder = ops.apply_attn_res(
            prefix,
            bank,
            torch.ones(prefix.shape[1]),
            1e-6,
            add,
            num_blocks=1,
            close_block=True,
        )
        assert remainder is None
        return mixed + bank[:, 1]

    compiled = torch.compile(run, backend="aot_eager", fullgraph=True, dynamic=True)
    for tokens in (2, 5, 2):
        storage = torch.full((tokens + 2, 5, 16), -7.0)
        bank = storage[1:-1, 1:4, :8]
        prefix = torch.arange(tokens * 8).view(tokens, 8).float()
        add = torch.full_like(prefix, 0.5)
        expected = storage.clone()
        expected[1:-1, 2, :8] = prefix + add
        result = compiled(prefix, bank, add)
        assert torch.equal(result, 2 * (prefix + add))
        assert torch.equal(storage, expected)
