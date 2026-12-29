# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_STREAM_GEMM without a GPU: the table fits the kernel, and what is declined."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

PATH = Path(__file__).parents[1] / "atom/model_ops/stream_gemm/__init__.py"


@pytest.fixture(scope="module")
def sg():
    guard = types.ModuleType("aiter.jit.utils.torch_guard")
    guard.torch_compile_guard = lambda **_: lambda fn: fn
    names = ["aiter", "aiter.jit", "aiter.jit.utils", guard.__name__]
    saved = {n: sys.modules.get(n) for n in names}
    sys.modules.update({n: types.ModuleType(n) for n in names[:3]})
    sys.modules[guard.__name__] = guard
    try:
        spec = importlib.util.spec_from_file_location("stream_gemm_under_test", PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module
    finally:
        for name, old in saved.items():
            sys.modules.pop(name) if old is None else sys.modules.update({name: old})


def test_every_row_fits_the_kernel(sg):
    """The static_asserts of kernel.hip and the vmcnt / LDS limits, row by row."""
    assert sg.table()
    for (rows, n, k, use), c in sg.table().items():
        situ = int(use == sg.SITU)
        most = sg.GATE_ROWS if use == sg.GATE else sg.MAX_ROWS
        assert rows % 16 == 0 and 0 < rows <= most
        # Rows a compute wave: 32 where nine waves of 16 would spill (in_proj at 128).
        wave = rows // c.CW
        assert rows % c.CW == 0 and wave in (16, 32)
        assert n % (8 if situ else 4) == 0
        assert k % (c.S * c.KBLK) == 0 and k // c.S // c.KBLK >= max(c.DB, c.DA)
        # The chunks of a band wait for each other: one XCD, all resident.
        assert 32 % c.S == 0 and (c.S == 1 or c.WGS == 256)
        halves, rows_a_load = 1 + situ, 512 // c.KBLK
        band = -(-(n // halves // 4) // (c.WGS // c.S)) * 4
        columns = halves * (band if not situ else -(-band // 16) * 16)
        loads = -(-columns // rows_a_load)
        lds = c.DB * loads + c.CW * c.DA * (wave // rows_a_load)
        assert lds * 1024 <= 160 * 1024
        assert (c.DB - 1) * -(-loads // c.LW) < 64  # on the way before the first wait
        assert (c.DA - 1) * (wave // rows_a_load) < 64
        assert c.workspace_bytes(n, use) <= sg.WORKSPACE_BYTES


def test_rows_round_up_to_their_bucket(sg):
    (rows, n, k, use), config = next(iter(sg.table().items()))
    assert sg.lookup(rows, n, k, use) == config
    assert sg.lookup(rows - 15, n, k, use) == config
    assert sg.lookup(0, n, k, use) is None
    assert sg.lookup(sg.MAX_ROWS + 1, n, k, use) is None
    assert sg.lookup(rows, n + 4, k, use) is None


def test_declines_what_the_kernel_cannot_run(sg):
    _, _, k, _ = next(iter(sg.table()))
    a = torch.zeros(1, k, dtype=torch.bfloat16)
    b = torch.zeros(4, k, dtype=torch.bfloat16)
    one = torch.ones(1)
    assert sg.served_config(a, b) is None  # not on a GPU
    assert sg.served_config(a, b, bias=one) is None
    assert sg.served_config(a, b, scale_a=one) is None
    assert sg.served_config(a.float(), b) is None
    assert sg.served_config(a, b, otype=torch.float32) is None


def test_attn_res_declines_what_the_kernel_cannot_run(sg):
    """On a CPU tensor nothing is served, whatever the shape."""
    prefix = torch.zeros(2, 7168, dtype=torch.bfloat16)
    bank = torch.zeros(2, 9, 7168, dtype=torch.bfloat16)
    weight, norm = torch.zeros(7168), torch.zeros(7168, dtype=torch.bfloat16)
    assert not sg.attn_res_serves(prefix, bank, weight, [prefix], norm, 4)


class _OnGpu:
    """A CPU tensor that answers ``is_cuda`` as a GPU one, all else its own: the
    gate's row bound is under test, not where the tensor lives."""

    is_cuda = True

    def __init__(self, tensor):
        self._tensor = tensor

    def __getattr__(self, name):
        return getattr(self._tensor, name)


@pytest.mark.parametrize("prefill", [False, True])
def test_attn_res_takes_prefill_rows_with_the_switch_alone(sg, monkeypatch, prefill):
    """Decode rows (up to MAX_ROWS) run attn_res.hip either way; a call of more
    rows only with ATOM_KIMI_K3_ATTN_RES_HIP_PREFILL."""
    monkeypatch.setattr(sg, "_gfx950_256", lambda: True)
    monkeypatch.setenv("ATOM_KIMI_K3_ATTN_RES_HIP_PREFILL", "1" if prefill else "0")
    weight, norm = torch.zeros(7168), torch.zeros(7168, dtype=torch.bfloat16)

    def serves(rows):
        prefix = torch.zeros(rows, 7168, dtype=torch.bfloat16)
        bank = torch.zeros(rows, 9, 7168, dtype=torch.bfloat16)
        return sg.attn_res_serves(_OnGpu(prefix), bank, weight, [prefix], norm, 4)

    assert serves(sg.MAX_ROWS)
    assert serves(sg.MAX_ROWS + 1) == prefill


@pytest.fixture(scope="module")
def fused(sg):
    """`stream_gemm.fused`, as a submodule of the package under test."""
    sg.__path__ = [str(PATH.parent)]
    sys.modules[sg.__name__] = sg
    try:
        yield importlib.import_module(f"{sg.__name__}.fused")
    finally:
        for name in (sg.__name__, f"{sg.__name__}.fused"):
            sys.modules.pop(name, None)


def test_every_fused_row_fits_the_kernel(sg, fused):
    """The static_asserts of kernel.hip and fused.h, and the buffers' sizes."""
    buckets = {key[0] for key in fused.table()}
    assert buckets == set(range(16, fused.MAX_ROWS + 1, 16))
    for (rows, n, k, parts), (c, router) in fused.table().items():
        assert parts in (fused.NORM, fused.TOPK)
        assert c.WGS == 256 and c.S in (2, 4, 8) and c.CW == rows // 16
        assert k % (c.S * c.KBLK) == 0 and k // c.S // c.KBLK >= max(c.DB, c.DA)
        bands, rows_a_load = c.WGS // c.S, 512 // c.KBLK
        band = -(-(n // 4) // bands) * 4
        if parts == fused.TOPK:
            # Router bands lie eight abreast, one an XCD, and are the narrower ones.
            groups = router["RGROUPS"]
            assert groups % (8 * c.S) == 0 and rows <= 2 * groups
            router_bands = groups // c.S
            band = -(-((n - fused.NUM_EXPERTS) // 4) // (bands - router_bands)) * 4
            assert fused.NUM_EXPERTS % (4 * router_bands) == 0
            assert fused.NUM_EXPERTS // router_bands <= band
            assert 2 <= router["DL"] <= c.DB
        loads = -(-band // rows_a_load)
        gain = 2 if parts == fused.NORM else 0
        lds = c.DB * loads + c.CW * c.DA * (16 // rows_a_load) + gain
        assert lds * 1024 <= 160 * 1024
        assert (c.DB - 2) * -(-loads // c.LW) < 64
        tiles = c.WGS * (c.CW * -(-band // 16) + gain) * 1024
        assert tiles <= sg.WORKSPACE_BYTES


def test_fused_arguments_match_the_header(fused):
    """`Ext` mirrors `struct Ext`: same names, order and kinds."""
    text = (PATH.parent / "fused.h").read_text()
    body = text.split("struct Ext {")[1].split("};")[0]
    lines = [line.split("//")[0] for line in body.splitlines()]
    names, pointers = [], []
    for declaration in "".join(lines).split(";"):
        for name in declaration.replace("const", "").split(",") if declaration else ():
            words = name.replace("*", " * ").split()
            if words:
                names.append(words[-1])
                pointers.append("*" in words)
    assert names == [name for name, _ in fused.Ext._fields_]
    kinds = [kind for _, kind in fused.Ext._fields_]
    assert pointers == [kind is fused.ctypes.c_void_p for kind in kinds]


def test_fused_launches_decline_what_no_kernel_serves(fused):
    x = torch.zeros(2, 7168, dtype=torch.bfloat16)
    front = torch.zeros(896 + 3584, 7168, dtype=torch.bfloat16)
    bias = torch.zeros(896)
    # On a CPU tensor nothing is served, whatever the shape.
    router, down = front[:896], front[896:]
    assert fused.route_and_project_down(x, router, down, bias, 1.0, None) is None
    latent, gain = torch.zeros(2, 3584, dtype=torch.bfloat16), torch.ones(3584)
    up = torch.zeros(7168, 3584, dtype=torch.bfloat16)
    assert fused.norm_and_project_up(latent, gain, 1e-5, up) is None
    assert not fused.served(0, 4480, 7168, fused.TOPK)
    assert not fused.served(fused.MAX_ROWS + 1, 4480, 7168, fused.TOPK)


def test_a_refusal_is_logged_once_a_reason(fused, caplog):
    fused.refuse.cache_clear()
    with caplog.at_level("INFO", logger="atom"):
        for rows in (129, 140, 144, 145, 300, 4096):
            assert not fused.serves(fused.FRONT, rows, 4480, 7168, fused.TOPK)
        assert fused.serves(fused.FRONT, 98, 4480, 7168, fused.TOPK)
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 3  # 144 rows, 160 rows, a longer pass
    assert "144 rows: no kernel for 4480 x 7168" in lines[0]
