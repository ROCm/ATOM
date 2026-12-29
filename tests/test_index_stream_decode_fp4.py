# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""index_stream.decode_topk_fp4 without a GPU: which decode steps its kernels take, what
they are launched with, that what they keep fits, and that a text which repeats itself
does not fill their lists."""

import ctypes
import shutil
import subprocess
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs

GROUP, REQUESTS, BLOCK, GROUPS = 7, 3, 128, 60
ROWS = GROUP * REQUESTS


@pytest.fixture(scope="module")
def modules():
    with atom_under_stubs() as load:
        yield SimpleNamespace(
            fp4=load("atom.model_ops.index_stream.decode_topk_fp4"),
            stream_gemm=load("atom.model_ops.stream_gemm"),
        )


@pytest.fixture
def fp4(modules, monkeypatch):
    monkeypatch.setattr(modules.fp4.stream_gemm, "_gfx950_256", lambda: True)
    return modules.fp4


def test_only_the_shapes_the_kernels_are_written_for(modules, fp4, monkeypatch):
    for group in range(1, 9):
        assert fp4.config_refusal(32, 128, 2048, 128, group) is None
    assert fp4.config_refusal(32, 128, 2048, 64, 7) is None
    for heads, dim, topk, block, group in (
        (64, 128, 2048, 128, 7),
        (32, 64, 2048, 128, 7),
        (32, 128, 1024, 128, 7),
        (32, 128, 2048, 256, 7),
        (32, 128, 2048, 128, 9),
        (32, 128, 2048, 128, 0),
    ):
        assert fp4.config_refusal(heads, dim, topk, block, group) is not None
    monkeypatch.setattr(modules.fp4.stream_gemm, "_gfx950_256", lambda: False)
    assert "gfx950" in fp4.config_refusal(32, 128, 2048, 128, 7)


class OnGpu(torch.Tensor):
    """A CPU tensor that says it is on the GPU: nothing is launched here."""

    is_cuda = True


def operands(fp4, rows=ROWS):
    u8, i32 = torch.uint8, torch.int32
    return {
        "q": torch.zeros(rows, 32, 64, dtype=u8).as_subclass(OnGpu),
        "q_scale": torch.zeros(rows, 2, 32, 2, dtype=u8),
        "kv_cache": torch.zeros(GROUPS, 4, 64, 16, dtype=u8),
        "kv_scale": torch.zeros(GROUPS, 2, 32, 4, dtype=u8),
        "weights": torch.zeros(rows, 32, dtype=torch.bfloat16),
        "block_tables": torch.zeros(REQUESTS, 25, dtype=i32),
        "row_ends": torch.zeros(rows, dtype=i32),
        "ids": torch.zeros(rows, 2048, dtype=i32),
        "workspace": torch.empty(fp4.workspace_elements(rows)),
        "group": GROUP,
        "block_rows": BLOCK,
    }


SAID = ("group", "block_rows")  # by keyword


def slots(rows=ROWS):
    sizes = (4000, REQUESTS + 1, rows, rows + 1, rows * 2048)
    return tuple(torch.zeros(size, dtype=torch.int32) for size in sizes)


def test_a_decode_step_is_taken(fp4):
    assert fp4.topk_refusal(**operands(fp4)) is None
    assert fp4.topk_refusal(**operands(fp4), slots=slots()) is None


@pytest.mark.parametrize(
    "change, why",
    [
        ({"weights": torch.zeros(ROWS, 32)}, "weights in torch.float32"),
        ({"q_scale": torch.zeros(ROWS, 32, 4, dtype=torch.uint8)}, "query scales"),
        ({"row_ends": torch.zeros(REQUESTS, dtype=torch.int32)}, "row ends"),
        ({"ids": torch.zeros(ROWS, 4096, dtype=torch.int32)}, "the 4096 best keys"),
        ({"ids": torch.zeros(ROWS, 4096, dtype=torch.int32)[:, ::2]}, "strided ids"),
        ({"block_tables": torch.zeros(1, 25, dtype=torch.int32)}, "block tables"),
        ({"block_tables": torch.zeros(3, 8193, dtype=torch.int32)}, "8193 blocks"),
        ({"workspace": torch.empty(1000)}, "a workspace too small"),
        ({"group": 4}, "21 rows, 4 a request"),
        ({"block_rows": 192}, "blocks of 192 tokens"),
        ({"slots": slots(14)}, "cache slots of fewer rows"),
    ],
)
def test_what_is_not_taken_is_named(fp4, change, why):
    assert why in fp4.topk_refusal(**{**operands(fp4), **change})


def test_a_descriptor_counts_the_bytes_of_the_keys(fp4):
    """In 32 bits: the largest index taken is the largest whose bytes they hold."""
    shapes = {"kv_cache": (4, 64, 16), "kv_scale": (2, 32, 4)}
    planes = lambda groups: {
        name: torch.empty(groups, *shape, dtype=torch.uint8, device="meta")
        for name, shape in shapes.items()
    }
    most = fp4.MAX_GROUPS
    assert most * 4096 < 1 << 32 <= (most + 1) * 4096
    assert fp4.topk_refusal(**{**operands(fp4), **planes(most)}) is None
    assert fp4.topk_refusal(**{**operands(fp4), **planes(most + 1)}) == "4 GB of keys"


def test_a_server_can_hold_one_workspace_for_all_steps(fp4):
    sizes = [fp4.workspace_elements(rows) for rows in range(1, fp4.MAX_ROWS + 1)]
    assert sizes == sorted(sizes)


def test_a_step_launches_what_install_has_loaded(fp4, monkeypatch):
    """Nothing is left to be loaded in a step, which may be recorded."""
    loaded, launched = [], []
    load = lambda path, symbol, device: loaded.append((path, symbol)) or loaded[-1]
    monkeypatch.setattr(fp4.stream_gemm, "_load", load)
    monkeypatch.setattr(fp4, "_build", lambda group, extra: f"{group} rows")
    monkeypatch.setattr(fp4.stream_gemm, "_launch", lambda f, *_: launched.append(f))
    fp4._function.cache_clear()
    fp4.install(torch.device("cuda", 0), GROUP)
    before = list(loaded)
    step = operands(fp4)
    arguments = [value for name, value in step.items() if name not in SAID]
    fp4.topk_decode_fp4(*arguments, **{name: step[name] for name in SAID})
    fp4._function.cache_clear()
    assert loaded == before == launched and len(before) == len(fp4._KERNELS)


def test_the_launches_of_a_step(modules, fp4, monkeypatch):
    seen = []
    monkeypatch.setattr(fp4, "_function", lambda kernel, group, *_: (kernel, group))
    monkeypatch.setattr(
        fp4.stream_gemm, "_launch", lambda f, d, g, t, v: seen.append((f, g, t, v[0]))
    )
    step = operands(fp4)
    names = ("q", "q_scale", "kv_cache", "kv_scale", "weights", "block_tables")
    names += ("row_ends", "ids", "workspace")
    given = slots()
    ids = fp4.topk_decode_fp4(
        *(step[name] for name in names), group=GROUP, block_rows=BLOCK, slots=given
    )
    assert ids is step["ids"]
    assert [(kernel, groups, threads) for (kernel, _), groups, threads, _ in seen] == [
        ("sample", 6 + 1 + REQUESTS * 64, 64),
        ("scan", 256, 512),
        ("choose", ROWS, 1024),
    ]
    assert {group for (_, group), *_ in seen} == {GROUP}
    told = seen[0][3]
    assert (told.num_requests, told.shift, told.num_groups) == (REQUESTS, 1, GROUPS)
    assert (told.topk, told.id_stride, told.table_stride) == (2048, 2048, 25)
    assert told.slots_out == given[4].data_ptr()
    start = step["workspace"].data_ptr()
    end = start + 4 * step["workspace"].numel()
    sizes = fp4._workspace(ROWS)
    kept = sorted((getattr(told, name), 4 * size) for name, size in sizes.items())
    assert kept[0][0] == start
    assert all(a + n == b for (a, n), (b, _) in pairwise(kept))
    assert kept[-1][0] + kept[-1][1] <= end
    assert ctypes.sizeof(told) == 21 * 8 + 6 * 4


def test_rows_of_many_equal_keys_fit_their_lists(fp4, tmp_path):
    """decode_threshold.h, compiled for the host: whether a key comes once or 100,000
    times, alone or in a loop, a row lists the keys it needs and no more than there is
    room for. One threshold for all of a row's keys does not manage that."""
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no host C++ compiler")
    source = Path(__file__).with_name("index_stream_decode_threshold.cpp")
    program = tmp_path / "threshold"
    command = [cxx, "-O2", "-std=c++17", f"-DDIRECT={fp4.LIST_ENTRIES}"]
    command += ["-I", Path(fp4.__file__).parent, source, "-o", program]
    subprocess.run(command, check=True)
    done = subprocess.run([program], capture_output=True, text=True, check=False)
    assert done.returncode == 0 and "\nthreshold: ok" in done.stdout, done.stdout
