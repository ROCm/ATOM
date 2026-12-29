# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""index_stream.prefill_topk_fp4 without a GPU: which calls its kernels take, that what
they keep in the workspace fits, however a step's rows are divided, and that a prompt
that repeats itself leaves a row's list as long as any other."""

import random
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs

ROWS, CONTEXT, BLOCK, GROUPS = (9, 24), (300, 2500), 128, 60


@pytest.fixture(scope="module")
def modules():
    with atom_under_stubs() as load:
        yield SimpleNamespace(
            fp4=load("atom.model_ops.index_stream.prefill_topk_fp4"),
            stream_gemm=load("atom.model_ops.stream_gemm"),
        )


@pytest.fixture
def fp4(modules, monkeypatch):
    monkeypatch.setattr(modules.stream_gemm, "_gfx950_256", lambda: True)
    monkeypatch.setattr(modules.fp4.stream_gemm, "_gfx950_256", lambda: True)
    return modules.fp4


def test_only_the_shapes_the_kernels_are_written_for(modules, fp4, monkeypatch):
    assert fp4.config_refusal(32, 128, 2048, 128) is None
    assert fp4.config_refusal(32, 128, 512, 64) is None
    for heads, dim, topk, block in (
        (64, 128, 2048, 128),
        (32, 64, 2048, 128),
        (32, 128, 4096, 128),
        (32, 128, 256, 128),
        (32, 128, 2048, 96),
        (32, 128, 2048, 256),
    ):
        assert fp4.config_refusal(heads, dim, topk, block) is not None
    monkeypatch.setattr(modules.fp4.stream_gemm, "_gfx950_256", lambda: False)
    assert "gfx950" in fp4.config_refusal(32, 128, 2048, 128)


def test_a_step_fits_however_its_rows_are_divided(fp4):
    rng = random.Random(0)
    for _ in range(300):
        requests = rng.randint(1, fp4.MAX_REQUESTS)
        rows = rng.randint(requests, 16384)
        cuts = sorted(rng.sample(range(1, rows), requests - 1))
        counts = [b - a for a, b in zip([0, *cuts], [*cuts, rows])]
        blocks = sum(-(-count // fp4.BLOCK_ROWS) for count in counts)
        used = sum(fp4._workspace(rows, blocks, requests).values())
        assert used <= fp4.workspace_elements(rows, requests)
        assert fp4.workspace_elements(rows, requests) <= min(
            fp4.workspace_elements(rows + 1, requests),
            fp4.workspace_elements(rows, requests + 1),
        )


def test_a_tasks_values_fit_the_lists_of_its_block(fp4):
    """A block's tasks of the threshold leave 4 values for each of 64 lanes and 4 pairs
    of rows in the storage of the block's lists: at most a task for 6 of 256 groups."""
    tasks = -(-fp4._SAMPLE_GROUPS // 6)
    assert tasks * fp4._PAIRS * 64 * 4 <= fp4._PAIRS * fp4.LIST_ENTRIES * 2


def test_equal_keys_leave_a_row_a_list_of_the_usual_length(fp4, tmp_path):
    """prefill_threshold.h, compiled for the host, in a model of the launches that find
    a row's threshold and list its keys: one key up to 100,000 times, loops of 2 to
    1,344 keys, all sums equal. No list lacks one of the K best or runs over."""
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no host C++ compiler")
    source = Path(__file__).with_name("index_stream_prefill_threshold.cpp")
    program = tmp_path / "threshold"
    command = [cxx, "-O2", "-std=c++17", "-I", Path(fp4.__file__).parent, source]
    subprocess.run([*command, "-o", program], check=True)
    done = subprocess.run([program], capture_output=True, text=True, check=False)
    assert done.returncode == 0 and done.stdout.startswith("threshold: ok"), done.stdout


class OnGpu(torch.Tensor):
    """A CPU tensor that says it is on the GPU: nothing is launched here."""

    is_cuda = True


def call(fp4, **change):
    rows, u8, i32 = sum(ROWS), torch.uint8, torch.int32
    starts = torch.tensor([0, ROWS[0], rows], dtype=i32)
    ends = [torch.arange(s - r + 1, s + 1) for r, s in zip(ROWS, CONTEXT)]
    tensors = {
        "q": torch.zeros(rows, 32, 64, dtype=u8).as_subclass(OnGpu),
        "q_scale": torch.zeros(rows, 2, 32, 2, dtype=u8),
        "kv_cache": torch.zeros(GROUPS, 4, 64, 16, dtype=u8),
        "kv_scale": torch.zeros(GROUPS, 2, 32, 4, dtype=u8),
        "weights": torch.zeros(rows, 32, dtype=torch.bfloat16),
        "block_tables": torch.zeros(2, 25, dtype=i32),
        "query_start_loc": starts,
        "row_ends": torch.cat(ends).int(),
        "ids": torch.zeros(rows, 2048, dtype=i32),
        "workspace": torch.empty(fp4.workspace_elements(rows, 2)),
    }
    said = {"block_rows": BLOCK, "request_rows": ROWS, "request_keys": CONTEXT}
    return fp4.topk_refusal(**{**tensors, **said, **change})


def test_the_engines_steps_are_taken(fp4):
    assert call(fp4) is None
    # a table row may be longer than W, and a table have rows of requests to come
    table = torch.zeros(5, 40, dtype=torch.int32)[:, :25]
    assert call(fp4, block_tables=table) is None


@pytest.mark.parametrize(
    "change, why",
    [
        ({"weights": torch.zeros(33, 32)}, "weights in torch.float32"),
        ({"q_scale": torch.zeros(33, 32, 4, dtype=torch.uint8)}, "query scales"),
        ({"row_ends": torch.zeros(32, dtype=torch.int32)}, "row ends"),
        ({"ids": torch.zeros(33, 4096, dtype=torch.int32)[:, ::2]}, "strided ids"),
        ({"ids": torch.zeros(33, 4096, dtype=torch.int32)}, "the 4096 best keys"),
        ({"block_tables": torch.zeros(1, 25, dtype=torch.int32)}, "block tables"),
        ({"request_keys": (300, 3300)}, "more keys than their table"),
        ({"workspace": torch.empty(1000)}, "a workspace too small"),
        ({"block_rows": 192}, "blocks of 192 tokens"),
    ],
)
def test_what_is_not_taken_is_named(fp4, change, why):
    assert why in call(fp4, **change)


def test_a_descriptor_counts_the_bytes_of_the_keys(fp4):
    """In 32 bits: the largest index taken is the largest whose bytes they hold."""
    shapes = {"kv_cache": (4, 64, 16), "kv_scale": (2, 32, 4)}
    planes = lambda groups: {
        name: torch.empty(groups, *shape, dtype=torch.uint8, device="meta")
        for name, shape in shapes.items()
    }
    most = fp4.MAX_GROUPS
    assert most * 4096 < 1 << 32 <= (most + 1) * 4096
    assert call(fp4, **planes(most)) is None
    assert call(fp4, **planes(most + 1)) == "4 GB of keys"


def test_a_launch_has_a_lane_for_each_request(fp4):
    many = fp4.MAX_REQUESTS + 1
    said = {"request_rows": (1,) * many, "request_keys": (300,) * many}
    starts = torch.arange(many + 1, dtype=torch.int32)
    assert "requests" in call(fp4, query_start_loc=starts, **said)
