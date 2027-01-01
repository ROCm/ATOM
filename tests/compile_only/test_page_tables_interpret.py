# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`--block-size 64` over the MHA cache's 16-token pages: the builder's
block_tables -> page_tables expansion under the Triton interpreter, on CPU
tensors (the production kernel, run without the GPU). Every token the cache
write placed at ``block * 64 + t % 64`` must be found again through the
page table the paged kernels read, ``page * 16 + t % 16``. In the
compile-only suite: it needs Triton, which the CPU runner lacks, but no GPU."""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHED, PAGE = 64, 16
RATIO = SCHED // PAGE

CHILD = """
import json, sys
from types import SimpleNamespace
import torch
import atom.model_ops.attentions.aiter_attention as aa
case = json.loads(sys.stdin.read())
blocks = torch.tensor(case["block_tables"], dtype=torch.int32)
rows, cols = blocks.shape
builder = object.__new__(aa.AiterAttentionMetadataBuilder)
builder.block_ratio = case["ratio"]
builder._muse_page_tables = torch.full((rows + 1, cols * case["ratio"]), -7, dtype=torch.int32)
builder._muse_page_tables_swa = None
builder._swa_map = None
meta = SimpleNamespace(block_tables=blocks, slot_mapping=None)
builder._muse_expand_pages(meta)
print(json.dumps(meta.page_tables.tolist()))
"""


def _run(block_tables):
    run = subprocess.run(
        [sys.executable, "-c", CHILD],
        input=json.dumps({"block_tables": block_tables, "ratio": RATIO}),
        env={
            **os.environ,
            "TRITON_INTERPRET": "1",
            "HIP_VISIBLE_DEVICES": "",
            "PYTHONPATH": f"{ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
        },
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-4000:]
    return json.loads(run.stdout.strip().splitlines()[-1])


def test_81_tokens_at_block_64_read_back_through_six_pages():
    ctx = 81
    # Two requests, 81 tokens each: two scheduler blocks, six 16-token pages.
    block_tables = [[1, 2, 0, 0], [5, 3, 0, 0]]
    pages = _run(block_tables)
    assert len(pages) == 2 and all(len(r) == 4 * RATIO for r in pages)
    assert pages[0][:6] == [4, 5, 6, 7, 8, 9]
    assert pages[1][:6] == [20, 21, 22, 23, 12, 13]
    assert -(-ctx // PAGE) == 6
    for r, row in enumerate(block_tables):
        for t in range(ctx):
            written = row[t // SCHED] * SCHED + t % SCHED
            read = pages[r][t // PAGE] * PAGE + t % PAGE
            assert read == written, (r, t)
