# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Compare staged and direct bf16 dots and split owners."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import pytest
import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl.expr.typing import Int32, Int64

from atom.model_ops.spec_sampling.verify.ratio_verify import RatioVerifySpec
from atom.models.deepseek_v41.mono.build_plan import head_policy
from atom.mono.device.ops import kernel_symbol, rsrc
from atom.mono.lm_head import common, ratio
from atom.mono.lm_head import kernel as lk
from atom.mono.lm_head.plan import VerifyHeadPlan
from atom.mono.plan.execution import THREADS
from atom.mono.runtime import kernels
from atom.mono.runtime.uncached import uncached_bytes


def _key(rows, hidden):
    return lk.PicksBuild(
        num_tokens=rows,
        vocab_shard_size=16160,
        hidden=hidden,
        tp_size=1,
        max_num_tokens=rows,
        num_tokens_per_req=1,
        greedy_eps=1e-6,
        seed=7,
    )


def _check_logits(key, launcher):
    device = torch.device("cuda", torch.cuda.current_device())
    # Exact binary fractions. Only the last K unit contributes to row 0.
    x = torch.ones(key.num_tokens, key.hidden, device=device, dtype=torch.bfloat16)
    x[0, :-128] = 0
    if key.k_split == 2:
        # Exercise both chunk owners. Distinguish missing, duplicated and
        # swapped halves even when the two chunks hold different row counts.
        x[1::2, ::2] = -0.5
        x[16:32, :128] = 2
        x[32:, 128:] = 0
    row = torch.arange(key.vocab_shard_size, device=device)[:, None]
    unit = torch.arange(key.hidden, device=device) // 128
    w = (((row + unit) % 9 - 4) / 128).bfloat16()
    expected = (x.float() @ w.float().T).bfloat16()
    assert expected[0].count_nonzero() > 0

    logits = torch.full_like(expected, torch.nan)
    if key.direct:
        tag = torch.zeros(1, device=device, dtype=torch.int64)
        launcher(
            x.data_ptr(),
            w.data_ptr(),
            tag.data_ptr(),
            logits.data_ptr(),
            stream=torch.cuda.current_stream(),
        )
        torch.testing.assert_close(logits, expected, atol=0, rtol=0)
        return

    # Non-greedy top-p keeps every logit for the sampling pass.
    temps = torch.ones(key.num_tokens, device=device, dtype=torch.float32)
    top_ps = torch.full_like(temps, 0.95)
    ids = torch.empty(key.num_tokens, device=device, dtype=torch.int32)
    tag = torch.zeros(1, device=device, dtype=torch.int64)
    sym = uncached_bytes(
        common.peer_bytes(key.max_num_tokens, key.tasks, 1, True), device
    )
    peers = torch.tensor([sym.data_ptr()], device=device, dtype=torch.int64)
    args = {
        "hidden": x.data_ptr(),
        "norm_w": 0,
        "x": 0,
        "w": w.data_ptr(),
        "ids": ids.data_ptr(),
        "temps": temps.data_ptr(),
        "top_ps": top_ps.data_ptr(),
        "lg": logits.data_ptr(),
        "tag": tag.data_ptr(),
        "sym": sym.data_ptr(),
        "peers": peers.data_ptr(),
        "rank": 0,
        "tl": 0,
    }
    _run_compiled(launcher, *lk.ABI.pack(args), torch.cuda.current_stream())
    torch.testing.assert_close(logits, expected, atol=0, rtol=0)


@pytest.mark.arch("gfx950")
@pytest.mark.parametrize("rows,hidden,split", [(2, 384, 1), (34, 5120, 2)])
def test_dot_includes_every_k_unit(rows, hidden, split):
    key = _key(rows, hidden)
    assert key.k_split == split
    if split == 2:
        assert key.kparts > 1 and key.chunks == 3
    _check_logits(key, kernels.launcher(key))


_STREAM = fx.Stream(None)


def _flash_key(num_tokens):
    builds, schedule, reuse_weight = head_policy(
        RatioVerifySpec(True, True, race_armed=True), 6, 129280, 8, 5120
    )
    plan = VerifyHeadPlan(
        vocab_shard_size=16160,
        hidden=5120,
        tp_size=8,
        max_num_tokens=48,
        norm_eps=None,
        num_tokens_per_req=6,
        ratio_builds=builds,
        reuse_weight=reuse_weight,
        ratio_schedule=schedule,
    )
    return plan.ratio[num_tokens][0]


def _direct(key):
    peer = common.peer_layout(
        key.max_num_tokens, key.tasks, key.tp_size, True, key.peer_regions()
    )
    Smem = ratio.launch_smem(key, 1)

    @flyc.kernel(
        name=kernel_symbol(f"test_direct_{key.num_tokens}"),
        known_block_size=[THREADS, 1, 1],
    )
    def dot(x: Int64, w: Int64, tag: Int64, logits: Int64):
        storage = fx.SharedAllocator().allocate(Smem)
        args = {
            "hidden": x,
            "norm_w": Int64(0),
            "x": x,
            "w": w,
            "tag": tag,
            "sym": logits,
            "rank": Int32(0),
        }
        ctx, _ = common.dot_context(
            key,
            args,
            storage.stages.dot.peek().ptr,
            storage.tls.peek().ptr,
            peer,
            ratio.TL_POINTS,
        )
        ctx["r_lg"] = rsrc(logits, key.num_tokens * key.vocab_shard_size * 2)
        ratio.dots(ctx, ratio._put_logits)

    @flyc.jit
    def run(x: Int64, w: Int64, tag: Int64, logits: Int64, stream: fx.Stream = _STREAM):
        dot(x, w, tag, logits).launch(
            grid=(key.tasks,), block=(THREADS,), stream=stream
        )

    return run


@pytest.mark.arch("gfx950")
@pytest.mark.parametrize("num_tokens", [54, 156, 246])
def test_direct_logits_for_deployed_widths(num_tokens):
    key = _flash_key(num_tokens)
    assert key.direct
    _check_logits(key, _direct(key))
