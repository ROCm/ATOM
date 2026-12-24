# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Unit tests for DeepSeek-V4.1 main-model piecewise-graph eventless shared-stream gating."""

from __future__ import annotations

import torch

from atom.utils import region_graph


def test_can_capture_unjoined_side_stream_allows_only_eager_and_token_graph(
    monkeypatch,
):
    # Eager mode (not capturing): safe because forward boundary drains side streams.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert region_graph.can_capture_unjoined_side_stream() is True

    # Raw CUDAGraph capture: False.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(region_graph._local, "recorder", None, raising=False)
    monkeypatch.setattr(region_graph._local, "whole_side_streams", None, raising=False)
    assert region_graph.can_capture_unjoined_side_stream() is False

    # ReqGraph / DraftGraph (_record_whole -> whole_side_streams set, recorder None): MUST also be False.
    monkeypatch.setattr(region_graph._local, "whole_side_streams", [], raising=False)
    assert region_graph.can_capture_unjoined_side_stream() is False
    monkeypatch.setattr(region_graph._local, "whole_side_streams", None, raising=False)

    # Active piecewise TokenGraph _Recorder: True.
    monkeypatch.setattr(region_graph._local, "recorder", object(), raising=False)
    assert region_graph.can_capture_unjoined_side_stream() is True
    monkeypatch.setattr(region_graph._local, "recorder", None, raising=False)


def test_decode_graph_only_eventless_shared_gate(monkeypatch, request):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from aiter_stub import atom_without_aiter, importable

    if importable("aiter"):
        import atom.models.deepseek_v4 as dsv4_mod
    else:
        stub_ctx = atom_without_aiter()
        load = stub_ctx.__enter__()
        request.addfinalizer(lambda: stub_ctx.__exit__(None, None, None))
        dsv4_mod = load("atom.models.deepseek_v4")

    monkeypatch.setenv("AITER_MEGA_EVENTLESS_SHARED", "1")
    monkeypatch.setenv("ATOM_DSV41_ATTN_SANDWICH_IOD", "0")
    seen_args: list[object] = []

    class FakeShared:
        def record_stream(self, _s):
            pass

    fake_sh = FakeShared()
    moe = object.__new__(dsv4_mod.MoE)
    moe._is_draft_layer = False
    moe.alt_stream = MagicMock()
    moe.experts = SimpleNamespace(combine_accepts_shared=lambda _n: True)
    moe.router_logits = lambda _x: "r_logits"
    moe.shared_experts = SimpleNamespace(forward=lambda _x: fake_sh)
    moe._routed_with_shared_in_combine = (
        lambda _x, _sh, sh_ready, router_logits=None: seen_args.append(sh_ready) or _sh
    )

    fake_event = object()
    monkeypatch.setattr(
        torch.cuda,
        "Event",
        lambda *_a, **_k: SimpleNamespace(
            record=lambda *_ra, **_rk: None, tag=fake_event
        ),
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a, **_k: MagicMock())
    monkeypatch.setattr(
        torch.cuda, "stream", lambda _s: __import__("contextlib").nullcontext()
    )

    x = torch.zeros((8, 16), dtype=torch.bfloat16)

    def run_case(
        *,
        capturing: bool,
        recorder_on: bool,
        whole_on: bool = False,
        is_prefill: bool,
        is_draft: bool,
        any_pf: bool = False,
        rec_phase: str | None = "decode",
    ):
        seen_args.clear()
        monkeypatch.setattr(
            torch.cuda, "is_current_stream_capturing", lambda: capturing
        )
        monkeypatch.setattr(
            region_graph._local,
            "recorder",
            MagicMock() if recorder_on else None,
            raising=False,
        )
        monkeypatch.setattr(
            region_graph._local,
            "whole_side_streams",
            [] if whole_on else None,
            raising=False,
        )
        monkeypatch.setattr(
            region_graph._local, "recording_phase", rec_phase, raising=False
        )
        ctx = SimpleNamespace(
            is_prefill=is_prefill,
            is_draft=is_draft,
            forward_mode=SimpleNamespace(
                sync=SimpleNamespace(any_rank_has_prefill=any_pf)
            ),
        )
        monkeypatch.setattr(
            region_graph.forward_context,
            "get_forward_context",
            lambda: SimpleNamespace(context=ctx),
        )
        moe.dual_stream_moe_forward(x)
        return seen_args[-1]

    try:
        # 1. Eager asymmetric prefill [0, 305, 0, 0]: MUST use Event (never alt_stream)
        assert (
            run_case(
                capturing=False, recorder_on=False, is_prefill=True, is_draft=False
            )
            is not moe.alt_stream
        )
        # 2. Eager decode warmup before capture: MUST use Event
        assert (
            run_case(
                capturing=False, recorder_on=False, is_prefill=False, is_draft=False
            )
            is not moe.alt_stream
        )
        # 3. Prefill TokenGraph capture: MUST use Event
        assert (
            run_case(
                capturing=True,
                recorder_on=True,
                is_prefill=True,
                is_draft=False,
                rec_phase="prefill",
            )
            is not moe.alt_stream
        )
        # 4. Unphased @token_graph(per_phase=False) recording (rec_phase=None): MUST use Event
        assert (
            run_case(
                capturing=True,
                recorder_on=True,
                is_prefill=False,
                is_draft=False,
                rec_phase=None,
            )
            is not moe.alt_stream
        )
        # 5. Decode rank while peer prefilling (any_rank_has_prefill=True): MUST use Event
        assert (
            run_case(
                capturing=True,
                recorder_on=True,
                is_prefill=False,
                is_draft=False,
                any_pf=True,
            )
            is not moe.alt_stream
        )
        # 6. DSpark DraftGraph ReqGraph capture (whole_on=True, is_draft=True): MUST use Event
        assert (
            run_case(
                capturing=True,
                recorder_on=False,
                whole_on=True,
                is_prefill=False,
                is_draft=True,
            )
            is not moe.alt_stream
        )
        # 7. Main-model --level 0 Decode ReqGraph capture (whole_on=True, is_prefill=False, is_draft=False): MUST pass alt_stream!
        assert (
            run_case(
                capturing=True,
                recorder_on=False,
                whole_on=True,
                is_prefill=False,
                is_draft=False,
            )
            is moe.alt_stream
        )
        # 8. Main-model pure Decode TokenGraph capture (per_phase="decode"): MUST pass alt_stream!
        assert (
            run_case(
                capturing=True,
                recorder_on=True,
                is_prefill=False,
                is_draft=False,
                rec_phase="decode",
            )
            is moe.alt_stream
        )
    finally:
        monkeypatch.setattr(region_graph._local, "recorder", None, raising=False)
        monkeypatch.setattr(
            region_graph._local, "whole_side_streams", None, raising=False
        )
        monkeypatch.setattr(
            region_graph._local, "recording_phase", "unset", raising=False
        )


def _shm_gloo_worker(rank: int, world_size: int, port: int, stats_file: str, out_q):
    import os
    import time

    import numpy as np
    import torch.distributed as dist

    from atom.distributed.shm_collectives import (
        REDUCE_MAX,
        REDUCE_SUM,
        get_shm_channel,
        shm_collectives_stats,
    )
    from atom.utils.tbo.ubatching import sync_dp_metadata

    os.environ["ATOM_SHM_DP_COLLECTIVES"] = "1"
    os.environ["ATOM_DP_SYNC_VERIFY"] = "16"
    os.environ["ATOM_SHM_DP_STATS_FILE"] = stats_file
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")

    store = dist.TCPStore("127.0.0.1", port, world_size, is_master=(rank == 0))
    dist.init_process_group(
        backend="gloo", store=store, rank=rank, world_size=world_size
    )
    pg = dist.group.WORLD
    running = np.zeros(world_size, dtype=np.int32)

    try:
        # Warmup + verify sync_dp_metadata across ragged/prefill/decode/TBO cases
        for step in range(1, 257):
            is_pf = (step % 17 == 0) and (rank == step % world_size)
            toks = 0 if (step % 19 == 0 and rank == 3) else (rank + 1) * 6 + (step % 5)
            res = sync_dp_metadata(
                dp_group=pg,
                dp_size=world_size,
                scheduled_tokens=toks,
                scheduled_bs=max(1, toks // 6),
                is_prefill=is_pf,
                tbo_on=(step % 3 == 0),
                running_tokens_per_dp_rank=running,
                needs_eager=(step % 23 == 0 and rank == 1),
                final_requests=rank,
                local_meets_min_tokens=(rank == 0 and is_pf),
                local_can_split=is_pf,
                local_ub_tokens=(toks // 2, toks - toks // 2),
                max_seqlen_q=6,
            )
            assert res.max_final_requests_across_dp == world_size - 1

        # Verify REDUCE_MAX and REDUCE_SUM with negative / large 64-bit values
        ch_max = get_shm_channel(pg, "dp_engine_state")
        ch_sum = get_shm_channel(pg, "prefill_delayer")
        assert ch_max is not None and ch_sum is not None
        for step in range(1, 129):
            b_max = np.array(
                [rank % 2, 0, 1 if rank == 2 else 0, -5 + rank, step], dtype=np.int64
            )
            ch_max.all_reduce_i64_inplace(b_max, 5, REDUCE_MAX)
            assert b_max.tolist() == [1, 0, 1, -5 + (world_size - 1), step]

            b_sum = np.arange(33, dtype=np.int64) * (rank + 1) - step
            ch_sum.all_reduce_i64_inplace(b_sum, 33, REDUCE_SUM)
            expected = (
                np.arange(33, dtype=np.int64) * (world_size * (world_size + 1) // 2)
                - step * world_size
            )
            assert np.array_equal(b_sum, expected)

        # Benchmark shm without Gloo verification
        os.environ["ATOM_DP_SYNC_VERIFY"] = "0"
        t0 = time.perf_counter()
        for _ in range(2000):
            sync_dp_metadata(
                dp_group=pg,
                dp_size=world_size,
                scheduled_tokens=36,
                scheduled_bs=6,
                is_prefill=False,
                tbo_on=False,
                running_tokens_per_dp_rank=running,
                max_seqlen_q=6,
            )
        shm_us = (time.perf_counter() - t0) * 1e6 / 2000.0
        out_q.put((rank, shm_us, shm_collectives_stats()))
    finally:
        dist.destroy_process_group()


def test_shm_dp_collectives_4rank(tmp_path):
    import glob
    import multiprocessing as mp
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    before_shm = set(glob.glob("/dev/shm/atom_dp_*"))
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    stats_file = str(tmp_path / "shm_dp_stats.json")
    procs = [
        ctx.Process(target=_shm_gloo_worker, args=(r, 4, port, stats_file, out_q))
        for r in range(4)
    ]
    for p in procs:
        p.start()
    results = [out_q.get(timeout=60) for _ in range(4)]
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0

    after_shm = set(glob.glob("/dev/shm/atom_dp_*"))
    assert after_shm - before_shm == set(), "leaked /dev/shm segment"
    for r, shm_us, st in results:
        assert st["hits"]["dp_sync_metadata"] == 2256
        assert st["hits"]["dp_engine_state"] == 128
        assert st["hits"]["prefill_delayer"] == 128
        assert shm_us < 5000.0


def _stateless_shm_worker(rank: int, world_size: int, port: int, out_q):
    import os

    import numpy as np

    from atom.distributed.shm_collectives import (
        REDUCE_MAX,
        REDUCE_SUM,
        get_shm_channel,
    )
    from atom.utils.distributed.utils import (
        stateless_destroy_torch_distributed_process_group,
        stateless_init_torch_distributed_process_group,
    )

    os.environ["ATOM_SHM_DP_COLLECTIVES"] = "1"
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    pg = stateless_init_torch_distributed_process_group(
        "127.0.0.1", port, rank, world_size, "gloo"
    )
    try:
        ch_state = get_shm_channel(pg, "dp_engine_state")
        ch_delay = get_shm_channel(pg, "prefill_delayer")
        assert ch_state is not None and ch_delay is not None
        for step in range(1, 65):
            st_buf = np.array([rank == 3, 0, 0, 0, 1], dtype=np.int64)
            ch_state.all_reduce_i64_inplace(st_buf, 5, REDUCE_MAX)
            assert st_buf.tolist() == [1, 0, 0, 0, 1]

            dl_buf = np.full(28, rank + step, dtype=np.int64)
            ch_delay.all_reduce_i64_inplace(dl_buf, 28, REDUCE_SUM)
            exp = sum(r + step for r in range(world_size))
            assert int(dl_buf[0]) == exp and int(dl_buf[-1]) == exp
        out_q.put((rank, "ok"))
    finally:
        stateless_destroy_torch_distributed_process_group(pg)


def test_shm_dp_collectives_stateless_engine_group():
    import multiprocessing as mp
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    procs = [
        ctx.Process(target=_stateless_shm_worker, args=(r, 4, port, out_q))
        for r in range(4)
    ]
    for p in procs:
        p.start()
    got = [out_q.get(timeout=60) for _ in range(4)]
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    assert sorted(got) == [(r, "ok") for r in range(4)]
