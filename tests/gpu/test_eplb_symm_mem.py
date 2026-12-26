# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""GPU unit test for MoRI CCO batched Triton P2P copy kernel."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import torch

from atom.model_ops import eplb_comm
from tests.test_eplb_symm_mem import _FakeCpuGroup, _install_fake_dist, _run_ranks


def test_cco_p2p_copy_kernel_gpu_launch(monkeypatch):
    """Compile and launch the batched Triton P2P copy kernel on GPU:
    1. Direct kernel launch covering multi-CTA aligned copies, aligned copies
       with 1..7 trailing bytes, tiny tail-only copies, unaligned byte copies,
       and 0-byte no-op copies with canary guard bytes.
    2. End-to-end ``MoriCcoSymmMemEplbCommunicator`` GPU path using a flat LSA
       ``DevCommHandle`` stand-in (Phase-1 warmup + ``_launch_p2p_kernel_copies``
       with contiguous & non-contiguous slices across 2 ring-buffer slots).
    """
    assert torch.cuda.is_available(), "tests/gpu/ requires a CUDA/ROCm GPU"
    device = torch.device("cuda", torch.cuda.current_device())
    kernel = eplb_comm._get_cco_p2p_copy_kernel()
    assert kernel is not None, "tests/gpu/ requires Triton"

    # --- Part 1: Direct kernel launch across all branches ---
    canary = 0xA5
    guard = 64
    cases = [
        (0, 0, 200_000),  # large aligned (> 16 CTAs * 1024 * 8 B)
        (0, 0, 8192 + 5),  # aligned with 5 trailing bytes
        (0, 0, 3),  # aligned tail-only (< 8 B)
        (1, 3, 4099),  # unaligned multi-chunk byte copy
        (0, 0, 0),  # zero-byte no-op (warmup shape)
    ]
    src_bufs: list[torch.Tensor] = []
    dst_bufs: list[torch.Tensor] = []
    expected_slices: list[tuple[int, int, torch.Tensor]] = []
    src_ptrs: list[int] = []
    dst_ptrs: list[int] = []
    sizes: list[int] = []

    for idx, (s_off, d_off, nbytes) in enumerate(cases):
        src = (
            (torch.arange(guard + s_off + nbytes + guard, device=device) + idx * 31 + 7)
            % 251
        ).to(torch.uint8)
        dst = torch.full(
            (guard + d_off + nbytes + guard,), canary, dtype=torch.uint8, device=device
        )
        s_start = guard + s_off
        d_start = guard + d_off
        src_bufs.append(src)
        dst_bufs.append(dst)
        expected_slices.append(
            (d_start, d_start + nbytes, src[s_start : s_start + nbytes])
        )
        src_ptrs.append(int(src.data_ptr()) + s_start)
        dst_ptrs.append(int(dst.data_ptr()) + d_start)
        sizes.append(nbytes)

    src_d = torch.tensor(src_ptrs, dtype=torch.int64, device=device)
    dst_d = torch.tensor(dst_ptrs, dtype=torch.int64, device=device)
    sz_d = torch.tensor(sizes, dtype=torch.int64, device=device)
    kernel[(eplb_comm._CCO_P2P_NUM_PROGRAMS,)](
        src_d,
        dst_d,
        sz_d,
        len(cases),
        BLOCK_ELEMS=eplb_comm._CCO_P2P_BLOCK_ELEMS,
    )
    torch.cuda.synchronize(device)

    for idx, (dst, (d_start, d_end, exp)) in enumerate(zip(dst_bufs, expected_slices)):
        assert torch.equal(dst[d_start:d_end], exp), f"case {idx} payload mismatch"
        assert torch.all(
            dst[:d_start] == canary
        ), f"case {idx} leading canary clobbered"
        assert torch.all(dst[d_end:] == canary), f"case {idx} trailing canary clobbered"

    # --- Part 2: MoriCcoSymmMemEplbCommunicator GPU execute() via Triton P2P ---
    world_size = 2
    group = _FakeCpuGroup(world_size)
    rank_tls = threading.local()
    _install_fake_dist(monkeypatch, rank_tls)

    w_template = [
        torch.zeros((2, 16), dtype=torch.float32, device=device),
        torch.zeros((2, 7), dtype=torch.uint8, device=device),
    ]
    _, layer_bytes = eplb_comm._compute_layer_slab_layout(w_template)
    total_bytes = 2 * layer_bytes
    per_rank_size = eplb_comm._round_up(total_bytes, 4096)
    flat_slab = torch.zeros(
        (world_size * per_rank_size,), dtype=torch.uint8, device=device
    )
    flat_base = int(flat_slab.data_ptr())
    barrier = threading.Barrier(world_size)

    def _make_gpu_lsa_comm(rank: int):
        class _Comm:
            lsa_size = world_size

            def alloc_mem(self, nbytes: int):
                assert nbytes >= total_bytes
                return SimpleNamespace(
                    ptr=flat_base + rank * per_rank_size,
                    size=total_bytes,
                )

            def register_window(self, ptr: int, size: int):
                barrier.wait()
                return object()

            def create_dev_comm(self):
                return SimpleNamespace(
                    flat_base=flat_base,
                    per_rank_size=per_rank_size,
                    lsa_rank=rank,
                    lsa_size=world_size,
                    close=lambda: None,
                )

            def barrier(self):
                barrier.wait()

        return _Comm()

    def _gpu_rank(rank: int) -> None:
        rank_tls.rank = rank
        torch.cuda.set_device(device)
        peer = 1 - rank
        w0 = [
            torch.full(
                (2, 16), float(rank * 10 + 1), dtype=torch.float32, device=device
            ),
            torch.full((2, 7), rank * 10 + 3, dtype=torch.uint8, device=device),
        ]
        w1_t = (
            torch.arange(32, dtype=torch.float32, device=device)
            .add(rank * 100)
            .reshape(16, 2)
            .transpose(0, 1)
        )
        assert not w1_t.is_contiguous()
        w1 = [
            w1_t,
            torch.full((2, 7), rank * 10 + 9, dtype=torch.uint8, device=device),
        ]

        comm = eplb_comm.MoriCcoSymmMemEplbCommunicator(
            groups=eplb_comm.EplbGroups(main=group, runtime=group),
            rank=rank,
            world_size=world_size,
            template_layer=w_template,
            expert_weights_of_layer={0: w_template},
            num_buffers=2,
            cco_comm=_make_gpu_lsa_comm(rank),
        )
        try:
            assert comm._p2p_kernel is not None
            slots = comm.owned_expert_buffers

            comm.set_buffer_slot(0)
            comm.set_transfer_context(
                num_logical_experts=4, recv_rows_by_rank=[{2: 0}, {0: 0}]
            )
            comm.add_send([w0[0][0], w0[1][0]], peer, rank * 2, 0)
            comm.execute()

            comm.set_buffer_slot(1)
            comm.set_transfer_context(
                num_logical_experts=4, recv_rows_by_rank=[{2: 1}, {0: 1}]
            )
            comm.add_send([w1[0][1], w1[1][1]], peer, rank * 2, 1)
            comm.execute()

            exp0_f = torch.full(
                (16,), float(peer * 10 + 1), dtype=torch.float32, device=device
            )
            exp0_u = torch.full((7,), peer * 10 + 3, dtype=torch.uint8, device=device)
            exp1_f = (
                torch.arange(32, dtype=torch.float32, device=device)
                .add(peer * 100)
                .reshape(16, 2)
                .transpose(0, 1)[1]
                .contiguous()
            )
            exp1_u = torch.full((7,), peer * 10 + 9, dtype=torch.uint8, device=device)
            assert torch.equal(slots[0][0][0], exp0_f)
            assert torch.equal(slots[0][1][0], exp0_u)
            assert torch.equal(slots[1][0][1], exp1_f)
            assert torch.equal(slots[1][1][1], exp1_u)
        finally:
            comm.close()

    _run_ranks(
        world_size, _gpu_rank, timeout=15.0, timeout_msg="GPU CCO P2P test deadlocked!"
    )
