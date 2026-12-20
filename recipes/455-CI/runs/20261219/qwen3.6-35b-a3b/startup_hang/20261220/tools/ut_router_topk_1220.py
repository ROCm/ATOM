#!/usr/bin/env python3
"""UT for the 455-CI Qwen3.6-35B-A3B router-GEMM queue hang (MI455X gfx1250), 2026-12-20.

Status: written from a reading of ATOM 09f0f52cc; run on e15-06 2026-12-20, no stall (startup_hang_20261220.md).

What it replays: the tail of one Qwen3.5/3.6 MoE decoder layer of the warmup
prefill (ModelRunner.warmup_model, model_runner.py:1793) on one DP-attention
rank (dp 4, TP 1 a rank, 16384 tokens a rank), eager, on the default stream,
through the same ATOM / aiter entry points the server calls:

  --with-pre  core_attn_out.zero_()                  attention_gdn.py:222
  --with-pre  RMSNormGated.forward_native            qwen3_5.py:473  pow mean add rsqrt mul mul silu mul
  --with-pre  out_proj  tgemm.mm 16384x2048x4096     qwen3_5.py:474  opus_gemm_gfx1250_...
  post_attention_layernorm  gemma_rms_norm + residual  qwen3_next.py:886  aiter fused_qk_rmsnorm_group_quant, no quant
  router gate  tgemm.mm 16384x272x2048 bf16          qwen3_next.py:275  _gemm_a16w16_gfx1250_bandwidth_bound 128x128x64
  top-k        rocm_aiter_topk_softmax, 8 of 256     moe.py:6074        topkGatingSoftmax<bf16,16,256,8,32,true,..>
  DP gather    all_gatherv [h, topk_w, topk_ids]     moe.py:6421        ncclDevKernel_Generic

Evidence: ring histories hang_s5 / hang_s7 (2026-12-20; 3 of 7 cold starts hung):
on the stuck rank one of the 8 XCCs never read the router GEMM packet (384 WGs of
128) in the 21st / 30th MoE layer of the first warmup forward, after 20+ layers
ran the same packets; top-k waits at its barrier, the NCCL kernel never starts,
the other ranks spin in NCCL. The measured grids fit these shapes: norm 16384 WGs
= 16384 rows; router 384 = (16384 / 128) x ceil(272 / 128); top-k 1024 = 16384
rows / 16 rows a CTA. Derivations and guesses: README_ut_router_topk.md.

Run (in the image): python -m torch.distributed.run --nproc-per-node 4 ut_router_topk_1220.py --minutes 30
Prints START / PROGRESS / HANG / DONE lines (UTC). After HANG the process sleeps
forever so the host can read its GPU queue state; kill it by hand.
"""

import argparse
import os
import threading
import time

import torch
import torch.distributed as dist

# Qwen3.6-35B-A3B text_config (qwen36_config.json) on one DP-attention rank (TP 1).
HIDDEN = 2048  # hidden_size
NUM_EXPERTS = 256  # num_experts
TOP_K = 8  # num_experts_per_tok
GATE_ROWS = NUM_EXPERTS + 1  # + shared_expert_gate row (qwen3_next.py:213, qwen3_5.py:710)
GATE_ROWS_PADDED = -(-GATE_ROWS // 16) * 16  # output_row_alignment=16 -> 272 (linear.py:1626)
NUM_V_HEADS, V_HEAD_DIM = 32, 128  # linear_num_value_heads, linear_value_head_dim
VALUE_DIM = NUM_V_HEADS * V_HEAD_DIM  # 4096: out_proj K
QKVZ_DIM = 2 * 16 * 128 + 2 * VALUE_DIM  # in_proj_qkvz N = 12288, z its last VALUE_DIM
EPS = 1e-6  # rms_norm_eps


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=10**9)
    p.add_argument("--minutes", type=float, default=0, help="stop after about M minutes; 0: no limit")
    p.add_argument("--sync-every", type=int, default=20, help="record an event every K iterations")
    p.add_argument("--timeout", type=float, default=60, help="seconds an event may take before HANG")
    p.add_argument("--print-every", type=int, default=1000)
    p.add_argument("--tokens", type=int, default=16384, help="rows a rank (warmup: 16384)")
    p.add_argument("--no-nccl", action="store_true", help="skip the DP all_gatherv")
    p.add_argument("--with-pre", action="store_true", help="also run the GDN tail before the norm")
    p.add_argument("--host-gap-us", type=float, default=0,
                   help="sleep a random 0..N us on the host after every op, so the GPU drains the queue and each "
                        "packet lands on an idle queue (the first run of a forward is host-bound, later ones are not)")
    p.add_argument("--storm", action="store_true",
                   help="a side thread keeps mapping new device memory (hipMalloc 64 MiB chunks, freed in batches "
                        "of 64 after a device synchronize): the first warmup forward maps ~85 times, later ones 0")
    args = p.parse_args()

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    gpu = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(gpu)
    dev = torch.device("cuda", gpu)

    # ATOM's own init (model_setup.py:110), laid out as DP attention does: TP 1, DP = world.
    from atom.distributed.pp_comm import init_pp_aware_dist_env

    init_pp_aware_dist_env(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        global_rank=rank,
        world_size=world,
        distributed_init_method="env://",
        local_rank=gpu,
        data_parallel_size=world,
    )
    from aiter.dist.parallel_state import get_dp_group
    from aiter.tuned_gemm import tgemm

    from atom.distributed.comm_utils import gather_rows
    from atom.model_ops.layernorm import RMSNormGated, gemma_rms_norm
    from atom.model_ops.topK import rocm_aiter_topk_softmax

    bf16, m = torch.bfloat16, args.tokens
    gen = torch.Generator(device=dev).manual_seed(1220 + rank)

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, generator=gen, device=dev, dtype=bf16) * scale

    residual = randn(m, HIDDEN)
    attn_out = randn(m, HIDDEN)  # stands in for out_proj's output without --with-pre
    norm_weight = randn(HIDDEN, scale=0.1)  # Gemma RMSNorm applies 1 + w
    gate_weight = torch.nn.functional.pad(  # rows 257..271 zero, as linear.py:1643
        randn(GATE_ROWS, HIDDEN, scale=0.02), (0, 0, 0, GATE_ROWS_PADDED - GATE_ROWS)
    )
    # Context.scheduled_tokens_gpu: batch_info.gpu[1:2], int32 (model_runner.py:359, 3319)
    num_valid_rows = torch.tensor([1, m, 0], dtype=torch.int32, device=dev)[1:2]
    if args.with_pre:
        qkvz = randn(m, QKVZ_DIM)
        z = qkvz[:, -VALUE_DIM:].view(m, NUM_V_HEADS, V_HEAD_DIM)  # strided (qwen3_5.py:459, 462)
        core = torch.empty(m, NUM_V_HEADS, V_HEAD_DIM, dtype=bf16, device=dev)
        gated_norm = RMSNormGated(V_HEAD_DIM, eps=EPS, norm_before_gate=True).to(dev, bf16)
        out_proj_weight = randn(HIDDEN, VALUE_DIM, scale=0.02)
    use_nccl = not args.no_nccl and world > 1
    if use_nccl:
        dp = get_dp_group()
        assert dp.world_size == world, dp.world_size
        sizes = [m] * world  # dp_metadata.get_sizes_across_dp() (moe.py:547)

    import random
    rng = random.Random(1220 + rank)

    def gap():
        if args.host_gap_us > 0:
            end = time.perf_counter() + rng.uniform(0, args.host_gap_us) * 1e-6
            while time.perf_counter() < end:  # busy wait: time.sleep is too coarse below ~100 us
                pass

    def step(gather=True):
        x = attn_out
        if args.with_pre:
            core.zero_()  # attention_gdn.py:222: the warmup has no GDN metadata
            normed, _ = gated_norm.forward_native(core, z)  # layernorm.py:648
            x = tgemm.mm(normed, out_proj_weight, None, otype=bf16)  # linear.py:1794
        h, _ = gemma_rms_norm(x, residual, norm_weight, EPS)  # layernorm.py:1122
        gap()
        logits = tgemm.mm(h, gate_weight, None, otype=bf16)[..., :GATE_ROWS]  # linear.py:1794, 1930
        gap()
        topk_weights, topk_ids = rocm_aiter_topk_softmax(  # moe.py:6074
            logits[:, :NUM_EXPERTS],  # qwen3_next.py:277: a strided view
            TOP_K,
            True,  # renormalize: norm_topk_prob defaults to True (qwen3_next.py:256)
            num_fused_shared_experts=0,
            num_routing_experts=NUM_EXPERTS,
            fused_shared_experts_scoring_func=None,
            num_valid_rows=num_valid_rows,
        )
        gap()
        if use_nccl and gather:  # moe.py:6421 -> 556 -> 517
            gather_rows(
                lambda ts: dp.device_communicator.all_gatherv(ts, dim=0, sizes=sizes),
                (h, topk_weights, topk_ids),
            )

    state = {"beat": time.monotonic(), "enqueued": 0, "hung": False}

    def hang(it, why):
        if not state["hung"]:
            state["hung"] = True
            print(
                f"HANG rank={rank} gpu={gpu} pid={os.getpid()} iter={it} "
                f"enqueued={state['enqueued']} utc={utc()} {why}",
                flush=True,
            )
        while True:  # stay alive: the host reads this process's GPU queues
            time.sleep(3600)

    def wait(it, event):
        start = time.monotonic()
        while not event.query():
            state["beat"] = time.monotonic()
            if state["beat"] - start > args.timeout:
                hang(it, f"event not done after {args.timeout:.0f} s")
            time.sleep(0.0002)
        state["beat"] = time.monotonic()

    def watchdog():  # the main thread stuck outside wait(), e.g. in the CPU collective
        while not state["hung"]:
            time.sleep(5)
            if time.monotonic() - state["beat"] > args.timeout + 30:
                hang(state["enqueued"], "main thread blocked outside the event poll")

    def record():
        event = torch.cuda.Event()
        event.record()
        return event

    def stop_now(expired):
        if not use_nccl:  # the ranks run independently
            return expired
        flag = torch.tensor([int(expired)])
        try:  # gloo: every rank leaves at the same iteration, no GPU packet
            dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=dp.cpu_group)
        except Exception as e:  # a peer stuck on its GPU never joined
            hang(state["enqueued"], f"CPU collective failed: {e!r}")
        return bool(flag.item())

    maps = [0]

    def storm():  # kfd_map_memory_to_gpu on every hipMalloc; the batch free waits for the device
        import ctypes
        hip = ctypes.CDLL("libamdhip64.so")
        hip.hipSetDevice(gpu)
        ptrs = []
        while not state["hung"]:
            ptr = ctypes.c_void_p()
            if hip.hipMalloc(ctypes.byref(ptr), ctypes.c_size_t(64 << 20)) == 0:
                ptrs.append(ptr)
                maps[0] += 1
            if len(ptrs) >= 64:
                hip.hipDeviceSynchronize()
                for ptr in ptrs:
                    hip.hipFree(ptr)
                ptrs = []
            time.sleep(0.001)

    with torch.inference_mode():
        step(gather=False)  # builds / loads every kernel, rank by rank
        wait(0, record())
        if use_nccl:
            dist.barrier(group=dp.cpu_group)
        print(
            f"START rank={rank} gpu={gpu} pid={os.getpid()} world={world} tokens={m} "
            f"gate_mnk={m}x{GATE_ROWS_PADDED}x{HIDDEN} nccl={int(use_nccl)} "
            f"pre={int(args.with_pre)} storm={int(args.storm)} host_gap_us={args.host_gap_us:g} "
            f"sync_every={args.sync_every} utc={utc()}",
            flush=True,
        )
        threading.Thread(target=watchdog, daemon=True).start()
        if args.storm:
            threading.Thread(target=storm, daemon=True).start()
        deadline = time.monotonic() + args.minutes * 60 if args.minutes > 0 else None
        start, done, previous = time.monotonic(), 0, None
        for it in range(1, args.iters + 1):
            step()
            state["enqueued"], state["beat"] = it, time.monotonic()
            if it % args.sync_every == 0:
                event = record()
                if previous is not None:  # poll the group before: the GPU keeps one queued
                    wait(*previous)
                    done = previous[0]
                previous = (it, event)
            if it % args.print_every == 0:
                rate = it / (time.monotonic() - start)
                print(
                    f"PROGRESS rank={rank} iter={it} done={done} it/s={rate:.1f} maps={maps[0]} utc={utc()}",
                    flush=True,
                )
                if deadline is not None and stop_now(time.monotonic() > deadline):
                    break
        wait(state["enqueued"], record())
    print(
        f"DONE rank={rank} iters={state['enqueued']} "
        f"seconds={time.monotonic() - start:.0f} utc={utc()}",
        flush=True,
    )
    if os.environ.get("UT_NORMAL_EXIT") != "1":  # a profiler needs the normal exit to write its output
        os._exit(0)  # skip NCCL / HIP teardown, not under test


if __name__ == "__main__":
    main()
