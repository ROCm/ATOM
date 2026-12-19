# ruff: noqa: UP031
"""[Diag] k31_barrier_probe.py, with aiter's custom all-reduce traffic as in Kimi DSpark.

The plain probe saw no early-released stream wait on the do pool in 25M
forks. The noCAR arm has not hung in 11 runs, so the custom all-reduce looks
necessary.

Here 8 ranks run one TP8 group with the custom all-reduce on, and replay two
CUDA graphs per step without any host sync, as the server does:
- "drafter" graph: 3 x (sleep 30us, 2stage all-reduce of 112 x 7168 bf16).
- "target" graph: a 2stage all-reduce, then `layers` x
    (main: sleep 20us, 2stage all-reduce of 128 x 7168, cnt += 1;
     fork: side waits on main, side seen[cnt] = cnt [, side all-reduce];
     join: main waits on side).

One phase per run (argv side_ar):
- side_ar=0: the side only records, so an early release counts as a missing
  seen slot.
- side_ar=1: the side also runs a 2stage all-reduce on the same group, as the
  shared expert does. An early release then desynchronises the counters, and
  the phase stalls. A stall is reported after `stall` seconds without progress.

usage: k31_barrier_probe_car.py <seconds> <side_ar 0|1> [layers=16] [stall=120] [sync_every=0]

sync_every=N: the host waits for the GPU every N steps, as the server does each
step (sampling), so every queue drains and the next graph's packets are written
while its command processor sits idle at the write index. v1/v2 ran 64 batches
ahead and never let a queue go idle; neither caught an early release.
"""

import multiprocessing as mp
import os
import sys
import time

WORLD = 8
HIDDEN = 7168


def rank_main(rank, seconds, layers, stall, side_ar, port, q, sync_every=0):
    sys.path.insert(0, os.getcwd())
    import torch

    torch.cuda.set_device(rank)
    from aiter.dist.communication_op import tensor_model_parallel_all_reduce as ar
    from aiter.dist.parallel_state import graph_capture

    from atom.distributed.pp_comm import init_pp_aware_dist_env

    init_pp_aware_dist_env(
        tensor_model_parallel_size=WORLD,
        pipeline_model_parallel_size=1,
        global_rank=rank,
        world_size=WORLD,
        distributed_init_method="tcp://127.0.0.1:%d" % port,
        backend="nccl",
        local_rank=rank,
    )
    side = torch.cuda.Stream()

    # sleep calibration: cycles per microsecond
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda._sleep(1000)
    a.record()
    torch.cuda._sleep(2_000_000)
    b.record()
    torch.cuda.synchronize()
    cyc = 2_000_000 / max(a.elapsed_time(b) * 1000.0, 1.0)

    def us(x):
        return int(x * cyc)

    cap = 1 << 22
    xd = torch.randn(112, HIDDEN, dtype=torch.bfloat16, device="cuda")
    xt = torch.randn(128, HIDDEN, dtype=torch.bfloat16, device="cuda")
    xs = torch.randn(128, HIDDEN, dtype=torch.bfloat16, device="cuda")

    if True:  # one phase per process: re-capturing the custom AR is not supported
        seen = torch.full((cap,), -1, dtype=torch.int64, device="cuda")
        cnt = torch.zeros(1, dtype=torch.int64, device="cuda")
        sink = torch.zeros(1, dtype=torch.float32, device="cuda")

        def drafter():
            for _ in range(3):
                torch.cuda._sleep(us(30))
                y = ar(xd)
                sink.add_(y[0, :1].float())

        def target(seen=seen, cnt=cnt, sink=sink, side_ar=side_ar):
            y = ar(xt)
            sink.add_(y[0, :1].float())
            main = torch.cuda.current_stream()
            for _ in range(layers):
                torch.cuda._sleep(us(20))
                y = ar(xt)
                sink.add_(y[0, :1].float())
                cnt.add_(1)
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    seen.scatter_(0, cnt, cnt)
                    if side_ar:
                        z = ar(xs)
                        sink.add_(z[0, :1].float())
                main.wait_stream(side)

        gd, gt = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with graph_capture() as ctx:
            drafter()
            target()  # warm up on the capture stream
            torch.cuda.synchronize()
            with torch.cuda.graph(gd, stream=ctx.stream):
                drafter()
            with torch.cuda.graph(gt, stream=ctx.stream):
                target()
        torch.cuda.synchronize()
        seen.fill_(-1)
        cnt.zero_()
        torch.cuda.synchronize()
        torch.distributed.barrier()

        steps, t0, last = 0, time.time(), time.time()
        # whole batches of 32 must stay inside `seen` (an overrun faults the GPU)
        max_steps = (cap - 1) // layers - 64
        stalled = False
        evs = []
        while time.time() - t0 < seconds and steps < max_steps:
            for _ in range(32):
                gd.replay()
                gt.replay()
                steps += 1
                if sync_every and steps % sync_every == 0:
                    torch.cuda.synchronize()
                    last = time.time()
            e = torch.cuda.Event()
            e.record()
            evs.append(e)
            # keep the host ~64 batches ahead, and notice a stall
            while len(evs) > 64:
                if evs[0].query():
                    evs.pop(0)
                    last = time.time()
                elif time.time() - last > stall:
                    stalled = True
                    break
                else:
                    time.sleep(0.001)
            if stalled:
                break
        if stalled:
            q.put(
                "K31-PROBE-CAR rank=%d side_ar=%d sync=%d STALL steps_enqueued=%d after %.0fs"
                % (rank, side_ar, sync_every, steps, time.time() - t0)
            )
            os._exit(3)  # the GPU is wedged; nothing more to learn in-process
        torch.cuda.synchronize()
        total = int(cnt.item())
        s = seen[1 : total + 1]
        idx = torch.arange(1, total + 1, device="cuda")
        missing = (s == -1).nonzero().flatten()
        wrong = int(((s != -1) & (s != idx)).sum().item())
        q.put(
            "K31-PROBE-CAR rank=%d side_ar=%d sync=%d steps=%d forks=%d missing=%d wrong=%d first_missing=%s"
            % (
                rank,
                side_ar,
                sync_every,
                steps,
                total,
                missing.numel(),
                wrong,
                (missing[:8] + 1).tolist(),
            )
        )
        del gd, gt
        torch.distributed.barrier()


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 240
    side_ar = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    layers = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    stall = float(sys.argv[4]) if len(sys.argv) > 4 else 120
    sync_every = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = 29000 + os.getpid() % 1000
    procs = [
        ctx.Process(
            target=rank_main,
            args=(r, seconds, layers, stall, side_ar, port, q, sync_every),
        )
        for r in range(WORLD)
    ]
    for p in procs:
        p.start()
    deadline = time.time() + seconds + stall + 900
    got = 0
    while got < WORLD and time.time() < deadline:
        try:
            line = q.get(timeout=30)
            print(line, flush=True)
            got += 1
            if "STALL" in line:
                deadline = min(deadline, time.time() + stall + 60)
        except Exception:  # noqa: BLE001
            if not any(p.is_alive() for p in procs):
                break
    for p in procs:
        p.join(timeout=10)
        if p.is_alive():
            p.kill()
        print("K31-PROBE-CAR proc exit %s" % p.exitcode, flush=True)


if __name__ == "__main__":
    main()
