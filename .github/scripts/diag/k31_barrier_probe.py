# ruff: noqa: UP031
"""[Diag] Count HIP cross-stream waits that let the waiting stream run early.

In the Kimi DSpark hangs, one GPU's side queue passed an AQL barrier-AND
whose dependency signal was still 1, set by a marker its main queue had not
reached yet. This probe repeats that shape without ATOM.

On every GPU, one process runs `layers` fork/join pairs per step:
- main: sleep, then cnt += 1;
- side: waits on main (fork), then seen[cnt] = cnt;
- main: waits on side (join).

Between steps, main sleeps for a long time, like the drafter, so the next
step's first fork waits a long time. A side copy that runs before its cnt += 1
rewrites the previous slot and leaves seen[k] = -1. So a missing slot is a
wait that let the side stream run early.

The probe runs two modes:
- eager: stream waits, i.e. HIP markers plus barrier-AND packets;
- graph: the step is captured once and replayed. HIP runs a multi-stream
  graph on several HW queues with the same packets.

usage: k31_barrier_probe.py <seconds per mode> [layers=16]
"""

import multiprocessing as mp
import sys
import time


def probe(dev, seconds, layers, q):
    import torch

    torch.cuda.set_device(dev)
    main = torch.cuda.Stream()
    side = torch.cuda.Stream()

    # calibrate the sleep kernel: cycles per microsecond
    with torch.cuda.stream(main):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        torch.cuda._sleep(1000)
        a.record()
        torch.cuda._sleep(2_000_000)
        b.record()
    torch.cuda.synchronize()
    cyc_us = 2_000_000 / max(a.elapsed_time(b) * 1000.0, 1.0)
    layer_sleep = int(20 * cyc_us)  # ~20 us of main work before each fork
    step_sleep = int(2000 * cyc_us)  # ~2 ms of main-only work between steps

    for mode in ("eager", "graph"):
        cap = 1 << 22
        seen = torch.full((cap,), -1, dtype=torch.int64, device="cuda")
        cnt = torch.zeros(1, dtype=torch.int64, device="cuda")

        def step(seen=seen, cnt=cnt):
            for _ in range(layers):
                torch.cuda._sleep(layer_sleep)
                cnt.add_(1)
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    seen.scatter_(0, cnt, cnt)
                main.wait_stream(side)

        graph = None
        if mode == "graph":
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(main):
                step()  # warm up outside capture
            torch.cuda.synchronize()
            seen.fill_(-1)
            cnt.zero_()
            torch.cuda.synchronize()
            with torch.cuda.graph(graph, stream=main):
                step()
            torch.cuda.synchronize()
            seen.fill_(-1)
            cnt.zero_()
            torch.cuda.synchronize()

        steps, t0 = 0, time.time()
        max_steps = (cap - 1) // layers - 1
        with torch.cuda.stream(main):
            while time.time() - t0 < seconds and steps < max_steps:
                # enqueue in batches without host sync, so the host runs far ahead
                for _ in range(64):
                    torch.cuda._sleep(step_sleep)
                    if graph is not None:
                        graph.replay()
                    else:
                        step()
                    steps += 1
                if steps % 4096 == 0:
                    torch.cuda.current_stream().synchronize()
        torch.cuda.synchronize()
        total = int(cnt.item())
        s = seen[1 : total + 1]
        idx = torch.arange(1, total + 1, device="cuda")
        missing = (s == -1).nonzero().flatten()
        wrong = int(((s != -1) & (s != idx)).sum().item())
        first = (missing[:8] + 1).tolist()
        q.put(
            "K31-PROBE gpu=%d mode=%s steps=%d forks=%d missing=%d wrong=%d first_missing=%s "
            "layer_us=20 step_us=2000 cyc_per_us=%.0f"
            % (dev, mode, steps, total, missing.numel(), wrong, first, cyc_us)
        )
        del graph


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 240
    layers = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    import torch

    n = torch.cuda.device_count()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=probe, args=(d, seconds, layers, q)) for d in range(n)]
    for p in procs:
        p.start()
    got = 0
    deadline = time.time() + 2 * seconds + 600
    while got < 2 * n and time.time() < deadline:
        try:
            print(q.get(timeout=30), flush=True)
            got += 1
        except Exception:  # noqa: BLE001
            if not any(p.is_alive() for p in procs):
                break
    for p in procs:
        p.join(timeout=10)
        if p.is_alive():
            p.kill()
        print("K31-PROBE proc exit %s" % p.exitcode, flush=True)


if __name__ == "__main__":
    main()
