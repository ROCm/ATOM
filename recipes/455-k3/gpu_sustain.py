# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# gpu_sustain.py [seconds]: every visible GPU at once, a compute-bound BF16 GEMM loop at full power for [seconds]
# (default 60), one process per GPU. Prints each GPU's sustained TFLOP/s over the last half of the run, so a GPU that
# clocks low at the power cap shows up next to its peers. Run inside the K3 container on idle GPUs:
#   python3 recipes/455-k3/gpu_sustain.py 60
import multiprocessing as mp
import sys
import time


def work(dev, seconds, q):
    import torch

    torch.cuda.set_device(dev)
    n = 8192
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(n, n, device="cuda", dtype=torch.bfloat16)
    flop = 2 * n**3
    t_end = time.time() + seconds
    half = time.time() + seconds / 2
    done = 0
    t_half = None
    while time.time() < t_end:
        for _ in range(20):
            torch.matmul(a, b, out=c)
        torch.cuda.synchronize()
        now = time.time()
        if now >= half:
            if t_half is None:
                t_half, done = now, 0
            else:
                done += 20
    q.put((dev, done * flop / (time.time() - t_half) / 1e12))


if __name__ == "__main__":
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 60
    import torch

    n_dev = torch.cuda.device_count()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=work, args=(d, seconds, q)) for d in range(n_dev)]
    for p in procs:
        p.start()
    res = dict(q.get() for _ in procs)
    for p in procs:
        p.join()
    import socket

    host = socket.gethostname().split(".")[0][-2:]
    for d in sorted(res):
        print(f"tray {host} gpu {d}: {res[d]:7.1f} TFLOP/s sustained (bf16 8192^3)")
