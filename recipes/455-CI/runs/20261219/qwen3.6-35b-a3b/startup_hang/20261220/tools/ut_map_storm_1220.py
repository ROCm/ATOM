"""Standalone reproducer attempt (no ATOM, no NCCL) for the gfx1250 multi-XCC AQL stall behind the Qwen3.6 DP4
warmup hang (455-CI 2026-12-20).

Evidence it is built from (e15-06, KFD tracepoints + per-XCC HQD dumps): the stall (one XCC of the main queue never
reads one packet; that slot's header is already INVALID; the other XCCs wait at the next barrier packet) came only in
the first warmup forward, which is also the only forward that maps new GPU memory (kfd_map_memory_to_gpu: about 50
maps in its last 40 s; 0 in forwards 2-20 of a 20-forward warmup, none of which stalled). In the hung start the
stuck rank's last map came right before the stall. Hypothesis: mapping memory (page-table update, TLB flush on every
XCC) while the queue streams kernels makes one XCC fall behind and miss a packet.

One process per GPU. The main thread streams kernels on the default stream (every AQL packet has the barrier bit):
a large elementwise op, a GEMM, a top-k, a small elementwise op. With --storm, a second thread keeps mapping new
device memory (hipMalloc of --chunk-mb chunks via libamdhip64, freed in batches every --batch chunks after a device
synchronize, so the frees do not stall the stream mid-burst). Every --sync-every iterations an event is polled with a
--hang-s timeout; on timeout the process prints HANG and stays alive (the host reads the queue state) until killed.
usage: ut_map_storm_1220.py --gpu N [--storm] --minutes M"""
import argparse, ctypes, os, threading, time
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, required=True)
ap.add_argument("--storm", action="store_true")
ap.add_argument("--minutes", type=float, default=20)
ap.add_argument("--chunk-mb", type=int, default=64)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--sync-every", type=int, default=50)
ap.add_argument("--hang-s", type=float, default=60)
a = ap.parse_args()
torch.cuda.set_device(a.gpu)
log = lambda *s: print(time.strftime("%H:%M:%S"), f"[ut gpu{a.gpu} {'storm' if a.storm else 'control'}]", *s, flush=True)

hip = ctypes.CDLL("libamdhip64.so")
maps = [0]
stop = threading.Event()


def storm():
    hip.hipSetDevice(a.gpu)
    ptrs = []
    while not stop.is_set():
        p = ctypes.c_void_p()
        if hip.hipMalloc(ctypes.byref(p), ctypes.c_size_t(a.chunk_mb << 20)) == 0:
            ptrs.append(p); maps[0] += 1
        if len(ptrs) >= a.batch:
            hip.hipDeviceSynchronize()
            for q in ptrs:
                hip.hipFree(q)
            ptrs = []
        time.sleep(0.001)
    for q in ptrs:
        hip.hipFree(q)


x = torch.randn(16384, 2048, device="cuda", dtype=torch.bfloat16)
w = torch.randn(256, 2048, device="cuda", dtype=torch.bfloat16)
s = torch.zeros(1, device="cuda")
if a.storm:
    threading.Thread(target=storm, daemon=True).start()
log(f"start pid {os.getpid()} torch {torch.__version__}")
it, t_end = 0, time.time() + a.minutes * 60
while time.time() < t_end:
    y = x * 1.0001                                   # large elementwise
    logits = torch.mm(y, w.t())                      # router-like GEMM (16384 x 256 x 2048)
    torch.topk(torch.softmax(logits.float(), -1), 8, dim=-1)
    s.add_(1)                                        # small elementwise
    it += 1
    if it % a.sync_every == 0:
        ev = torch.cuda.Event(); ev.record(); t0 = time.time()
        while not ev.query():
            if time.time() - t0 > a.hang_s:
                log(f"HANG iteration {it} not done after {a.hang_s:.0f}s (memory maps so far {maps[0]})")
                while True:
                    time.sleep(3600)
            time.sleep(0.0005)
        if it % (a.sync_every * 200) == 0:
            log(f"progress iterations {it} memory maps {maps[0]}")
stop.set()
torch.cuda.synchronize()
log(f"DONE iterations {it} memory maps {maps[0]}")
