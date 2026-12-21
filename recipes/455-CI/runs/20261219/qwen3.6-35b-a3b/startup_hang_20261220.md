# Qwen3.6-35B-A3B DP4 startup hang: one XCC misses an AQL packet; ROCr's per-NCCL scratch reclaim is involved (455-CI follow-up, 2026-12-20/21)

Status: cause located below ATOM; `HSA_NO_SCRATCH_RECLAIM=1` set for the 455-CI Qwen3.6 server (2026-12-21). Hand-over to ROCr / CP firmware pending.

## Verdict
The intermittent DP4 startup hang (known since 2026-12-05) is below ATOM and RCCL. On the stuck rank's GPU, one of the 8 XCCs never reads one AQL packet of the main queue: when that XCC gets to the slot, its header is already INVALID. The other XCCs wait forever at the next barrier packet, the rank's NCCL kernel never launches, and the other three ranks spin in NCCL. It happens only in the first run of a forward shape, one or two packets before an NCCL launch. On gfx1250, ROCr releases the NCCL kernel's scratch after a launch and acquires it again for the next one (a queue stop, a host allocation and a resume each time). With `HSA_NO_SCRATCH_RECLAIM=1` those round trips stop: no start hung in 12 (default: 6 of 13; Fisher one-sided p ≈ 0.01), decode ITL fell by 28 %, and GSM8K is unchanged.

The table compares the two configurations on e15-06 (image 20261219, the 455-CI Qwen3.6 server command unchanged, 8K/1K bench, seeded prompts); measured. Throughput and latency are means over the starts that reached the bench, with the change against the default in parentheses.

| Configuration | Cold starts | Hung | c4 total tok/s | c4 ITL p50 (ms) | c1 total tok/s | c1 ITL p50 (ms) | c1 TPOT mean (ms) |
|---|---|---|---|---|---|---|---|
| Default (recipe env) | 13 | 6 | 4465.7 | 13.13 | 2416.1 | 12.93 | 3.59 |
| + `HSA_NO_SCRATCH_RECLAIM=1` | 12 | 0 | 5043.0 (+12.9 %) | 9.44 (−28.1 %) | 3297.1 (+36.5 %) | 9.26 (−28.4 %) | 2.58 (−28.2 %) |

Cold starts count the GSM8K starts too (default 13 = 11 bench starts + 2 GSM8K starts; setting 12 = 10 + 2); the bench columns average the starts that reached the bench (default 5, setting 10). If the setting did nothing, all 6 hangs would fall in the default group with probability C(13,6) / C(25,6) = 1716 / 177100 ≈ 1 % (Fisher's exact test, one-sided). The c4 throughput spreads widely in both groups (setting: 4630.7-5636.4) because the first bench of a fresh server holds compile stalls (`repro.md`); ITL p50 is steady (setting: 9.32-9.57 ms). Cost of the setting: about 2 GB more device memory held a GPU (`non_torch` 19.2-19.8 GB → 20.9-21.8 GB in the server's memory budget), so the KV pool shrinks by 0.65 % (338.1-338.7 GB → 336.1-336.3 GB); warmup takes the same time (221.4-221.6 s vs 221.6-221.7 s).

GSM8K does not move beyond its run-to-run spread. The 2026-12-21 runs are on e15-06 with the same image and command (`startup_hang/20261220/gsm8k_1221.txt`); the 2026-12-19 CI row ran on e15-07 (`accuracy.csv`) and is for reference only:

| Run | Configuration | flexible-extract | strict-match |
|---|---|---|---|
| 2026-12-19 CI (e15-07) | default | 0.8734 | 0.9340 |
| 2026-12-21 03:59 start | default | 0.8688 | 0.9356 |
| 2026-12-21 03:35 start | + `HSA_NO_SCRATCH_RECLAIM=1` | 0.8506 | 0.9333 |
| 2026-12-21 04:10 start | + `HSA_NO_SCRATCH_RECLAIM=1` | 0.8704 | 0.9431 |

On e15-06 the default run (0.8688 flexible, 0.9356 strict) lies inside the range of the two runs with the setting (0.8506-0.8704 flexible, 0.9333-0.9431 strict), which differ by 1.98 points of flexible-extract within 35 min. The four CI sessions before (2026-12-09 to 12-19, default, on several trays) range 0.8590-0.8741 flexible and 0.9340-0.9447 strict.

Next steps:
1. The 455-CI recipe sets `HSA_NO_SCRATCH_RECLAIM=1` for the Qwen3.6 server (this follow-up). Measure the other models with it at the next CI before setting it for them: any model whose NCCL kernels need scratch may pay the same round trip.
2. Hand over to ROCr and the CP / MES firmware owners: a multi-XCC queue loses a packet on one XCC around ROCr's scratch reclaim and re-acquire. The reproducer is the 455-CI Qwen3.6 server cold start with the recipe's earlier env (6 of 13); a hung server can be held for live inspection.
3. No standalone UT reproduces it yet (below).

<details><summary>Starts and data</summary>

Every cold start of 2026-12-20/21 on e15-06 (`startup_hang/20261220/hang_rocgdb_06.txt`; results from each start's `driver.log`). Start 11 ran the warmup-repeat debug patch; its first forward is the one the others run. Starts 8-10, 12-15 and 18-20 were not run: the batches of 8-10 and 18-20 stopped at the hung start they kept (7, 17); the batch of 12-15 was stopped by hand during start 11, in its bench after its 20 warmup forwards, to free the GPUs for the UT.

| Start | Configuration | Result | c4 total tok/s | c4 ITL p50 (ms) | c1 total tok/s | c1 ITL p50 (ms) |
|---|---|---|---|---|---|---|
| 1 | default | ready | 4623.8 | 13.18 | 2413.8 | 12.95 |
| 2 | default | ready | 4425.6 | 13.14 | 2417.4 | 12.91 |
| 3 | default | hung | — | — | — | — |
| 4 | default | ready | 4368.5 | 13.10 | 2419.4 | 12.92 |
| 5 | default | hung | — | — | — | — |
| 6 | default | ready | 4362.5 | 13.14 | 2409.3 | 12.96 |
| 7 | default | hung | — | — | — | — |
| 11 | default + warmup prefill ×20 | ready (stopped in the bench) | — | — | — | — |
| 16 | default | ready | 4548.1 | 13.09 | 2420.7 | 12.91 |
| 17 | default | hung | — | — | — | — |
| 21 | default, ROCr uprobes on | hung | — | — | — | — |
| 22 | `HSA_NO_SCRATCH_RECLAIM=1` | ready | 4893.1 | 9.41 | 3319.0 | 9.21 |
| 23 | same | ready | 4843.9 | 9.57 | 3309.5 | 9.26 |
| 24 | same | ready | 4630.7 | 9.42 | 3311.9 | 9.23 |
| 25 | same | ready | 4819.0 | 9.32 | 3303.1 | 9.24 |
| 26 | same | ready | 5596.0 | 9.45 | 3279.6 | 9.30 |
| 27 | same | ready | 5602.0 | 9.49 | 3278.1 | 9.31 |
| 28 | same | ready | 4878.3 | 9.48 | 3287.1 | 9.28 |
| 29 | same | ready | 5636.4 | 9.36 | 3279.4 | 9.31 |
| 30 | same | ready | 4640.8 | 9.49 | 3296.5 | 9.26 |
| 31 | same | ready | 4889.5 | 9.40 | 3307.0 | 9.22 |
| GSM8K 03:35 | `HSA_NO_SCRATCH_RECLAIM=1` | ready | — | — | — | — |
| GSM8K 03:49 | default | hung | — | — | — | — |
| GSM8K 03:59 | default | ready | — | — | — | — |
| GSM8K 04:10 | `HSA_NO_SCRATCH_RECLAIM=1` | ready | — | — | — | — |

</details>

<details><summary>What a hang looks like: every capture read whole</summary>

One row per hung cold start, measured from KFD debugfs `hqds` (per XCC, packets fetched = `CP_HQD_PQ_RPTR` / 16) and rocgdb reads of the stuck queue's ring (`startup_hang/20261220/captures/`). "Missed slot" is the next slot of the XCC furthest behind; every packet before it is consumed (header INVALID).

| Start | Stuck rank / GPU | Packets fetched per XCC | Missed slot: kernel (workgroups) | Waiting head | Forward, MoE layer |
|---|---|---|---|---|---|
| 3 | DP3 / GPU 3 | XCC 0-6: 2348; XCC 7: 2346 | 2346: router GEMM (384) | 2347 topkGatingSoftmax | first prefill (ring not read whole) |
| 5 | DP2 / GPU 2 | XCC 0,2,3: 2384; 4-7: 2383; XCC 1: 2382 | 2382: router GEMM (384) | 2383 topkGatingSoftmax | first prefill, 30th |
| 7 | DP2 / GPU 2 | XCC 0,2,3: 2408; 4-7: 2407; XCC 1: 2406 | 2406: router GEMM (384) | 2407 topkGatingSoftmax | first prefill, 21st |
| 17 | DP1 / GPU 1 | XCC 6: 4222; others: 4223 | 4222: topkGatingSoftmax (5) | 4223 NCCL | first DP decode warmup (80 tokens a rank), 38th |
| 21 | DP1 / GPU 1 | XCC 2,7: 2381; 1,5: 2382; 0,3,4,6: 2383 | 2381: router GEMM (384) | 2382 topkGatingSoftmax | first prefill, 30th |
| 2026-12-19 22:06 (GPU 3 holder on) | GPU 3 | XCC 3: 1892; others: 1893 | (ring not read) | | |
| 2026-12-19 22:08, e15-07 (holder on) | GPU 2 | 3619 / 3620 / 3621 | (ring not read) | | |

- In every capture exactly one of the tray's 128 compute queues has XCCs that disagree, and the positions do not move between snapshots taken minutes apart.
- The three other ranks each run 60 waves of `ncclDevKernel_Generic_32` waiting for the stuck rank (rocgdb `info threads`); the stuck rank runs no wave, its Python stack is in `Event.synchronize`.
- The packet after the waiting head is the rank's NCCL launch (header 0x1500: barrier, system-scope acquire and release, completion signal).
- The packets of the stuck layer are identical, apart from kernarg and signal addresses, to those of the 20 or more layers before it that passed.
- The router GEMM is `_gemm_a16w16_gfx1250_bandwidth_bound_kernel_BLOCK_M_128_BLOCK_N_128_BLOCK_K_64` on (16384, 272, 2048): 128 × 3 = 384 workgroups. On gfx1250 these AMD vendor-format-3 packets carry the workgroup count in dword 3 (checked on the NCCL packet: 256 there, rocgdb grid 65536 = 256 × 256).

</details>

<details><summary>Scratch round trips (uprobes on ROCr)</summary>

Only the NCCL kernel requests scratch: packet dword 6 is 3600 B a lane, 0 on every other kernel in the rings. Linux uprobes on ROCr's scratch handlers (`AqlQueue::HandleInsufficientScratch`, `GpuAgent::AcquireQueueMainScratch` / `ReleaseQueueMainScratch` and the alternate-scratch pair, static symbols of the image's `libhsa-runtime64.so.1`) record every call without changing anything.

- **Server, default (start 21).** From load to the stall each rank did 88-89 rounds of "the queue reports too little scratch → acquire → release". In the last rounds all four ranks released at the same moment; about 1 ms later three of them requested scratch for the next NCCL launch; the fourth, the rank whose queue is stuck, never did (`captures/s21_scratch_last_events.txt`; its thread maps to `ATOM::DP1TP0`, the owner of the stuck ring).
- **Server, `HSA_NO_SCRATCH_RECLAIM=1` (starts 22-31).** About 6 requests a start, at load, then none.
- **UT A/B** (ATOM's own norm → router GEMM → top-k → DP all_gatherv, 80 tokens a rank, 2 min each): default 3881 round trips a second a process and 3900 iterations a second; with the setting no round trips and 5075 iterations a second (+30.1 %). One round trip therefore costs about 1/3900 − 1/5075 ≈ 59 µs (derived).

The timing alone does not prove cause: the release follows the previous NCCL launch, while the missed packet sits one or two packets before the next one, about 1 ms later. The A/B is the evidence that the reclaim path is involved.

</details>

<details><summary>What was ruled out</summary>

| Candidate | How checked | Verdict |
|---|---|---|
| The GPU 3 holder | Starts 3, 5, 7, 17, 21 hung without it | Not needed |
| One machine or one GPU | Stuck GPUs 1, 2, 3 on e15-06; GPU 2 on e15-07 | Not specific |
| KFD process eviction / restore | amdkfd tracepoints over starts 6, 7 (hung) and 11 | 0 events |
| First launch (JIT) of the missed kernel | Ring history: the router GEMM first ran at slot 1423, the stall at 2382 (start 5) | Not a first launch |
| Packet contents | Raw packets of the stuck layer vs layers that passed | Identical |
| Concurrent work on other queues | Every queue of every rank dumped (start 17) | Only copies waiting on the main stream's event |
| Repeated forwards | Warmup prefill run 20 times (start 11): forward 1 221 s, forwards 2-20 about 2 s together | No stall in 19 more forwards; first runs only |
| `CP_HQD_EOP_EVENTS` = 9 as "nine kernels not retired"; `PROCESSING_MQD` / `QUANTUM_ACTIVE` as "stuck in a queue switch" | Same registers on healthy queues and across snapshots | Misreadings, withdrawn |

</details>

<details><summary>Reproducer attempts (none stalled)</summary>

The ATOM-op UT launches the same kernels with the same grids as the hung rings (rocprofv3 kernel trace: norm 16384 workgroups, router GEMM 384, top-k 1024, NCCL 256). No run stalled (`startup_hang/20261220/ut_06.txt`).

| UT | Condition | Run | Stalls |
|---|---|---|---|
| torch ops + `hipMalloc` storm | ~250k memory maps a GPU vs none | 7 min, about 4.7M iterations a GPU | 0 |
| ATOM-op UT, 16384 tokens, GDN tail, `hipMalloc` storm | host far ahead of the GPU | 15 min, 843k iterations a rank | 0 |
| ATOM-op UT, 80 tokens, random 0-300 µs host gaps | every packet on an idle queue | 10 min, 710k iterations a rank | 0 |
| ATOM-op UT, 80 tokens, default vs `HSA_NO_SCRATCH_RECLAIM=1` | about 3.9k scratch round trips a second vs none | 2 + 2 min | 0 |

The UT does hundreds of thousands of scratch round trips without a stall, so the round trip alone does not trigger it; what else the first run of a forward adds is open.

</details>

<details><summary>Method and tools</summary>

- rocgdb on every DP worker (`info dispatches`, `info queues`, `info threads`, always `detach`), per ATOM's `debug-agent-locate-kernel` skill. Attaching remaps the process's queues, so HQD slot changes around an attach are the debugger's.
- KFD debugfs `hqds`: registers at (reg + 0x1260) × 4 of gc 12.1; per-XCC packets fetched and IQ timer.
- AQL rings read with rocgdb `x/16xw` from slot 0 (consumed slots keep their bodies); kernel objects named with `info symbol`.
- amdkfd tracepoints and ROCr uprobes streamed through `trace_pipe` with wall-clock markers every 30 s.
- Versions: kernel 7.0.0-38-generic, amdgpu 7.1.0.31300009, MEC 0x99c (feature 29), MES 0x80, RLC 0x22, SMC 125.20.0, VBIOS 113-M4500001-000B, image ROCm 10.2.0 (`libhsa-runtime64.so.1.21.0`).
- Scripts and captures: `startup_hang/20261220/` (`tools/README.md`).

</details>
