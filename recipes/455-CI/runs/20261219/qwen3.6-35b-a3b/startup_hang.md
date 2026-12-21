# Qwen3.6-35B-A3B: the known DP4 startup warmup hang, 5 of 13 starts of the 20261219 image (455-CI 2026-12-19)

## Known since 2026-12-05
This is the intermittent hang of `runs/20261205/qwen3.6-35b-a3b/repro.md` ("Three separate problems", 3): DP4 startup hung in warmup on 2026-12-05 (e15-06) and 2026-12-07 (e15-07), every rank waiting in `warmup_model` → `_wait_for_pending_copies` → `Event.synchronize`; three ranks were running `ncclDevKernel_Generic_32` and the fourth had no active dispatch, its main queue stopped at an AMD vendor-specific packet (header `0x1500`) before its NCCL launch. With ROCm/ATOM#3191's DP capture barrier ported, 8 cold starts on e15-07 did not hang, which did not show that it helps; #3191 was closed unmerged (2026-11-11). The BKC reference (§5.8) says to restart the server. What is new on 2026-12-19 is only how often it came.

## Environment
- Image: `rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261219` (ATOM `main@09f0f52cc`, aiter `main@1c7856f86`, FlyDSL 0.6.0); control `gfx1250-atom-ci455-20261216` (ATOM `cb55b491b`, aiter `a99c3807c`, FlyDSL 0.5.5).
- Machines: e15-07 and e15-06 (4 GPUs each), the recipe's Qwen3.6 server: TP4 + DP attention + MTP 3 (`../qwen3.6-35b-a3b/server_cmd.sh`), weights `Qwen3.6-35B-A3B-BF16-MXFP4`. Every start below used this command unchanged; each container started fresh.
- A 1-element torch tensor on GPU 3 (one HIP context, the "holder") was present in every evening start, and in the afternoon starts at 14:16 and 15:36; it was not in the 12:01 CI start.

## Steps
Start the server (`run_model_v9d.sh` = the CI driver plus run labels; `hang_ab4_1219.sh` for the night starts) and wait for `/v1/models`. A start not ready 16 min after it began is captured (py-spy Python and native stacks of every rank, `rocm-smi`, KFD debugfs, server log tail, dmesg) and killed. A normal start is ready in 441–501 s.

## Expected vs actual
Every start of the two images on 2026-12-19 (driver logs, Beijing time):

| Image | Tray | Starts | Hung in warmup | Hung starts |
|---|---|---|---|---|
| 20261219 | e15-07, 12:01–15:36 | 3 | 0 | — |
| 20261219 | e15-07, 17:49–22:24 | 7 | 4 | 17:49, 18:03, 18:45, 22:08 |
| 20261219 | e15-06, 21:56–22:22 | 3 | 1 | 22:06 |
| 20261216 | e15-07, 14:04–18:15 | 4 | 0 | — |

Two more starts (22:33 on each tray) were stopped for the machine hand-over before they finished.

## What a hang looks like
- The server log stops after `[opus gen_instances] ...` (a normal start writes `DP decode warmup 20 reqs x 4 tokens before KV sizing` about 4 min later); all four GPUs at 100% use; no amdgpu, KFD or HWS message in dmesg (`*/dmesg_tail.txt`).
- Every rank is inside `ModelRunner.warmup_model` (`model_runner.py:1793`, the first dummy forward, or just after it), and its host thread waits on an HSA signal (`rocr::core::InterruptSignal::WaitRelaxed` / `BusyWaitSignal::WaitRelaxed`, `*_full/pyspy_native.txt`): GPU work it submitted never completes. Where the ranks stand differs from hang to hang:

| Hung start | Where the four ranks wait |
|---|---|
| e15-07 17:49 | DP1 in `sp_gather_rows` (`ulysses_sp.py:122`, LM head); DP0, DP2, DP3 in `all_reduce` of `DPMetadata.gather_running_tokens` (`drafter.py:981`) |
| e15-07 18:03 | DP0, DP1, DP3 in `EagleProposer._propose` (`eagle_proposer.py:845`, an `index_select`); DP2 in `Event.synchronize` of `tokenIDProcessor._wait_for_pending_copies` (`model_runner.py:476`) |
| e15-07 18:45 | all four in `Event.synchronize` of `_wait_for_pending_copies` (`model_runner.py:476`, warmup line 1835) |
| e15-06 22:06 | DP0, DP1, DP2 in `eagle_proposer.py:845`; DP3 in `Event.synchronize` (warmup line 1798) |
| e15-07 22:08 | all four in `Event.synchronize` of `_wait_for_pending_copies` |

## What we checked
- Not one machine: e15-06 hangs too (1 of 3), at the same point.
- Not a GPU fault the driver saw: dmesg has nothing; KFD process count drops to 0 after the kill and the next start on the same tray can succeed (e15-07 18:30, e15-06 22:22).
- The 20261216 image did not hang in 4 starts on e15-07 with the same holder; that does not clear it: the hang was seen on older images (2026-12-05, 12-07), and the 20261219 image did not hang in its 3 afternoon starts either. These few starts cannot tell whether this image makes it more frequent.
- Should the rate turn out to differ between the images, the candidates: between them ATOM has 35 commits, 4 of them in the files on these stacks: #4430 (DWDP; off by default, `enable_dwdp: False` in the engine kwargs, but it edits `embed_head.py`, `drafter.py`, `forward_context.py`, `model_runner.py`), #4375, #4554, #4590; aiter moved `a99c3807c` → `1c7856f86` and FlyDSL 0.5.5 → 0.6.0.
- On the trays, not committed (too large): the KFD hardware queue dumps `kfd_hqds.txt` / `kfd_mqds.txt` in `runs/20261219/hang_ab4_06_s2_full/` (e15-06) and `hang_ab4_07_s2_full/` (e15-07, hqds only).

## 2026-12-20 follow-up
Located below ATOM and RCCL; details in `startup_hang_20261220.md`. On the stuck GPU one of the 8 XCCs never reads one AQL packet of the main queue (its header is already INVALID when that XCC gets to it); the other XCCs wait at the next barrier packet, so the rank's NCCL launch never starts. It comes only in the first run of a forward shape, one or two packets before an NCCL launch, and ROCr releases and re-acquires the NCCL kernel's scratch around every such launch. On e15-06 with the 20261219 image: 6 of 13 default cold starts hung; with `HSA_NO_SCRATCH_RECLAIM=1`, 0 of 12, decode ITL p50 13.13 → 9.44 ms at c4 (−28.1 %), and GSM8K unchanged (four runs). The 455-CI recipe sets it for the Qwen3.6 server from 2026-12-21.

## Next steps (2026-12-19), outcome on 2026-12-20
1. Decode the saved KFD queue dumps: done. Both (e15-06 22:06, e15-07 22:08) show one queue whose XCCs disagree on packets fetched, the same signature as the 2026-12-20 captures.
2. Starts without the GPU 3 holder: done. Five starts hung without it; the holder is not needed.
3. Starts with `HSA_ENABLE_SDMA=0`: dropped. The stuck queue is the compute queue; the other queues hold only copies waiting on the main stream's event.
4. Mixed images: not needed while the cause sits below ATOM and aiter.

Files: `startup_hang/` (stacks per hung start, two full captures, the night logs, `hang_ab4_1219.sh`); `startup_hang/20261220/` (the 2026-12-20 captures, logs and tools).
