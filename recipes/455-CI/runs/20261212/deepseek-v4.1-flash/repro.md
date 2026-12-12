# DeepSeek-V4.1-Flash: TP4 server hangs at the first decode steps since ROCm/ATOM#4402 (455-CI 2026-12-12)

## Environment
- Image: `rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261212` (digest `sha256:14c3ce345acccccfad9a3e35f3d84d52381b28c2c4fd4d34c718aab5d2f9f66c`)
- ATOM `main@51ba0aa84`, aiter `main@6bc089a6b`; last good session: 2026-12-09, ATOM `f8b83d080`, aiter `eff012836`
- Machines: e15-06, e15-07, e15-09, 4 x MI455X each; weights `deepseek-ai/DeepSeek-V4.1-Flash` @ `dba1be0a40aa45a94ad051997016db3960a90277`

## Steps
1. Start the test container (455-CI recipe, "DeepSeek-V4.1-Flash", server c4 TP4; command as run: `server_cmd_tp4.sh` here).
2. Run the recipe's GSM8K (InferenceX method, `gsm8k_cmd_tp4.sh`).

## Expected vs actual
- Expected: GSM8K about 0.97 (12-09: 0.9712), then the c4 bench.
- Actual: right after the first prefill batches of GSM8K (~16K tokens each) the server stops making progress: all four TP ranks wait in `Event.synchronize` (`D2HQueue.receive` ← `tokenIDProcessor.recv_spec_status` ← `ModelRunner.forward`), the GPUs stay at 100%, no kernel error in dmesg. Reproduced 7 of 7 runs on three trays. See `error.log`.

## Bisect (each run: this command, GSM8K only)
| Image | Result |
|---|---|
| 20261209 CI image | passes (0.9735), same trays |
| 20261212 image, ATOM at 12-09 (f8b83d080), aiter 12-12 | passes: aiter ruled out |
| 20261212 image, ATOM#4436 / #4354 / #3443 reverted one at a time; `ATOM_MONO_ENABLE=0` | hangs |
| ATOM commits 22 (a8f6f7b1d) and 24 (13dccf28a) of the 44 | pass |
| ATOM commits 28, 32, 33 and 44 (HEAD) | hang |
| 20261212 image with only commit 25, [ROCm/ATOM#4402](https://github.com/ROCm/ATOM/pull/4402) (f74a2976a), reverted | passes: GSM8K 0.9712 (e15-07), 0.9719 (e15-09), 0.9742 + c4 222.19 tok/s/GPU (e15-07) |
| 20261212 image unchanged, `ATOM_ENGRAM_UVA_SIDE_PROGRAMS=0` | passes: GSM8K 0.9727, c4 221.13 tok/s/GPU, 1137/1137 samples (12-05 CI: 221.18) |

#4402 caps the Engram UVA gather that a prefill forks onto a side stream at `ATOM_ENGRAM_UVA_SIDE_PROGRAMS` (default 32) programs a layer; it was measured on MI355X. On gfx1250 TP4 the capped gather and the compute stream end up waiting on each other (an inference from the stacks, not yet confirmed at kernel level). DEP4 (DP attention) does not hang.

## Workaround
`export ATOM_ENGRAM_UVA_SIDE_PROGRAMS=0` in the TP4 server environment (removes the cap, the behaviour before #4402).

## What we checked
- PRs searched (ROCm/ATOM, updated since 12-10): "engram uva", "engram side-stream", "UVA lookup grid", "4402", "engram hang", "V4.1 hang", "dspark hang", "spec_status"; none about this.
