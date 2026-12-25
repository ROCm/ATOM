# Miles on MI355X: the port and the runs behind the Miles comparison

This directory holds what ran on the Miles side of
[the Miles comparison report](../report/miles-mi355x.zh.md) (DeepSeek-V4.1-Flash full-parameter GRPO on
2 x 8 MI355X), and the scripts and extracted data that regenerate the report's numbers
([REPRODUCE.md](REPRODUCE.md)). AtomRL's side is the `dsv41-flash-fullparam-2node` example (F1) and, for the
convergence comparison, `dsv41-flash-fullparam-milesd22-2node`, both in [../examples.yaml](../examples.yaml).

```
patches/        diffs against the pinned upstream sources; BASELINE.sha256 = the unpatched files
driver/         miles_cmd.py (train.py arguments per level), run_node.sh (one node), engram_lock.py,
                miles_evidence.py (step-time events), reward_f1.py (AtomRL's DAPO scorer for Miles)
tools/          prepare_tree.sh (patched tree + dependencies), convert_miles_bf16.py (checkpoint),
                make_f1_prompts.py (AtomRL's prompts in AtomRL's order, as a Miles prompt file)
repro/          scripts, data and expected outputs for every number of the report this kit covers
```

## Sources

| Component | Source | Pinned at |
|---|---|---|
| Miles | source tree of the public image `radixark/miles:deepseek-v41` (manifest `sha256:1131f90a4c2a6f8fcee7304e9b07c338ef53546f5f1ac6b1cb6b26e4ef8c6e51`, created 2026-09-10) | image label `dsv41.miles-commit=dd96382ca` |
| SGLang | same image | image label `dsv41.sglang-commit=4e7e72c50` |
| Megatron-LM | `radixark/Megatron-LM` | `8c1e05747eb612b382df2632783df5c83a853646` |
| mbridge | `ISEEKYAN/mbridge` | `89eb10887887bc74853f89a4de258c0702932a1c` |
| torch_memory_saver | `fzyzcjy/torch_memory_saver` | `f05a8754daf68238d54e4cf31cb3ba866684bbaf` |
| Miles docs (recipe, convergence example) | `radixark/miles` | `df0e677f6dd51fa551d48d37860812ece904cd8f` |

The Miles and SGLang commits named by the image labels are not reachable on GitHub; the image is the source of
truth, and `patches/BASELINE.sha256` lists the SHA-256 of every file the patches touch, so a different tree is
refused by `tools/prepare_tree.sh`.

## Patches

| Patch | Applies to | What it does |
|---|---|---|
| `miles/0001-mi355x-port-and-step-events.patch` | Miles root | HIP port of the DeepSeek-V4 TileLang kernels (`exp2f` extern in the sparse-MLA backward, one pipeline stage in the indexer forward); training-side quantization points aligned with AtomRL's BF16 path (`deepseek_v41.py`, `ops/indexer.py`); a check that every sample carries its rollout routes (routing replay); at actor start, a wait of up to 60 s for the colocated engine to release GPU memory; a page-cache drop of the checkpoint after load (active only for the measured runs' checkpoint mount path); and the step-time events (`_audit.event(...)` calls into `driver/miles_evidence.py`, read and write timers in the NVMe optimizer; every measured run had them) |
| `miles/0002-fp32-main-in-host-memory.patch` | Miles root | keeps the FP32 master weights of the streamed optimizer in host memory (moments stay on NVMe); levels 2 and up, and the first port runs |
| `sglang/0001-mi355x-port-and-step-events.patch` | SGLang root | HIP radix attention backend: the ratio-1 / ratio-2 compressed-attention and indexer path DeepSeek-V4.1 needs on HIP; BF16 (unquantized) attention projections take the generic path instead of the gfx950 FP8 kernels; Engram host tables addressed through `hipHostGetDevicePointer`; routed experts returned with log-probs for routing replay; weight-update fixes (bounded in-flight copies, CPU BF16 tensors cloned, CUDA-graph memory kept across updates); step-time events in the scheduler, sampler and weight updater |
| `megatron/0001-tp1-grad-buffer-release-before-alloc.patch` | Megatron-LM root | allocates the DDP gradient buffer after the parameter buffer is mapped, under the memory-saver context, and frees the cache first for buffers over 1e9 elements (TP1 / EP8 shards do not fit otherwise) |
| `mbridge/0001-read-weights-onto-own-device.patch` | mbridge root | reads checkpoint shards directly onto the actor's own GPU instead of GPU 0 (half of the platform fix, all levels but `prefix`) |
| `torch_memory_saver/0001-hip-reacquire-address-on-pause.patch` | torch_memory_saver root | HIP: frees and re-reserves the virtual address range on pause, as the CUDA path does |

The events in the patches record timestamps and counters (driver step boundaries, per-step sample tokens and
rewards, weight-sync buckets, NVMe read / write time); `driver/miles_evidence.py` writes them to
`$PAIR_EVIDENCE_DIR`, one JSON line each. It also holds checks that run a bounded number of times in the engine and
ran in every measured run: activation maxima on the first prefill of weight versions 0 and 1, sampled parameter
hashes around the first four weight updates, and the first three sampling-probability checks. One function there is
functional rather than a record: `clear_padding` zeroes the reserved first page of the KV pools after the engine
resumes, because the HIP sparse-attention kernel redirects negative indices to slot 0.

## Levels

`driver/miles_cmd.py LEVEL` prints the environment and the `train.py` arguments of each configuration; the argv it
prints is identical to the recorded command line of the measured runs of every level but `prefix` (that run recorded
only its changes to the base plan, and they match).

| Level | Configuration | Measured runs | Report |
|---|---|---|---|
| `prefix` | first port: `GPU_MAX_HW_QUEUES=4` everywhere, weights staged through GPU 0 | 1 run, 3 steps | 1485 s |
| `hwqfix` | `prefix` + training actors `GPU_MAX_HW_QUEUES=2` + mbridge patch | 10 runs, 3 steps | ~399 s |
| `L1` | `hwqfix` with Miles' engine concurrency (128), radix cache on, stock NVMe optimizer (no `0002`) | 2 runs, 3 steps | 370.1 s |
| `L2` | `L1` + `0002` (FP32 master weights in host memory) | 2 runs, 3 steps | ~353 s |
| `L3` | `L2` + round-robin routing, 64 running requests, 4 GiB weight-sync buckets, `engram_lock.py` | 2 runs, 3 steps | 294.1 s |
| `L4` | `L3` for 24 steps | 2 runs, 24 steps | 291.9 s |
| `D22` | `L4` on Miles' convergence example: `dapo-math-17k.jsonl`, `--rollout-shuffle` (seed 42), `--rm-type math`, 81 steps | 1 run | section 3 |

All levels use TP1 / PP2 / EP8, 3072-token packing, memory fraction 0.556, 16 prompts x 8 samples, 2048-token
replies, temperature 0.8, AtomRL's prompts in AtomRL's order (`L1`-`L4`) and AtomRL's DAPO scorer
(`driver/reward_f1.py`). Weight sync uses Miles' default weight iterator (EP gather, then broadcast) at every
level, from the first port run to `D22`: 17.66 TB of logical bytes per sync (`repro/timing/ladder.py`).

## Environment

Base image `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261209b` (ROCm 7.2.4, PyTorch 2.10, TileLang 0.1.10), the
same as AtomRL's examples. On each node, from pristine copies of the five sources above:

```bash
MILES_SRC=... SGLANG_SRC=... MEGATRON_SRC=... MBRIDGE_SRC=... TMS_SRC=... \
  bash tools/prepare_tree.sh L4 /data/miles-tree-L4      # one tree per level (patch set differs for prefix and L1)
```

It checks the baseline hashes, applies the patches for the level, pip-installs the pinned Python packages into
`<tree>/deps`, applies Miles' own `tile_kernels` ROCm patch, and builds `torch_memory_saver` and SGLang's AOT
kernels (`sgl_kernel`) for gfx950.

Container (one per node; the RDMA provider library of the host's NICs has to be visible inside, e.g. bind-mounted
under `/usr/lib/x86_64-linux-gnu/libibverbs` with its `/etc/libibverbs.d/*.driver`):

```bash
docker run -d --network host --shm-size=300g --ulimit memlock=-1:-1 \
  --device=/dev/kfd --device=/dev/dri --device=/dev/infiniband --group-add video \
  -v /data:/data rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261209b sleep infinity
```

## Data

- Checkpoint: `python3 tools/convert_miles_bf16.py <DeepSeek-V4.1-Flash-bf16experts> <out>` (the input is the
  checkpoint AtomRL's full-parameter example trains from, `../tools/convert_bf16_experts.py`). The measured runs used
  44 shards, 47,008 tensors, index SHA-256
  `52b18c9f2e87db8562c51906cfcaae6d524473ee630a39f4eeb9558c887368d8`.
- `L1`-`L4` prompts: `python3 tools/make_f1_prompts.py <prepare>/data/dsv41rl/dapo17k_train.parquet <model> 24
  prompts24.jsonl --miles <miles tree>` (3 steps for `L1`-`L3`, 24 for `L4`; the 24-step file of the measured runs
  had SHA-256 `d5d3117486bc1ae6f3437bb851c240a12b70bc08314567735ac6f7f8bf83f76b`). It checks every step's prompt
  tokens against AtomRL's log.
- `D22`: `dapo-math-17k.jsonl` from the Hugging Face dataset `zhuzilin/dapo-math-17k` at revision
  `2e65612930298bde4c5d58fd97b3f23a483aaff9` (SHA-256
  `cc9c39c2aa19177abe9464741e121cf4cac90fd25484ef3cdf86535101e3a5b6`). AtomRL's side of D22 reads the same problems
  in the same order through `../tools/prepare_miles_d22.py`.

## Running

On both nodes, inside the container, with the same paths on both:

```bash
export LEVEL=L4 TREE=/data/miles-tree-L4 MODEL_DIR=/data/dsv41-miles-bf16 PROMPT_DATA=/data/prompts24.jsonl \
  OFFLOAD_DIR=/nvme/miles-offload OUT_DIR=/data/out/L4-a HEAD_IP=<head ip> NET_IF=<tcp if> IB_HCAS=<rdma devs>
NODE_RANK=0 NODE_IP=<head ip>   bash driver/run_node.sh     # head: Ray head, Engram lock, train.py
NODE_RANK=1 NODE_IP=<other ip>  bash driver/run_node.sh     # worker
```

`OFFLOAD_DIR` is node-local NVMe (about 2.2 TB free for `L1`, 1.1 TB from `L2` on). `L3`, `L4` and `D22` lock the
two Engram table shards in the head's page cache (`driver/engram_lock.py`, needs `memlock` unlimited and about
1.5 TB of free host memory left after locking). For `D22` set `LEVEL=D22` and
`PROMPT_DATA=<dir>/dapo-math-17k.jsonl`; AtomRL's two runs are
`bash atomrl/examples/run.sh dsv41-flash-fullparam-milesd22-2node --site <site.yaml> --full`.

## Reading step time

Each run writes `OUT_DIR/events/events-<pid>.jsonl` on both nodes. The Miles driver emits a `ready` event when a
step's weights are published; step k's wall time is `ready(k-1) -> ready(k)` (monotonic clock, one process). Copy
a run's event files to `<run>/receipts/node0/` and `<run>/receipts/node1/`, then

```bash
python3 -I repro/timing/l4_steady.py <run>          # per-step walls, median of steps 4..N, AtomRL on the same steps
python3 -I repro/d22/extract_r3.py <run> <out>      # D22: per-step accuracy and truncation from the rows events
```

Levels 1-3 are the mean of steps 2 and 3 (step 1 carries the warm-up), `L4` the median of steps 4-24. AtomRL's
numbers come from its trainer's step callbacks (wall between adjacent callbacks; `perf/time_per_step` for the
timer).

## Not verified in this kit

`tools/prepare_tree.sh` was checked up to the patch step (baseline hashes and all patches apply, giving files
byte-identical to the measured runs); the dependency install and the two HIP builds were not re-run.
`tools/convert_miles_bf16.py` and `tools/make_f1_prompts.py` are cleaned-up merges of the scripts that made the
measured inputs and were not re-run (each needs the full checkpoint). `../tools/prepare_miles_d22.py`'s order is
checked against the measured runs' order (all 81 steps); its parquet bytes were not compared with the measured
runs' files.
