# Kimi K3 DSpark draft distillation on MI350X (bf16 and MXFP4)

Trains the [Kimi-K3 DSpark](https://huggingface.co/Inferact/Kimi-K3-DSpark)
speculative-decoding draft from scratch against a frozen Kimi K3 teacher
served by ATOM, either in bf16 or with the draft's layer GEMMs in MXFP4. The
result is a draft directory that ATOM serves with `--method dspark`; the
MXFP4 recipe's export keeps those GEMMs in MXFP4 (see
[MXFP4](#mxfp4)).

- **Topology:** five nodes of 8× MI350X. Four each run one ATOM teacher at
  TP=8; the fifth runs the draft trainer on 8 ranks. With N nodes the launcher
  starts N−1 teachers.
- **Data flow:** the training data already holds Kimi K3's answers, so the
  teachers only prefill each sequence and capture hidden states from layers
  2, 23, 47, 71 and 89. The tensors reach the draft node over Mooncake TCP;
  Ray carries only tokens, masks and keys.
- **Run:** 3 epochs, 57,849 steps, global batch 128, 32,768-token window.

```
teacher 0, TP=8 ─┐
teacher 1, TP=8 ─┼─ Mooncake TCP ──> draft node, ranks 0..7
teacher 2, TP=8 ─┤                   (each rank fetches 16 of 128 sequences)
teacher 3, TP=8 ─┘
```

> **Status.** This recipe was developed on five MI350X nodes and then ported
> to AtomRL. In this tree it has been tested on CPU only: unit tests cover the
> configs, the launch overrides, the preflight checks and both exports, the
> MXFP4 one with a stand-in quantizer. The image has not been built from this
> tree, and the launch, export and benchmark scripts have not been run from it
> on GPUs. The recipe is not registered in `examples.yaml`.

## Requirements

- Five nodes with eight MI350X GPUs each, held for the whole run, with no
  other GPU process on any of them. Kimi K3 at TP=8 takes about 217.6 GiB per
  GPU. NUMA auto-balancing off (`/proc/sys/kernel/numa_balancing` is 0).
- Docker on every node, with access to `/dev/kfd` and `/dev/dri`.
- Node-local storage (`DATA_ROOT`) on every node for Kimi K3 (1.56 TB), and on
  the draft node for the token cache.
- Storage mounted at the same path on every node (`SHARED_ROOT`) for this
  checkout, the training data, checkpoints, logs and the files the nodes use
  to find each other. Containers mount only `DATA_ROOT`, `SHARED_ROOT` and
  `/dev/shm`, so every input has to be under one of them.
- Access to the gated
  [training data](https://huggingface.co/datasets/ZhuoBohang-AMD/Kimi-K3-Draft-mxfp4-training-data).

## 1. Get the code

Clone ATOM onto the shared storage and work from this directory:

```bash
git clone https://github.com/ROCm/ATOM.git
cd ATOM/atomrl/examples/SDDD/Kimi_K3_SDDD_MI350_ATOM
```

Every command below runs from here, in one shell.

## 2. Configure

```bash
export K3_NODES='node1 node2 node3 node4 node5'   # first is the Ray head, last is the draft node
export ONNODE_ENV=/path/to/onnode.sh
export DATA_ROOT=/path/to/local_nvme              # node-local
export SHARED_ROOT=/path/to/shared/atomrl         # same path on every node
export MODEL="$DATA_ROOT/models/Kimi-K3"
export DATASET_PATH="$SHARED_ROOT/datasets/kimi-k3-draft-data/data/train.jsonl"
export TOKEN_CACHE_DIR="$DATA_ROOT/cache/atomrl"
export EVAL_FIXED_PATH="$SHARED_ROOT/eval/kimi_k3_dspark_fixed_128.pt"
export TRAIN_IMAGE=kimi_k3_dspark_atom:latest
EX=examples/SDDD/Kimi_K3_SDDD_MI350_ATOM          # this directory inside the image
```

Leave `CKPT_DIR` unset to use the recipe-specific defaults. If you override
it, give each precision a separate directory: a resumed run loads the
highest-step checkpoint in the directory, whichever recipe wrote it.

`ONNODE_ENV` is a shell file that defines `onnode <node> <command>`: run the
command with bash on that node and return its exit status. The launcher starts
each node's process with `setsid nohup ... &`, so that process has to keep
running after `onnode` returns. `ssh` does this:

```bash
onnode() { ssh -o BatchMode=yes "$1" "$2"; }
```

Set `K3_DRAFT_NODE` to put the draft on a node other than the last one.

## 3. Build and distribute the image

```bash
bash docker/build.sh
mkdir -p "$SHARED_ROOT/images"
docker save "$TRAIN_IMAGE" -o "$SHARED_ROOT/images/kimi_k3_dspark_atom.tar"
source "$ONNODE_ENV"
for n in $K3_NODES; do onnode "$n" "docker load -i $SHARED_ROOT/images/kimi_k3_dspark_atom.tar"; done
docker run --rm "$TRAIN_IMAGE" python3 $EX/selfcheck/preflight.py
```

The build needs no GPU. `docker/Dockerfile` puts this checkout's ATOM and
AtomRL on top of `rocm/atom-dev:latest`. That tag moves; for a run that has to
be repeatable, build on a base you have validated:
`BASE_IMAGE=rocm/atom-dev@sha256:<digest> bash docker/build.sh`.

Build once and load the same archive everywhere. Images are node-local, and
two builds of the same Dockerfile can differ; the launcher compares the image
IDs of all nodes and stops when they differ.

`selfcheck/preflight.py` takes seconds. It checks that the ATOM interfaces the
teacher builds on are the ones it expects, that the configs keep every
teacher prefill in one scheduler step, and that the MXFP4 configs select
weights the export and ATOM can serve. The image build runs it too.

## 4. Download the model and data

Kimi K3 goes onto every node's local storage; the recipe was developed with
revision `a590ce090cb049c93a33dfe8c208ec652aa20503`. With `huggingface_hub`
installed (`pip install -U huggingface_hub`, then `hf auth login`):

```bash
# on every node
hf download moonshotai/Kimi-K3 \
  --revision a590ce090cb049c93a33dfe8c208ec652aa20503 --local-dir "$MODEL"

# once, to shared storage
hf download ZhuoBohang-AMD/Kimi-K3-Draft-mxfp4-training-data --repo-type dataset \
  --local-dir "$SHARED_ROOT/datasets/kimi-k3-draft-data"
```

Other data works in the same format: JSONL with one `conversations` list of
`role`/`content` turns per row. The column has to be called `conversations`;
preprocessing stops with an error when no row has it. Only the final
assistant turn is supervised, so it should be Kimi K3's own answer.

## 5. Build the token cache and the eval slice

Only the draft node reads the token cache, so build it there. Neither step
needs a GPU. On the draft node:

```bash
docker run --rm -v "$DATA_ROOT:$DATA_ROOT" -v "$SHARED_ROOT:$SHARED_ROOT" \
  -e HF_DATASETS_CACHE="$DATA_ROOT/cache/hf_datasets" "$TRAIN_IMAGE" \
  python3 $EX/selfcheck/preprocess_dataset.py \
    --dataset "$DATASET_PATH" --tokenizer "$MODEL" \
    --max-length 32768 --cache-dir "$TOKEN_CACHE_DIR"

docker run --rm -v "$DATA_ROOT:$DATA_ROOT" -v "$SHARED_ROOT:$SHARED_ROOT" \
  -e HF_DATASETS_CACHE="$DATA_ROOT/cache/hf_datasets" "$TRAIN_IMAGE" \
  python3 $EX/selfcheck/build_eval_slice.py \
    --dataset "$DATASET_PATH" --tokenizer "$MODEL" \
    --max-length 32768 --num-samples 128 \
    --cache-dir "$TOKEN_CACHE_DIR" --out "$EVAL_FIXED_PATH"
```

`selfcheck/preprocess_dataset.py` runs the trainer's own preprocessing, so the
training run finds a warm cache. Its arguments, the dataset path included, are
part of the cache key; pass the same values the config uses or the run builds
a second cache. `num_training_steps: 57849` in
`configs/train_from_scratch.yaml` assumes 2,468,457 surviving rows, the count
recorded for the released data when it was prepared. Compare it with the
count this prints. If it differs, or with other data, pass the step count
it prints at launch: `EXTRA_OVERRIDES="num_training_steps=<N>"`.

The trainer holds out the last 128 rows of the shuffled data for eval and
never trains on them. Those rows change with the dataset, so their metrics are
not comparable between runs on different data.
`selfcheck/build_eval_slice.py` writes the same 128 rows to `EVAL_FIXED_PATH`;
the config evaluates that file as well, under the prefix `eval_fixed/`. Keep
the file to compare later runs on other data against this one.

## 6. Train

Start with the five-step smoke test. It uses the same window and teacher
settings as the real run, so it meets the same memory limits and warms the
same token cache:

```bash
CONFIG_NAME=smoke_test.yaml RUN_TAG=smoke bash scripts/launch_multinode.sh
```

Then the real run:

```bash
bash scripts/launch_multinode.sh
```

The MXFP4 recipe starts the same way, with its own configs. Leave `CKPT_DIR`
unset to use the MXFP4 checkpoint directory (see [MXFP4](#mxfp4)):

```bash
CONFIG_NAME=smoke_test_mxfp4.yaml RUN_TAG=smoke bash scripts/launch_multinode.sh
CONFIG_NAME=train_from_scratch_mxfp4.yaml bash scripts/launch_multinode.sh
```

`scripts/launch_multinode.sh` starts one copy of `run_multinode_rank.sh` on
every node, prints the run ID and the log directory, and returns once all Ray
nodes have joined. Training keeps running on the nodes. Loading the teachers
takes up to about 20 minutes before the first step.

The configs are read from the image, not from this checkout. To change a
setting for one launch, pass `EXTRA_OVERRIDES`, space-separated `key=value`
pairs; an edit to a YAML file takes effect only after the image is rebuilt and
loaded on every node.

**Monitor.** Logs are in `$SHARED_ROOT/logs/kimi_k3_dspark_atom_<RUN_ID>/`,
or `kimi_k3_dspark_mxfp4_atom_<RUN_ID>/` for the MXFP4 recipe:
`node-00-<draft-host>.log` has the step, loss and eval lines, and
`rank-<r>-<node>.out` has each node's startup. Each teacher's engine log stays
on its host in `/dev/shm/atomrl_teacher_hidden/`. Eval runs every 1,500 steps.
`simulated_acc_len` in the step lines is the expected number of accepted draft
tokens per block that the step's per-position accuracies (`step_<k>_acc`)
imply; add 1 to compare it with the benchmark's tok/fwd.
After the first steps, check in the draft log that

- `Using composable replicate for gradient sync` appears once per rank,
- `timing/fetch_wait_s` is near zero: the draft is waiting on the teachers,
  not on the transfer,
- `timing/teacher_s` is similar from step to step. Most of it is the wait
  for the next step's batch, which comes from the replica after the one in
  `teacher/replica` (replicas take the steps in turn).

**Stop.** Remove the run's container on every node. Rank 0 then records the
exit and the other nodes follow:

```bash
source "$ONNODE_ENV"
RUN_ID=<run ID printed by the launcher>
for n in $K3_NODES; do onnode "$n" "docker rm -f kimi-k3-dspark-$RUN_ID"; done
```

**Resume.** Relaunch with the same `CKPT_DIR` and the overrides of the first
launch, plus `checkpointing.resume=true`. The trainer loads the highest-step
`checkpoint_*.pt` and restores the draft, the optimizer state and the
learning-rate schedule. Keep `num_training_steps` unchanged.

```bash
EXTRA_OVERRIDES="checkpointing.resume=true" bash scripts/launch_multinode.sh
```

**Checkpoints.** One is written to `CKPT_DIR` every 500 steps and one after the
last step, `checkpoint_57849.pt`; the last 10 are kept. With
`eval.interval_on_completed_steps: true` the eval suites run after steps
`eval.interval`, 2 × `eval.interval` and so on; when the last step is not one
of these, as with 57849 steps and `interval: 1500`, they run once more after
it. Set it to false to evaluate after steps 1, `eval.interval` + 1, and so on
instead.

## 7. Export the draft

Convert a checkpoint to the directory ATOM serves. This runs on CPU and reads
the token embedding from `$MODEL`, so run it on a node that has the model:

```bash
docker run --rm -v "$DATA_ROOT:$DATA_ROOT" -v "$SHARED_ROOT:$SHARED_ROOT" "$TRAIN_IMAGE" \
  python3 $EX/scripts/export_dspark_hf.py \
    --ckpt "${CKPT_DIR:-$SHARED_ROOT/checkpoints/kimi_k3_dspark_atom}/checkpoint_57849.pt" --base-model "$MODEL" \
    --output "$SHARED_ROOT/drafts/dspark-bf16"
```

`scripts/export_dspark_hf.py` renames the trainer's tensors to the names ATOM
reads, refuses to write a draft that lacks one of them or carries one ATOM
does not read, and compares the `config.json` it writes with
`configs/train_from_scratch.yaml`. If the run used different draft settings,
pass its YAML with `--train-config`. For a draft trained with the MXFP4
recipe, use `scripts/export_mxfp4.py` instead (see [MXFP4](#mxfp4)).

## 8. Benchmark acceptance length

Bring your own question sets. Each set is `$BENCH_DIR_ROOT/data/<name>.jsonl`,
one object per line with an `id` and a `turns` list; only the first turn is
sent, as a single user message:

```json
{"id": "gsm8k-0", "turns": ["Janet's ducks lay 16 eggs per day. ..."]}
```

Run on one node once its GPUs are free; it needs `$MODEL` and all eight GPUs:

```bash
DRAFT="$SHARED_ROOT/drafts/dspark-bf16" LABEL=bf16 SETS="gsm8k math500" \
  BENCH_DIR_ROOT="$SHARED_ROOT/bench" TARGET_MODEL="$MODEL" \
  bash scripts/run_benchmark.sh
```

`scripts/run_benchmark.sh` serves Kimi K3 with the draft through
`scripts/benchmark_dspark.sh`, sends every prompt with greedy decoding through
`benchmark/run_client.py`, and restarts the server and resumes when a request
stops answering. Results land in
`$BENCH_DIR_ROOT/results/bench_<LABEL>-<set>.json`, with the server log beside
them, and a summary line per set gives tok/fwd: 1 + accepted draft tokens per
target forward step, the scale of the acceptance length on the reference
draft's model card. The defaults are a 16,384-token window, a 10,240-token
batched-token budget and a 12,288-token output cap; raise `MAX_MODEL_LEN` and
`MAX_NUM_BATCHED_TOKENS` together for longer prompts.

`benchmark/summarize_runs.py` collects one label's results into a table, one
row per set, and their mean tok/fwd:

```bash
python3 benchmark/summarize_runs.py --results "$SHARED_ROOT/bench/results" --label bf16
```

## MXFP4

`configs/train_from_scratch_mxfp4.yaml` and `configs/smoke_test_mxfp4.yaml`
are the bf16 configs with the draft's layer GEMMs run in MXFP4 during
training. Only `quantization.training` and the checkpoint directory differ,
so they read the same token cache and eval slice and take the same steps 5
and 6 above. The weights, the gradients and the optimizer state stay in bf16
and fp32; only the GEMMs run in MXFP4.

`mxfp4_quant_weight_selection` lists the weights, by their name in the
training model. In each layer these are `gate_proj`, `up_proj`, `down_proj`,
`q_b_proj`, `kv_b_proj` and `o_proj`; `fc`, `q_a_proj`,
`kv_a_proj_with_mqa`, the Markov head and the confidence head stay bf16. ATOM
loads `q_a_proj` with `kv_a_proj_with_mqa`, and `gate_proj` with `up_proj`,
into one fused GEMM each, so both halves of a pair have to be quantized
alike; it quantizes neither `fc` (served as `context_proj`) nor the heads.
The export refuses a selection that breaks either rule, and
`selfcheck/preflight.py` reports one without a GPU.

The launch scripts default to
`kimi_k3_dspark_mxfp4_atom` directories for configs whose name ends in
`_mxfp4` and keep the Triton cache under the node-local `DATA_ROOT/cache/triton`.
A GEMM that cannot run in MXFP4 runs in bf16 instead, and the draft
log gets one warning starting `MXFP4 BF16 fallback:` per direction, layer
shape and reason; the run continues, slower.

**Export.** `scripts/export_mxfp4.py` needs a GPU. It first writes the bf16
export to `--bf16-output`, a draft ATOM can also serve, then quantizes the
selected weights into `--output`: packed E2M1 bytes with one E8M0 scale per
32 values, ATOM's `per_1x32` A4W4 layout. Its `config.json` carries a quark
quantization config whose exclude list, the modules ATOM keeps in bf16, comes
from the training selection; `mxfp4_manifest.json` lists every quantized
weight. The output directory is written in full or not at all.

```bash
docker run --rm --device /dev/kfd --device /dev/dri \
  --group-add video --group-add render --security-opt seccomp=unconfined \
  -v "$DATA_ROOT:$DATA_ROOT" -v "$SHARED_ROOT:$SHARED_ROOT" "$TRAIN_IMAGE" \
  python3 $EX/scripts/export_mxfp4.py \
    --ckpt "${CKPT_DIR:-$SHARED_ROOT/checkpoints/kimi_k3_dspark_mxfp4_atom}/checkpoint_57849.pt" --base-model "$MODEL" \
    --train-config $EX/configs/train_from_scratch_mxfp4.yaml \
    --bf16-output "$DATA_ROOT/drafts/dspark-mxfp4-bf16" \
    --output "$SHARED_ROOT/drafts/dspark-mxfp4"
```

Existing output directories are kept unless `--force` is given.

**Benchmark.** As in step 8, with the MXFP4 draft:

```bash
DRAFT="$SHARED_ROOT/drafts/dspark-mxfp4" LABEL=mxfp4 SETS="gsm8k math500" \
  BENCH_DIR_ROOT="$SHARED_ROOT/bench" TARGET_MODEL="$MODEL" \
  bash scripts/run_benchmark.sh
python3 benchmark/summarize_runs.py --results "$SHARED_ROOT/bench/results" --label mxfp4
```

## Silent failure modes

Each of these gives a run that starts and logs normally and ends with a worse
draft, or none. What guards against it is listed with each.

- **Truncated teacher features.** ATOM writes a request's hidden states once
  per scheduler step, under one key. With chunked prefill or prefix caching on
  (both are ATOM defaults), or with `max_num_batched_tokens` below
  `max_model_len`, only part of each sequence is stored and the draft trains
  on it. The teacher refuses to start with such settings, and
  `selfcheck/preflight.py` reports them without loading the model.
- **Mistyped teacher settings.** ATOM drops engine arguments it does not know,
  so a misspelt key under `teacher.atom` does nothing. The teacher refuses
  unknown keys. To see what the engine received, find the
  `Creating AsyncLLMEngine:` line in a teacher's engine log; it should show
  `'kv_cache_dtype': 'fp8'`.
- **A teacher that differs from serving.** `kv_cache_dtype` and
  `index_cache_dtype` are `fp8`, as in ATOM serving, and the aux layers are
  the five the reference draft uses. Change either and the draft learns from
  hidden states it will not be given when served.
- **Taps without the shared experts.** A K3 layer returns its routed and
  shared expert outputs unsummed, for the next layer to fold in, so ATOM's
  stock capture hook, which adds a layer's first two outputs, drops the shared
  experts. `AtomRLModelRunner` captures through the layer's
  `aux_hidden_state`, the value the served draft reads, and
  `tests/unit/test_atom_runner_ext.py` checks it.
- **An export ATOM half-loads.** ATOM ignores tensors whose names it does not
  know, so a draft exported under the trainer's names loads without error and
  accepts no tokens. A `rope_interleave` key in `config.json` makes ATOM
  apply the half-split rotation, which the draft was not trained with.
  `scripts/export_dspark_hf.py` checks both; do not hand-edit its output.
- **A last checkpoint that is not the end of training.** See *Checkpoints*
  above.
- **A teacher that slows down before it hangs.** An engine can keep answering
  while one replica takes many times longer per batch than the others. The
  run continues at the pace of the slowest replica. Watch `timing/teacher_s`:
  a slow replica raises it on the step before each step whose
  `teacher/replica` names it. If one replica drifts away, stop and resume.
- **A server that is up but not serving.** The benchmark server's `/health`
  answers from a different process than the engine, so it can report healthy
  while the engine is stuck. `scripts/run_benchmark.sh` goes by request
  timeouts instead, and refuses to start when the port is already served by
  another process, whose draft it would otherwise measure.
- **The YAML's Mooncake segment size.** `mooncake.global_segment_size` in the
  config does not take effect: the launcher passes
  `MOONCAKE_GLOBAL_SEGMENT_SIZE` from `run_multinode_rank.sh` as an override.
  Change the 256 GB values there.
- **`TORCHDYNAMO_DISABLE=1` on the draft node.** The draft's attention is
  fast only when `torch.compile` can compile it. With compilation switched
  off (`TORCH_COMPILE_DISABLE=1` does the same) each draft rank falls back
  to dense masked attention and logs one warning; the run continues, far
  slower and with far more memory per step. `docker/Dockerfile` does not
  set either variable, and `selfcheck/preflight.py` fails when the image's
  environment does; AtomRL's general-purpose images set the first.
- **Leftover engine processes.** After a stop, confirm that no GPU process
  remains on any node before the next start; a leftover engine holds the
  memory the next teacher needs.

## Settings to keep

- **Batch 128, lr `5e-5`, max grad norm 1.0, cosine decay to `min_lr: 2e-6`**
  belong together. `min_lr` is not 0, so the last steps still train.
- **`max_num_seqs: 24`.** At 32, some batches hung a teacher's collective
  communication at the same step on every attempt. A resumed run replays the
  same batches, so a restart alone does not get past such a step.
- **`gpu_memory_utilization: 0.80`.** At 0.90 a teacher ran out of memory on
  the largest batches: staging the hidden states needs about 3.5 GiB more
  after the prefill.
- **Mooncake runs over TCP**, with one 256 GB segment per teacher. Set
  `MOONCAKE_PROTOCOL=rdma` and `MOONCAKE_DEVICE_NAME` only where one process
  can register enough RDMA memory for a whole batch (about 24 GiB).
- **NCCL fabric settings are not set by the scripts.** Export
  `NCCL_SOCKET_IFNAME`, `NCCL_IB_HCA`, `NCCL_IB_GID_INDEX` or
  `NCCL_DMABUF_ENABLE` before `scripts/launch_multinode.sh` when your fabric
  needs them; it hands them to every node, and they are passed into the
  containers when set. The same holds for the `MOONCAKE_*` variables above.
- **`stream_prefetch_batches: 8`** queues two batches per teacher with four
  teachers, so every teacher stays busy while the draft trains.
- **`balance_disagg_rows: true`** gives each draft rank rows of about equal
  total length; the loss of each micro-batch is still normalized over the
  same rows on all ranks.
- **The MXFP4 weight selection** is the same in both MXFP4 configs. Change it
  in both, and run `selfcheck/preflight.py` before training on it.

## Layout

```
scripts/launch_multinode.sh       training entry: run ID, one rank per node
run_multinode_rank.sh             per-node container and Ray startup
ray_multinode_launcher.py         Ray driver on rank 0: teacher actors and the draft's torchrun
configs/train_from_scratch.yaml   the 57,849-step run
configs/smoke_test.yaml           the same settings for five steps
configs/train_from_scratch_mxfp4.yaml, configs/smoke_test_mxfp4.yaml
                                  the same two with the layer GEMMs in MXFP4
docker/Dockerfile, docker/build.sh
selfcheck/preflight.py            ATOM interface and config checks, no GPU
selfcheck/preprocess_dataset.py   token cache and step count
selfcheck/build_eval_slice.py     fixed eval slice
scripts/export_dspark_hf.py       training checkpoint to ATOM draft directory
scripts/export_mxfp4.py           MXFP4-trained checkpoint to ATOM MXFP4 draft directory
scripts/run_benchmark.sh          benchmark driver with restart and resume
scripts/benchmark_dspark.sh       one server, one draft
benchmark/run_client.py           acceptance-length client
benchmark/summarize_runs.py       per-set table and mean tok/fwd for one label
```

## References

- [Inferact/Kimi-K3-DSpark](https://huggingface.co/Inferact/Kimi-K3-DSpark): the reference draft and its config
- [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3): the teacher
- [DSpark paper (arXiv:2607.05147)](https://arxiv.org/abs/2607.05147)
- [ZhuoBohang-AMD/Kimi-K3-Draft-mxfp4-training-data](https://huggingface.co/datasets/ZhuoBohang-AMD/Kimi-K3-Draft-mxfp4-training-data): training data
