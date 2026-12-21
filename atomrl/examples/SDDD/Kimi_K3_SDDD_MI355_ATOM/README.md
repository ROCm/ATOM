# Kimi K3 DSpark draft distillation on MI355X (bf16)

Trains the [Kimi-K3 DSpark](https://huggingface.co/Inferact/Kimi-K3-DSpark)
speculative-decoding draft from scratch, in bf16, against a frozen Kimi K3
teacher served by ATOM. The result is a draft directory that ATOM serves with
`--method dspark`.

- **Topology:** N nodes of 8 GPUs, N ≥ 2. One node runs the draft trainer on
  8 ranks; each of the other N − 1 runs one ATOM teacher at TP=8.
- **Data flow:** the training data already holds Kimi K3's answers, so the
  teachers only prefill each sequence and capture hidden states from layers
  2, 23, 47, 71 and 89. The tensors reach the draft node over Mooncake TCP;
  Ray carries only tokens, masks and keys.
- **Run:** 3 epochs, global batch 128, 32,768-token window. The step count
  follows from the data; step 5 prints it.

```
teacher 0,   TP=8 ─┐
teacher 1,   TP=8 ─┤
...                ├─ Mooncake TCP ──> draft node, ranks 0..7
teacher N-2, TP=8 ─┘                   (each rank fetches 16 of 128 sequences)
```

## Layout

```
scripts/launch_multinode.sh       training entry: run ID, one rank per node
run_multinode_rank.sh             per-node container and Ray startup
ray_multinode_launcher.py         Ray driver on rank 0: teacher actors and the draft's torchrun
configs/train_from_scratch.yaml   the full run
configs/smoke_test.yaml           the same settings for five steps
docker/Dockerfile, docker/build.sh
selfcheck/preflight.py            ATOM interface and config checks, no GPU
selfcheck/preprocess_dataset.py   token cache and step count
selfcheck/build_eval_slice.py     fixed eval slice
scripts/export_dspark_hf.py       training checkpoint to ATOM draft directory
scripts/run_benchmark.sh          benchmark driver with restart and resume
scripts/benchmark_dspark.sh       one server, one draft
benchmark/run_client.py           acceptance-length client
```

## Requirements

- N nodes with eight MI355X GPUs each, held for the whole run, with no other
  GPU process on any of them. Kimi K3 at TP=8 takes about 217.6 GiB per GPU.
  NUMA auto-balancing off (`/proc/sys/kernel/numa_balancing` is 0).
- Docker on every node, with access to `/dev/kfd` and `/dev/dri`.
- Node-local storage (`DATA_ROOT`) on every node for Kimi K3 (1.56 TB), and on
  the draft node for the token cache.
- Storage mounted at the same path on every node (`SHARED_ROOT`) for this
  checkout, the training data, checkpoints, logs and the files the nodes use
  to find each other. Containers mount only `DATA_ROOT`, `SHARED_ROOT` and
  `/dev/shm`, so every input has to be under one of them.

## 1. Get the code

Clone ATOM onto the shared storage and work from this directory:

```bash
git clone https://github.com/ROCm/ATOM.git
cd ATOM/atomrl/examples/SDDD/Kimi_K3_SDDD_MI355_ATOM
```

Every command below runs from here. Steps 5, 7 and 8 run on one of the nodes;
set the variables of step 2 in that shell as well.

## 2. Configure

```bash
export K3_NODES='<host 1> <host 2> ... <host N>'  # first is the Ray head, last is the draft node
export ONNODE_ENV=/path/to/onnode.sh
export DATA_ROOT=/path/to/local_nvme              # node-local
export SHARED_ROOT=/path/to/shared/atomrl         # same path on every node
export MODEL="$DATA_ROOT/models/Kimi-K3"
export DATASET_PATH="$SHARED_ROOT/data/train.jsonl"
export TOKEN_CACHE_DIR="$DATA_ROOT/cache/atomrl"
export EVAL_FIXED_PATH="$SHARED_ROOT/eval/kimi_k3_dspark_fixed_128.pt"
export CKPT_DIR="$SHARED_ROOT/checkpoints/kimi_k3_dspark_atom"
export TRAIN_IMAGE=kimi_k3_dspark_atom:latest
EX=examples/SDDD/Kimi_K3_SDDD_MI355_ATOM          # this directory inside the image
```

`ONNODE_ENV` is a shell file that defines `onnode <node> <command>`: run the
command with bash on that node and return its exit status. The launcher starts
each node's process with `setsid nohup ... &`, so that process has to keep
running after `onnode` returns. `ssh` does this:

```bash
onnode() { ssh -o BatchMode=yes "$1" "$2"; }
```

Set `K3_DRAFT_NODE` to put the draft on a node other than the last one.

The scripts set no NCCL fabric variables. Export `NCCL_SOCKET_IFNAME`,
`NCCL_IB_HCA`, `NCCL_IB_GID_INDEX` or `NCCL_DMABUF_ENABLE` before
`scripts/launch_multinode.sh` when your fabric needs them; it hands them to
every node, and they are passed into the containers. The hidden states travel
over Mooncake TCP, with one 256 GB segment per teacher. Set
`MOONCAKE_PROTOCOL=rdma` and `MOONCAKE_DEVICE_NAME` only where one process can
register enough RDMA memory for a whole batch, about 24 GiB. The segment sizes
come from `MOONCAKE_GLOBAL_SEGMENT_SIZE` and, per draft rank,
`ATOMRL_DRAFT_MOONCAKE_SEGMENT_SIZE` (4 GB), not from the YAML.

## 3. Build and distribute the image

```bash
bash docker/build.sh
mkdir -p "$SHARED_ROOT/images"
docker save "$TRAIN_IMAGE" -o "$SHARED_ROOT/images/kimi_k3_dspark_atom.tar"
source "$ONNODE_ENV"
for n in $K3_NODES; do onnode "$n" "docker load -i $SHARED_ROOT/images/kimi_k3_dspark_atom.tar"; done
```

The build needs no GPU. `docker/Dockerfile` puts this checkout's ATOM and
AtomRL on top of `rocm/atom-dev:latest`. That tag moves; for a run that has to
be repeatable, build on a base you have validated:
`BASE_IMAGE=rocm/atom-dev@sha256:<digest> bash docker/build.sh`.

Build once and load the same archive everywhere. Images are node-local, and
two builds of the same Dockerfile can differ; the launcher compares the image
IDs of all nodes and stops when they differ.

The build ends by running `selfcheck/preflight.py` in the new image. It checks
that the ATOM interfaces the teacher builds on are the ones it expects, and
that the configs keep every teacher prefill in one scheduler step.

## 4. Download the model and prepare the data

Kimi K3 goes onto every node's local storage; the recipe was developed with
revision `a590ce090cb049c93a33dfe8c208ec652aa20503`. With `huggingface_hub`
installed (`pip install -U huggingface_hub`, then `hf auth login`), on every
node:

```bash
hf download moonshotai/Kimi-K3 \
  --revision a590ce090cb049c93a33dfe8c208ec652aa20503 --local-dir "$MODEL"
```

The training data is a JSONL file at `DATASET_PATH`, one conversation per row:

```json
{"conversations": [{"role": "user", "content": "..."}, {"role": "assistant", "reasoning_content": "...", "content": "..."}], "source": "chat"}
```

- The column has to be called `conversations`; preprocessing stops with an
  error when no row has it. Other columns, such as `source`, are ignored.
- Every row ends with an assistant turn, and only that turn is supervised, so
  it should be Kimi K3's own answer, with its reasoning in
  `reasoning_content`.
- Earlier assistant turns of a multi-turn row are context. Each carries its
  reasoning inline, as a leading `<think>...</think>` in `content`, or none.
  A system turn, if there is one, comes first.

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
a second cache. It prints how many rows survive and the `num_training_steps`
of three epochs over them. `configs/train_from_scratch.yaml` has no default
step count and reads it from `NUM_STEPS`; set it in the shell that runs step 6,
and the rank script refuses to start the run without it:

```bash
export NUM_STEPS=<num_training_steps printed above>
```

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

It saves one checkpoint after its last step, into `${CKPT_DIR}_smoke`, so it
is safe to repeat while `CKPT_DIR` holds a run's checkpoints. The teachers take
the steps in turn, so with more than five teachers add
`EXTRA_OVERRIDES="num_training_steps=<number of teachers>"` to reach every one.

Then the real run. `scripts/launch_multinode.sh` passes `NUM_STEPS` from step 5
to every node. Two queued batches per teacher keep every teacher busy while
the draft trains; the config's 8 is for four teachers, so set it from
`K3_NODES`:

```bash
TEACHERS=$(( $(wc -w <<<"$K3_NODES") - 1 ))
RUN_OVERRIDES="algorithm.spec_distill.stream_prefetch_batches=$(( 2 * TEACHERS ))"
EXTRA_OVERRIDES="$RUN_OVERRIDES" bash scripts/launch_multinode.sh
```

`scripts/launch_multinode.sh` starts one copy of `run_multinode_rank.sh` on
every node, prints the run ID and the log directory, and returns once all Ray
nodes have joined. Training keeps running on the nodes. Loading the teachers
takes up to about 20 minutes before the first step.

The configs are read from the image, not from this checkout. To change a
setting for one launch, pass `EXTRA_OVERRIDES`, space-separated `key=value`
pairs; an edit to a YAML file takes effect only after the image is rebuilt and
loaded on every node. Where a setting in `configs/train_from_scratch.yaml` was
chosen for a reason, the comment above it gives the reason; read it before
changing the setting.

**Monitor.** Logs are in `$SHARED_ROOT/logs/kimi_k3_dspark_atom_<RUN_ID>/`:
`node-00-<draft-host>.log` has the step, loss and eval lines, and
`rank-<r>-<node>.out` has each node's startup. Each teacher's engine log stays
on its host in `/dev/shm/atomrl_teacher_hidden/`. Eval runs every 1,500 steps.
After the first steps, check in the draft log that

- `Using composable replicate for gradient sync` appears once per rank,
- `timing/fetch_wait_s` is near zero: the draft is waiting on the teachers,
  not on the transfer,
- `timing/teacher_s` is similar from step to step. Most of it is the wait
  for the next step's batch, which comes from the replica after the one in
  `teacher/replica` (replicas take the steps in turn). A replica can slow
  down for a long time before it hangs, and the run then goes at its pace;
  it shows as a rise on the step before each step whose `teacher/replica`
  names it. If one replica drifts away, stop and resume.

**Finish.** After the last step, `rank-0-<node>.out` ends with
`K3 SDDD <T>-teacher + 1-draft job completed`, rank 0 writes its exit code, 0,
to `$SHARED_ROOT/coord/kimi_k3_dspark_atom_<RUN_ID>/exit-code`, and every node
removes its container.

**Stop.** Remove the run's container on every node. Rank 0 then records the
exit and the other nodes follow:

```bash
source "$ONNODE_ENV"
RUN_ID=<run ID printed by the launcher>
for n in $K3_NODES; do onnode "$n" "docker rm -f kimi-k3-dspark-$RUN_ID"; done
```

Before the next start, check that no GPU process is left on any node; a
leftover engine holds the memory the next teacher needs.

**Resume.** Relaunch with the same `CKPT_DIR`, `NUM_STEPS` and overrides as
the first launch, plus `checkpointing.resume=true`. The trainer loads the
highest-step `checkpoint_*.pt` and restores the draft, the optimizer state and
the learning-rate schedule.

```bash
EXTRA_OVERRIDES="$RUN_OVERRIDES checkpointing.resume=true" bash scripts/launch_multinode.sh
```

**Checkpoints.** One is written to `CKPT_DIR` every 500 steps and one after the
last step, `checkpoint_${NUM_STEPS}.pt`; the last 10 are kept. The eval suites
run after steps 1, `eval.interval` + 1, 2 × `eval.interval` + 1 and so on; when
the last step is not one of these, they run once more after it.

## 7. Export the draft

Convert a checkpoint to the directory ATOM serves. This runs on CPU and reads
the token embedding from `$MODEL`, so run it on a node that has the model:

```bash
docker run --rm -v "$DATA_ROOT:$DATA_ROOT" -v "$SHARED_ROOT:$SHARED_ROOT" "$TRAIN_IMAGE" \
  python3 $EX/scripts/export_dspark_hf.py \
    --ckpt "$CKPT_DIR/checkpoint_${NUM_STEPS}.pt" --base-model "$MODEL" \
    --output "$SHARED_ROOT/drafts/dspark-bf16"
```

`scripts/export_dspark_hf.py` renames the trainer's tensors to the names ATOM
reads, refuses to write a draft whose tensor names differ from the reference
draft's, and compares the `config.json` it writes with
`configs/train_from_scratch.yaml`. If the run used different draft settings,
pass its YAML with `--train-config`. Do not hand-edit the output: ATOM only
warns about tensor names it does not know, and `rope_interleave: false` makes
it rotate differently from training, so a draft broken either way is still
served and accepts almost no tokens.

## 8. Benchmark acceptance length

Bring your own question sets. Each set is `$BENCH_DIR_ROOT/data/<name>.jsonl`,
one object per line with an `id` and a `turns` list; only the first turn is
sent, as a single user message:

```json
{"id": "math-0", "turns": ["A bookshop sells 45 books on Monday and twice as many on Tuesday. ..."]}
```

Run on one node once its GPUs are free; it needs `$MODEL` and all eight GPUs:

```bash
DRAFT="$SHARED_ROOT/drafts/dspark-bf16" LABEL=bf16 SETS="gsm8k math500" \
  BENCH_DIR_ROOT="$SHARED_ROOT/bench" TARGET_MODEL="$MODEL" BENCH_IMAGE="$TRAIN_IMAGE" \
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

To compare with the
[reference draft](https://huggingface.co/Inferact/Kimi-K3-DSpark), run the same
sets with it under another `LABEL`:

```bash
hf download Inferact/Kimi-K3-DSpark --local-dir "$SHARED_ROOT/drafts/reference"
DRAFT="$SHARED_ROOT/drafts/reference" LABEL=reference SETS="gsm8k math500" \
  BENCH_DIR_ROOT="$SHARED_ROOT/bench" TARGET_MODEL="$MODEL" BENCH_IMAGE="$TRAIN_IMAGE" \
  bash scripts/run_benchmark.sh
```

## References

- [Inferact/Kimi-K3-DSpark](https://huggingface.co/Inferact/Kimi-K3-DSpark): the reference draft and its config
- [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3): the teacher
- [DSpark paper (arXiv:2607.05147)](https://arxiv.org/abs/2607.05147)
