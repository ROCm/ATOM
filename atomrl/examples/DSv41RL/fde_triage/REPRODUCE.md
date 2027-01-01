# Reproducing the runs, step by step

Commands run from the checkout's root unless a step says otherwise, with

```bash
export DATA_ROOT=/data/atomrl                       # models/, megatron_dsv4/, data/ and logs/
export EX=atomrl/examples/DSv41RL/fde_triage
export IMAGE=rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261209b
```

"In the container" means that image with this checkout mounted over its ATOM; add `-v` for other disks a step uses:

```bash
docker run --rm -it --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  -v "$PWD":/opt/atomrl/ATOM -v $DATA_ROOT:$DATA_ROOT -e DATA_ROOT -e RL_ROOT=/opt/atomrl \
  -w /opt/atomrl/ATOM/$EX --entrypoint bash $IMAGE
```

Before the first run: the model at `$DATA_ROOT/models/DeepSeek-V4.1-Flash` ([`README.md`](README.md), "Requirements") and
the patched Megatron-Core, `bash atomrl/examples/DAPO/dsv41/megatron/build_megatron_dsv4.sh $DATA_ROOT/megatron_dsv4`.

## 1. Data

1. **Download and clean.** Write the config, the ticket list and the hold-out list for your own site
   ([`data/README.md`](data/README.md)). Inside AMD they are prepared on our cluster's shared storage; the path is in
   [issue 5788](https://github.amd.com/PFO/codegen-infra/issues/5788) (internal repository, access needed), see
   "How to use it" in [`README.md`](README.md). Then, with your own account:

   ```bash
   export JIRA_USER=<account> JIRA_TOKEN=<token>    # read access is enough
   python3 $EX/data/fetch.py --config config.yaml --out $DATA_ROOT/data/triage/tickets
   python3 $EX/data/build.py --config config.yaml --tickets $DATA_ROOT/data/triage/tickets --out $DATA_ROOT/data/triage
   ```

   The training file is `$DATA_ROOT/data/triage/train.parquet`. Read a sample of it before anyone without access to the
   tickets sees it: masking misses things.

   **Right when** the only failures `fetch.py` reports are `HTTPError 404`, the tickets your account cannot read, and
   `build.py` ends with its counts. With such tickets `fetch.py` exits with 1; `build.py` leaves them out. After an
   interruption or any other failure run `fetch.py` again; it skips what it has. If every ticket fails, check the account
   and the token first.
2. **Without a ticket system**, the same scripts run on made-up tickets, with a stand-in for Jira:

   ```bash
   cd $EX/data
   python3 example/fake_jira.py --port 8089 &
   JIRA_USER=me JIRA_TOKEN=anything python3 fetch.py --config example/config.yaml --out /tmp/tickets
   python3 build.py --config example/config.yaml --tickets /tmp/tickets --out /tmp/out
   kill %1; cd -
   ```

   **Right when** `build.py` keeps 10 of the 14 tickets.
3. **A training file you already have can be used as it is**: put it at `$DATA_ROOT/data/triage/train.parquet` and go on to
   step 2. Tickets change, so a new download does not give the same text again.

Training checks the file against the model's tokenizer before it loads the model, and names the rows it cannot take.
Any other source works too, in the format of [`data/FORMAT.md`](data/FORMAT.md).

The same `build.py` writes `test.parquet` for the tickets marked `test` in the hold-out list: see "The test file" in
[`data/README.md`](data/README.md).

## 2. The checkpoint with BF16 routed experts (full parameters only)

The release stores its routed experts in FP4. The full-parameter run trains them in BF16, and the export needs a
base in BF16, so convert once. One GPU, in the container; the result is 1.33 TB, on local NVMe:

```bash
PYTHONPATH=/opt/atomrl/ATOM:/app/aiter-test python3 ../tools/convert_bf16_experts.py \
  $DATA_ROOT/models/DeepSeek-V4.1-Flash $DATA_ROOT/models/DeepSeek-V4.1-Flash-bf16experts
```

- **Right when** it ends with `done`, and this prints nothing: it reads every shard's header against the file's size.

  ```bash
  python3 eval/export_fullparam.py bundle $DATA_ROOT/models/DeepSeek-V4.1-Flash-bf16experts > /dev/null
  ```

- **After an interruption**, run that check first and delete the shard it names, then convert again with `SKIP_DONE=1`,
  which keeps the shards already written, whole or not.
- Both nodes need the converted checkpoint at the same path.

## 3. Train

**LoRA**, one machine:

```bash
bash atomrl/examples/run.sh prepare dsv41-flash-triage-lora-1node --atom-src "$PWD"     # the made-up samples
bash atomrl/examples/run.sh dsv41-flash-triage-lora-1node --atom-src "$PWD"             # 3 steps on them, saves nothing
bash atomrl/examples/run.sh dsv41-flash-triage-lora-1node --atom-src "$PWD" --full \
  --env TRAIN_FILE=$DATA_ROOT/data/triage/train.parquet
```

**Full parameters**: write a site file after `../site.2node.example.yaml`: the two hosts, the network interface, the RDMA
devices, `data_root`, and `OPTSTATE_DIR`, a directory on local NVMe at the same path on both nodes, also listed under `mounts`. Then:

```bash
bash atomrl/examples/run.sh prepare dsv41-flash-triage-fullparam-2node --site site.yaml --atom-src "$PWD"
bash atomrl/examples/run.sh dsv41-flash-triage-fullparam-2node --site site.yaml --atom-src "$PWD"          # 3 steps
bash atomrl/examples/run.sh dsv41-flash-triage-fullparam-2node --site site.yaml --atom-src "$PWD" --full \
  --env TRAIN_FILE=$DATA_ROOT/data/triage/train.parquet --env TRAIN_SHA256=<its sha256>
```

- `prepare` runs on the head only. Without a shared `data_root`, copy `data/triage/sample.parquet` and `train.parquet` to
  the same path on the worker; each node checks that the training file is there.
- Each node checks itself first (`train/preflight.sh`): data and hash, model, idle GPUs, host memory, disk, NICs. `run.sh`
  prints what failed.
- Another seed or length: `--env SEED=<n>`, `--steps <n>`. Any other setting: `--override key=value`.
- **Right when** the log ends with `label SFT: step 88 saved in ...`. The full-parameter weights are half on each node:
  `rank00.json`-`rank07.json` and `rank08.json`-`rank15.json` with their `.safetensors`, about 515 GiB a node.
- Time: full parameters 60 s a step (median), 96 minutes in all; LoRA 10 s a step (median), 20 minutes in all. The totals
  include loading and saving.

## 4. Export (full parameters only)

Copy the worker's `trained-...` directory to the head node, next to the head's own (here `node0` and `node1`), then in the
container, on CPUs:

```bash
python3 eval/export_fullparam.py check  --base $DATA_ROOT/models/DeepSeek-V4.1-Flash-bf16experts \
  --ranks /nvme/trained/node0 --ranks /nvme/trained/node1
python3 eval/export_fullparam.py export --base $DATA_ROOT/models/DeepSeek-V4.1-Flash-bf16experts \
  --ranks /nvme/trained/node0 --ranks /nvme/trained/node1 --out /nvme/models/triage-fullparam
```

- The container saved the weights as root with mode 0700: copy them with `sudo` or from a container.
- `check` reads headers only and says whether the pieces make a model.
- Files without trained tensors are reflinked or hard-linked from `--base`, so `--out` has to be on the same filesystem;
  otherwise add `--link copy`.
- **Right when** `export` ends with `EXPORT DONE`. The directory holds `EXPORTED` and `SHA256SUMS`; `verify --out <dir>`
  re-hashes it, after a copy for instance. The export took about 6 minutes; it is 1.34 TB.
- A stopped export goes on where it was when the same command runs again.
- The dense layers of the release are FP8; the trained ones are BF16. ATOM alone refuses such a directory, and
  `eval/bf16_dense.py`, which `eval/serve.sh` turns on, loads it.

## 5. Serve

In a container with all GPUs, in this directory, an OpenAI-compatible server:

```bash
MODEL=/nvme/models/triage-fullparam bash eval/serve.sh                                               # full parameters, 8 GPUs
MODEL=$DATA_ROOT/models/DeepSeek-V4.1-Flash ADAPTER=<adapter.safetensors> bash eval/serve.sh          # LoRA, 4 GPUs
```

- **Right when** the log shows `bf16_dense: ... tensors into ... BF16 linears` or `adapter ...: 15720 tensors written`,
  and `curl http://127.0.0.1:30000/v1/models` answers.
- The serving image needs a newer AITER than the training image has (`README.md`, "Troubleshooting", 1).
  `rocm/atom-dev:nightly_202612281448` works. On it the server took about 4 minutes to start with the release, with or
  without an adapter, and about 8 minutes with the exported full-parameter model.

## 6. Evaluate

With your own test tickets, in the same format as the training file:

```bash
python3 $EX/eval/evaluate.py test.parquet --url http://127.0.0.1:30000/v1 --out answers.jsonl
```

- Each ticket is asked 8 times at temperature 1.0. The figure is the accuracy of a single answer: the first team named
  is one of the right ones.
- `--weights` weights a sampled test set back to the real mix, and `--keep` counts a fixed list of tickets.
- An interrupted evaluation asks only what is missing when run again. `--score answers.jsonl` scores without asking.
- To see what training changed, serve the release alone (`MODEL=$DATA_ROOT/models/DeepSeek-V4.1-Flash bash eval/serve.sh`)
  and evaluate it the same way.
- Do not test on tickets that were trained on, or on near copies of them.
