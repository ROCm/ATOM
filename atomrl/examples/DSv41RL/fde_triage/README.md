# Routing bug tickets with DeepSeek-V4.1-Flash

[Chinese version](README_cn.md)

A new bug ticket has to reach the team that can fix it. This example trains DeepSeek-V4.1-Flash to pick that team from
the ticket's title, its description and a few similar tickets that were already solved. It covers the whole path: tickets
to training file, training, export, serving and evaluation, with a command for every step. You do not need to know AtomRL.

Two ways to train, on the same data:

| | LoRA | Full parameters |
|---|---|---|
| What trains | rank-32 adapters on layers 20-39, routed experts included | the whole language model except the router, the indexers and the Engram tables |
| Hardware | 1 node, 8 x MI355X | 2 nodes, 8 x MI355X each |
| Training data | 2,708 solved tickets, 2,693 of them trained on | the same |
| Learning rate | 3e-5 | 1e-6 |
| Seed | 10086 | 20086 |
| Output | one 3.5 GB adapter | a 1.34 TB model directory |
| Time per step (median) | 24 s | 60 s |

**New here? Start with LoRA.** It needs one node and fewer steps, and its output is small.

## Results

First-choice accuracy: how often a single answer puts a right team first, weighted back to the real mix of tickets.

| | 591 tickets that carry enough information (main figure) | All 677 tickets |
|---|---|---|
| Untrained | 87.9% | 78.5% |
| LoRA | 88.9% | 79.6% |
| Full parameters | **90.7%** | **81.6%** |
| Claude Opus 5.6, for reference | 93.6% | 83.4% |

All four models get the same prompts. Opus answered each ticket 4 times and the others 16 times; each figure is the
average over single answers. On the 591 tickets, full-parameter training is 2.8 points above the untrained model (95%
interval +1.3 to +4.4) and 2.9 points below Opus (-5.5 to -0.4).

**What was left out of the test set.** The test set leaves out tickets that did not carry enough information. We started
from 677 held-out tickets and removed 86 that none of the five models we tried could route from what was known when the
ticket was filed.

**Trained again from scratch** with the code in this directory and the prepared training file, both methods come within 1
point of the table on the 591 tickets, the range that was set beforehand:

| | 591 tickets, from scratch | In the table | All 677 tickets, from scratch | In the table |
|---|---|---|---|---|
| LoRA | 89.1% | 88.9% | 79.7% | 79.6% |
| Full parameters | 91.2% | 90.7% | 82.0% | 81.6% |

Each is one run with one seed, averaged over two evaluation passes of 8 answers per ticket. The conditions are close to the
original runs' but not identical: personal details in the training and test texts are masked here, and 2,671 tickets were
trained on instead of 2,693. The range checks that the code gives about the same figures. It does not show that these runs
are better than the original ones, and it does not measure the gain over the untrained model, which was not evaluated
again. The answers behind the two columns were read by slightly different parsers, which moves the from-scratch figures by
at most 0.4 points.

**From a new download**: the path below was also walked once with LoRA: the tickets were downloaded with a Jira account,
cleaned and trained on, and the model was evaluated on the prepared test set. It scores 89.4% on the 591 tickets, within
the same range (87.9% to 89.9%). This shows a similar level and no more: it is one run with one seed, and like the runs
above it does not measure the gain over the untrained model. Its answers were read by the same parser as the from-scratch
runs above, which again moves the figure by about 0.4 points. The few tickets the account could not read were skipped.
About 40% of the prompts are word for word those of the prepared file; most of the others differ because the masking
lists were not the same, and the tickets are drawn in another order. The base model and Megatron were already on the
machine, and full parameters were not trained on the new download.

> The first table and the dispatch table below come from the models of the original two runs. The dispatch table was
> measured again on a newer version of the dispatch flow; the models are the same.

## In a dispatch flow: does the ticket reach the right team?

Accuracy only looks at the first choice. In practice a dispatch flow sends a ticket to one or a few teams, and each
team's automatic check decides whether to claim it. We replayed past tickets through such a flow, with the model's answer
and the existing rules deciding together where a ticket goes, and counted how often the right team received it.

| The right team receives the ticket | 641 tickets |
|---|---|
| Existing rules only | 56.1% |
| Rules + untrained model | 89.1% |
| Rules + LoRA | 90.3% |
| Rules + full parameters | **91.3%** |
| Rules + Claude Opus 5.6, for reference | 92.0% |

- With full parameters the right team receives 35.2 points more of the tickets than with the rules alone (95% interval
  +31.2 to +39.2), and 2.1 more than with the untrained model (+1.3 to +3.1). Full parameters and Opus cannot be told
  apart (-0.7, -1.9 to +0.5).
- **The version tested** is the dispatch flow of 2027-01-01. Only its rules are that new: what had been collected about each
  ticket for the flow to decide on was recorded on 2026-12-21 and not collected again. An earlier version of this README
  gave 90.9%, measured on 469 tickets with the flow of 2026-12-21. The two do not compare: more teams can be dispatched to
  now, and the rules have changed, as has the way the model is combined with them.
- **Teams that could not be dispatched to automatically are left out.** For 36 of the 677 tickets, the right team had no
  automatic check in the version we tested, so the flow had nowhere to send them. They are 5.0% of the real mix. With them
  included, the rules alone reach 54.2%, full parameters 87.9% and Opus 88.5%.
- Only the team decides what is left out here. Tickets that every model gets wrong still count, unlike in the 591 above.
- Receiving a ticket is not the same as being the first choice: with full parameters a ticket goes to 2.06 teams on
  average, and with the rules alone to 1.05.
- **The two models trained again from scratch** on the prepared training file give 91.4% with full parameters and 90.0%
  with LoRA in the same replay, within 1 point of the table, the range set beforehand. One seed each. The answers are the
  ones stored during their evaluation; the models were not asked again. This does not show that they are better than the
  original ones.
- This is a replay of past tickets, not a live result. The dispatch flow itself is not part of this directory.
- **Two teams are outside the model's scope.** None of their tickets were used for training, and the model never names
  them. The rules' own checks for these teams are always kept. When the rules put one of them first, the model is asked as
  well and its teams are added. That happened for 43 tickets, 7.9% of the real mix, all of which belong to other teams;
  without asking the model about them, 91.3% would be 84.6%. The test set has no tickets that belong to these two teams,
  so how theirs fare was not measured.

## How to use it

The whole path has four steps: download the tickets from Jira, clean them into a training file, train, evaluate.

| | Inside AMD, with access to our cluster | Everyone else |
|---|---|---|
| Download and cleaning | your own Jira account, with the config we prepared | your own ticket system, with a config you write |
| Test set | the prepared 677 tickets, comparable with the tables above | tickets you hold out yourself |
| What to expect | the target is within 1 point of the table | the same method; your figures do not compare with the table |

**Inside AMD**: the data config, the test set, a prepared training file and a two-node site file are on our cluster's shared
storage. AMD colleagues: the path is in [issue 5788](https://github.amd.com/PFO/codegen-infra/issues/5788), which is in an
internal repository that you need access to; if you cannot open it, ask the author of this PR. The README on the shared
storage has the commands with every path filled in.

```bash
export TRIAGE=<the path in issue 5788>
(cd $TRIAGE && sha256sum -c SHA256SUMS)
```

Do "Set up once" under "Setup and training data" first, then go through the steps:

```bash
# 1. Download, with your own Jira account; read access is enough. It takes about 2.5 hours. After an interruption, run it
#    again: saved tickets are skipped. Tickets your account cannot read fail with HTTPError 404 and the exit code is 1:
#    go on, step 2 leaves them out
export JIRA_USER=<account e-mail> JIRA_TOKEN=<token>
python3 $EX/data/fetch.py --config $TRIAGE/data_config/config.yaml --out $DATA_ROOT/data/triage/tickets
# 2. Clean: writes $DATA_ROOT/data/triage/train.parquet
python3 $EX/data/build.py --config $TRIAGE/data_config/config.yaml --tickets $DATA_ROOT/data/triage/tickets \
  --out $DATA_ROOT/data/triage
```

3. **Train and serve** with the commands below, unchanged: steps 1 to 3 for LoRA, or 1 to 5 for full parameters. Full-parameter
   training needs the training file at the same path on both nodes.
4. **Evaluate** on the prepared test set, which gives figures on the same footing as the tables:

```bash
# the 591 tickets
python3 $EX/eval/evaluate.py $TRIAGE/test.parquet --url http://127.0.0.1:30000/v1 --out answers.jsonl \
  --weights $TRIAGE/weights.json --keep $TRIAGE/keep591.txt
# all 677: scores the same answers again, without asking the model
python3 $EX/eval/evaluate.py $TRIAGE/test.parquet --score answers.jsonl --weights $TRIAGE/weights.json
```

**A prepared training file is there to use as it is.** To skip the download and the cleaning, copy `$TRIAGE/train.parquet` to
`$DATA_ROOT/data/triage/train.parquet`. Tickets change over time, so a new download does not give exactly this file; use it
to come as close to the tables as possible.

A run counts as reproduced when it lands, on the 591 tickets, in 87.9%-89.9% for LoRA and 89.7%-91.7% for full parameters.

To use the trained model without training, see the README in the shared directory: the full-parameter model is there too, with
the command that serves it.

## How far this has been checked

- **Checked**: with the same data and seed, this code and the original training code agree at every one of the 88 steps:
  which 32 tickets are taken, the input tokens, and the positions that carry the loss. Both methods were compared, by
  running the two codes side by side on CPUs; the per-step counts also match the logs of the original runs.
- **Run on GPUs**: both examples train and save, and the two halves of the full-parameter weights export to one model. On
  the original data and seeds, the losses of the first three steps equal the original runs' to all four logged decimals.
  The BF16 conversion gives the same weights as the one the original run used. The server starts with the untrained model,
  with an adapter and with the exported full-parameter model.
- **From scratch**: both methods, all 88 steps and the evaluation, see "Results".
- Times and memory on this page come from the original runs, which used earlier code and also validated during training.
  The runs from scratch, without validation, took 10 s a step (median) and 20 minutes in all with LoRA, and 60 s a step and
  96 minutes in all with full parameters, loading and saving included.

## What the model learns

The prompt asks for JSON with the best team first. Training appends the fixed opening of that answer, then the name of
the right team:

```text
<prompt> </think>{"ranking":["<right team>
                             ^^^^^^^^^^^^ only these tokens carry the loss
```

- Each step takes 32 tickets and makes one update. 88 steps are about one pass over the data.
- Reasoning is not trained. The trained model still thinks first and answers after.
- Only tickets with exactly one right team are trained on.

Model loading, parallelism, the optimizers and the expert updates are AtomRL's own. Gradients are clipped to norm
1.0: at every step of the full-parameter run, and rarely with LoRA.

## Requirements

**Code**: a full checkout of this branch. Its ATOM is used instead of the one in the image. With two nodes, put the
checkout on local disk at the same path on both: containers read it as root, which a network home directory often does
not allow. To start `run.sh` from a third machine, keep a checkout there too, and pass `--atom-src <checkout on the
nodes>` and `--atomrl-src <checkout on the nodes>/atomrl`.

**Images**

- Training: `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261209b`.
- Serving: `rocm/atom-dev:nightly_202612281448`, checked on GPUs with the untrained model, an adapter and the exported full-parameter
  model. The training image does not work for serving, see "Troubleshooting", item 1.

**On the host**: docker, and Python 3 with `pyyaml`, `pyarrow`, `numpy` and `scipy`.

**Model**: DeepSeek-V4.1-Flash, release 1214, 511 GB. It is public on Hugging Face:

```bash
pip install -U huggingface_hub
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 \
  --local-dir $DATA_ROOT/models/DeepSeek-V4.1-Flash
```

The sha256 of `model.safetensors.index.json` should be
`defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e`. Results from another release do not compare.

**Each node**

| | LoRA | Full parameters |
|---|---|---|
| GPU memory (peak held by PyTorch) | 201 GB per GPU | 240 GB per GPU |
| Host memory | about 140 GB in use | about 1.3 TB in use; the preflight asks for 2 TB available |
| Local disk | 3.5 GB for the adapter | 1.33 TB for the converted model; during training 1.1 TB for optimizer state and 0.55 TB for trained weights |
| Network | none | RDMA between the nodes |

Exporting the full-parameter model takes more disk, see [`REPRODUCE.md`](REPRODUCE.md).

## Setup and training data

Commands run from the root of the checkout unless noted. `$DATA_ROOT` holds the models, the data and the logs.

**Set up once**

```bash
export DATA_ROOT=/data/atomrl
export EX=atomrl/examples/DSv41RL/fde_triage
export IMAGE=rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261209b

# Megatron-Core with our patches; the script starts its own container
bash atomrl/examples/DAPO/dsv41/megatron/build_megatron_dsv4.sh $DATA_ROOT/megatron_dsv4
```

Then download the model as shown under "Requirements".

**Training data**

Write a config first: your site's address, which team owns which repository, and which tickets to use.
[`data/README.md`](data/README.md) explains it and has a made-up example that runs without a ticket system.

```bash
export JIRA_USER=<account e-mail> JIRA_TOKEN=<token>     # read access is enough
python3 $EX/data/fetch.py --config config.yaml --out $DATA_ROOT/data/triage/tickets
python3 $EX/data/build.py --config config.yaml --tickets $DATA_ROOT/data/triage/tickets \
  --out $DATA_ROOT/data/triage
```

This writes `$DATA_ROOT/data/triage/train.parquet`, and `test.parquet` when the config holds tickets out for testing.
Data from anywhere else works too, in the format of [`data/FORMAT.md`](data/FORMAT.md).

Tickets change over time, so a new download does not give the text the original runs saw. The original training file
holds real tickets and is not public; inside AMD, see "How to use it".

## LoRA: from training to evaluation

**1. Try three steps on made-up samples.** This saves nothing; it shows that the image, the model and the GPUs work.

```bash
bash atomrl/examples/run.sh prepare dsv41-flash-triage-lora-1node --atom-src "$PWD"
bash atomrl/examples/run.sh dsv41-flash-triage-lora-1node --atom-src "$PWD"
```

**2. Train**

```bash
bash atomrl/examples/run.sh dsv41-flash-triage-lora-1node --atom-src "$PWD" --full \
  --env TRAIN_FILE=$DATA_ROOT/data/triage/train.parquet
```

The log ends with `label SFT: step 88 saved in ...`, followed by the directory that holds `adapter.safetensors`. Logs are
in `$DATA_ROOT/logs/`.

**3. Serve**

```bash
export SERVE_IMAGE=rocm/atom-dev:nightly_202612281448
export ADAPTER=<the directory from step 2>/adapter.safetensors
docker run --rm --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  -v "$PWD":/opt/atomrl/ATOM -v $DATA_ROOT:$DATA_ROOT -e RL_ROOT=/opt/atomrl \
  -e MODEL=$DATA_ROOT/models/DeepSeek-V4.1-Flash -e ADAPTER \
  --entrypoint bash $SERVE_IMAGE /opt/atomrl/ATOM/$EX/eval/serve.sh
```

`adapter ...: 15720 tensors written` in the log means the adapter is loaded. The server speaks OpenAI's API at
`http://127.0.0.1:30000/v1`.

**4. Evaluate**, in a second terminal, on tickets that were not trained on:

```bash
python3 $EX/eval/evaluate.py $DATA_ROOT/data/triage/test.parquet --url http://127.0.0.1:30000/v1 --out answers.jsonl
```

Each ticket is asked 8 times, and the script prints how often a single answer puts a right team first. Without
`--weights` and `--keep` that is a plain average over the file, which does not compare with the tables above. To see what
training changed, start the server again without `-e ADAPTER` and evaluate the untrained model the same way.

## Full parameters: from conversion to evaluation

This needs two nodes with 8 GPUs each. Do "Setup and training data" first. The Megatron build, the models and the training file
have to be at the same path on both nodes.

**1. Convert the routed experts to BF16**, for both nodes. The release stores them in FP4 and training needs BF16. One GPU
is enough; the result is 1.33 TB. Copy it to the other node afterwards, or run the conversion there too.

```bash
docker run --rm --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  -v "$PWD":/opt/atomrl/ATOM -v $DATA_ROOT:$DATA_ROOT -e PYTHONPATH=/opt/atomrl/ATOM:/app/aiter-test \
  --entrypoint python3 $IMAGE /opt/atomrl/ATOM/atomrl/examples/DSv41RL/tools/convert_bf16_experts.py \
  $DATA_ROOT/models/DeepSeek-V4.1-Flash $DATA_ROOT/models/DeepSeek-V4.1-Flash-bf16experts
docker run --rm -v "$PWD":/opt/atomrl/ATOM:ro -v $DATA_ROOT:$DATA_ROOT --entrypoint python3 $IMAGE \
  /opt/atomrl/ATOM/$EX/eval/export_fullparam.py bundle $DATA_ROOT/models/DeepSeek-V4.1-Flash-bf16experts > /dev/null
```

The conversion ends with `done`. The second command checks every file's size and prints nothing when all is well.

**2. Describe the two nodes, then try three steps.** Write `site.yaml` after
[`../site.2node.example.yaml`](../site.2node.example.yaml): the nodes' addresses, the network interface, the RDMA devices
and `OPTSTATE_DIR`, a directory on local NVMe at the same path on both nodes, also listed under `mounts`.

```bash
bash atomrl/examples/run.sh prepare dsv41-flash-triage-fullparam-2node --site site.yaml --atom-src "$PWD"
# without a shared DATA_ROOT: copy $DATA_ROOT/data/triage/sample.parquet to the same path on the other node
bash atomrl/examples/run.sh dsv41-flash-triage-fullparam-2node --site site.yaml --atom-src "$PWD"
```

Both nodes pass their preflight, and the log has three lines `label SFT: rows=32 ...`. Nothing is saved.

**3. Train, 88 steps**

```bash
bash atomrl/examples/run.sh dsv41-flash-triage-fullparam-2node --site site.yaml --atom-src "$PWD" --full \
  --env TRAIN_FILE=$DATA_ROOT/data/triage/train.parquet
```

The log ends with `label SFT: step 88 saved in ...`. Each node keeps half of the weights, about 0.55 TB, in
`OPTSTATE_DIR/trained-<log name>`: `rank00` to `rank07` on one, `rank08` to `rank15` on the other.

**4. Bring both halves together and export.** The container saved them as root, so copy
them with `sudo`. Put the two directories on one node, for example at `$DATA_ROOT/trained/node0` and `node1`. The export runs
in the training image, on CPUs:

```bash
run_export() { docker run --rm -v "$PWD":/opt/atomrl/ATOM:ro -v $DATA_ROOT:$DATA_ROOT --entrypoint python3 $IMAGE \
  /opt/atomrl/ATOM/$EX/eval/export_fullparam.py "$@"; }
BASE="--base $DATA_ROOT/models/DeepSeek-V4.1-Flash-bf16experts"
RANKS="--ranks $DATA_ROOT/trained/node0 --ranks $DATA_ROOT/trained/node1"
run_export check $BASE $RANKS
run_export export $BASE $RANKS --out $DATA_ROOT/models/triage-fullparam
```

`check` says whether the halves make a model. `export` ends with `EXPORT DONE` and leaves a 1.34 TB model directory. Keep the
output on the same filesystem as the converted model, or add `--link copy`. The export takes about 6 minutes.

**5. Serve**, as for LoRA but with the exported model and no adapter. This takes all 8 GPUs.

```bash
docker run --rm --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  -v "$PWD":/opt/atomrl/ATOM -v $DATA_ROOT:$DATA_ROOT -e RL_ROOT=/opt/atomrl \
  -e MODEL=$DATA_ROOT/models/triage-fullparam \
  --entrypoint bash $SERVE_IMAGE /opt/atomrl/ATOM/$EX/eval/serve.sh
```

The log has `bf16_dense: ... tensors into ... BF16 linears`, and `curl http://127.0.0.1:30000/v1/models` answers.

**6. Evaluate**, with the command from the LoRA section:

```bash
python3 $EX/eval/evaluate.py $DATA_ROOT/data/triage/test.parquet --url http://127.0.0.1:30000/v1 \
  --out answers-fullparam.jsonl
```

[`REPRODUCE.md`](REPRODUCE.md) covers interrupted runs, other seeds and how to check each step.

## Is training going well?

Every step logs one line:

```text
label SFT: rows=32 nll=... p=... tokens=...
```

- `nll` is the mean loss per ticket. Lower is better.
- `p` is the mean probability the model gives the right team. Higher is better.

In the original runs the mean `nll` of the first five and the last five steps went from 1.10 to 0.58 with LoRA, and from
1.00 to 0.46 with full parameters. A step has only 32 tickets, so single values jump around.

Step 1 compiles kernels: about 3 minutes with LoRA and 5 to 7 minutes with full parameters. One of the next two steps of
the full-parameter run takes about 2 minutes.

## Troubleshooting

1. **The server fails with `cannot import name 'mla_sparse_prefill_v41_fused'`.** The training image's AITER is too old for
   this branch's ATOM. Use the serving image named under "Requirements". Training is not affected, since it does not start ATOM.
2. **`prompts are longer than policy.max_prompt_length`.** Some prompts exceed 8,192 tokens. Shorten them, or turn those
   rows into placeholders ([`data/FORMAT.md`](data/FORMAT.md)). They are never cut automatically: that would drop the
   end of the prompt.
3. **Training was interrupted.** It cannot resume; start it again.
4. **Step 1 of the full-parameter run hangs for a long time.** It pins 1.1 TB of host memory, and has to wait when the page
   cache is full of large files you just read. The launcher drops the model's files from the cache; drop any other large
   files you copied. The preflight prints the free memory of each socket.
5. **The two nodes do not connect, or are slow.** The interface and the RDMA devices in the site file must match on both
   nodes, and the NIC's user-space driver has to be mounted into the container, as
   [`../site.2node.example.yaml`](../site.2node.example.yaml) does.
6. **The BF16 conversion was interrupted.** Check for half-written files before you run it again
   ([`REPRODUCE.md`](REPRODUCE.md), step 2).

## What is in this directory

| Path | Content |
|---|---|
| [`REPRODUCE.md`](REPRODUCE.md) | both methods step by step, with the check for each step |
| [`data/`](data/README.md) | from tickets to the training file, the file format, made-up samples |
| `configs/` | the two training configs |
| `train/` | launcher, preflight checks, training code |
| `eval/` | export, serving, evaluation |
| `examples.yaml` | registers the two examples with `examples/run.sh` |
| `tests/` | tests that need no GPU: `cd atomrl && python3 -m pytest examples/DSv41RL/fde_triage/tests` |

All samples in this directory are made up.
