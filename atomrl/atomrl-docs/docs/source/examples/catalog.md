# Example catalog and release image

Every AtomRL example runs with one command and is judged against recorded reference metrics; together the examples form AtomRL's regression suite. The source of truth is [`atomrl/examples/README.md`](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/README.md); `bash examples/run.sh list` prints the live catalog.

## Quick start

```bash
git clone https://github.com/ROCm/ATOM.git && cd ATOM/atomrl
docker pull rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.3-261119   # release image
export DATA_ROOT=/path/to/data
bash examples/run.sh prepare 1 6     # models and data, once
bash examples/run.sh list            # the catalog below, live
bash examples/run.sh 1               # run one example and judge it
```

The release image pins ROCm, PyTorch, AITER, ATOM, Megatron and vLLM and ships precompiled kernels. `run.sh` mounts the checkout into it, so code changes take effect on the next run without a rebuild.

## Catalog

Status as of 2026-11-19, on the release image above. **Validated**: passes against its references on the hardware shown. **Long run**: full-size, run on request, no recorded pass yet.

| Family | Example | `run.sh` id (alias) | Hardware | Status | Smoke time |
|---|---|---|---|---|---|
| DAPO | Qwen3-8B, FSDP2 BF16, vLLM BF16 | `dapo-qwen3-8b-vllm-bf16` (1) | 1×8 MI355X | validated | 3.8 min |
| DAPO | Qwen3-8B, FSDP2 BF16, vLLM FP8 rollout | `dapo-qwen3-8b-vllm-fp8-rollout` (2) | 1×8 MI355X | validated | 2.6 min |
| DAPO | Qwen3-8B, FSDP2 FP8, vLLM FP8 rollout | `dapo-qwen3-8b-vllm-fp8-e2e` (3) | 1×8 MI355X | validated | 4.0 min |
| DAPO | Qwen3-8B, FSDP2 FP8, ATOM FP8 rollout | `dapo-qwen3-8b-atom-fp8` (4) | 1×8 MI355X | validated | 12.3 min |
| DAPO | Qwen3-8B, FSDP2 BF16, ATOM BF16 rollout | `dapo-qwen3-8b-atom-bf16` (5) | 1×8 MI355X | validated | 7.4 min |
| DAPO | Qwen3-30B-A3B, FSDP2 BF16, vLLM BF16 | `dapo-qwen3moe-vllm-bf16` (6) | 1×8 MI355X | validated | 10.1 min |
| DAPO | Qwen3-30B-A3B, Megatron EP=8, vLLM BF16 | `dapo-qwen3moe-megatron-ep8` (7) | 1×8 MI355X | validated | 8.7 min |
| DAPO | Qwen3-30B-A3B, FSDP2 BF16, ATOM BF16 rollout | `dapo-qwen3moe-atom-bf16` (9) | 1×8 MI355X | validated | 16.3 min |
| DAPO | Qwen3-30B-A3B, fully async, 4 + 4 GPUs | `dapo-qwen3moe-vllm-fully-async` | 1×8 MI355X | validated | 13.4 min |
| DAPO | Qwen3-30B-A3B, fully async, two nodes, vLLM | `dapo-qwen3moe-fully-async-vllm-2node` | 2×8 MI355X | validated | 17.0 min |
| DAPO | Qwen3-30B-A3B, fully async, two nodes, ATOM | `dapo-qwen3moe-fully-async-atom-2node` | 2×8 MI355X | validated | 26.9 min |
| GRPO | Qwen3-30B-A3B, trainer and vLLM rollout on separate nodes | `grpo-qwen3moe-vllm-2node` (8) | 2×8 MI355X | validated | 25.0 min |
| GRPO | the same with ATOM rollout | `grpo-qwen3moe-atom-2node` | 2×8 MI355X | validated | 25.2 min |
| GRPO | DeepSeek-V4-Flash, Megatron TP4/PP4/EP4, vLLM FP8 | `grpo-dsv4-flash-3node` | 3×8 | long run | |
| FlowGRPO | Qwen-Image FlowGRPO on verl-omni | `flowgrpo-qwen-image-baseline` | 1×8 MI350X | long run¹ | |
| FlowGRPO | the same with Lumen actor patches | `flowgrpo-qwen-image-lumen` | 1×8 MI350X | long run¹ | |
| SDDD | Eagle3 distillation smoke, Qwen3-8B teacher | `sddd-eagle3-smoke-hf` | 1 GPU | validated | 0.9 min |
| SDDD | Kimi K2.5 Eagle3, phases 1 and 2, ATOM MXFP4 teacher | `sddd-kimi-k25-eagle3-phase1`, `-phase2` | 1×8 MI350X | long run | |
| Plugins | verl GRPO with the AtomRL engine | `verl-plugin-qwen3-8b-vllm` | 1×8 | not yet run² | |
| Plugins | vime RL with the AtomRL Megatron bridge | `vime-plugin-qwen3-8b` | 1×8 | not yet run² | |
| Repository | AtomRL unit tests in the release image | `unit-tests` | 1×8 | validated | 6.2 min |
| Repository | GRPO on Qwen3-0.6B, one GPU | `quickstart-grpo-qwen3-0.6b` | 1 GPU | validated | 14.2 min |

¹ The 300-step runs behind the {doc}`FlowGRPO results </examples/flowgrpo_training>` were made with the same scripts outside `run.sh`.
² The verl example was validated in its own image ({doc}`/advance/plugins`); neither plugin has been run through `run.sh` yet.

Reference metrics, spreads and per-run results are in [`release/VALIDATION.md`](https://github.com/ROCm/ATOM/blob/main/atomrl/release/VALIDATION.md).

## Regression suite

```bash
bash examples/run.sh suite                       # t0 + t1, plus t2 when two hosts are configured
bash examples/run.sh suite --tier t1 --only 1,4,9
bash examples/run.sh suite --tier long --only flowgrpo-qwen-image-lumen
bash examples/run.sh compare <results-A> <results-B>
```

| Tier | Contents | Time | Default |
|---|---|---|---|
| t0 | unit tests | 5–30 min | yes |
| t1 | one-node smokes | 1.5–2 h | yes |
| t2 | two-node smokes | 1 h | when the site file names two hosts |
| long | full-size runs, or any example with `--full` | hours to days | on request |

An example passes when it exits cleanly, reaches its final step, logs no runtime errors, syncs every weight, and keeps each checked metric within tolerance of its reference. Each run writes `summary.md`, `summary.json` and `junit.xml` under `atomrl/output/regression/`. Multi-host sites, the `examples.yaml` format and the verdict rules are described in [`examples/harness/README.md`](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/harness/README.md).

## Running from source

The [`examples/docs`](https://github.com/ROCm/ATOM/tree/main/atomrl/examples/docs) chapters cover the same examples without the release image:

| Chapter | Covers |
|---|---|
| [1. Environment setup](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/docs/01-env-setup.md) | building the environment from source |
| [2. Dependencies](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/docs/02-dependencies.md) | installs, patches, kernel precompilation |
| [3. Models and data](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/docs/03-data.md) | downloads and prompt filtering |
| [4. Launching](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/docs/04-launching.md) | configs, smoke and long runs, health criteria |
| [5. Multi-node RDMA](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/docs/05-multinode-rdma.md) | RDMA checks for two-node runs |
| [6. Troubleshooting](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/docs/06-troubleshooting.md) | known failure modes and fixes |
| [7. Disaggregated two-node RDMA](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/docs/07-disaggregated-rdma.md) | example 8 deployed by hand |
| [8. Release image](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/docs/08-release.md) | the image, the DAPO table, references and criteria |
