# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Miles train.py arguments and environment for each configuration of the MI355X comparison.

The base is Miles' DeepSeek-V4.1 recipe as its launcher (scripts/run_deepseek_v41.py, MI355X, 2 x 8 GPUs) expands
it, with the training layout, packing and engine settings set to AtomRL's full-parameter example (TP1 / PP2 / EP8,
3072 tokens, 64 running requests, memory fraction 0.556) and the workload set to AtomRL's (16 prompts x 8 samples,
2048-token responses, temperature 0.8, AtomRL's prompts in AtomRL's order, AtomRL's DAPO scorer). Each level then
changes only what its row in README.md says; the edits below are the ones the measured runs made, in the same order,
with the same checks.

  prefix   first port: GPU_MAX_HW_QUEUES=4 everywhere, weights staged through GPU 0 (no mbridge patch)
  hwqfix   prefix + GPU_MAX_HW_QUEUES=2 for the training actors + mbridge patch (weights read onto the own GPU)
  L1       hwqfix with Miles' engine concurrency (128), radix cache on, no SGLang token cap, stock NVMe optimizer
  L2       L1 + FP32 master weights in host memory (patches/miles/0002)
  L3       L2 + round-robin routing, 64 running requests, 4 GiB weight-sync buckets (+ engram_lock.py on the head)
  L4       L3 for 24 steps (prompts: tools/make_f1_prompts.py --steps 24)
  D22      L4 with Miles' own data, order and scorer (dapo-math-17k, --rollout-shuffle, seed 42, --rm-type math),
           81 steps, no prompt-length filter (Miles filters before it shuffles)

Usage: python3 miles_cmd.py LEVEL --model DIR --prompt-data FILE --offload-dir DIR [--replay-dir DIR]
Prints bash: `export` lines for the environment and MILES_ARGS=(...) for train.py; run_node.sh evals it.
"""

import argparse
import json
import shlex

LEVELS = ("prefix", "hwqfix", "L1", "L2", "L3", "L4", "D22")
_MOE_LAYER_FREQ = "[" + ",".join(["1"] * 40) + "]"
_CSA_RATIOS = "[" + ",".join(["0"] * 2 + ["2"] * 18 + ["1"] * 20) + "]"

# Environment of the plan every run started from (Miles' recipe environment for the MI355X launcher).
BASE_ENV = {
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "NCCL_ALGO": "Ring",
    "NCCL_CUMEM_ENABLE": "1",
    "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0",
    "PYTHONFAULTHANDLER": "1",
    "SGLANG_DG_CACHE_DIR_PER_PROCESS": "1",
    "SGLANG_DISABLE_MULTIMEM_AG": "1",
    "SGLANG_DSV4_FP4_EXPERTS": "0",
    "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE": "1",
    "SGLANG_HEALTH_CHECK_TIMEOUT": "900",
    "SGLANG_OPT_FP8_WO_A_GEMM": "0",
    "SGLANG_OPT_FUSE_WQA_WKV": "0",
    "TORCHINDUCTOR_COMPILE_THREADS": "1",
    "SGLANG_USE_AITER": "1",
    "WANDB_MODE": "disabled",
    "HF_HUB_OFFLINE": "1",
    "RAY_USAGE_STATS_ENABLED": "0",
    "TOKENIZERS_PARALLELISM": "false",
    "VLLM_PLUGINS": "",
}

# fmt: off
BASE_ARGS = [
    "--disable-bias-linear",
    "--num-layers", "40",
    "--hidden-size", "5120",
    "--ffn-hidden-size", "2304",
    "--num-attention-heads", "64",
    "--normalization", "RMSNorm",
    "--position-embedding-type", "rope",
    "--norm-epsilon", "1e-20",
    "--swiglu",
    "--untie-embeddings-and-output-weights",
    "--vocab-size", "129280",
    "--make-vocab-size-divisible-by", "64",
    "--hidden-dropout", "0.0",
    "--attention-dropout", "0.0",
    "--multi-latent-attention",
    "--q-lora-rank", "1280",
    "--kv-lora-rank", "512",
    "--qk-head-dim", "512",
    "--qk-pos-emb-head-dim", "64",
    "--v-head-dim", "512",
    "--qk-layernorm",
    "--rotary-scaling-factor", "16",
    "--rotary-base", "10000",
    "--original-max-position-embeddings", "65536",
    "--beta-fast", "32",
    "--beta-slow", "1",
    "--attention-softmax-in-fp32",
    "--no-rope-fusion",
    "--num-experts", "384",
    "--moe-layer-freq", _MOE_LAYER_FREQ,
    "--moe-ffn-hidden-size", "2304",
    "--moe-router-topk", "6",
    "--moe-shared-expert-intermediate-size", "2304",
    "--moe-router-pre-softmax",
    "--moe-router-score-function", "sqrtsoftplus",
    "--moe-router-enable-expert-bias",
    "--moe-router-load-balancing-type", "seq_aux_loss",
    "--moe-token-dispatcher-type", "alltoall",
    "--moe-aux-loss-coeff", "0",
    "--moe-grouped-gemm",
    "--moe-router-topk-scaling-factor", "1.5",
    "--num-residual-streams", "4",
    "--mhc-sinkhorn-iterations", "20",
    "--csa-compress-ratios", _CSA_RATIOS,
    "--csa-compress-rotary-base", "160000",
    "--o-groups", "8",
    "--o-lora-rank", "1024",
    "--moe-n-hash-layers", "0",
    "--csa-window-size", "128",
    "--dsa-indexer-n-heads", "32",
    "--dsa-indexer-head-dim", "128",
    "--dsa-indexer-topk", "512",
    "--spec", "miles_plugins.models.deepseek_v41.deepseek_v41", "get_dsv41_spec",
    "--activation-func-clamp-value", "10",
    "--no-bias-swiglu-fusion",
    "--hf-checkpoint", "{model}",
    "--ref-load", "{model}",
    "--label-key", "label",
    "--rm-type", "math",
    "--num-rollout", "3",
    "--rollout-batch-size", "16",
    "--n-samples-per-prompt", "8",
    "--rollout-temperature", "0.8",
    "--num-steps-per-rollout", "1",
    "--balance-data",
    "--rollout-max-response-len", "2048",
    "--prompt-data", "{prompt_data}",
    "--input-key", "prompt",
    "--optimizer", "adam",
    "--lr", "1e-6",
    "--lr-decay-style", "constant",
    "--weight-decay", "0.1",
    "--adam-beta1", "0.9",
    "--adam-beta2", "0.98",
    "--stream-optimizer-state-to-disk",
    "--offload-train-target", "disk",
    "--offload-train-disk-dir", "{offload_dir}",
    "--advantage-estimator", "grpo",
    "--kl-loss-coef", "0.00",
    "--kl-loss-type", "low_var_kl",
    "--entropy-coef", "0.00",
    "--eps-clip", "0.2",
    "--eps-clip-high", "0.28",
    "--tensor-model-parallel-size", "1",
    "--pipeline-model-parallel-size", "2",
    "--context-parallel-size", "1",
    "--expert-model-parallel-size", "8",
    "--expert-tensor-parallel-size", "1",
    "--micro-batch-size", "1",
    "--max-tokens-per-gpu", "3072",
    "--rollout-num-gpus-per-engine", "8",
    "--sglang-tp-size", "8",
    "--sglang-dp-size", "1",
    "--sglang-ep-size", "8",
    "--sglang-attention-backend", "dsv4",
    "--sglang-moe-runner-backend", "auto",
    "--sglang-cuda-graph-max-bs-decode", "128",
    "--sglang-max-running-requests", "64",
    "--sglang-mem-fraction-static", "0.556",
    "--router-health-success-threshold", "1",
    "--router-health-check-interval-secs", "15",
    "--router-health-failure-threshold", "40",
    "--update-weight-buffer-size", "1073741824",
    "--actor-num-nodes", "2",
    "--actor-num-gpus-per-node", "8",
    "--num-gpus-per-node", "8",
    "--train-memory-margin-bytes", "3221225472",
    "--accumulate-allreduce-grads-in-fp32",
    "--colocate",
    "--colocate-memory-peak-device", "cpu",
    "--dsv4-impl", "miles",
    "--model-name", "deepseekv41",
    "--qkv-format", "bshd",
    "--moe-router-freeze-gate",
    "--freeze-e-score-correction-bias",
    "--rollout-health-check-interval", "300",
    "--rollout-health-check-timeout", "300",
    "--transformer-impl", "transformer_engine",
    "--bf16",
    "--recompute-granularity", "full",
    "--recompute-method", "uniform",
    "--recompute-num-layers", "1",
    "--use-rollout-routing-replay",
    "--deterministic-mode",
    "--stream-optimizer-state-moment-dtype", "bf16",
    "--rollout-seed", "10086",
    "--seed", "10086",
    "--seq-length", "3072",
    "--log-probs-max-tokens-per-gpu", "3072",
    "--rollout-max-context-len", "3072",
    "--rollout-max-prompt-len", "1024",
    "--rollout-top-p", "1.0",
    "--rollout-top-k", "-1",
    "--sglang-context-length", "3072",
    "--sglang-kv-cache-dtype", "bfloat16",
    "--sglang-disable-radix-cache",
]
# fmt: on


def _set(cmd, flag, old, new):
    i = cmd.index(flag) + 1
    assert cmd[i] == old and cmd.count(flag) == 1, (flag, cmd[i])
    cmd[i] = new


def _drop(cmd, flag, nvals):
    assert cmd.count(flag) == 1, flag
    i = cmd.index(flag)
    del cmd[i : i + 1 + nvals]


def build(level, model, prompt_data, offload_dir, replay_dir):
    """Return (env, argv) for train.py at LEVEL."""
    assert level in LEVELS, level
    cmd = [
        a.format(model=model, prompt_data=prompt_data, offload_dir=offload_dir)
        for a in BASE_ARGS
    ]
    env = dict(BASE_ENV)
    # Every level: RCCL across the two nodes needs NCCL_CUMEM_ENABLE=0; keep the Engram tables' page cache; the
    # engine's KV cache in FP8 (this SGLang's DSv4 pool stores uint8 only); AtomRL's DAPO scorer; one replay file
    # per step (written by every measured run).
    env["NCCL_CUMEM_ENABLE"] = "0"
    env["SGLANG_ENABLE_DSV41_ENGRAM_DROP_PAGE_CACHE"] = "0"
    _set(cmd, "--sglang-kv-cache-dtype", "bfloat16", "fp8_e4m3")
    cmd += ["--sglang-max-total-tokens", "262144"]
    i = cmd.index("--rm-type")
    assert cmd[i + 1] == "math"
    if level != "D22":
        cmd[i : i + 2] = ["--custom-rm-path", "reward_f1.score"]
    if replay_dir:
        cmd += [
            "--save-debug-rollout-data",
            replay_dir.rstrip("/") + "/{rollout_id}.pt",
        ]
    if level == "prefix":
        return env, cmd
    # The platform fix: two hardware queues per training process (the rollout engines keep the container's 4).
    cmd += ["--train-env-vars", json.dumps({"GPU_MAX_HW_QUEUES": "2"})]
    if level == "hwqfix":
        return env, cmd
    _drop(cmd, "--sglang-max-total-tokens", 1)
    _drop(cmd, "--sglang-disable-radix-cache", 0)
    if level in ("L1", "L2"):
        _set(cmd, "--sglang-max-running-requests", "64", "128")
        return env, cmd
    assert "--sglang-router-policy" not in cmd
    cmd += ["--sglang-router-policy", "round_robin"]
    _set(cmd, "--update-weight-buffer-size", "1073741824", "4294967296")
    if level == "L3":
        return env, cmd
    if level == "L4":
        _set(cmd, "--num-rollout", "3", "24")
        return env, cmd
    _set(cmd, "--num-rollout", "3", "81")
    _set(cmd, "--rollout-seed", "10086", "42")
    _drop(cmd, "--rollout-max-prompt-len", 1)
    assert (
        cmd[cmd.index("--input-key") + 1] == "prompt"
        and cmd[cmd.index("--label-key") + 1] == "label"
    )
    cmd += [
        "--apply-chat-template",
        "--apply-chat-template-kwargs",
        '{"thinking_mode":"thinking"}',
    ]
    cmd += ["--rollout-shuffle"]
    return env, cmd


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("level", choices=LEVELS)
    p.add_argument(
        "--model",
        required=True,
        help="BF16 checkpoint from tools/convert_miles_bf16.py",
    )
    p.add_argument(
        "--prompt-data",
        required=True,
        help="L1-L4: tools/make_f1_prompts.py output; D22: dapo-math-17k",
    )
    p.add_argument(
        "--offload-dir",
        required=True,
        help="node-local NVMe directory, about 2.2 TB free (L1) per node",
    )
    p.add_argument(
        "--replay-dir", default="", help="optional: write each step's rollout data here"
    )
    a = p.parse_args()
    env, cmd = build(a.level, a.model, a.prompt_data, a.offload_dir, a.replay_dir)
    for k, v in env.items():
        print(f"export {k}={shlex.quote(v)}")
    print("MILES_ARGS=(" + " ".join(shlex.quote(x) for x in cmd) + ")")


if __name__ == "__main__":
    main()
