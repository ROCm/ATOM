# verl + AtomRL plugin

verl 0.10.0 trains with AtomRL's `atomrl_fsdp2` engine and generates with vLLM or
ATOM. AtomRL registers both through verl's plugin entry point; no verl source is
modified.

## What the plugin registers

On `import verl`, verl discovers the AtomRL entry point and runs
`atomrl.plugin.verl.register:register()`:

- **`atomrl_fsdp2` training engine** in verl's `EngineRegistry`, wrapping AtomRL's `FSDP2Engine`.
- **`atom` rollout** in verl's `RolloutReplicaRegistry`. Each replica launches one
  named `ATOMRayServer` on its workers' GPUs and answers verl's agent loop with
  `TokenOutput` (token ids, log-probs, stop reason).
- **`atom` rollout adapter** for the workers. verl's naive checkpoint engine
  streams weights on every rank; rank 0 writes them once as safetensors into a
  fresh directory under `$ATOMRL_SHARED_WEIGHT_DIR`, every ATOM server reloads,
  and the directory is removed once every reload settles. Other ranks only
  drain the stream. Servers off rank 0's node need `ATOMRL_SHARED_WEIGHT_DIR`
  on shared storage. Server names carry the Ray job id, and rank 0 looks up
  exactly the `world_size / (tp * dp * pp)` replicas verl launched, failing the
  update if any is missing.
- vLLM rollout uses verl's native support (`rollout.name: vllm`).

## Configs

| Config | Model | Rollout | Recipe |
|---|---|---|---|
| `dapo_qwen3moe_a3b_atom_verlref_4k_smoke.yaml` | Qwen3-30B-A3B-Base | ATOM | DAPO, port of `examples/DAPO/configs/dapo_qwen3moe_a3b_ray_vllm_verlref_4k_smoke.yaml` |
| `qwen3_8b_grpo_atom.yaml` | Qwen3-8B-Base | ATOM | GRPO |
| `qwen3_8b_grpo_fp8.yaml` | Qwen3-8B-Base | vLLM | GRPO, Lumen FP8 training |
| `qwen3_8b_grpo.yaml` | Qwen3-8B-Base | ATOM | GRPO |

The DAPO smoke uses verl's `dapo` reward manager with a 512-token overlong
buffer, `filter_groups` on `acc`, and token-level rollout correction (TIS 2.0).
ATOM stays resident at 0.40 memory utilization (the native recipe's vLLM uses
0.30, but ATOM's budget also covers non-torch memory, and 0.30 leaves no KV
cache next to the TP=1 weights); `free_cache_engine` is off.

## Run

Models and data under `$DATA_ROOT` ([data preparation](../../docs/03-data.md)).

```bash
bash examples/run.sh verl-plugin-dapo-qwen3moe-a3b-atom-verlref-4k-smoke
```

By hand, from the ATOM repository's `atomrl/` directory:

```bash
docker build -f atomrl/examples/plugin/Dockerfile.plugin \
  --target verl-test -t atomrl-plugin-test-verl .   # from the ATOM repository root

docker run --rm --network=host --ipc=host \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  --tmpfs /tmp:exec,size=10g \
  -v $DATA_ROOT:/data -v $(pwd):/workspace/ATOM/atomrl \
  -e DATA_ROOT=/data -e ATOMRL_FP32_MOE_ROUTER=0 -e STEPS=3 \
  -e CONFIG=examples/plugin/verl/dapo_qwen3moe_a3b_atom_verlref_4k_smoke.yaml \
  --entrypoint bash atomrl-plugin-test-verl \
  -c 'cd /workspace/ATOM/atomrl && bash examples/plugin/verl/run.sh'
```

A successful run ends with `Training Progress: 100% | 3/3` and finite
`actor/pg_loss` and `critic/score/mean`.

## Known issues

| Issue | Workaround |
|---|---|
| Framework/API drift | `Dockerfile.plugin` pins `verl==0.10.0` and `TransferQueue==0.1.12` |
| verl's agent loop sends no `max_tokens` | the ATOM server defaults it to the remaining response budget |
| Delta and bucketed checkpoint wire formats | only the `naive` checkpoint engine (`named_tensors`) is supported |
| FSDP2 reduce-scatter aborts with `MEMORY_APERTURE_VIOLATION` in `torch._chunk_cat` on ROCm | `run.sh` exports `ATOMRL_FSDP_CHUNK_CAT_FALLBACK=1` |
