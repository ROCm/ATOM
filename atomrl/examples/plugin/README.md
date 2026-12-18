# AtomRL plugin examples

AtomRL's training engines and ATOM rollout plugged into external RL frameworks
on 8 AMD GPUs. Each host gets the same smoke, a port of
`examples/DAPO/configs/dapo_qwen3moe_a3b_ray_vllm_verlref_4k_smoke.yaml`:
3 DAPO steps on Qwen3-30B-A3B-Base, 8 prompts × 16 samples, 2k prompt / 4k
response, clip 0.2/0.28, overlong penalty 512, token-level TIS 2.0.

| Framework | Pin | Actor | Rollout | Weight sync |
|---|---|---|---|---|
| [verl](verl/README.md) | `0.10.0` | `atomrl_fsdp2` engine | `atom` rollout replica | naive checkpoint engine → rank-0 safetensors → ATOM reload |
| [vime](vime/README.md) | `a29de73` | Megatron model provider + Lumen hooks | ATOM rollout function | host HF disk export → ATOM reload |
| [miles](miles/README.md) | `5427991` (Megatron `e82afba`) | Megatron model provider + Lumen hooks | ATOM rollout function | `export_hf` to `/dev/shm` → ATOM reload |
| [slime](slime/README.md) | `8ec3d9e` | Megatron model provider + Lumen hooks | ATOM rollout function | host HF disk export → ATOM reload |

```bash
bash examples/run.sh verl-plugin-dapo-qwen3moe-a3b-atom-verlref-4k-smoke
bash examples/run.sh vime-plugin-dapo-qwen3moe-a3b-atom-verlref-4k-smoke
bash examples/run.sh miles-plugin-dapo-qwen3moe-a3b-atom-verlref-4k-smoke
bash examples/run.sh slime-plugin-dapo-qwen3moe-a3b-atom-verlref-4k-smoke
```

The Megatron hosts share one launcher, `megatron_dapo_atom_smoke.sh`. With
`ATOMRL_PLUGIN_ROLLOUT=atom`, trainer rank 0 starts a named Ray actor
(`atomrl-atom-rollout-<ray job id>`) that colocates one ATOM replica per trainer GPU; the
host's own inference engines are disabled. The rollout function sends one
request per prompt group and keeps oversampling until the DAPO filter has
filled the batch.

| Variable | Default | Meaning |
|---|---|---|
| `ATOMRL_PLUGIN_ROLLOUT` | unset | `atom` starts the ATOM rollout service from `custom_megatron_init` |
| `ATOMRL_PLUGIN_ATOM_TP` | host engine size | ATOM tensor parallel size per replica |
| `ATOMRL_PLUGIN_ATOM_MAX_NUM_SEQS` | host value | ATOM `max_num_seqs` |
| `ATOMRL_PLUGIN_ATOM_GPU_MEMORY_UTILIZATION` | host value | ATOM KV-cache memory fraction |
| `ATOMRL_PLUGIN_ATOM_MAX_CONCURRENCY` | `64` | in-flight requests per ATOM replica |
| `ATOMRL_PLUGIN_ATOM_SLEEP` | `0` | `1` releases ATOM memory between rollouts |
| `ATOMRL_PLUGIN_WEIGHT_DIR` | `/dev/shm/atomrl-plugin-weights` | HF snapshot directory for Megatron-host weight sync |
| `ATOMRL_SHARED_WEIGHT_DIR` | `/dev/shm/atomrl-verl-weights` | safetensors staging directory for verl weight sync |
| `ATOMRL_PLUGIN_MAX_SAMPLING_ROUNDS` | `10` | dynamic-sampling rounds before failing |
| `ATOMRL_PLUGIN_OVERLONG_BUFFER_LEN` / `_PENALTY` | `512` / `1.0` | DAPO overlong reward shaping |

Pinned framework validation is isolated from the public image and public unit
suite:

```bash
bash atomrl/examples/plugin/test.sh
```

Design: [docs/plugin-integration.md](../../docs/plugin-integration.md). Plugin code:
[atomrl/plugin/](../../atomrl/plugin/README.md).
