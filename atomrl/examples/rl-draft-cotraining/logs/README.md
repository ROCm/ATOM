# Raw logs and provenance

Raw trainer logs are intentionally excluded from git. `run_benchmark.sh`
creates `logs/<UTC>-<arm>-<scale>/trainer.log` without overwriting an earlier
run and records the full log SHA-256 in the matching
`results/runs/<UTC>-<arm>-<scale>/metadata.json`.

The verified source files have these full SHA-256 values and log byte counts:

| Run | Log SHA-256 | Config SHA-256 | Log bytes |
|---|---|---|---:|
| release-4K AR | `95ccacceb58811936a497407e83479c7b747e4639b6f7f32a0945202a103535e` | `93bde0ed598cc5644673e9a98a7c6b3cdc50fb27c3849fde24508f216d62495b` | 272658 |
| release-4K DSpark | `d12454f042929fcb7e7eb82b1699fd8307a66b151734cef8c9d056e26899b737` | `7dbd571a4fc2158fd8f262032418ed30fb1d6d29bf7cb7dbf7a53778967b9399` | 386629 |
| paper-aligned AR | `ddd0351e9a810b4c3d35c123289d58fe7efe38a2a02decaf081543248a524c1d` | `43b57ca13f8143de4727d745cb2eac8ed0059a19df12175a9717adf355974219` | 1208032 |
| paper-aligned DSpark | `358945386d8e5fe3486f05b8bd5f1a933c87ca9132882d4dae2cfebad9d04d2b` | `0169959b9bd4513f017a8bf70fc6de20d758234df35898fdcd8b8aea12295f07` | 1322288 |
| fixed-prompts32 | `2630a22335dbe9d7582241977b0b816ecffd54a75d0f93a43cdef429ce5e6c2e` | `3c39399703de836308992a71e33a24a757196c7211071bb527dac54f7cd1f6da` | 1015312 |

[`results/provenance.json`](../results/provenance.json) records the source
commits/patches, 8× MI350X hardware, container image, remote raw paths, W&B
run IDs/URLs, and strict summary-generation commands.

Verified W&B runs in project
[`danyzhan-amd/ATOMRL`](https://forge.coreweave.com/wandb/danyzhan-amd/ATOMRL),
group `qwen3-8b-dspark-cotrain-mi350x`:

- [release4k-ar-bf16](https://forge.coreweave.com/wandb/danyzhan-amd/ATOMRL/runs/jh8z1wbl)
- [release4k-dspark-bf16](https://forge.coreweave.com/wandb/danyzhan-amd/ATOMRL/runs/tc3ktqsf)
- [paper20k-ar-bf16](https://forge.coreweave.com/wandb/danyzhan-amd/ATOMRL/runs/xjlsi90s)
- [paper20k-dspark-bf16](https://forge.coreweave.com/wandb/danyzhan-amd/ATOMRL/runs/it9ofu81)
- [fixed-prompts32](https://forge.coreweave.com/wandb/danyzhan-amd/ATOMRL/runs/2bzs30oh)
  (the existing W&B run retains legacy name `paper20k-dspark-fixed32`)

Example:

```bash
export WANDB_API_KEY=...
python scripts/upload_wandb.py \
  --project atomrl-draft-cotraining --group paper-aligned \
  --name dspark-full --log logs/<run>/trainer.log \
  --config configs/paper_aligned_dspark_bf16.yaml \
  --summary results/<run-summary>.json \
  --metadata results/runs/<run>/metadata.json
```

Credentials are read by W&B from the environment and are never accepted as
arguments, copied into metadata, or printed by these scripts.
