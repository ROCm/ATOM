# AtomRL third-party notices

AtomRL and Lumen are distributed under the repository's MIT license. That
license does not relicense incorporated or adapted sources. Apache-2.0 terms
are shipped in `LICENSE-APACHE`; each adapted file also carries its own SPDX,
upstream copyright, immutable source URL, and AMD modification notice.

## Lumen DeepSpeed integration

- Upstream: <https://github.com/ZhangDanyang-AMD/Lumen/tree/dev/deepspeed-support>
  at `cb64385c1143b17eeee6cf9183ea26138f487e75` (MIT)
- Upstream notice: Copyright (c) 2025, Advanced Micro Devices, Inc. All rights
  reserved. The MIT license text is included in `atomrl/LICENSE`.
- Adapted into:
  - `atomrl/atomrl/lumen/models/deepspeed.py`
  - `atomrl/atomrl/lumen/models/llama2/deepspeed/`
  - `atomrl/atomrl/lumen/models/llama31/deepspeed/`
  - related Lumen config, quantization, RoPE, attention, and SwiGLU integration

The ATOM adaptation preserves the upstream behavior while using ATOM package
paths, SPDX headers, public AITER APIs, and the repository's existing AITER
runtime rather than the upstream experiment branch's submodule revision.

## verl-derived sources

- Upstream: <https://github.com/verl-project/verl>
- Primary revision: `8357f1e0a7ce4c06dc970c2c637d49b33815f5cc`
- Historical source revisions retained for files removed upstream:
  - DAPO trainer: `246cac4ca6b0e3ce1009bc48aaa798689e0600af`
  - PPO Ray trainer: `ca439aa5afcfe913c075570a9cb3f0f83730904d`
- License: Apache-2.0

Files:

- `atomrl/atomrl/algorithms/advantage_estimators.py`
- `atomrl/atomrl/algorithms/dapo_sampling.py`
- `atomrl/atomrl/algorithms/kl_controller.py`
- `atomrl/atomrl/algorithms/loss_functions.py`
- `atomrl/atomrl/algorithms/rollout_correction.py`
- `atomrl/atomrl/data/sft_dataset.py`
- `atomrl/atomrl/engine/inference/bucketed_weight_transfer.py`
- `atomrl/atomrl/engine/inference/vllm_colocate_worker_ext.py`
- `atomrl/atomrl/engine/training/base_engine.py`
- `atomrl/atomrl/engine/training/fsdp_engine.py`
- `atomrl/atomrl/engine/training/fsdp_initialization.py`
- `atomrl/atomrl/engine/training/vllm_colocate_worker_ext.py`
- `atomrl/atomrl/rewards/math_reward.py`
- `atomrl/atomrl/trainer/metric_utils.py`
- `atomrl/atomrl/utils/fsdp_utils.py`
- `atomrl/atomrl/utils/lr_scheduler.py`
- `atomrl/atomrl/utils/seqlen_balancing.py`
- `atomrl/atomrl/utils/torch_functional.py`
- `atomrl/atomrl/utils/ulysses.py`
- `atomrl/atomrl/utils/vocab_parallel.py`
- `atomrl/atomrl/workers/base_worker.py`

`atomrl/atomrl/quantization/rollout_correction.py` is an AMD-authored MIT
compatibility module that only re-exports the Apache-2.0 implementation; it
does not copy the implementation.

## vLLM-derived weight-transfer code

- Upstream: <https://github.com/vllm-project/vllm>
- Revision: `fad09e8a1f51b31eba1f42ff5d651256c77a734d`
- License: Apache-2.0
- Source:
  `examples/offline_inference/rlhf_utils.py`
- Local file:
  `atomrl/atomrl/engine/inference/bucketed_weight_transfer.py`

The file preserves both verl and vLLM provenance and is not relicensed as MIT.

## VeOmni-derived example configurations

- Upstream: <https://github.com/ByteDance-Seed/VeOmni>
- Revision: `573848a00fcd7329c2411346c6f4a983e9f67e3f`
- License: Apache-2.0

Files:

- `atomrl/lumen/examples/perf-veomni/qwen_image_1024.yaml`
- `atomrl/lumen/examples/perf-veomni/qwen_image_smoke.yaml`
- `atomrl/lumen/examples/perf-veomni/wan_video.yaml`

## SGLang-derived model-name remapping

- Upstream: <https://github.com/sgl-project/sglang>
- Revision: `88c10654aedd7d3cc8ae7f16699020aff53efee0`
- License: Apache-2.0
- Copyright: SGLang Team 2023-2024
- Source:
  `python/sglang/srt/models/deepseek_v4.py`
- Local file:
  `atomrl/lumen/examples/dsv4/tools/param_name_remap.py`

## MILES-derived launch arguments

- Upstream: <https://github.com/radixark/miles>
- Revision: `9437366e0aa3a25294720f70d18b081067595f85`
- License: Apache-2.0
- Copyright: RadixArk, Inc. 2025; includes software attributed to Zhipu AI 2025
- Source:
  `scripts/models/deepseek-v4-flash.sh`
- Local file:
  `atomrl/lumen/examples/dsv4/dsv4_flash_megatron_args.sh`

`atomrl/tests/lumen/models/dsv4/test_miles_qat_forward_semantics.py` is an
AMD-authored behavioral compatibility test. It inspects local source behavior
and does not copy MILES implementation code.

## Megatron-LM-derived FP8 fake quantization

- Upstream: <https://github.com/PeterYang12/Megatron-LM>
- Revision: `5968896c17df62e9ee4b0abd30f83a2a17ef162c`
- License: BSD-3-Clause
- Copyright: NVIDIA CORPORATION 2026
- Source:
  `megatron/core/fp8_fake_quant.py`
- Local files:
  - `atomrl/atomrl/lumen/ops/dsv4/fp8_fake_quant.py`
  - `atomrl/tests/lumen/models/dsv4/test_fp8_rollout_format.py` (reference
    copy)

## Megatron-Bridge-derived FP8 weight export reference

- Upstream: <https://github.com/PeterYang12/Megatron-Bridge>
- Revision: `658c695c560b5cfcb6ccfedc35bf9d3f6f747ffe`
- License: Apache-2.0
- Copyright: NVIDIA CORPORATION 2026
- Source:
  `src/megatron/bridge/models/conversion/quantization_utils.py`
- Local file:
  `atomrl/tests/lumen/models/dsv4/test_fp8_rollout_format.py` (reference
  copy)

The file headers reproduce the BSD-3-Clause conditions and disclaimer of the
Megatron-LM notice.

## DeepSeek-V4.1-Flash model code

- Upstream: <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash>
- Revision: `314113f8a7dadb388215396ba5fbee2c610a04d6`
- License: MIT
- Copyright: `Copyright (c) 2023 DeepSeek`
- Source: `inference/`, and the top-level `config.json`
- Local files:
  - `atomrl/atomrl/models/deepseek_v41/engram.py` (adapted)
  - `atomrl/atomrl/models/deepseek_v41/model.py` (adapted)
  - `atomrl/tests/unit/models/deepseek_v41/reference/` (test copy, with the
    license text in `LICENSE`)
  - `atomrl/tests/unit/models/deepseek_v41/fixtures/config.json` (test copy of
    `config.json`)

## Lumen-RL plugin adapter updates

- Upstream: <https://github.com/ZhangDanyang-AMD/Lumen-RL>
- Revision: `1e42e9238517e1675447f21c9d90c31959b4e488`
- License: MIT
- Copyright: `Copyright (c) 2026 ZhangDanyang-AMD`

The AtomRL framework adapters under `atomrl/atomrl/plugin/` and the plugin
validation assets under `atomrl/examples/plugin/` adapt the lifecycle,
checkpoint reload, and host hook interfaces from this revision. File headers
preserve the upstream copyright and identify subsequent AMD modifications.

## Container-only third-party distributions

`atomrl/lumen/examples/dsv4/prepare_bootstrap.sh` can copy installed Python
distributions from a user-selected bootstrap image. The package list is in
`atomrl/lumen/examples/dsv4/miles_overlay_packages.txt`. The copy operation
preserves each distribution's matching `.dist-info` directory, including its
license metadata, and writes `THIRD_PARTY_IMAGE_SOURCES` with the selected
image/container and copied distributions.

`atomrl/examples/GRPO/docker/Dockerfile` also copies bootstrap runtime
components from the image selected by `DSV4_BOOTSTRAP_IMAGE`. Those components
remain under their own licenses; the image build records the source image and
in-tree source revisions in `/workspace/SOURCE_VERSIONS`.
