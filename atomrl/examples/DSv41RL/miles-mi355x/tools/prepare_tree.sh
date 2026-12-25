#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Build the patched source tree driver/run_node.sh runs, for one LEVEL. Run inside the base image (README.md,
# "Environment") on each node, or once on shared storage; the GPU is not needed but the ROCm toolchain is (HIP
# builds of torch_memory_saver and SGLang's AOT kernels, gfx950).
#
# Inputs (pristine upstream sources; patches/BASELINE.sha256 checks every file the patches touch):
#   MILES_SRC     Miles dd96382ca (the source tree of the radixark/miles:deepseek-v41 image)
#   SGLANG_SRC    SGLang 4e7e72c50 (same image; the repository root, with python/sglang)
#   MEGATRON_SRC  radixark/Megatron-LM 8c1e05747eb612b382df2632783df5c83a853646
#   MBRIDGE_SRC   ISEEKYAN/mbridge 89eb10887887bc74853f89a4de258c0702932a1c
#   TMS_SRC       fzyzcjy/torch_memory_saver f05a8754daf68238d54e4cf31cb3ba866684bbaf
# Usage: prepare_tree.sh LEVEL OUT   (LEVEL as in driver/miles_cmd.py; OUT must not exist)
set -euo pipefail
LEVEL=${1:?LEVEL}
OUT=${2:?OUT}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
P=$HERE/patches
: "${MILES_SRC:?}" "${SGLANG_SRC:?}" "${MEGATRON_SRC:?}" "${MBRIDGE_SRC:?}" "${TMS_SRC:?}"
case "$LEVEL" in prefix | hwqfix | L1 | L2 | L3 | L4 | D22) ;; *) echo "unknown LEVEL $LEVEL" >&2; exit 2 ;; esac
test ! -e "$OUT"
mkdir -p "$OUT"
cp -a "$MILES_SRC" "$OUT/miles"
cp -a "$SGLANG_SRC" "$OUT/sglang"
cp -a "$MEGATRON_SRC" "$OUT/megatron"
cp -a "$MBRIDGE_SRC" "$OUT/mbridge"
cp -a "$TMS_SRC" "$OUT/tms"
(cd "$OUT" && sha256sum --quiet -c "$P/BASELINE.sha256")

apply() { (cd "$OUT/$1" && patch -p1 --forward --quiet <"$P/$2"); }
apply miles miles/0001-mi355x-port-and-step-events.patch
apply sglang sglang/0001-mi355x-port-and-step-events.patch
apply megatron megatron/0001-tp1-grad-buffer-release-before-alloc.patch
apply tms torch_memory_saver/0001-hip-reacquire-address-on-pause.patch
# The platform fix's second half: every level from hwqfix on reads the weights onto the actor's own GPU.
if [ "$LEVEL" != prefix ]; then apply mbridge mbridge/0001-read-weights-onto-own-device.patch; fi
# FP32 master weights in host memory: the first port and the HWQ-fix runs had it, L1 is Miles' stock NVMe store,
# L2 and above add it back.
if [ "$LEVEL" != L1 ]; then apply miles miles/0002-fp32-main-in-host-memory.patch; fi

# Python packages the base image lacks, installed beside the sources (the versions the measured runs used).
mkdir "$OUT/deps"
python3 -m pip install --no-cache-dir --no-deps --target "$OUT/deps" \
  orjson==3.13.0 tile_kernels==1.0.0 pybase64==1.5.3 blake3==1.0.9 zstandard==0.25.0 xxhash==3.7.1 blobfile==4.0.0 \
  pylatexenc==3.0a33 partial-json-parser==0.2.1.1.post7 fastsafetensors==0.5.0 \
  transformers==5.12.1 tokenizers==0.22.2 sglang-router==0.3.2 \
  absl-py==2.5.1 distro==1.9.0 easydict==1.15 gguf==0.19.0 gitdb==4.0.12 gitpython==3.2.1 kubernetes-asyncio==37.3.0 \
  markdown==3.11.4 openai-harmony==0.0.4 polars==1.42.1 polars-runtime-32==1.42.1 psycopg==3.3.10 \
  psycopg-binary==3.3.10 qwen-vl-utils==0.0.14 sentry-sdk==3.1.0 smmap==5.0.3 soundfile==0.13.1 tensorboard==2.22.0 \
  tensorboard-data-server==0.7.2 wandb==0.31.3 werkzeug==3.1.9
# Miles' own ROCm patch for tile_kernels (docker/amd_patch/latest in the Miles tree).
patch -p1 -d "$OUT/deps" --quiet <"$OUT/miles/docker/amd_patch/latest/tile_kernels.patch"

# torch_memory_saver for HIP, built in place (its hook libraries sit next to the package).
(cd "$OUT/tms" && python3 setup.py build_ext --inplace --force >"$OUT/tms-build.log" 2>&1)
ls "$OUT"/tms/torch_memory_saver_hook_mode_{preload,torch}.abi3.so

# SGLang's own AOT kernels (sgl_kernel) for gfx950, from the same SGLang tree.
k=$OUT/sgl-kernel-build
mkdir "$k"
cp -r "$OUT"/sglang/python/sglang/kernels/aot/{csrc,include,python,setup_rocm.py} "$k/"
cp "$OUT/sglang/python/sglang/kernels/aot/pyproject_rocm.toml" "$k/pyproject.toml"
(cd "$k" && MAX_JOBS=${MAX_JOBS:-5} AMDGPU_TARGET=gfx950 PYTORCH_ROCM_ARCH=gfx950 \
  python3 setup_rocm.py build_ext --inplace >"$OUT/sgl-kernel-build.log" 2>&1)
cp -r "$k/python/sgl_kernel" "$OUT/deps/"
PYTHONPATH=$OUT/deps python3 -c 'import sgl_kernel; print("sgl_kernel", sgl_kernel.__file__)'
echo "tree ready: $OUT ($LEVEL)"
