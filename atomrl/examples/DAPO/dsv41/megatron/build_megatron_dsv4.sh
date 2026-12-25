#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Build the DeepSeek-V4-patched Megatron-Core that the DeepSeek-V4.1 training path imports:
#   base   /root/Megatron-LM/megatron of the pinned vime image (NVIDIA/Megatron-LM dev @ 1dcf0dafa
#          plus the image's own changes, megatron-core 0.16.0rc0)
#   patch  megatron_dsv4.patch (18 files: DSv4 config fields, hash routing, hyper-connection hooks,
#          expert-bias handling, FP32 gradient reduction through the TP copy)
# The result is checked against the digest of the tree the published runs used. Put <OUT> first
# on PYTHONPATH (ahead of the image's megatron-core).
#
#   bash build_megatron_dsv4.sh <OUT>
set -euo pipefail
out=${1:?usage: build_megatron_dsv4.sh <OUT>}
image=${MEGATRON_SRC_IMAGE:-vllm/vime-rocm@sha256:3de38e0566effb9d97e14cd2412fa97467db96401776afb71fd424b09d9dfda9}
want=387ccd54fadb2b3e1002539b2db61749caddfd8b5511e1eb4e40bc3700709c84
here=$(cd "$(dirname "$0")" && pwd)
[ -e "$out/megatron" ] && { echo "$out/megatron exists; remove it first" >&2; exit 1; }
mkdir -p "$out"
out=$(cd "$out" && pwd)
docker run --rm --user "$(id -u):$(id -g)" -v "$here:/patch:ro" -v "$out:/out" --entrypoint bash "$image" -c '
  set -euo pipefail
  tmp=$(mktemp -d)
  cp -a /root/Megatron-LM/megatron "$tmp/"
  find "$tmp" -name __pycache__ -prune -exec rm -rf {} +
  find "$tmp" -name "*.pyc" -delete
  cd "$tmp"
  git apply -p1 --whitespace=nowarn /patch/megatron_dsv4.patch
  find megatron -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > manifest
  cp -a megatron /out/
  cp manifest /out/.manifest
  sha256sum < manifest | cut -d" " -f1 > /out/.tree.sha256'
got=$(cat "$out/.tree.sha256")
[ "$got" = "$want" ] || { echo "tree sha256 $got != $want" >&2; exit 1; }
echo "megatron_dsv4 OK: $out"
