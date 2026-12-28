#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Pretraining data for run_pretrain.sh: the DAPO-Math-17k parquet, deduplicated by problem, split into train and
# validation problems and tokenized with the checkpoint's tokenizer into Megatron indexed datasets.
#   RAW_DAPO=.../dapo-math-17k.parquet prepare_data.sh build   # once, offline: datasets to $RUNS_DIR/data
#   prepare_data.sh install                                     # on every node: copy them to $DATA_DIR
# build runs build_pretrain_data.py in $IMAGE (pyarrow, tokenizers and megatron.core importable) with the tokenizer
# of $CKPT_DIR.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHARED_DATA=${RUNS_DIR:?set RUNS_DIR to a directory every node shares}/data
FILES=(dapo_train_text_document.bin dapo_train_text_document.idx dapo_valid_text_document.bin
  dapo_valid_text_document.idx manifest.json)

case ${1:-} in
build)
  : "${IMAGE:?set IMAGE}" "${CKPT_DIR:?set CKPT_DIR}"
  [ -f "${RAW_DAPO:-}" ] || { echo "set RAW_DAPO to the DAPO-Math-17k parquet file" >&2; exit 1; }
  # shellcheck source=pretrain_common.sh
  source "$SCRIPT_DIR/pretrain_common.sh"
  megatron_docker_args
  mkdir -p "$SHARED_DATA"
  docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp "${megatron_args[@]}" \
    -v "$(dirname "$RAW_DAPO"):/raw:ro" -v "$CKPT_DIR:/model:ro" -v "$SCRIPT_DIR:/scripts:ro" -v "$SHARED_DATA:/data" \
    --entrypoint bash "$IMAGE" -c \
    'export PYTHONPATH="${MEGATRON_PATH:-/workspace/Megatron-LM}${PYTHONPATH:+:$PYTHONPATH}"
     exec python3 -B /scripts/build_pretrain_data.py "$@"' _ \
    --parquet "/raw/$(basename "$RAW_DAPO")" --tokenizer /model --out /data
  (cd "$SHARED_DATA" && sha256sum "${FILES[@]}" > SHA256SUMS)
  cat "$SHARED_DATA/SHA256SUMS"
  ;;
install)
  : "${DATA_DIR:?set DATA_DIR to the node-local data directory}"
  mkdir -p "$DATA_DIR"
  for f in "${FILES[@]}" SHA256SUMS; do cp "$SHARED_DATA/$f" "$DATA_DIR/$f"; done
  (cd "$DATA_DIR" && sha256sum -c SHA256SUMS)
  ;;
*)
  echo "usage: $0 build | install" >&2
  exit 2
  ;;
esac
