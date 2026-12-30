# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Host: select the same Megatron source for data preparation and training.
megatron_docker_args() {
  megatron_args=()
  if [ -n "${MEGATRON_DIR:-}" ]; then
    [ -f "$MEGATRON_DIR/megatron/core/__init__.py" ] || {
      echo "MEGATRON_DIR=$MEGATRON_DIR is not a prepared Megatron-LM tree" >&2
      exit 1
    }
    MEGATRON_PATH=${MEGATRON_PATH:-/workspace/Megatron-LM}
    megatron_args+=(-v "$MEGATRON_DIR:$MEGATRON_PATH:ro")
  fi
  # Otherwise keep the image's MEGATRON_PATH and PYTHONPATH unless explicitly overridden.
  if [ -n "${MEGATRON_PATH:-}" ]; then megatron_args+=(-e MEGATRON_PATH="$MEGATRON_PATH"); fi
}

# The torch_dist checkpoint layout used both to publish and to restore metadata.
tracker=latest_checkpointed_iteration.txt
checkpoint_iteration() {
  local step
  step=$(cat "$1/$tracker") || return 1
  [[ $step =~ ^[1-9][0-9]*$ ]] || { echo "invalid checkpoint tracker in $1" >&2; return 1; }
  printf 'iter_%07d' "$step"
}

# Megatron runs make in its source directory on global rank 0. Give each node
# writable modules and discard binaries built for a different Python ABI.
copy_megatron_modules() {
  local source_dir=$1
  MEGATRON_PATH=$(mktemp -d /tmp/Megatron-LM.XXXXXXXX)
  export MEGATRON_PATH
  cp -RL "$source_dir"/megatron "$source_dir"/*.py "$MEGATRON_PATH/"
  chmod u+w "$MEGATRON_PATH/megatron/core/datasets"
  rm -f "$MEGATRON_PATH"/megatron/core/datasets/helpers_cpp*.so
}

# The container shell is PID 1. Forward shutdown to torchrun and keep the
# signal status even if torchrun handles it and returns success.
stop_training() {
  trap '' HUP INT TERM
  if [ -n "$trainer" ]; then
    kill -TERM "$trainer" 2>/dev/null || true
    wait "$trainer" || true
  fi
  exit "$1"
}

run_training() {
  # EXIT can run after Bash has unwound the function's local variables.
  training_log=$1
  local publish=$2 trainer=
  shift 2
  trap 'echo "$?" > "$training_log.exit"' EXIT
  trap 'stop_training 129' HUP
  trap 'stop_training 130' INT
  trap 'stop_training 143' TERM
  exec > "$training_log.log" 2>&1

  copy_megatron_modules "${MEGATRON_PATH:-/workspace/Megatron-LM}"
  export PYTHONPATH="/workspace/ATOM/atomrl:$MEGATRON_PATH${PYTHONPATH:+:$PYTHONPATH}"
  (
    cd "$MEGATRON_PATH/megatron/core/datasets"
    make
    python3 -c 'import helpers_cpp'
  )
  torchrun "$@" &
  trainer=$!
  wait "$trainer"
  trainer=

  # Only the last rank logs iterations. Reject a clean but premature exit
  # before publishing a checkpoint, including a signal sent only to torchrun.
  if [ -n "${EXPECTED_STEP:-}" ] && ! grep -Eq " iteration +${EXPECTED_STEP}/" "$training_log.log"; then
    echo "training ended before the expected iteration $EXPECTED_STEP" >&2
    exit 1
  fi

  if [ -n "$publish" ]; then
    local iter
    cd /ckpt
    iter=$(checkpoint_iteration .)
    mkdir -p "${publish%/*}"
    mkdir "$publish"
    cp --parents "$iter"/{common.pt,metadata.json,.metadata} "$publish/"
    # The tracker is the readiness signal: never expose it on a failed or partial copy.
    cp "$tracker" "$publish/.tracker"
    mv "$publish/.tracker" "$publish/$tracker"
  fi
  exit 0
}
