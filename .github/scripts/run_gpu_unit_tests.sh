#!/usr/bin/env bash
# Run the ATOM GPU unit test suite (tests/gpu) and emit a JUnit report.
#
# tests/gpu holds every unit test that needs a GPU;
# .github/scripts/run_compile_only_unit_tests.sh runs the tests that need the
# aiter / triton / FlyDSL stack but no GPU (tests/compile_only), and
# .github/scripts/run_unit_tests.sh every other test on a plain CPU runner. A
# host without the stack or a GPU fails this suite rather than skipping it
# (tests/gpu/conftest.py).
#
# Usage: run_gpu_unit_tests.sh [multi_gpu]
#   (none)     the tests not marked multi_gpu, over one pytest-xdist worker
#              per GPU, each worker started with HIP_VISIBLE_DEVICES set to its
#              own GPU. Tests are dealt out individually (--dist worksteal): one
#              file's tests may run on several workers at once. This is what CI
#              runs (.github/workflows/atom-gpu-unit-test.yaml).
#   multi_gpu  the tests marked multi_gpu(n), in one process that sees every
#              GPU. Not run by CI for now: run it by hand on a GPU host.
#
# The GPUs used are the caller's visible-device list when it sets one --
# HIP_VISIBLE_DEVICES, else CUDA_VISIBLE_DEVICES, the order HIP reads them in
# (HIP_VISIBLE_DEVICES=4,5,6,7: four workers, on GPUs 4..7) -- else every GPU
# torch sees. Core dumps are off: a GPU memory fault writes one per process,
# gigabytes each.
#
# Env:
#   GPU_UNIT_TEST_REPORT_DIR  directory for the JUnit report (default: .)
set -euo pipefail
ulimit -c 0

REPORTS="${GPU_UNIT_TEST_REPORT_DIR:-.}"
mkdir -p "${REPORTS}"

case "${1:-}" in
  multi_gpu)
    exec python -m pytest tests/gpu -m multi_gpu \
      -rs \
      --junitxml="${REPORTS}/gpu-unit-report-multi-gpu.xml"
    ;;
  "")
    ;;
  *)
    echo "usage: $0 [multi_gpu]" >&2
    exit 64
    ;;
esac

visible="${HIP_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}"
if [ -n "${visible}" ]; then
  IFS=, read -r -a gpus <<< "${visible}"
  for gpu in "${gpus[@]}"; do
    if [ -z "${gpu// /}" ]; then
      echo "run_gpu_unit_tests.sh: empty entry in the visible devices '${visible}'" >&2
      exit 64
    fi
  done
else
  count="$(python -c 'import torch; print(torch.cuda.device_count())')"
  gpus=()
  for ((gpu = 0; gpu < count; gpu++)); do
    gpus+=("${gpu}")
  done
fi
if [ "${#gpus[@]}" -lt 1 ]; then
  echo "run_gpu_unit_tests.sh: no GPU visible" >&2
  exit 1
fi

cache_root="${GPU_UNIT_TEST_CACHE_DIR:-${TMPDIR:-/tmp}/atom-gpu-unit-cache}"
mkdir -p "${cache_root}"

workers=()
worker_index=0
for gpu in "${gpus[@]}"; do
  worker_cache="${cache_root}/worker-${worker_index}"
  mkdir -p \
    "${worker_cache}/aiter" \
    "${worker_cache}/torchinductor" \
    "${worker_cache}/triton"
  workers+=(
    --tx
    "popen//env:HIP_VISIBLE_DEVICES=${gpu}//env:AITER_JIT_DIR=${worker_cache}/aiter//env:TORCHINDUCTOR_CACHE_DIR=${worker_cache}/torchinductor//env:TRITON_CACHE_DIR=${worker_cache}/triton"
  )
  worker_index=$((worker_index + 1))
done

# -v: each test's line names its worker ([gwN]), so a failure's predecessors on
# that worker can be read from the log.
exec python -m pytest tests/gpu -m "not multi_gpu" \
  "${workers[@]}" --dist worksteal \
  -v -rs \
  --junitxml="${REPORTS}/gpu-unit-report.xml"
