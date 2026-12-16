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
# Usage: run_gpu_unit_tests.sh [multi_gpu | exclusive_host]
#   (none)     the tests marked neither multi_gpu nor exclusive_host, over one
#              pytest-xdist worker
#              per GPU, each worker started with HIP_VISIBLE_DEVICES set to its
#              own GPU. Tests are dealt out individually (--dist worksteal): one
#              file's tests may run on several workers at once. This is what CI
#              runs (.github/workflows/atom-gpu-unit-test.yaml).
#   multi_gpu  the tests marked multi_gpu(n), in one process that sees every
#              GPU. Not run by CI for now: run it by hand on a GPU host.
#   exclusive_host
#              the tests marked exclusive_host (and not multi_gpu), in one
#              process on the first visible GPU: timing that CPU contention
#              skews. Run it with nothing else on the host; CI runs it after
#              the parallel suites end.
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
  exclusive_host)
    exec python -m pytest tests/gpu -m "exclusive_host and not multi_gpu" \
      -v -rs \
      --junitxml="${REPORTS}/gpu-unit-report-exclusive-host.xml"
    ;;
  "")
    ;;
  *)
    echo "usage: $0 [multi_gpu | exclusive_host]" >&2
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

workers=()
for gpu in "${gpus[@]}"; do
  workers+=(--tx "popen//env:HIP_VISIBLE_DEVICES=${gpu}")
done

# -v: each test's line names its worker ([gwN]), so a failure's predecessors on
# that worker can be read from the log.
exec python -m pytest tests/gpu -m "not multi_gpu and not exclusive_host" \
  "${workers[@]}" --dist worksteal \
  -v -rs \
  --junitxml="${REPORTS}/gpu-unit-report.xml"
