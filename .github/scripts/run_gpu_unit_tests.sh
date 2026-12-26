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
# The ROCm 10 image sets 0, under which torch.profiler records no GPU kernels.
export ROCPROFILER_REGISTER_ENABLED=1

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

workers=()
for gpu in "${gpus[@]}"; do
  workers+=(--tx "popen//env:HIP_VISIBLE_DEVICES=${gpu}")
done

# -v: each test's line names its worker ([gwN]), so a failure's predecessors on
# that worker can be read from the log.
# The log is also kept: a test's PASSED line in it, written before its worker
# crashed, is read below (the JUnit report can fold that pass into the crash).
log="${REPORTS}/gpu-unit-tests.log"
status=0
python -m pytest tests/gpu -m "not multi_gpu" \
  "${workers[@]}" --dist worksteal \
  -v -rs \
  --junitxml="${REPORTS}/gpu-unit-report.xml" 2>&1 | tee "${log}" || status=$?
if [ "${status}" -eq 0 ]; then
  exit 0
fi

# TEMPORARY -- remove once the CI image moves to ROCm 10.3 (ROCm/ATOM#3534).
# The 7.2.4 HIP runtime has a use-after-free in its graph activity reporting:
# a ROCr signal-handler thread reads a freed graph's kernel names, which
# segfaults the xdist worker under whatever graph test it is running. The
# test itself is not at fault (upstream fix: ROCm/rocm-systems#6897, #8400;
# in therock 10.2+, not backported to 7.2). A test whose worker crashed after
# the log shows it PASSED (the crash came in its teardown or later) counts as
# passed; any other crashed test is run again, alone, in its own process. The
# suite passes only when every failure was such a crash and every crashed
# test passed before it or on its rerun; an ordinary failure or error still
# fails it.
mapfile -t crashed < <(python - "${REPORTS}/gpu-unit-report.xml" <<'PY'
import re
import sys
import xml.etree.ElementTree as ET

crash = re.compile(r"worker '[^']+' crashed while running '([^']+)'")
crashed, other = [], 0
for case in ET.parse(sys.argv[1]).iter("testcase"):
    for result in case:
        if result.tag not in ("failure", "error"):
            continue
        text = (result.get("message") or "") + "\n" + (result.text or "")
        match = crash.search(text)
        if match:
            crashed.append(match.group(1))
        else:
            other += 1
if other:
    # An ordinary failure: nothing to rerun, the suite fails as it stands.
    sys.exit(0)
for nodeid in dict.fromkeys(crashed):
    print(nodeid)
PY
)
if [ "${#crashed[@]}" -eq 0 ]; then
  exit "${status}"
fi

echo "::warning::${#crashed[@]} GPU unit test(s) crashed their xdist worker (HIP 7.2.4 graph use-after-free)"
status=0
index=0
for nodeid in "${crashed[@]}"; do
  # The -v line "[gwN] [ xx%] PASSED <nodeid>": the test's call passed.
  if awk -v id="${nodeid}" '{ sub(/\r$/, "") } NF >= 2 && $(NF-1) == "PASSED" && $NF == id { found = 1 } END { exit !found }' "${log}"; then
    echo "::warning::crashed after it passed, counted as passed: ${nodeid}"
    continue
  fi
  index=$((index + 1))
  echo "::group::rerun ${index}/${#crashed[@]}: ${nodeid}"
  if HIP_VISIBLE_DEVICES="${gpus[0]}" python -m pytest "${nodeid}" -p no:cacheprovider -v -rs \
      --junitxml="${REPORTS}/gpu-unit-report-rerun-${index}.xml"; then
    echo "::endgroup::"
    echo "::warning::rerun passed: ${nodeid}"
  else
    echo "::endgroup::"
    echo "::error::rerun failed: ${nodeid}"
    status=1
  fi
done
exit "${status}"
