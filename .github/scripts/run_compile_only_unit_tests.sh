#!/usr/bin/env bash
# Run the ATOM compile-only unit test suite (tests/compile_only) and emit a
# JUnit report.
#
# tests/compile_only holds every unit test that needs the aiter / triton /
# FlyDSL stack but no GPU: kernels built for gfx950 and checked for what they
# compile to, none launched. It runs with no GPU visible, and
# tests/compile_only/conftest.py makes capability queries see no devices.
# It rejects PyTorch initialization and low-level driver probes during the
# guarded collection and test hooks. The environment below supplies the arch
# and CU count so aiter and FlyDSL can build without running rocminfo.
#
# CI runs it beside the GPU suite in the same container
# (.github/workflows/atom-gpu-unit-test.yaml): the GPU suite keeps one worker
# per GPU, this one a fixed pool of workers. pytest-xdist starts its workers one
# after another and runs no test before every one has collected, so a worker
# per logical CPU spends most of the run starting up and starves the GPU
# suite's workers of CPU.
#
# Env:
#   COMPILE_ONLY_UNIT_TEST_REPORT_DIR  directory for the JUnit report
#                                      (default: .)
#   COMPILE_ONLY_UNIT_TEST_WORKERS     pytest-xdist workers (default: 32)
set -euo pipefail
ulimit -c 0

REPORTS="${COMPILE_ONLY_UNIT_TEST_REPORT_DIR:-.}"
mkdir -p "${REPORTS}"

exec env HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  ARCH=gfx950 FLYDSL_GPU_ARCH=gfx950 GPU_ARCHS=gfx950 \
  AITER_AOT_REPLAY=1 CU_NUM=256 \
  python -m pytest tests/compile_only \
  -n "${COMPILE_ONLY_UNIT_TEST_WORKERS:-32}" --dist worksteal \
  -rs \
  --junitxml="${REPORTS}/compile-only-unit-report.xml"
