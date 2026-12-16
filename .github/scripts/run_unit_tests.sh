#!/usr/bin/env bash
# Run the ATOM native, non-GPU unit test suite and emit a JUnit report.
#
# Scope: pure-Python unit tests that run on a plain runner (CPU torch, no GPU,
# no aiter/MoRIIO native libs). Four paths are excluded here because they
# cannot run in this environment:
#   - tests/gpu/                               : the GPU unit suite, every test
#       that needs a GPU (.github/scripts/run_gpu_unit_tests.sh runs it on a
#       GPU runner).
#   - tests/compile_only/                      : the compile-only unit suite,
#       every test that needs the aiter / triton / FlyDSL stack but no GPU
#       (.github/scripts/run_compile_only_unit_tests.sh runs it beside the
#       GPU suite).
#   - tests/plugin/                            : sglang/vllm/rtpllm plugin
#       tests (next-stage work). They also install module-level sys.modules
#       stubs at import time that would leak into and break native tests.
#   - tests/entrypoints/test_openai_server.py  : integration test that spawns a
#       real ATOM server and blocks on wait_for_ready; needs a GPU + model.
#
# A test that needs an optional library this runner does not install
# (Mooncake, LMCache, vLLM, SGLang, a MoRI UMBP build) self-skips via an
# importorskip guard, so it shows up as a visible SKIP rather than an error.
#
# The tests run in pytest-xdist worker processes, one per logical CPU by
# default (`auto` counts physical cores: 2 on a 4-vCPU GitHub runner), each
# test going to whichever worker is free.
#
# Env:
#   UNIT_TEST_REPORT   JUnit XML output path (default: unit-report.xml)
#   UNIT_TEST_WORKERS  pytest-xdist workers (default: logical, one per
#                      logical CPU)
#   UNIT_TEST_SHARD    i/n: collect and run only shard i of n, whole files
#                      split by tests/unit_test_file_durations.json
#                      (tests/unit_test_shard.py); unset runs every file
set -euo pipefail

REPORT="${UNIT_TEST_REPORT:-unit-report.xml}"

python -m pytest tests/ \
  --ignore=tests/gpu \
  --ignore=tests/compile_only \
  --ignore=tests/plugin \
  --ignore=tests/entrypoints/test_openai_server.py \
  -n "${UNIT_TEST_WORKERS:-logical}" --dist worksteal \
  -rs \
  --junitxml="${REPORT}"
