# Test Lumen

Lumen's tests live in [`atomrl/tests/lumen`](https://github.com/ROCm/ATOM/tree/main/atomrl/tests/lumen), split by package: `core`, `env`, `models`, `modules`, `ops`, `patches`, `quantize` and `utils`. Most need an AMD GPU; a CPU-safe subset runs in CI on every change.

## On a GPU

`atomrl/lumen/build.sh` builds `lumen/tests:latest` from `Dockerfile.lumen` and runs the operator tests in it on one GPU:

```bash
cd atomrl/lumen
bash build.sh                       # pytest tests/ops/ -v --tb=short
bash build.sh -k attention          # extra arguments go to pytest
HIP_VISIBLE_DEVICES=3 bash build.sh
```

Inside a Lumen or AtomRL image, run any part of the suite directly from the ATOM checkout:

```bash
PYTHONPATH=atomrl python -m pytest atomrl/tests/lumen/quantize -q
```

## In CI

The [AtomRL and Lumen CI](https://github.com/ROCm/ATOM/actions/workflows/atomrl-unit-tests.yaml) workflow classifies each change and runs:

- **Lumen CPU** — CPU-safe Lumen coverage, including the patch registry, its CLI, launcher parity and the training-stack policy tests;
- **AtomRL CPU** — `atomrl/tests/unit`;
- **Verify wheel** — builds and inspects the `atomrl` wheel.

The README-case shard runs runbook recipes in the latest-source `Dockerfile.lumen` image.

## Before submitting a change

Run runbook rows **1, 6, 10, 12 and 13** ({doc}`/lumen/examples/runbook`). Together they cover BF16, FP8 delayed, FP8 blockwise, MXFP4 and the FSDP path; compare step time and loss with the reference table. Run the remaining rows when you change their path.
