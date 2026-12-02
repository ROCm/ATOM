# Test AtomRL

AtomRL has two layers of tests: pytest suites that run in minutes, and the example regression suite that trains real models against recorded references.

## Unit tests

Run inside the development or release image, from `ATOM/atomrl`:

```bash
python3 -m pytest tests/unit tests/atomrl -q -p no:cacheprovider -rfE
```

From the ATOM repository root, the CPU job in CI runs `python -m pytest atomrl/tests/unit`.

`tests/unit` covers algorithms, architecture, engines, MoE, quantization, utilities and workers; `tests/atomrl` holds the GPU tests (for example fused MoE expert weight sync); `tests/integration`, `tests/e2e` and `tests/lumen` hold the slower suites. The `unit-tests` example runs the unit tests in the release image and judges them on the pytest summary:

```bash
bash examples/run.sh unit-tests
```

## Regression suite

```bash
bash examples/run.sh suite                       # t0 + t1, plus t2 when two hosts are configured
bash examples/run.sh suite --tier t1 --only 1,4,9
bash examples/run.sh suite --tier long --only flowgrpo-qwen-image-lumen
bash examples/run.sh check <id> --log <file>     # judge an existing log
bash examples/run.sh compare <results-A> <results-B>
```

| Tier | Contents | Time | Default |
|---|---|---|---|
| t0 | unit tests | 5–30 min | yes |
| t1 | one-node smokes | 1.5–2 h | yes |
| t2 | two-node smokes | 1 h | when the site file names two hosts |
| long | full-size runs, or any example with `--full` | hours to days | on request |

### Verdicts

| Verdict | Meaning |
|---|---|
| PASS | exit code 0, final step logged, no `Traceback` / `OutOfMemory` / `CUDA error` / `HSA_STATUS`, no weight-sync bucket that skipped tensors, every checked metric within tolerance |
| FAIL | any of the above violated |
| XFAIL / XPASS | the example carries a `known_issue` and failed / passed |
| SKIP | cannot run here: too few hosts, image or data missing, a capability the image lacks |
| ERROR | the environment got in the way: busy GPUs, a stalled log, a failed container |

The exit status is non-zero on any FAIL or ERROR, or if nothing completed; `--strict` adds SKIP.

## Adding an example

Each example directory carries an `examples.yaml` with its ids, tier, hardware, commands and reference metrics. The format and the rules for recording references are in [`examples/harness/README.md`](https://github.com/ROCm/ATOM/blob/main/atomrl/examples/harness/README.md).
