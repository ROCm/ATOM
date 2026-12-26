# AtomRL release validation

Results behind the reference values in
[`examples/docs/08-release.md`](../examples/docs/08-release.md) §8.5 and the catalog in
[`examples/README.md`](../examples/README.md). The historical example runs used
eight MI355X GPUs (gfx950) per node and seed 10086. The launcher
`examples/run.sh` judged the examples and read DAPO metrics at step 1.
Before 2026-11-17, `release/run_example.sh` used the same references and
tolerances. The image inspections and CPU install checks below are separate.

The catalog defaults to 261125. Run `bash examples/run.sh suite` from
`atomrl/` for today's suite. Add `--site <two-host site>` for the two-node
tier. The current suite also includes cases added after the 261125 results.

## Current release

The release recipe uses the dependencies from
`rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261209b` (image ID `dce01c330c81`),
with AITER moved from that image's `b50e5d39` to `9afd8548`. AITER `9afd8548`
includes ROCm/aiter#9702, which masks the ragged blockscale scale prefetches
whose out-of-bounds reads crashed DAPO examples 3 and 4 on gfx950. The
recipe's AITER step updates the inherited checkout in place when the SHA differs.
Building from a checkout installs that checkout's ATOM, AtomRL and Lumen sources.
When building from a `git archive` export, set `ATOM_COMMIT` to the exported
revision so the image records its source.

The 261209 build log (step 5/17, image ID `620f49fcd21c`) records
`export AITER_USE_SYSTEM_TRITON=1` before the editable install of AITER
`b50e5d39`. The 261209b image inherits that layer and updates the ATOM
checkout to `05d76146e` with the recipe changes. Its layer history shows
the same export and install.

The base (`rocm/atom-dev:vllm-v0.31.0-nightly_20261208`), the 261209 build
and 261209b all have Triton `3.9.0+amd.rocm7.2.0.git24d5394c` with identical
SHA-256 hashes of the installed Triton `RECORD` text after CRLF to LF conversion
(`72760d267bda4564e8f6f83c17bb900ee97395c853ea4b4e5268696bc14f8e17`).
On 2026-12-15, a CPU-only container started from 261209b ran the two
AITER pip commands from `docker/Dockerfile.release` in this change, with
`AITER_USE_SYSTEM_TRITON=1` and the image's own AITER checkout `b50e5d39`
already present. The installer reported that it kept the system Triton. Before
and after the editable install, the version and normalized hash matched the base above.
The raw `RECORD` SHA-256 was unchanged as well
(`ac4a03a23484beb544e2374cb0274dbd45b7481e03c4e48c98148fb8da439182`).
This checks the install on the existing release without rebuilding the image.

The release also retains FlyDSL 0.5.5 and `amd_mori_nightly` 1.2.6.dev20261206 from the base.
These checks used the existing images.

On 8 MI355X GPUs, the 261209b unit suite passed 1,454 tests with 11 skipped.
The quickstart also passed. Both checks used the AtomRL sources from the
261209b image. To select that image for `suite --tier t0` and
`run quickstart-grpo-qwen3-0.6b`, pass
`--image release=rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261209b`
to `examples/run.sh`. Use `--atomrl-src` to match the source revision.

### Results

On 2026-12-16, DAPO examples 1–7 and 9 were judged on 8 MI355X GPUs with the
261209b image after its AITER checkout was moved to `9afd8548` with the AITER
commands of `docker/Dockerfile.release`; Triton 3.9.0 and torch 2.10.0 stayed those
of the image. The move did not empty the image's `AITER_JIT_DIR`
(`/opt/atomrl/aiter-jit`), which still held five modules the 261209b image had
compiled for `b50e5d39` (`module_aiter_core`, `module_gemm_common`,
`module_quant`, `module_rmsnorm` and `module_rmsnorm_quant`), and these runs
loaded them. All eight pass, one run each. ATOM came from the image
(`05d76146e`, no `--atom-src`) and AtomRL from this change (`--atomrl-src`)
on main with ROCm/ATOM#4523.

| Example | Verdict | `k3_kl` | Reference | Δ | Wall clock |
|---|---|---|---|---|---|
| 1 DAPO Qwen3-8B, vLLM BF16 | PASS | 0.00119 | 0.00110 ±30% | +8.3% | 4.1 min |
| 2 DAPO Qwen3-8B, vLLM FP8 rollout | PASS | 0.00473 | 0.00481 ±30% | −1.7% | 2.8 min |
| 3 DAPO Qwen3-8B, FP8 end to end | PASS | 0.00367 | 0.00410 ±35% | −10.4% | 2.9 min |
| 4 DAPO Qwen3-8B, ATOM FP8 | PASS | 0.00284 | 0.00399 ±50% | −28.9% | 12.6 min |
| 5 DAPO Qwen3-8B, ATOM BF16 | PASS | 0.00119 | 0.000954 ±50% | +24.9% | 9.1 min |
| 6 DAPO Qwen3-30B-A3B, vLLM | PASS | 0.00153 | 0.00144 ±50% | +6.3% | 8.1 min |
| 7 DAPO Qwen3-30B-A3B, Megatron EP=8 | PASS | 0.00176 | 0.00161 ±50% | +9.2% | 7.8 min |
| 9 DAPO Qwen3-30B-A3B, ATOM | PASS | 0.00153 | 0.00153 ±50% | −0.2% | 17.3 min |

With the image's AITER `b50e5d39`, example 9's step-1 `k3_kl` was 0.00234 and
0.00236 in two runs, above its band; those runs used this change before its
rebase onto main.

On 2026-12-17, the move was repeated with those five modules and AITER's
`aiter/jit` kernels removed, so every AITER module was compiled at `9afd8548`
when first used (image `e07377ff32c4`). With AtomRL from this change, examples
3 and 4 ran on 8 MI355X GPUs, and example 8 and the fully async vLLM example on
two nodes of 8 MI355X GPUs connected by RoCE. All four pass, one run each. The
wall clocks include compiling the AITER modules.

| Example | Verdict | `k3_kl` | Reference | Δ | Wall clock |
|---|---|---|---|---|---|
| 3 DAPO Qwen3-8B, FP8 end to end | PASS | 0.00366 | 0.00410 ±35% | −10.8% | 4.3 min |
| 4 DAPO Qwen3-8B, ATOM FP8 | PASS | 0.00298 | 0.00399 ±50% | −25.4% | 13.4 min |
| 8 GRPO Qwen3-30B-A3B, two nodes | PASS | 0.000813 | 0.00082 ×/÷3 | −0.8% | 20.9 min |
| DAPO Qwen3-30B-A3B fully async, vLLM, two nodes | PASS | 0.00167 | 0.00156 ×/÷3 | +7.3% | 15.8 min |

On that image, the quick-start example did not reach its second step within a
10-minute budget, most of which went to compiling AITER modules, and the GPU
unit suite did not finish within 22 minutes.

The same day, that image was given the AITER kernels that
`release/precompile_kernels.sh` bakes, built at `9afd8548` (image
`746db4f70e99`), as the release recipe does after `build_image.sh`. With AtomRL
from this change, the t0 tier (the GPU unit suite), example 9 and the
quick-start example ran on 8 MI355X GPUs, one run each. Example 9 and the
quick-start example pass. The unit suite passed 2,218 tests, skipped 12 and
failed one: `tests/integration/test_lumen_attn_e2e.py` loads the model in
`/dev/shm/atomrl_weight_sync` when that directory holds a `config.json`, and an
earlier test of the suite had left a DeepSeek V4.1 configuration there, which
`AutoModelForCausalLM` does not accept. Run alone in a new container with
`MODEL_PATH` set to Qwen3-8B-Base, the test passes.

| Example | Verdict | `k3_kl` | Reference | Δ | Wall clock |
|---|---|---|---|---|---|
| t0 GPU unit suite | FAIL, 1 of 2,219 (see above) | | | | 34.0 min |
| 9 DAPO Qwen3-30B-A3B, ATOM | PASS | 0.00141 | 0.00153 ±50% | −7.8% | 18.4 min |
| Quick start, GRPO Qwen3-0.6B | PASS | | | | 15.4 min |

The same day, the four release-image examples of tiers t1 and t2 that the runs
above do not cover ran once each, with AtomRL from this change. The one-node
fully async vLLM example and the SDDD smoke ran on 8 MI355X GPUs on image
`746db4f70e99`. The two ATOM examples ran on two nodes of 8 MI355X GPUs
connected by RoCE, on the image whose AITER modules are compiled at `9afd8548`
when first used, built the same way on each node (`e07377ff32c4` and
`3a742416abe2`). All four pass, one run each. The wall clocks of the two-node
examples include compiling the AITER modules.

| Example | Verdict | `k3_kl` | Reference | Δ | Wall clock |
|---|---|---|---|---|---|
| DAPO Qwen3-30B-A3B fully async, vLLM, one node | PASS | 0.00164 | 0.00157 ×/÷3 | +4.3% | 12.9 min |
| SDDD Eagle3 smoke | PASS | loss 39.1, position 0: 13.5 | bounds 29–60, 10–20 | | 0.8 min |
| DAPO Qwen3-30B-A3B fully async, ATOM, two nodes | PASS | 0.00171 | 0.00157 ×/÷3 | +8.8% | 29.3 min |
| GRPO Qwen3-30B-A3B, ATOM, two nodes | PASS | 0.00184 | 0.0017 ×/÷3 | +8.4% | 30.4 min |

On 2026-12-17, the release recipe at `9d82aa8` (since then,
`docker/Dockerfile.release` and `release/` have changed only in this file and in
which commit `release/build_image.sh` records) was built without
GPUs with `release/build_image.sh` on its default base (registry digest
`sha256:d25fe72536cb…`) in 26 minutes, and given its AITER kernels with
`release/precompile_kernels.sh` (image `3ac805a6b8e5`). A first build stopped
in the AtomRL step: AtomRL's requirement `accelerate>=1.16`, added on main, let
pip replace the base's ROCm build of PyTorch with `2.16.0+cu132` from PyPI,
because the base's PyTorch requires a Triton build that the base does not ship,
and the Apex build then failed. The recipe now installs Accelerate and AtomRL
without their dependencies and stops if PyTorch changes. In the image, AITER is
at `9afd8548`, PyTorch `2.10.0+rocm7.2.4` and Triton 3.9.0 are the base's, and
ATOM and AtomRL are `9d82aa8`. With AtomRL from `9d82aa8`, examples 1, 2,
5, 6 and 7 ran on that image on 8 MI355X GPUs. Examples 1, 2, 5 and 6 pass, one
run each. Example 7 fails in both of its runs on its step-1 entropy, which is
below the catalog's band of 0.59–1.25; its `k3_kl` is inside its band.

| Example | Verdict | `k3_kl` | Reference | Δ | Wall clock |
|---|---|---|---|---|---|
| 1 DAPO Qwen3-8B, vLLM BF16 | PASS | 0.00107 | 0.00110 ±30% | −2.6% | 3.9 min |
| 2 DAPO Qwen3-8B, vLLM FP8 rollout | PASS | 0.00476 | 0.00481 ±30% | −1.0% | 3.8 min |
| 5 DAPO Qwen3-8B, ATOM BF16 | PASS | 0.00107 | 0.000954 ±50% | +11.7% | 9.1 min |
| 6 DAPO Qwen3-30B-A3B, vLLM | PASS | 0.00158 | 0.00144 ±50% | +9.6% | 9.1 min |
| 7 DAPO Qwen3-30B-A3B, Megatron EP=8 | FAIL, entropy 0.569 | 0.00160 | 0.00161 ±50% | −0.6% | 7.9 min |
| 7, second run | FAIL, entropy 0.551 | 0.00154 | 0.00161 ±50% | −4.2% | 7.9 min |

Example 7's entropy moves with the ATOM sources, which this change does not
touch, and from run to run. Its band in the catalog is 0.92 ±36% (0.589 to
1.251). On the same image with the same AtomRL and ATOM replaced through
`--atom-src`, example 7 passed in every run with the ATOM of the 261209b image
(`05d76146e`, 0.657) and with main's ATOM at `e8f2357d2`, `69cdc3e1`,
`dc4ab7ae`, `cb2ebb33`, `b7065c48`, `ef1818e2`, `3381c7e0`, `10fb33f8d` and
`ba306b728`. With main's ATOM at `9b009e92` it failed in its first run (0.567)
and passed in the next two; with the image's own ATOM, `cb55b491`, it failed
in both runs above (0.569 and 0.551) and passed in the next three (0.681, 0.772
and 0.796), and with the same commit through `--atom-src` it passed three times
(0.832, 0.591 and 1.072). On image `746db4f70e99`, whose ATOM is `05d76146e`, it
passed twice (0.693 and 0.682). Revisions near the band's
floor were run again on 2026-12-18, interleaved:

| ATOM | Runs | Step-1 entropy | Verdict |
|---|---|---|---|
| `cb2ebb33` | 4 | 0.679, 0.664, 0.835, 0.647 | 4 PASS |
| `b7065c48` | 2 | 0.636, 0.833 | 2 PASS |
| `ef1818e2` (ROCm/ATOM#4457) | 5 | 0.618, 0.614, 0.634, 0.682, 0.648 | 5 PASS |
| `3381c7e0` (ROCm/ATOM#4201) | 4 | 0.595, 0.670, 0.683, 0.600 | 4 PASS |
| `10fb33f8d` | 2 | 0.613, 0.666 | 2 PASS |
| `ba306b728` | 2 | 0.641, 0.637 | 2 PASS |
| `9b009e92` | 3 | 0.567, 0.681, 0.676 | 1 FAIL, 2 PASS |
| `cb55b491`, the image's own ATOM | 5 | 0.569, 0.551, 0.681, 0.772, 0.796 | 2 FAIL, 3 PASS |
| `cb55b491` through `--atom-src` | 3 | 0.832, 0.591, 1.072 | 3 PASS |

`e8f2357d2`, `69cdc3e1` and `dc4ab7ae` ran once each (0.753, 0.768 and 0.844).
The revisions with ROCm/ATOM#4457 and ROCm/ATOM#4201 pass in every run, two
runs at `3381c7e0` within 0.011 of the floor, and so do `10fb33f8d` and
`ba306b728`, the two changes to `atom/` between `3381c7e0` and `9b009e92`. No
revision fails in every run: `9b009e92` failed once in three runs, and
`cb55b491`, which main reached 17 `atom/` commits after `9b009e92`, failed its
first two runs as the image's own ATOM and passed the next three, and all three
through `--atom-src`. Across all these runs the step-1 entropy spans 0.551 to
1.072, so a single run near the band's floor can fail on run-to-run spread
alone. `k3_kl` stayed inside its band in every run.

On 2026-12-17, the Kimi K3 SDDD example's Dockerfile, which runs the release
AITER step with its own pin `c813348a`, was built without GPUs. Its default base,
`rocm/atom-dev:latest` as present on the build node (image ID `ea74fa0b05d8`,
AITER `b9e08dac`), fails the `apt-get install` step, which this change does not
touch: the image's `rccl` does not satisfy its `rocm-hip`. With that step
removed (the four packages it installs are already the newest in that image),
the AITER step moved the checkout to `c813348a` with its submodules, removed
the 146 kernels the base had compiled, and kept Triton 3.8.0 with its `RECORD`
SHA-256 unchanged (`9c9a56216461ad91…`); `import aiter, triton, torch` works
in that layer. The next step then stopped the build as intended:
`pip install -e ./atomrl` replaced the ROCm build of PyTorch 2.10.0 with
`2.16.0+cu132` from PyPI, which the Dockerfile's PyTorch check refused. That
step now installs AtomRL without its dependencies, as the release recipe now
does. On 2026-12-18 the Dockerfile as of `1b6177661`, which differs from this
change's only in running `apt-get install` when one of its four packages is
missing, built on the same base in 4 minutes (image `523e1e15ef70`): apt did
not run, PyTorch stayed `2.10.0+rocm7.2.4.git3d3aa833` across the AtomRL step,
Accelerate is 1.16.0, and the image's own checks passed (ROCm PyTorch; ATOM and
AtomRL from the checkout; Ray, OmegaConf, ZeroMQ and Mooncake import;
`selfcheck/preflight.py`). On `rocm/atom-dev:vllm-latest` (`de0921825d3e`), the
AITER step fails with the Dockerfile from main as with this one:
`pip install -r requirements.txt` replaces the base's FlyDSL 0.5.3 with 0.5.0
and leaves an installation pip cannot uninstall, and AITER `c813348a`'s
`setup.py` then fails to reinstall FlyDSL 0.5.0 for the editable install. On
its default base the example builds only with the `apt-get install` step
skipped, as above.

On 2026-12-18, `docker/Dockerfile.lumen` as of `4ecfb4afe`, which installs
Accelerate and AtomRL without their dependencies, was built without GPUs on its
default base `rocm/atom-dev:latest` (image ID `ea74fa0b05d8`) in 3 minutes
(image `ff16af7cb748`). PyTorch stayed `2.10.0+rocm7.2.4.git3d3aa833` across the
AtomRL step and the image's ROCm check passed; Accelerate is 1.16.0.
This change leaves `docker/Dockerfile.lumenrelease` as it is on main. Built
without GPUs on its Python 3.10 base, its MORI step, the same as on main,
fails in pip's isolated build, and Accelerate 1.16, which AtomRL requires,
does not install on Python 3.10.

Every t0, t1 and t2 example on the release image has a run at `9afd8548` above,
except `unit-tests-dsv41-moe`, which was added later (its run is under 261125 below).
The four plugin examples of tier t1, which use their own images, and the long-tier
examples were not run. The references come from
the 261125 runs with AITER `c813348a`, and example 4's `k3_kl` has moved with
the AITER revision before (see the notes below).

## Previous release: 261125

| | |
|---|---|
| Image | `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261125` (91.6 GB uncompressed) |
| Image ID | `sha256:4ede265ad0f1…` (local build) |
| Stack | ROCm 7.2.4, torch 2.10.0, vLLM 0.31.1.dev0 (`gdb9527a46`), transformers 5.16.1, Triton 3.8.0, flydsl 0.5.0, AITER `c813348a`, MORI 1.2.6.dev20261119, megatron-core 0.18.2, TransformerEngine `6e541a10`, flash-attention 2.8.3 (CK), Apex 1.10.0 (`751f5dd5`, see below) |
| Base | `rocm/atom-dev:vllm-v0.31.0-nightly_20261119` |
| Source | ATOM `4f40b7e87` (`ATOM_COMMIT`): main `62999fb21` plus the release-recipe fixes |
| Hardware | 2 nodes × 8 MI355X, RoCE between them |
| Date | 2026-11-26 |

The image is the recipe's first 261125 build (`4fd0c73007fb`, source `cfdfffec0`) with layers
added rather than a rebuild: flash-attention 2.8.3 built against its torch, the files that
changed up to `4f40b7e87`, and `ATOM_COMMIT`. The recipe now does all of it itself. The 16
results below ran on the image before its last layer (`809111e8d0bb`); that layer changes
only Megatron native's attention backend (below), so example 7, the one Megatron-native
example, ran again on the final image.

### Results

All 16 pass, one run each, the ATOM examples without `--atom-src`.

| Example | Verdict | `k3_kl` | Reference | Δ | Wall clock |
|---|---|---|---|---|---|
| `unit-tests` | PASS | 1073 passed, 9 skipped | | | 5.0 min |
| 1 DAPO Qwen3-8B, vLLM BF16 | PASS | 0.00109 | 0.00110 ±30% | −1.0% | 3.1 min |
| 2 DAPO Qwen3-8B, vLLM FP8 rollout | PASS | 0.00449 | 0.00481 ±30% | −6.7% | 2.8 min |
| 3 DAPO Qwen3-8B, FP8 end to end | PASS | 0.00350 | 0.00410 ±35% | −14.7% | 3.5 min |
| 4 DAPO Qwen3-8B, ATOM FP8 | PASS | 0.00261 | 0.00399 ±50% | −34.5% | 10.9 min |
| 5 DAPO Qwen3-8B, ATOM BF16 | PASS | 0.000889 | 0.000954 ±50% | −6.8% | 8.0 min |
| 6 DAPO Qwen3-30B-A3B, vLLM | PASS | 0.00167 | 0.00144 ±50% | +15.9% | 8.0 min |
| 7 DAPO Qwen3-30B-A3B, Megatron EP=8 | PASS | 0.00176 | 0.00161 ±50% | +9.3% | 8.2 min |
| 9 DAPO Qwen3-30B-A3B, ATOM | PASS | 0.00158 | 0.00153 ±50% | +3.2% | 15.8 min |
| DAPO fully async, 4 + 4 GPUs | PASS | 0.00173 | 0.00157, ×3 band | +9.9% | 12.8 min |
| DAPO fully async, two nodes, vLLM | PASS | 0.00168 | 0.00156, ×3 band | +7.6% | 15.0 min |
| DAPO fully async, two nodes, ATOM | PASS | 0.00169 | 0.00157, ×3 band | +7.6% | 22.4 min |
| 8 GRPO Qwen3-30B-A3B, two nodes, vLLM | PASS | 0.000817 | 0.00082, ×3 band | −0.4% | 20.5 min |
| GRPO Qwen3-30B-A3B, two nodes, ATOM | PASS | 0.00184 | 0.0017, ×3 band | +8.3% | 28.4 min |
| SDDD Eagle3 smoke | PASS | loss 36.2, position 0: 12.3 | bounds 29–60, 10–20 | | 0.8 min |
| Quick start, Qwen3-0.6B GRPO, one GPU | PASS | `grad_norm` 0 at step 2 (every sample wrong) | | | 13.8 min |

On 2026-12-26 `unit-tests` ran again on this image, and `unit-tests-dsv41-moe` for the first
time, on one node, from later checkouts:

| Example | ATOM | Verdict | Result | Wall clock |
|---|---|---|---|---|
| `unit-tests`, with `--env MODEL_PATH=<a local Qwen3-8B>` | `6c50311a2` | PASS | 2656 passed, 21 skipped, 3 deselected | 37.3 min |
| `unit-tests-dsv41-moe` | `e41b5e122` | PASS | 7 passed | 1.3 min |

GRPO with ATOM rollout, two nodes, 5 steps: steps 2–5 take 176–189 s (244–261 s on 261119),
generation 78–80 s (103–107 s), training 72–81 s, weight sync 4.5–4.9 s.

Example 7's entropy reference moved to 0.68 ±60%, the band of example 6, on 2026-11-26: its
step-1 entropy moves with sampling (0.686, 0.986 and 1.243 on the pinned model; 0.626, 0.818,
0.597, 0.700 and 0.650 on this stack), while `k3_kl` stays put. Under the old 0.986 ±32% it failed
twice on this stack.

**What this stack changes.** Against 261119, five things needed launcher, config or code
changes, all on this branch:

- *`expandable_segments` now takes effect.* `run_grpo.sh` exported
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and `run_dapo.sh` defaults to it; on
  261119's torch it was a no-op on HIP. With it, a sleeping colocated ATOM no longer returns
  its memory (a colocated Qwen3-8B Megatron GRPO step at 2048 × 4096 runs out of memory),
  and `hipIpcGetMemHandle` rejects a TP2 custom all-reduce's buffers (vLLM
  `custom_all_reduce_hip.cuh:167 'invalid argument'`). `run_grpo.sh` now keeps a caller's
  empty value, and the GRPO two-node examples pass one.
- *vLLM 0.31 checks routing replay.* `enable_return_routed_experts` needs prefix caching;
  example 8 turns it on (every weight update already resets the cache). vLLM 0.31 also keeps
  FusedMoE's weights in a nested `RoutedExperts`, which the RDMA receiver's completeness
  check counted as 96 missing parameters out of 435; it now uses the router's aliases.
- *AITER `c813348a` asserts in a custom all-gather* when the custom all-reduce is off, which
  AtomRL does for ATOM TP > 1; the GRPO example with ATOM sets `ATOMRL_DISABLE_CUSTOM_AR=0`.
- *No `flash_attn` in the base.* Without it Megatron's `attention_backend: flash` falls back
  to unfused attention, which routing replay refuses (example 8) and which made GRPO with ATOM
  train about 15% slower; the packed log-prob path also loses its fused cross-entropy.
- *TransformerEngine on ROCm prefers flash_attn's backend* whenever the package is
  installed. For Qwen3-30B-A3B's packed causal attention it is half as fast as TE's fused
  attention (fwd + bwd 2.60 vs 1.33 ms per 8192 tokens), which made Megatron native training
  14% slower once flash-attention was in the image. Megatron native now asks for fused
  attention there; `megatron_cfg.te_attention_backend: auto` restores TE's choice.

The first build, without flash-attention or these changes, passed 13 of 16: example 7 on its
old entropy check, and both GRPO two-node examples.

Not fixed: the pinned Apex `daed8525` is built as an egg that the base's Apex 1.10.0 shadows,
so `import apex` loads the base's (261119 loaded the pinned 1.14.0a0).

## Previous release: 261119

| | |
|---|---|
| Image | `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.3-261119` (13.4 GB compressed) |
| Digest (linux/amd64) | `sha256:ced66f1525e7…` |
| Stack | ROCm 7.2.3, torch 2.10.0, vLLM 0.23.0, transformers 5.12.0, Triton 3.8.0, flydsl 0.5.0, AITER `2037a7711`, MORI `9c42e3240` |
| Source | ATOM `2a5440e5b` (`ATOM_COMMIT`) |
| Hardware | 2 nodes × 8 MI355X, RoCE between them |
| Date | 2026-11-19 |

### Results

All 16 pass, one run each. The full suite ran on an image built from `04acce33c` with the
same pins; the paths that the later Lumen fixes (`f6c43d7b3`) touch -- the unit tests, the
FP8-training examples 3 and 4, and the quick start -- were run again on the published image,
and those are the values below. The ATOM examples run without `--atom-src`: the image's
ATOM includes the RDMA weight receiver of ROCm/ATOM#3058.

| Example | Verdict | `k3_kl` | Reference | Δ | Wall clock |
|---|---|---|---|---|---|
| `unit-tests` | PASS | 1090 passed, 10 skipped | | | 6.2 min |
| 1 DAPO Qwen3-8B, vLLM BF16 | PASS | 0.00108 | 0.00110 ±30% | −1.7% | 3.8 min |
| 2 DAPO Qwen3-8B, vLLM FP8 rollout | PASS | 0.00470 | 0.00481 ±30% | −2.3% | 2.6 min |
| 3 DAPO Qwen3-8B, FP8 end to end | PASS | 0.00348 | 0.00410 ±30% | −15.0% | 4.0 min |
| 4 DAPO Qwen3-8B, ATOM FP8 | PASS | 0.00236 | 0.00399 ±50% | −40.9% | 12.3 min |
| 5 DAPO Qwen3-8B, ATOM BF16 | PASS | 0.000867 | 0.000954 ±50% | −9.1% | 7.4 min |
| 6 DAPO Qwen3-30B-A3B, vLLM | PASS | 0.00157 | 0.00144 ±50% | +8.9% | 10.1 min |
| 7 DAPO Qwen3-30B-A3B, Megatron EP=8 | PASS | 0.00159 | 0.00161 ±50% | −1.0% | 8.7 min |
| 9 DAPO Qwen3-30B-A3B, ATOM | PASS | 0.00157 | 0.00153 ±50% | +2.5% | 16.3 min |
| DAPO fully async, 4 + 4 GPUs | PASS | 0.00152 | 0.00157, ×3 band | −3.0% | 13.4 min |
| DAPO fully async, two nodes, vLLM | PASS | 0.00160 | 0.00156, ×3 band | +2.4% | 17.0 min |
| DAPO fully async, two nodes, ATOM | PASS | 0.00163 | 0.00157, ×3 band | +3.6% | 26.9 min |
| 8 GRPO Qwen3-30B-A3B, two nodes, vLLM | PASS | 0.000821 | 0.00082, ×3 band | +0.1% | 25.0 min |
| GRPO Qwen3-30B-A3B, two nodes, ATOM | PASS | 0.00171 | 0.0017, ×3 band | +0.5% | 25.2 min |
| SDDD Eagle3 smoke | PASS | loss 42.8, position 0: 14.4 | bounds 29–60, 10–20 | | 0.9 min |
| Quick start, Qwen3-0.6B GRPO, one GPU | PASS | `grad_norm` 0.55 at step 2 | | | 14.2 min |

Example 4 ran three times on this stack: 0.00204, 0.00256 and 0.00236 (−48.9%, −35.7%, −40.9%).

GRPO on Qwen3-30B-A3B, two nodes, 5 steps:

| | vLLM rollout (example 8) | ATOM rollout |
|---|---|---|
| Time per step | 196–239 s | 199–234 s |
| Generation per step | 99–104 s | 103–107 s |
| Weight sync, trainer → 4 rollout replicas | 3.9–4.4 s | 4.5–5.0 s |

ATOM's generation now matches vLLM's. On the 261117 image it took 145–150 s per step, with an
AITER (`ff745fb09`) that lacks ROCm/aiter#7640; ATOM itself also changed between the two
images, so the gain is not attributed to #7640 alone.

## Earlier release: 261117

| | |
|---|---|
| Image | `rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.3-261117` (13.3 GB compressed) |
| Multi-architecture index | `sha256:9e12afe84fd2…` |
| linux/amd64 manifest | `sha256:fd2bf0e17658…` |
| Stack | ROCm 7.2.3, torch 2.10.0, vLLM 0.23.0, transformers 5.12.0, Triton 3.8.0, flydsl 0.4.2, AITER `ff745fb09`, MORI `9c42e3240` |
| Source | ATOM `3f4492da1` (`ATOM_COMMIT`), a pre-merge commit of PR #3355 |
| Hardware | 2 nodes × 8 MI355X, RoCE between them; the image pulled from Docker Hub and its digest checked |
| Date | 2026-11-17 |

These results describe source commit `3f4492da1`; they do not establish parity
with the current merge candidate. Runtime fixes made after that commit require
the release suite to be re-recorded before merge-candidate validation can be
claimed.

### Results

15 examples and the unit-test suite pass; one run each. Example 8 with ATOM rollout comes from
the two-node rerun below.

| Example | Verdict | `k3_kl` | Reference | Δ | Wall clock |
|---|---|---|---|---|---|
| `unit-tests` | PASS | 1073 passed, 14 skipped | | | 6.4 min |
| 1 DAPO Qwen3-8B, vLLM BF16 | PASS | 0.000950 | 0.00110 ±30% | −13.7% | 4.0 min |
| 2 DAPO Qwen3-8B, vLLM FP8 rollout | PASS | 0.00469 | 0.00481 ±30% | −2.5% | 2.7 min |
| 3 DAPO Qwen3-8B, FP8 end to end | PASS | 0.00351 | 0.00410 ±30% | −14.3% | 3.0 min |
| 4 DAPO Qwen3-8B, ATOM FP8 | PASS | 0.00253 | 0.00399 ±50% | −36.5% | 12.0 min |
| 5 DAPO Qwen3-8B, ATOM BF16 | PASS | 0.00102 | 0.000954 ±50% | +7.3% | 6.4 min |
| 6 DAPO Qwen3-30B-A3B, vLLM | PASS | 0.00147 | 0.00144 ±50% | +2.3% | 9.1 min |
| 7 DAPO Qwen3-30B-A3B, Megatron EP=8 | PASS | 0.00162 | 0.00161 ±50% | +0.8% | 8.7 min |
| 9 DAPO Qwen3-30B-A3B, ATOM | PASS | 0.00169 | 0.00153 ±50% | +10.3% | 16.2 min |
| DAPO fully async, 4 + 4 GPUs | PASS | 0.00153 | 0.00157, ×3 band | −2.5% | 12.8 min |
| DAPO fully async, two nodes, vLLM | PASS | 0.00148 | 0.00156, ×3 band | −5.1% | 17.7 min |
| DAPO fully async, two nodes, ATOM¹ | PASS | 0.00154 | 0.00157, ×3 band | −1.9% | 31.7 min |
| 8 GRPO Qwen3-30B-A3B, two nodes, vLLM | PASS | 0.000815 | 0.00082, ×3 band | −0.6% | 24.1 min |
| GRPO Qwen3-30B-A3B, two nodes, ATOM¹ | PASS | 0.00168 | first run | | 28.9 min |
| SDDD Eagle3 smoke | PASS | loss 44.2, position 0: 15.0 | bounds 29–60, 10–20 | | 0.8 min |
| Quick start, Qwen3-0.6B GRPO, one GPU | PASS | `grad_norm` 0.81 at step 2 | | | 12.4 min |

¹ With ATOM from [ROCm/ATOM#3058](https://github.com/ROCm/ATOM/pull/3058) (`--atom-src`), which adds the RDMA weight receiver.

Every run exited 0 with no `Traceback`, `OutOfMemory`, `CUDA error` or `HSA_STATUS`, and
every weight-sync bucket reported `skipped=0`.

Not covered by this release run: the verl plugin (validated in its own image, not run
through `run.sh`), the vime plugin (no published image), and the long tier (FlowGRPO,
DeepSeek-V4-Flash GRPO, Kimi K2.5 SDDD).

### Two-node rerun on the final series

The two-node tier again on the same image with the final local series (`9d5966da6` plus
example 8's two-node ATOM config), after the history was regrouped:

| Example | Verdict | `k3_kl`, step 1 | Steps 2–N | Weight sync | Wall clock |
|---|---|---|---|---|---|
| DAPO fully async, two nodes, vLLM | PASS | 0.00155 | 52–74 s, trainer wait ≤ 11 s | 3.2 s | 16.5 min |
| DAPO fully async, two nodes, ATOM¹ | PASS | 0.00165 | 54–118 s, trainer wait ≤ 52 s | 3.7 s | 31.3 min |
| 8 GRPO, two nodes, vLLM | PASS | 0.000819 | 199–216 s | 3.9–4.5 s | 24.3 min |
| GRPO, two nodes, ATOM¹ | PASS | 0.00168 | 244–261 s | 4.6–4.9 s | 28.9 min |

Example 8 with ATOM previously ran out of trainer memory on a config written for one
colocated node. Its new config is the vLLM two-node config with the rollout on ATOM and
R3 off, since ATOM does not support routing replay; that is also why its `k3_kl` is about
twice the vLLM example's.

## Stability across builds

Historical DAPO `k3_kl` measurements through 261125, compared with the reference:

| # | Reference (n runs) | 2026-11-16, local build | 2026-11-17, local build | 2026-11-17, published | 2026-11-19, published | 2026-11-26, local build |
|---|---|---|---|---|---|---|
| 1 | 0.00110 (3) | 0.00108 | 0.000999 | 0.000950 | 0.00108 | 0.00109 |
| 2 | 0.00481 (3) | | 0.00470 | 0.00469 | 0.00470 | 0.00449 |
| 3 | 0.00410 (3) | | 0.00352 | 0.00351 | 0.00348 | 0.00350 |
| 4 | 0.00399 (5) | 0.00268 | 0.00267 | 0.00253 | 0.00204 / 0.00256 / 0.00236 | 0.00261 |
| 5 | 0.000954 (3) | 0.000941 | 0.00111 | 0.00102 | 0.000867 | 0.000889 |
| 6 | 0.00144 (3) | | 0.00146 | 0.00147 | 0.00157 | 0.00167 |
| 7 | 0.00161 (3) | | 0.00179 | 0.00162 | 0.00159 | 0.00176 |
| 9 | 0.00153 (3) | 0.00153 | 0.00147 | 0.00169 | 0.00157 | 0.00158 |

AtomRL also ran unchanged in the previous private Lumen-RL validation image:
example 1 at 0.00115 (+4.1%), example 5 at 0.00103 (+8.2%).

## Reference values

### DAPO

Established on 2026-09-21 on the previous private Lumen-RL validation image:
26 runs, all PASS. Each reference is the mean of its runs; spread is the worst
deviation of a run from that mean.

| # | Runs of `k3_kl` | Reference | Spread | `entropy` reference | Tolerance (`k3_kl` / `entropy`) |
|---|---|---|---|---|---|
| 1 | 0.00112 / 0.00107 / 0.00112 | 0.00110 | 2.6% | 0.628 | ±30% / ±25% |
| 2 | 0.00471 / 0.00485 / 0.00485 | 0.00481 | 2.0% | 0.791 | ±30% / ±25% |
| 3 | 0.00481 / 0.00373 / 0.00375 | 0.00410 | 17.2% | 0.790 | ±35% / ±25% |
| 4 | 0.00460 / 0.00339 / 0.00426 / 0.00499 / 0.00271 | 0.00399 | 32.1% | 0.599 | ±50% / ±50% |
| 5 | 0.000841 / 0.000993 / 0.00103 | 0.000954 | 11.8% | 0.85 | ±50% / ±55% |
| 6 | 0.00136 / 0.00157 / 0.00138 | 0.00144 | 9.2% | 0.620 | ±50% / ±60% |
| 7 | 0.00166 / 0.00160 / 0.00157 | 0.00161 | 3.2% | 0.92 | ±50% / ±36% |
| 9 | 0.00158 / 0.00146 / 0.00154 | 0.00153 | 4.7% | 0.683 | ±50% / ±60% |

The references and tolerances are the catalog's (`examples/DAPO/examples.yaml`).
It later widened two `entropy` checks for step-1 noise: example 5's to
0.85 ±55% (0.667, 0.67, 0.78 and 1.27 across runs of the same code) and
example 7's to 0.92 ±36%, 0.589 to 1.251 (0.597 to 1.243 on the pinned model
and the 261125 stack).

`rollout_corr/k3_kl` is the primary criterion; `entropy` is a coarse secondary check;
`rollout_corr/kl` must stay within a factor of 10 of its reference. A run also needs
`skipped=0` on every weight-sync bucket, since a rollout that misses weights otherwise
exits cleanly. Full criteria: [§8.5.2](../examples/docs/08-release.md#852-criteria).

### Other examples

New examples take a factor-3 band around their first runs until enough runs establish
a spread: fully async one node 0.00157, two nodes 0.00156 (vLLM) and 0.00157 (ATOM),
example 8 0.00082 (runs 0.000818 / 0.000820 / 0.000815 / 0.000819), example 8 with ATOM
0.0017 (one run, 0.00168). The SDDD smoke is bounded
around ln(vocab) = 11.9 nats per position, because the draft's random initialisation
moves its starting loss by more than a tolerance allows: four runs gave 12.2–15.0 at
position 0 and 36.0–44.2 in total.

## History

| Date | Image | Change | Result |
|---|---|---|---|
| 2026-12-16 | `atomrl:…-261209b` with AITER `9afd8548` (local) | AITER `9afd8548` (ROCm/aiter#9702) on the 261209b image | DAPO examples 1–7 and 9: 8 / 8 PASS |
| 2026-11-26 | `atomrl:…-261125` (local build) | flash-attention 2.8.3 and `ATOM_COMMIT` added to the first build; GRPO two-node launcher and config changes, the RDMA reload check, example 7's entropy band; Megatron native keeps TE's fused attention | 16 / 16 PASS (example 7 again on the final image) |
| 2026-11-25 | `atomrl:…-261125` (local build) | Base `vllm-v0.31.0-nightly_20261119` (ROCm 7.2.4, vLLM 0.31), AITER `c813348a`, megatron-core 0.18.2; four recipe fixes (base pin, `MORI_SHA`, entrypoint, megatron-core) | 13 / 16 PASS (first build); example 7 entropy; GRPO two-node: no `flash_attn`, `expandable_segments`, AITER custom all-gather |
| 2026-11-19 | `atomrl:…-261119` (published) | AITER `2037a7711` (ROCm/aiter#7640) and flydsl 0.5.0; ATOM with ROCm/ATOM#3058 baked in, so the ATOM two-node examples need no `--atom-src` | 16 / 16 PASS |
| 2026-11-17 | `atomrl:…-261117` (published) | Two-node rerun on the final series; example 8 with ATOM on a two-node config | 4 / 4 PASS |
| 2026-11-17 | `atomrl:…-261117` (published) | First published AtomRL image; `run.sh` default | 14 examples + unit tests PASS |
| 2026-11-17 | local build of 2026-11-16 | First `examples/run.sh` suite, one and two nodes; three defects found and fixed (SDDD HF teacher embedding, OpenMathInstruct-2 field names, verl plugin model path) | 13 PASS, plus two-node ATOM with #3058; quick start fixed afterwards |
| 2026-11-16 | local build | First build from the ATOM repository: in-tree ATOM and Lumen, official AITER `ff745fb09`, Triton 3.8.0 | 4 / 4 PASS (examples 1, 4, 5, 9) |
| 2026-09-21 | `lumen-rl:…-260921b` | ATOM PR #2267 merged; AITER rebased; reference table re-measured with 3–5 runs per example | 26 / 26 PASS; references moved −8.9% to +10.5% |
| 2026-09-17 | `lumen-rl:…-260917` | ATOM `main` baked in, measured with nothing mounted | 11 / 11 PASS |
| 2026-09-16 | `lumen-rl:…-260910` | ATOM re-pinned to `main` after ROCm/ATOM#2028 merged; rollout sleep releases memory | 15 / 15 clean exits |
| 2026-09-10 | `lumen-rl:…-260910` | ATOM re-pinned to the PR #2028 head; four latent defects on `main` fixed | 8 / 8 PASS, `k3_kl` within ±8.2% |

Findings from those rounds that still apply:

- **Releasing rollout memory during sleep costs about 1.1 s per step** (+2–3%) on examples
  4 and 9. Example 9 ran 48 balanced release/resume cycles with no KV-pool or memory faults.
- **`ATOM_FORCE_ATTN_TRITON=1` is set for every ATOM mode.** ATOM's assembly paged-decode
  kernel returns wrong output for a context of exactly 16 pages with a partial last one;
  on example 4 it produced a `chi2_token` of 5761.69 at step 3, against at most 5.39 with
  the Triton path. Step-1 `k3_kl` cannot see this defect and is unchanged by the setting.
- **Single runs mislead.** Example 4's five runs span a factor of 1.8, and two earlier
  three-run clusters looked like systematic shifts that further runs dissolved. References
  are multi-run means for this reason.

## Limits

- References are smoke-scale (1–3 steps): they show that a stack reproduces, not that it
  trains well. Training quality is measured by the long runs in
  [asynchronous training](../atomrl-docs/docs/source/advance/async_training.md#results) and
  [FlowGRPO](../examples/FlowGRPO/README.md).
- The 261125 results report one run per example. Spreads come from 2026-09-21.
- Example 4 sat below the 0.00271–0.00499 range of its reference runs on every image built
  from the ATOM repository before 261125: 0.00253–0.00268 with AITER `ff745fb09` and
  0.00204–0.00256 over three runs with `2037a7711`; with `c813348a` it gave 0.00282 and 0.00261, inside
  the range. One run does not settle whether the reference should move.
- gfx950 only. Cold `docker pull` time and logging to a live W&B project were not measured.
