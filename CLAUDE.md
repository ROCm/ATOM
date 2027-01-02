# CLAUDE.md — ATOM

ATOM is a lightweight LLM inference engine built on AITER GPU kernels for the AMD ROCm platform.

## Build & Test & Lint

```bash
pip install -e .                          # editable install
bash .github/scripts/run_unit_tests.sh     # CPU suite: tests/ outside tests/gpu, tests/compile_only, tests/plugin and test_openai_server.py (no GPU, no AITER)
bash .github/scripts/run_compile_only_unit_tests.sh  # compile-only suite: tests/compile_only, no GPU visible (needs the AITER stack)
bash .github/scripts/run_gpu_unit_tests.sh # GPU suite: tests/gpu, one GPU per worker (needs GPUs and the AITER stack)
bash .github/scripts/run_gpu_unit_tests.sh multi_gpu  # the multi_gpu(n) tests; not run by CI for now
black . && ruff check .                   # format + lint (CI enforced)
```

A unit test lives in exactly one suite: one that needs a GPU goes under
`tests/gpu/`; one that needs the GPU stack (AITER, Triton, FlyDSL, MoRI) but
no GPU -- a kernel built and checked, none launched -- under
`tests/compile_only/`; both mirror `tests/`, and everything else stays in
`tests/`. Outside all three: `tests/plugin/` (the SGLang / vLLM / RTP-LLM
plugin tests) and `tests/entrypoints/test_openai_server.py` (a live server),
which no CI job runs (`run_unit_tests.sh` says why). On the hosts each suite
is for -- the CPU suite on one without the GPU stack, the compile-only suite
with the stack and no GPU visible, the GPU suite with a GPU and the stack --
none skips a test for a missing GPU or GPU stack: a GPU test in the CPU suite
fails there, `tests/compile_only/conftest.py` fails its suite where the stack
is missing and, on any host, a test of it that initializes CUDA, and
`tests/gpu/conftest.py` fails the GPU suite on a host without a GPU or the
stack. (A CPU-suite test run on a host with AITER is in none of these: there
`aiter_stub.atom_without_aiter` skips rather than mix the real AITER with its
stand-ins.) A test that needs several
GPUs in one process is marked `multi_gpu(n)`.

## Running

```bash
# OpenAI-compatible serving
python -m atom.entrypoints.openai_server --model <model> --kv-cache-dtype fp8 -tp 8

# Offline inference
python -m atom.examples.simple_inference --model <model> --kv-cache-dtype fp8
```

- Accuracy validation: see `/ci-pr-guide` for `lm_eval` setup and CI thresholds
- Performance benchmark: see `/benchmark-guide` for full parameters

## Architecture (Quick Index)

```
openai_server.py → LLMEngine → CoreManager → EngineCore → Scheduler → ModelRunner
                   (tokenizer)   (ZMQ IPC)    (inference    (batching)  (forward pass,
                                               loop)                    KV cache, CUDAGraphs)
```

ATOM also has a **diffusion subsystem** (`atom/diffusion/`) for video+audio
generation, which is a sibling of `atom/model_engine/` rather than an extension
of it — no KV cache, one fixed N-step denoise loop per job, four heterogeneous
networks, and sequence parallelism across a *single* request:

```
diffusion_server.py → DiffusionEngine → DiffusionCoreManager → DiffusionEngineCore → PipelineRunner
   (/v1/videos)        (JobScheduler)      (ZMQ, one PUSH/rank)    (per-GPU worker)     (ComposedPipeline)
```

Key entry points:
- Server: `atom/entrypoints/openai_server.py`
- Engine: `atom/model_engine/llm_engine.py` → `engine_core.py` → `scheduler.py` → `model_runner.py`
- Models: `atom/models/` — registered in `atom/models/registry.py:support_model_arch_dict`
- Verify head and deferred status: `ModelRunner.run_model` returns the
  forward's hidden states (a decode graph records the forward alone); the head
  runs after it, eagerly, on the forward's stream (`ModelRunner.run_lm_head` ->
  `LmHeadOutput`, handed to `postprocess`): a verify head's token ids where they
  stand for the step, on a lossless drafter's sampled step
  (`RejectionSampler.verifies_by_ratio`, the one answer
  `RejectionSampler.verify` dispatches on) its verify by the probability ratio
  where `VerifyHead.verify_step` can use the V4.1 mono head on the
  scheduled requests' verify tokens, else `ModelRunner.compute_logits` (such
  a step the head does not verify, and a masked rollout vocabulary take the
  logits). The verify head
  (`atom/model_ops/verify_head.py` `VerifyHead`, bound by
  `ModelRunner._bind_verify_head`: the model's own `verify_head`, else for a
  drafted model whose `ParallelLMHead.logits_are_head` the shared mono LM head
  launch (`atom/mono/lm_head`) in front of ATOM's Triton `ArgmaxVerifyHead`):
  `sample_token_ids(hidden)` a verify's output ids and
  spec status (`verify_ids.VerifyOutput`), `samples_step(batch, spec, rows)`
  whether they stand for the step of `rows` forward rows (`samples`,
  `samples_top_p(rows)`: the rows it samples), `ids_agree` whether every TP rank's
  are alike. The verify from a head's ids, exact match
  or forced acceptance: `atom/model_ops/verify_ids.py` (`IdVerifiers`); a
  vocab-sharded head's picks (`ShardedPicks`, ATOM's and the V4.1 mono LM
  head's): a temperature row's id a Gumbel-max sample (`verify_ids.HeadTemperatureSampling`; the
  mono head's by `atom/mono/device/race.py`), within its top-p in the mono head
  (`atom/mono/lm_head/top_p.py`: the set within each rank's K largest,
  `top_p_candidates`, sorted by the wave bitonic networks of
  `atom/mono/device/bitonic.py`; past them hi's two-level scan, `top_p_scan`;
  the slices both read, `top_p_logits`); forced
  acceptance admits every request greedy where the draft is greedy
  (`LLMEngine`, `SpeculativeConfig.synthetic_forces_greedy`; a lossless
  DSpark or MTP draft keeps each request's sampling and the whole ratio verify, only
  its accept decision forced); an attention builder may
  say a step consumes the previous verdict on the device
  (`AttentionMetadataBuilder.consumes_device_verdict`: the runner then takes
  the speculative status after the target's launch) or stages the step before
  that status and restages what it moves once taken
  (`settles_spec_status` / `take_spec_status`)
- Rollout Router Replay (`--enable-return-routed-experts`):
  `atom/model_engine/routed_experts.py`, its runner and scheduler hooks
  (`ModelRunner.step_hooks`, `Scheduler.output_hooks`; empty with the flag off),
  which exchange the `extra_output` of a batch, its output and a sequence; the
  capture itself in `atom/model_ops/fused_moe/routed_experts_capturer.py`
- Peer embedding: `atom/model_ops/peer_embedding.py` — a vocab-parallel
  embedding read from each row's owner rank's shard (HIP IPC), one launch;
  `shared_peer_embedding` one mapping an embedding and group (a DSpark draft
  shares its target's)
- Model hooks: `atom/model_engine/model_hooks.py` — `DecodeRound`, the part of a
  step a model's install hands DeepSeek-V4.1's metadata builder
  (`DeepseekV41MetadataBuilder.use_decode_round`); `DecodeRound.service` is the
  step's one routing decision (`AttentionMetaData.served_by_round`,
  `RoundService`) that the builder, its cache, Engram staging, the DSpark
  proposer and the model's forward all read
- Ops: `atom/model_ops/` — AITER kernel wrappers (linear, attention, fused_moe)
- Structured output: `atom/structured_output/` — request validation, schema compilation, grammar state and asynchronous token/mask transfers
- Config: `atom/config.py` (Config, KVCacheConfig, CompilationConfig)
- Extensions: `atom/extensions.py` — out-of-tree packages loaded through the entry point group `atom.extensions` (`ATOM_EXTENSIONS`); they call ATOM's own public functions, no framework in ATOM; `docs/extensions.md`
- Env vars: `atom/utils/envs.py` (all `ATOM_*` variable definitions)
- Pipeline parallel: `atom/model_engine/pp_engine_core.py` (head / downstream stage
  loops) over `atom/distributed/pp_transport.py`; dynamic chunked PP prefill in
  `atom/model_engine/dynamic_chunking.py` (latency model, pure) and
  `dynamic_chunking_worker.py` (startup sweep and runtime timing in the runner),
  sized by `Scheduler._dynamic_chunk_limit`
- Ulysses sequence parallel (`-sp`, on the PCP rank dimension):
  `atom/distributed/ulysses_sp.py` (the SP group, the token shard / gather and
  the QKV exchange), `group_agreement.py` (verdicts every rank of a CPU group
  takes alike); the model runs on a rank's token range through `atom/utils/sp_wrapper.py`; the
  attention and its head gather in `atom/model_ops/sp_attention.py`, and the MXFP4 MoE
  through AITER MegaMoE in `atom/model_ops/fused_moe/sp_mega_moe.py`
- Mono decode (fused per-layer decode kernels): the shared mechanisms in `atom/mono/`
  (`runtime/`: TP consensus and a runner's bind-then-agree construction
  (`consensus.bind_agreed`), peer memory and its owned buffer (`lifecycle`),
  the step's mailbox zeroing and peer fence, one FlyDSL launch
  (`mailboxes.StepMailboxes.begin_step` -> `step_begin`; with an epoch word,
  V4.1's: the step's epoch written into the peer buffer and carried in every
  mailbox tag, the buffers zeroed only where it wraps, the untagged counters
  every step, `StepPlan.every_step_clear`), a build key's one builder and
  argument list (`kernels`: each kernel module declares `@builds(XxxBuild, ABI)`
  on its builder; `launcher(key)` built once a key, `abi(key)`; an unregistered
  key type is an error), a runner's kernels a step (`step_kernels.StepKernels`:
  the model plan's `kernels(step)` -> the build keys, each built, compiled and
  gated on every rank on the step's first `prepare`, then a read-only
  `StepLaunchers` the forward looks each key up in; `kernels(step)` raising
  anything but `MonoUnsupported` raises on every rank; a step taken instead
  from an `aot_preload.AotPreloader` where one holds its keys. CPU child
  processes populate aiter's FlyDSL AOT cache from an `AotKernels` description
  of sources, entry key, builder and ABI. The V4.1 indexer and runners start
  their preloaders at install; Kimi-K3's, MiniMax-M3's and the DSA indexer's
  runners start theirs at bind (`aot_keys`). The LM head starts its preloader
  with an `AotFamily` selecting picks or ratio by key at bind
  (`MonoLmHead.prepare`) and gates the results on every TP rank. The runtime
  also provides the routing wrapper's
  lazy runner (`route`), debug wait reports, kernel argument tables, compile-only
  builds and their traced hand-offs (`compile.trace` / `compile.check_traced`),
  deployment checks (`deployment`), including fallback for resident kernels
  under a CU mask (`cu_mask_variables`) or CU-limited RapidServe streams,
  and compiled kernels (`code_objects` is the only runtime module that
  reads ELF objects through FlyDSL, using the last compile for names,
  resources, scratch and the build gate's verdict;
  each runner gives its `StepKernels` the `CompiledCode` in `COMPILED_CODE`;
  a launch's residency, `compute_units` / `launcher_ctas_per_cu` (HIP's
  occupancy of the compiled launch, `compiled_ctas_per_cu`: the device's own
  allocation rules, no model of them; needs the GPU);
  `compile` and `build_gate` read ELF bytes alone and import without FlyDSL;
  no disassembly in `atom/mono/`, the hi programs keep their own,
  `deepseek_v41/mono/hi/runtime/kernel.py`), a sequence of FlyDSL launches
  recorded once and fired with a later step's arguments, each declared a
  `StepArg` where it is passed (`launch_replay`; the lossless sampling
  kernels' launches -- `atom/model_ops` reads `atom/mono/{device,plan,runtime}`
  as any FlyDSL kernel does), and the mono build gate every
  step's build passes before it runs (`build_gate.elf_refusal`, on the
  metadata of that one compile's code objects: no scratch, a private segment
  counting only with VGPRs spilled, `compile.scratch_bytes`; the fixed
  launches with a handful of VGPRs -- `step_begin`, the DSA indexer's
  `local_step`, the NUMA probe -- are not gated, nothing in them can spill; a
  build key's verdict `code_objects.gate_refusal(key)`, taken by
  `StepKernels`, which also gates V4.1's launches beside the layers; the
  prebuilt gfx1250 step objects are held to the same rule when they load: a
  kernel refused on any rank sends its whole step to the original path, nothing
  rebuilt or left out; the mono LM head gates its own builds a width at a
  time, every width at its bind (`MonoLmHead.prepare`, from its
  `AotPreloader`, `lm_head/aot.py`): a width refused on any rank takes the
  original head alone; `code_objects.compile_gated` in GLM-5.2, standalone Race
  and survivors warmup), check-mode comparison (`compare`), the dual-copy
  scratch's calibration (`numa` selects the copy each XCD reads, one per I/O
  die; hi's `dual` uses its own probe);
  `plan/`: execution and task placement, build keys, each TP rank's share
  of the widths (`shard`, a model's `Dims` and its TP refusal), mailbox
  layout (`layout`), int / traced arithmetic (`arith`) and hand-off checks
  on a trace (`check.check`);
  `device/`: reader scopes and data transfers (`hand_off`), tagged
  mailboxes and `publish`, the TP group's peer bases and all-reduce sum
  (`ranks`), FP8 / MX codes, FP4 tile loads and the scaled MFMA (`mx`), a CTA's
  dual copy (`numa`), the producer / consumer FP8 GEMV of one CTA: weight rows
  against every token tile over the whole K, no cross-wave reduce, the token
  rows through an LDS-DMA ring (`ring_gemv`; V4.1's DEP wo_a), an indexer's
  key walk: a wave's stream of key steps over a piece of query rows, DEPTH
  steps in flight, a row's MFMAs one burst, the scorer's rows / key format /
  page table / combine / logit sink its `WalkModel` (`key_walk`; V4.1's FP4
  scorer), the lane / wave max reductions every model shares (`lane_max`),
  packed 16-bit pair arithmetic on an i32 word, `v_pk_*` (`halves`; the ratio
  verify's scan),
  a kernel's code read into L2 at entry (`code_warm`), raw LDS / global
  pointer loads and stores beside `ops`' buffer loads (`pointers`), a launch's
  work queues and its units' claims, a wait running a unit no CTA holds
  instead of spinning on it (`queue`: `take`, `claim_unit`, `first_unheld`;
  the lossless sampling kernels'), a stage's
  kernel arguments read at its start off the kernarg segment, by the stage's own
  table, none held from the kernel's entry for it (`kernargs`: `arg_fields`,
  `stage_args`, `read_stage_args`, a context's `arg_views` the arguments made
  of a buffer argument where the stage reads it, the mono LM head's ratio
  build's regions; the offsets `runtime.abi.kernarg_fields`; V4.1's layer kernel's
  `*_ARGS` tables) and wave / math primitives), a model's
  kernels in `atom/models/<model>/mono/kernels/` and every build key a
  deployment runs in its `build_plan.py` (MiniMax-M3, `M3Plan`; DeepSeek-V4.1 and
  Kimi-K3, both wrapped after load through
  `models.registry.mono_decode_installers`; V4.1's per-step cell decisions live in
  `atom/mono/dsa_indexer/plan.py` (the indexer's, shared with the standalone
  indexer) and `deepseek_v41/mono/{attention,moe}_plan.py`, each called by both the
  kernel and its CPU I3 test; its dual-copy regions in `numa_plan.py`; every
  build key a runner deploys in `build_plan.py` (`StepPlan`, made from the
  loaded model or from the HF config, so a harness builds the runner's keys;
  the runner's once at install, `runner.target_plan` / `draft_runner.draft_plan`,
  the routing wrapper's row bound its `max_rows`; a step's every build
  `StepPlan.kernels`, the launches beside the layers among them from the
  config and the deployment (`engram_eps`, `draft_ctx_eps`,
  `draft_head_keys`; the LM head's `lm_head_keys` at the verify widths of
  `Deploy.num_speculative_tokens`, with `Deploy.ratio_spec` its ratio builds
  `lm_head_ratio_keys`, planned there but built and gated by the head
  itself), a runner keeping each only where every rank binds it
  to the loaded modules alike; the draft's last stage collapses out only
  where its draft head build lands it, `StepPlan.collapse_out`; the forward
  launches each by its key method); K1 and
  K2 of a layer in one launch (`kernels/layer.py`), a column-sharded residual's
  gather (`kernels/col_gather.py`, keyed by `StepPlan.col_gathers`; the
  DSpark draft's residual sharded too at the TP sizes of
  `build_plan.DRAFT_SHARD_TPS`, its draft head gathering the columns in its own
  tail: `DraftHeadBuild.gather_cols`, or at the request counts of
  `build_plan.COLLAPSE_OUT_REQUESTS` its last stage's K2 pushing them past its
  reduce, `LayerPostBuild.collapse_out` / `DraftHeadBuild.layer_pushes`; a
  step's K2 build a layer: `StepPlan.stage_post_keys`; a sharded target step's
  DSpark taps pushed by their layers' seams into every rank's TAPG,
  `AttnPreBuild.tap_plane`, read there by the draft context write,
  `DraftCtxBuild.taps_from_peers`, landed by a `col_gather` only where the
  draft writes its context itself), K2a's attention core as a stage of K2's or the  layer kernel's launch where it serves (`kernels/mla_rowgroup_stage.py`,
  `attention_plan.uses_mla_rowgroup`: the units of
  `kernels/sparse_mla_rowgroup.py`, their device helpers in
  `kernels/sparse_mla_rowgroup_ops.py`; under DP attention wherever they fit); under DP attention the MoE expert parallel or TP over the DP
  ranks, and with `--moe-backend mega` the steps past the mono MoE's widest on
  MegaMoE after the launch (`LayerPostBuild.experts_mega`, the MoE backend read
  from the bound layers' method, `weights.experts_on_mega`); and the launches beside the layers, each
  falling back to the original path where not built (`compress_launch`,
  `engram_launch`, `head_launch`, `draft_ctx_launch`; `head_launch` binds the
  shared mono LM head over V4.1's norm and head). The shared dot streams
  weights by default. V4.1 opts into reuse on its target and draft builds
  (`reuse_weight`). On gfx950 a bf16 shard that fits in the 256 MiB MALL
  then uses default loads (`dot.weight_cache_modifier`, `target.MALL_BYTES`).
  The shared mono LM head
  (`atom/mono/lm_head/`): a vocab-parallel bf16 head's picks in one launch
  (`kernel`: an optional final RMSNorm, the shard's dot (`dot`), each row's
  greedy id or temperature sample over every TP rank (`argmax`), a top-p row's
  sample within its top-p (`top_p`: `top_p_candidates`, else `top_p_scan`)), its hand-offs
  tagged with the verify launch count so nothing zeroes its own peer buffer
  between launches. V4.1 can fuse the projection and ratio verification of a
  sampled step when draft ids agree across TP ranks (`ratio_launch` binds the verify arguments and
  checks the ABI, `ratio_plan` gives each filter variant a `RatioVerifyBuild`
  with the sampler's conditional rates under forced acceptance,
  `filter_variant_builds`; which CTAs run its stages, `cta_plan`;
  the flags past the head's regions, the logits and statistics in its peer
  buffer's plain part, the head's own scratch; `ratio` the launch's stages;
  a token's stored q's logits handed over the ranks by hosts on CTAs the
  tile statistics do not run on, `ratio_q_logits`), each rank over its own
  vocab shard, the ids alike on every rank (`MonoLmHead.launch_ratio`; V4.1's planned as
  `StepPlan.lm_head_ratio_keys`). The model config and bound weights use the same
  `lm_head.plan.VerifyHeadPlan` to enumerate widths. Each width admits picks
  independently of the full set of ratio variants. The head's picks
  and ratio builds at every width are built in the background by CPU child
  processes (`aot`: the head's `AotFamily`) and gated on every rank at its
  bind (`MonoLmHead.prepare`). Each width admitted for either mode gets its
  verifier at bind. V4.1 checks the scheduled width against the head even
  when the layers ran at a padded graph width. The V4.1 ratio head plans
  through `build_plan.ratio_schedule` independently of the layer and picks
  limits. A step with staged race rows passes `VerifyStep.race`
  to either verify. The drafter reports whether it armed Race in
  `RatioVerifySpec.race_armed`. The head plan resolves `RatioVerifyBuild.race`
  once for all widths and filters. The kernel name records `race_chain`
  for ordinary verification, `race_anchor` for a dense verdict completed by
  `RaceVerify.fixup`, or `race_fused` for `ratio_race.dense_verdict` inside
  the head after the slot renorms.
  The generic
  `bind_verify_head` binds only picks for a drafted model
  with a `ParallelLMHead`, in front of ATOM's Triton picks. Kimi-K3 runs K1 (the attention seam through
  the KDA recurrence) and K2 (`o_proj` + the latent MoE) on its KDA layers, on
  a plain decode or a uniform speculative verify of at most 64 rows (16-row
  token groups past 16), with or without ReplaySSM. The MLA layers keep
  their original paged attention but also run K2; an MLA layer that cannot bind
  K2 stays on the production path alone. Which steps it serves lives in
  `kimi_k3/mono/plan.py`, apart from `runner.py` so the CPU test gate can
  reach it without AITER or FlyDSL; a served step's builds (a step its
  (rows, query length)) in `kimi_k3/mono/build_plan.py` (`K3Plan`, from the
  constants the runner binds). Its DSA layers' indexer (plain
  decode or verify) runs the shared `atom/mono/dsa_indexer/` launch: under DCP over
  each rank's own keys, without DCP over the replicated cache (a request's rows
  owned by one rank, a long request's keys split over the ranks) (`wq_b`
  through the selected KV slots; any model with the V3.2-style `Indexer`, keyed and
  named by the layer's `IndexerShape`, `plan.unsupported` the shapes it is not
  written for); the bf16 GEMV it shares with K1 / K2 is
  `atom/mono/device/gemv.py`. The same package holds DeepSeek-V4.1's indexer
  (q projection, FP4 MFMA scoring, Top-512; a long request's keys split over the
  TP ranks): one standalone launch a selecting layer on the decode steps its
  whole-layer kernels do not take (`ATOM_DSV41_MONO_INDEXER`, on by default for
  the FP4 MFMA index cache: TP2/4/8 up to 384 rows, DP attention 2/4/8 up to 192
  a rank; host side `deepseek_v41/mono/indexer*.py`), and the plan and query
  pieces V4.1's whole-layer kernels score with. GLM-5.2's single `kernels/kernel.py` covers the
  whole layer, `kernels/op.py` is its host wrapper, and `kernels/geometry.py` /
  `kernels/geometry_config.py` hold its launch geometry and its own `LayerConfig`.
  What is NOT GLM-5.2's sits in `atom/mono/`: the storage vocabulary and host-side
  weight preparation in `mono/weights/` (`config` the enum vocabulary and
  `LayerConfig`, `formats` MX conversion, `mx` the group-32 MXFP8 codec,
  `packing`, `layer` the `LayerWeights` ABI), ATOM's MXFP4 index arithmetic in `plan/tiles.py`, and the HIP IPC wrapper
  in `runtime/hip_ipc.py`. `runtime/peer_memory.py` now holds BOTH peer-buffer
  implementations side by side — `PeerBuffer` (aiter's heap) and
  `SymmetricPeerBuffer` (HIP directly, GLM-5.2's) — because they are different
  implementations rather than two copies, and merging them is a GPU behaviour
  change, not a move; both allocate through `runtime/uncached.py`, as do the
  other models' step scratch buffers (uncached device memory: a hand-off's polls
  never hit a stale cache line). DeepSeek-V4.1's high-interactivity monokernels
  (below) keep a third, their own: the hi programs' peer groups
  (`deepseek_v41/mono/hi/runtime/peer.py`, `PeerGroup`) and uncached scratch
  arenas (`hi/runtime/uncached.py`, a block retired and reused, never freed), both
  over `runtime/hip_ipc.py`. Qwen3.8-Flash-Next's kernels (`qwen38/mono/`, beside
  the single-file `qwen4_exp.py`) are whole-layer programs composed from FlyDSL stages
  (`kernels/blocks/`, `kernels/recipe.py`); its MTP drafter is wrapped at install like
  V4.1's (`draft_model.MonoDraftModel`). Where a model ships a
  `mono/contract.py` with a `__main__` (DeepSeek-V4.1, MiniMax-M3), check its
  hand-offs without a GPU with `ARCH=gfx950 python -m
  atom.models.<model>.mono.contract`; GLM-5.2's `contract.py` is the
  per-step input check only, and Kimi-K3 ships neither it nor a `check.py`
  yet). DeepSeek-V4.1 also has the high-interactivity monokernels
  (on only with `ATOM_DSV41_MONO_HI=1`, where `deepseek_v41/mono/hi_gate.py`
  says they serve: MI355X, TP2, TP4 or TP8, DSpark; at TP8 the shared expert's K
  is padded in place, 288 -> 320, until ROCm/aiter#7967): one persistent FlyDSL launch a layer
  (the runtime in `deepseek_v41/mono/hi/`), the host hook in `hi_runner.py` /
  `hi_compose.py` / `hi_dispatch.py`, its verify head (`HiVerifyHead`: the
  in-graph verify, `round/post_verify.py`) and its decode round in
  `round/` (`HiRound`)
- DeepSeek-V4.1 gfx1250 single-launch step: the prebuilt code objects in
  `deepseek_v41/mono/gfx1250/prebuilt/`, loaded by
  `atom/mono/runtime/prebuilt_co.py` and offered to `ModelRunner` through
  `atom/mono/runtime/step_override.py`; CPU test `tests/mono/test_gfx1250_mono.py`.
  The deployment gate holds every object the step loads (target, draft and
  preparation) to addressing no scratch (`elf_refusal`)
- Diffusion: `atom/diffusion/` — framework at the top level (`pipeline.py`,
  `attention.py`, `ulysses.py`), engine in `engine/`, server in `entrypoints/`,
  and one package per model in `models/<family>/`. Extras: `pip install -e ".[diffusion]"`

## Critical Rules

- **A source file's header is these three lines, the ATOM line included** (every
  new file gets all three):
  ```
  # SPDX-License-Identifier: MIT
  # Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
  # Copyright (c) 2026 ATOM Project Contributors
  ```
- **Change `@support_torch_compile` decorated model files with care** — edits are allowed, but debug/instrumentation code inside traced functions breaks Dynamo tracing even with `--enforce-eager`. Instrument at call sites instead (e.g., `ModelRunner.run_model()`, `EagleProposer._propose()`, `DSparkProposer._propose()`; `Drafter.propose()` is only the template that calls them), know which functions are traced before editing, and run the compiled path afterwards. `deepseek_v4_dspark.py` carries a COMPILE BOUNDARY block at the top naming exactly which functions are traced — read it before touching that file
- **Multiprocessing must use `spawn`** — `fork` causes CUDA re-initialization crashes
- **Set `AITER_LOG_LEVEL=WARNING` before starting server** — suppresses aiter kernel log flooding
- **Clear compile cache before server restart:** `rm -rf /root/.cache/atom/*` — stale cache causes silent failures after code changes
- **Verify server with GPU, not just HTTP:** `curl /health` can return OK even when model is not loaded. Always check `rocm-smi --showmemuse` (VRAM% > 0) to confirm
- **On any server/GPU error, run `/debug-guide` first** — do not blindly retry
- **Fix-then-sweep**: after fixing a bug, immediately grep for the same pattern across the codebase and fix all occurrences in one pass
- **Name-matches-function**: variable, function, and file names must accurately describe what they do. When behavior changes, rename immediately — stale names mislead future readers
- **Names follow the repo's vocabulary**: dimensions, parameters, attributes, constants and kernel symbol / build-key fields use the full nouns the repo already uses — `num_tokens`, `vocab_size`, `head_dim`, `batch_size`, `hidden_size`, `tp_size` / `tp_rank`, `shard_size`, `num_embeddings_per_partition`, `num_tokens_per_req`, `wave_size`; a count is `num_<things>`, a per-unit count `<things>_per_<unit>`, a bool `has_<thing>` / `is_<state>`. No single-letter or coined names for anything passed between functions or stored (`rows` / `S` / `W` / `B`, `shard_width`, `k_rows`, `cus`, `g1`, `mb`); shape comments read `(num_tokens, vocab_size)`, not `[rows, S, W]`. A new name needs a precedent in the repo (`grep` it); one with none is the maintainers' call. Short names are fine only for loop indices and register-level hardware terms inside a kernel (`lane`, `wave`, `tile`). Renaming a kernel symbol field must leave the ISA unchanged (compare the `.text` hashes)

## Key Development Patterns

- **Adding a model**: see `/add-model` for full guide
- **Model reuse**: DeepSeek V3/V3.2/GLM-5 share `deepseek_v2.py`; MTP models in `deepseek_mtp.py`, `qwen3_next_mtp.py`, and `qwen3_5_mtp.py`
- **Compilation levels**: `--level` 0=eager, 1=torch.compile, 2=dynamo once, 3=piecewise compile (default); CUDA graphs are `--cudagraph-mode`'s, independent of the level

## Dependencies

- **AITER** (`from aiter import ...`) — GPU compute kernels
- **MORI** — MoE expert-parallel all-to-all communication
- **RCCL** — collective communication primitives

## Detailed Guides

| Topic | Source |
|-------|--------|
| Architecture | `docs/architecture_guide.md` |
| Environment variables | `docs/environment_variables.md` |
| Compilation & CUDAGraph | `docs/compilation_cudagraph_guide.md` |
| Model support | `docs/model_support_guide.md` |
| Structured output | `docs/structured_output_capabilities.md` |
| Extensions | `docs/extensions.md` |
| Model ops (AITER kernels) | `docs/model_ops_guide.md` |
| Scheduling & KV cache | `docs/scheduling_kv_cache_guide.md` |
| Serving & benchmarking | `docs/serving_benchmarking_guide.md` |
| Configuration | `docs/configuration_guide.md` |
| Distributed | `docs/distributed_guide.md` |
| EPLB (expert placement policies) | `docs/eplb_guide.md` |
| Dynamic chunked pipeline parallel | `docs/dynamic_chunking_guide.md` |
| Metrics & observability | `docs/metrics_guide.md` |
| Weight cache (`ATOM_PRELOAD`, `/model_weight/*`) | `docs/weight_cache.md` |
| Weight cache rules for model code | `docs/weight_cache_rules.md` |
| ATOMesh multimodal images and E/P/D (design) | `docs/atomesh_multimodal_epd.md` |
| CI/PR workflow | `/ci-pr-guide` |
| Performance benchmark | `/benchmark-guide` |
| Debugging | `/debug-guide` |
| Adding a model | `/add-model` |
| MiniMax-H3 (video+audio diffusion) | `recipes/MiniMax-H3.md` |
| DeepSeek-V4.1-Flash | `recipes/DeepSeek-V4.1-Flash.md` |
| Qwen3.8-Flash-Next mono decode | `recipes/Qwen3.8-Flash-Next-Mono-Program.md` |
