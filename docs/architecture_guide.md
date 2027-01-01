# ATOM architecture guide

## Quick reference

| Class | Import | Purpose |
|-------|--------|---------|
| `LLMEngine` | `from atom.model_engine.llm_engine import LLMEngine` | User-facing inference API |
| `InputOutputProcessor` | `from atom.model_engine.llm_engine import InputOutputProcessor` | Tokenize/detokenize, TTFT/TPOT stats |
| `CoreManager` | `from atom.model_engine.engine_core_mgr import CoreManager` | Multi-process orchestration via ZMQ |
| `EngineCore` | `from atom.model_engine.engine_core import EngineCore` | Per-process engine loop |
| `DPEngineCoreProc` | `from atom.model_engine.engine_core import DPEngineCoreProc` | Data-parallel engine core variant |
| `ModelRunner` | `from atom.model_engine.model_runner import ModelRunner` | Per-GPU model execution |
| `Scheduler` | `from atom.model_engine.scheduler import Scheduler` | Prefill-first request scheduling |
| `BlockManager` | `from atom.model_engine.block_manager import BlockManager` | KV cache block allocation |
| `Sequence` | `from atom.model_engine.sequence import Sequence` | Request state and token tracking |
| `ForwardContext` | `from atom.utils.forward_context import ForwardContext` | Global forward pass metadata |
| `Config` | `from atom.config import Config` | Master configuration dataclass |

## System overview

ATOM (AiTer Optimized Model) is AMD's lightweight LLM inference engine, inspired by vLLM's architecture and built on the [AITER](https://github.com/ROCm/aiter) kernel library for ROCm/HIP GPUs.

Key design principles:

- **Multi-process architecture** — each engine core runs in its own process, with ZMQ-based IPC connecting the user-facing API to one or more GPU workers.
- **AITER-native execution** — model forward passes use AITER's optimized attention, MoE, sampling, and communication kernels rather than generic PyTorch operators.
- **CUDA graph acceleration** — decode batches are captured into CUDA graphs for replay, eliminating per-step kernel launch overhead.
- **Prefill-first scheduling** — the scheduler prioritizes prompt prefills before decode steps, following vLLM's continuous batching strategy.
- **Speculative decoding** — optional EAGLE/MTP (Multi-Token Prediction) draft models propose tokens that are verified via rejection sampling.

## Component architecture

```text
LLMEngine (user-facing API)
├── InputOutputProcessor (tokenize/detokenize, TTFT/TPOT stats)
├── CoreManager (multi-process orchestration via ZMQ)
│   └── EngineCore (one per DP rank, runs in its own process)
│       ├── ModelRunner (per-GPU execution via AsyncIOProcManager)
│       │   ├── Model (Qwen3, Llama, DeepSeek, Mixtral, etc.)
│       │   ├── Sampler / RejectionSampler
│       │   └── EagleProposer (optional MTP draft)
│       └── Scheduler
│           └── BlockManager (KV cache block management)
└── Config (master configuration)
```

**Supported model architectures** (registered in `support_model_arch_dict`, a module-level dict in `atom/models/registry.py`):

| Architecture key | Implementation |
|---|---|
| `Qwen3ForCausalLM` | `atom.models.qwen3.Qwen3ForCausalLM` |
| `Qwen3MoeForCausalLM` | `atom.models.qwen3_moe.Qwen3MoeForCausalLM` |
| `LlamaForCausalLM` | `atom.models.llama.LlamaForCausalLM` |
| `MixtralForCausalLM` | `atom.models.mixtral.MixtralForCausalLM` |
| `DeepseekV3ForCausalLM` | `atom.models.deepseek_v2.DeepseekV2ForCausalLM` |
| `DeepseekV32ForCausalLM` | `atom.models.deepseek_v2.DeepseekV2ForCausalLM` |
| `GptOssForCausalLM` | `atom.models.gpt_oss.GptOssForCausalLM` |
| `Glm4MoeForCausalLM` | `atom.models.glm4_moe.Glm4MoeForCausalLM` |

## Request lifecycle

A request flows through the system in ten steps:

1. **`LLMEngine.add_request()` / `generate()`** — you submit a list of prompts (strings or pre-tokenized token IDs) together with `SamplingParams`.

2. **`InputOutputProcessor.preprocess()`** — each prompt is tokenized via the HuggingFace tokenizer. A `Sequence` object is created to track the request's state, timing, and block allocation. `arrive_time` is recorded.

3. **`CoreManager.add_request()`** — the list of `Sequence` objects is serialized with `pickle` and sent over a ZMQ `ROUTER` socket. When multiple DP ranks are active, requests are routed by a configurable load-balancing strategy (`least_requests` by default; `round_robin`, `least_tokens` and `prefix_spread` also available).

4. **`EngineCore.process_input_sockets()`** — an I/O thread on the `EngineCore` process receives the serialized data on a ZMQ `DEALER` socket, deserializes it, and places the sequences into the `input_queue`.

5. **`EngineCore.busy_loop()`** — the main execution loop pulls from `input_queue` via `pull_and_process_input_queue()`, feeds new sequences into the scheduler, and repeatedly calls `_process_engine_step()` until all work is done.

6. **`Scheduler.schedule()`** — implements prefill-first scheduling. Waiting sequences are scheduled for prefill if they fit within `max_num_seqs` and `max_num_batched_tokens` and the `BlockManager` can allocate blocks. If no prefills are pending, running sequences are batched for decode. The scheduler returns a `ScheduledBatch` and the corresponding sequence map.

7. **`ModelRunner.forward()`** — executes the three-phase forward pass:
   - `prepare_model()` — assembles input IDs (handling deferred output from previous steps), builds attention metadata, and gathers sampling temperatures.
   - `run_model()` — runs the model forward. Prefill and large batches run eagerly; decode batches replay captured CUDA graphs. Returns the hidden states.
   - `run_lm_head()` — the LM head on the forward's stream: a verify head's ids where they stand for the step, or its verify by the probability ratio where it verifies a lossless drafter's sampled step itself, else the logits (`compute_logits()`).
   - `postprocess()` — samples tokens from the head's output (or runs rejection sampling for speculative decoding), prepares deferred output via `tokenIDProcessor`, and optionally proposes draft tokens through `EagleProposer`.

8. **`Scheduler.postprocess()`** — appends sampled tokens to each `Sequence`, records `first_token_time`, checks stop conditions (EOS, stop token IDs, stop token sequences, `max_tokens`), and moves finished sequences out of the running queue. The `BlockManager` deallocates blocks for finished sequences.

9. **Output via ZMQ** — finished sequences are placed on the `output_queue`. A dedicated output thread serializes them and sends them over a ZMQ `PUSH` socket back to the `CoreManager`, which receives them on a `PULL` socket and places them in `outputs_queue`.

10. **`InputOutputProcessor.postprocess()`** — detokenizes completed sequences, computes TTFT (Time To First Token) and TPOT (Time Per Output Token), and returns structured output dictionaries.

## Forward context pattern

ATOM uses a module-level global `ForwardContext` to pass metadata through CUDA graph boundaries without threading it as function parameters.

**Core dataclasses** (defined in `atom/utils/forward_context.py`):

- **`ForwardContext`** — top-level container holding:
  - `attn_metadata` (`AttentionMetaData`) — cumulative sequence lengths, block tables, slot mappings, and backend-specific metadata.
  - `context` (`Context`) — positions, prefill flag, batch size, graph batch size, draft flag.
  - `dp_metadata` (`DPMetadata`) — cross-DP-rank token counts and cumulative sums.
  - `spec_decode_metadata` (`SpecDecodeMetadata`) — draft token IDs, target/bonus logits indices.
  - `kv_cache_data` (`dict[str, KVCacheTensor]`) — per-layer KV cache tensor references.

- **`Context`** — lightweight struct: `positions`, `is_prefill`, `batch_size`, `running_bs`, `running_tokens`, `is_draft`. The last two are the step's DP-unified padded shape: sequences and hidden_states rows respectively.

- **`DPMetadata`** — data parallel metadata holding every rank's running tokens (`running_tokens_per_dp_rank`, a numpy array), with `gather_running_tokens()` (all-reduce, for a caller that knows only its own count), `max_tokens_across_dp`, and `get_sizes_across_dp()`.

**Global accessors:**

| Function | Purpose |
|---|---|
| `set_forward_context(attn_metadata, atom_config, context, running_tokens_per_dp_rank, ...)` | Set the global context before a forward pass |
| `get_forward_context()` | Retrieve the current context (used by attention backends) |
| `reset_forward_context()` | Clear after forward pass completes |
| `set_kv_cache_data(kv_cache_data)` | Register KV cache tensors at initialization |

This pattern enables stateless dispatch: attention backends and model operators call `get_forward_context()` to access metadata without requiring it as a function parameter, which is critical for CUDA graph compatibility.

## Model hooks (verify head, deferred status, decode round)

Two switches of `ModelRunner` let a model take over part of a step; neither
is specific to one model, and a model that uses neither runs exactly as before.

- **The verify head.** `ModelRunner.run_model` returns the forward's hidden
  states; a decode graph records the forward alone, and the head runs after it,
  eagerly, on the forward's stream (`ModelRunner.run_lm_head`, whose `LmHeadOutput`
  `postprocess` takes; under RapidServe inside the CU-masked decode stream).
  A verify head (`atom/model_ops/verify_head.py`
  `VerifyHead`, bound once at install by `ModelRunner._bind_verify_head`: the
  model's own `verify_head`, else for a drafted model whose logits are its
  `ParallelLMHead` the shared mono LM head launch, `atom/mono/lm_head`, in
  front of ATOM's Triton `ArgmaxVerifyHead` on the steps it does not serve)
  handles the scheduled requests in `VerifyHead.verify_step`. It returns
  `verify_ids.VerifyOutput` with token ids of shape `[requests, num_spec_steps + 1]`
  and status of shape `[3, requests]` (accepted, rejected, anchor row), or None
  to request logits. For sample-and-match it calls `sample_token_ids` only
  when `VerifyHead.samples_step` accepts the step. This requires
  no logprobs, structured output or required channel, exact or forced
  acceptance, a full draft span per request, and rows that are
  all greedy or all sampled in a supported mode (`samples` /
  `samples_top_p(rows)`: the mono LM head samples a row within its top-p in the
  launch, `atom/mono/lm_head/top_p*.py`).
  A sampled step with a lossless draft requires ratio verification.
  The V4.1 mono head can fuse verification when
  only the verifier reads the logits, every request has its full draft span,
  and the draft ids agree across ranks. Both picks and fused verification
  run on the scheduled requests' rows. A head reading an in-graph result
  uses the captured width. Both ratio paths use `DSparkLossless.verify_inputs`
  for the same conditional rates under forced acceptance. When the head does
  not serve the step or returns None, the logits (`ModelRunner.compute_logits`,
  which an RLHF rollout masks past the true vocabulary, binding no verify head),
  the sampler and the rejection sampler run as before. As on every other step,
  the output ids are broadcast over TP unless the head's agree
  (`VerifyHead.ids_agree`) or the step was verified by the probability ratio
  with a TP-sharded DSpark draft (`DSparkLossless.ratio_spec.ids_agree`; never under
  PCP/SP), and each request's next id (the next forward's
  ids, the drafter's anchor) is gathered from those ids (rank 0's where
  broadcast).
- **The deferrable status wait.** An attention builder may say a step consumes
  the previous verify's verdict on the device rather than its host-side status
  (`AttentionMetadataBuilder.consumes_device_verdict`, asked once a step in
  `prepare_model`): `tokenIDProcessor.prepare_input_ids` then builds the step
  from zero rejected / bonus counts and the runner takes the status
  (`take_deferred_spec_status`) right after the target's launch, where
  `postprocess` needs it. A prefill defers it the same way: it carries no
  request over, so nothing before its launch reads the status. The GDN builder
  (Qwen3-Next, Qwen3.5) consumes the verdict on the device on every MTP verify
  that carries requests over
  (`AiterAttentionMetadataBuilder.rebases_decode_on_verdict`): it lays the
  step out at the scheduler's lengths and moves it on the device, from the
  verdict the previous forward left there (`tokenIDProcessor.device_spec_counts`,
  `atom/model_ops/decode_verdict.py`): context lengths, `kv_indptr`, positions
  (or MRoPE planes), slots and GDN's `num_accepted_tokens`.

DeepSeek-V4.1's metadata builder also takes a model's decode round
(`atom/model_engine/model_hooks.py`, `DecodeRound`, handed over by the model's
install: `DeepseekV41MetadataBuilder.use_decode_round`) and asks it at its own
points of a step: `consumes_device_verdict` (its answer to the runner),
`service` before the layout, `laid_out` after it and `committed` before the
speculative commit (at the anchors the runner commits). `DecodeRound.service`
is the step's one routing decision, `AttentionMetaData.served_by_round`
(`RoundService`): `NONE`, or `FORWARD` (the model's own forward runs every
layer, looks its Engram rows up itself and writes the DSpark draft's context
KV), `LEAN` (laid out without the compress plans and step planners nothing it
runs reads) and `DEVICE` (positions advanced on the device from the previous
verdict). The builder decides it once before the step's layout; the builder,
its cache, Engram staging (`EngramStep.served_by_round`), the DSpark proposer
and the model's forward all read it, so they agree on every step.

DeepSeek-V4.1's high-interactivity monokernels (`atom/models/deepseek_v41/mono/hi_*.py`,
`round/`, the FlyDSL runtime in `hi/`; on only with `ATOM_DSV41_MONO_HI=1`, where
`hi_gate` says they serve: MI355X at TP2, TP4 or TP8) use all three: `hi_dispatch` wraps the model
(`HiDecodeModel`, whose verify head, `HiVerifyHead`, takes the in-graph head and
post-verify's outputs, `round/post_verify.py`), and `round.HiRound` is its decode round
(the device round, `round/device_round.py`, consumes the device verdict).

## Multi-process architecture

ATOM uses a multi-process design with ZMQ sockets for inter-process communication:

```text
                    ┌──────────────────────────────────┐
                    │          LLMEngine               │
                    │  ┌────────────────────────────┐  │
                    │  │    CoreManager              │  │
                    │  │                             │  │
                    │  │  ROUTER ──────► DEALER      │  │
                    │  │  (input)        (per rank)  │  │
                    │  │                             │  │
                    │  │  PULL ◄─────── PUSH         │  │
                    │  │  (output)      (per rank)   │  │
                    │  └────────────────────────────┘  │
                    └──────────────────────────────────┘
                          │                    ▲
                 pickle   │                    │  pickle
                          ▼                    │
           ┌──────────────────────────────────────┐
           │         EngineCore (Process)          │
           │                                       │
           │  input_queue ──► busy_loop             │
           │                    │                   │
           │  ┌─────────────────▼───────────────┐  │
           │  │  AsyncIOProcManager              │  │
           │  │  ┌────────────────────────────┐  │  │
           │  │  │ ModelRunner (TP rank 0)     │  │  │
           │  │  │ ModelRunner (TP rank 1)     │  │  │
           │  │  │ ...                         │  │  │
           │  │  └────────────────────────────┘  │  │
           │  └──────────────────────────────────┘  │
           │                                       │
           │  Scheduler + BlockManager             │
           └──────────────────────────────────────┘
```

**Socket types:**

| Socket | Type | Direction | Purpose |
|---|---|---|---|
| Input | `ROUTER` (CoreManager) / `DEALER` (EngineCore) | CoreManager → EngineCore | Send requests and control commands |
| Control | `ROUTER` (CoreManager) / `DEALER` (EngineCore) | CoreManager → EngineCore | Serialized utility and collective-RPC commands |
| Output | `PUSH` (EngineCore) / `PULL` (CoreManager) | EngineCore → CoreManager | Return finished sequences and stream outputs |
| Worker forward output | `PUSH` (TP rank 0) / `PULL` (AsyncIOProcManager) | ModelRunner → AsyncIOProcManager | Rank 0's forward results |
| Worker KV output | one `PUSH` / `PULL` pair per TP rank | ModelRunner → AsyncIOProcManager | Each rank's KV completion answer |
| Worker RPC output | one `PUSH` / `PULL` pair per TP rank | ModelRunner → AsyncIOProcManager | One correlated collective-RPC reply per worker |
| KV progress doorbell | one `PULL` per engine, one `PUSH` per worker | offload load pool → EngineCore | Only on an engine that runs step hooks (`EngineCore.runs_step_hooks`; not the P/D or PP cores) where `progress_doorbell.enabled` (`ATOM_OFFLOAD_LOAD_EVENT_WAIT` and an offload tier that loads early): bound before its workers start and stopped by its `exit` (`progress_doorbell.serve`); a worker connects only to the address it is handed (`progress_doorbell.connect`) |

A worker sends on its three output channels from its main thread (`PushSender`, no lock): a handoff to a sender thread waits for the GIL the main thread holds, measured at up to a switch interval (5 ms) on rank 0's forward results.

**Process hierarchy:**

- **`CoreManager`** spawns one `EngineCore` process per DP rank using `multiprocessing.Process`.
- Each **`EngineCore`** creates an `AsyncIOProcManager`, which in turn spawns one subprocess per TP rank.
- Each **`ModelRunner`** subprocess initializes AITER's distributed environment via `init_dist_env()` from AITER, setting up NCCL communication across TP ranks.

**Data-parallel variant** (`DPEngineCoreProc`):

When `data_parallel_size > 1` (and not `--enable-dwdp`, whose engines each step on their own as a plain `EngineCore`), each EngineCore process is a `DPEngineCoreProc` that synchronizes with other DP ranks via `torch.distributed.all_reduce` on a Gloo process group. The `busy_loop()` override ensures all DP ranks stay in lockstep: a rank with no request runs a step with none (`dummy_execution()`) in the group's phase, to keep NCCL collectives synchronized.

### Collective worker RPC

`AsyncLLMEngine.collective_rpc()` sends a small control call to every DP
engine and every TP worker, returning `RpcResult` entries in DP-major,
TP-rank order. The wire types and request-id router live in
`atom/model_engine/collective_rpc.py`; worker dispatch and per-rank reply
sockets live in `atom/model_engine/async_proc.py`; capability aggregation is
split between `atom/model_engine/capabilities.py` and
`atom/rollout/capabilities.py`.

Every call carries a request id and a finite deadline. Both ordinary utility
replies and collective replies are routed to the caller holding that id; a
late reply is dropped rather than becoming the next utility caller's answer.
Worker exceptions are returned as `RpcResult.error`, preserving successful
rank results as well.

The API is synchronous and intended for control messages, not bulk tensor
transfer. A target returns plain data -- `None`, `bool`, `int`, `float`, `str`
and `bytes`, in lists, tuples and dicts -- since its reply is unpickled in
EngineCore and again in the API server; anything else, a tensor included, is
returned as that rank's error. Only the runner methods listed in
`COLLECTIVE_RPC_METHODS` run on this generic path, and they are exactly what
`get_worker_capabilities` advertises: the rest of a runner -- weight updates,
memory release/resume, its profiler, KV allocation, graph capture, dummy
forwards -- has EngineCore state around it that a direct call would bypass.
Pipeline-parallel and prefill/decode-disaggregated engines are also rejected
because their engine processes are not one-to-one DP ranks.
RPC targets (`collective_rpc`) must not perform cross-DP collectives: each EngineCore dequeues
control work independently, so another DP engine may already be waiting in the busy loop's state
all-reduce. A command that has to (one that runs the model's collectives across the DP engines, such
as a CUDA graph recapture) is a utility command sent with `dp_sync=True`
(`CoreManager.broadcast_utility_command_sync(cmd, ..., dp_sync=True)`; not for weight updates or KV
changes). `CoreManager` sends one `dp_sync` command at a time (the next waits on a lock until the
previous one is answered or has timed out), so two callers' commands cannot reach two engines in
opposite orders and each engine needs one slot. A DP engine holds the command in its slot (`hold_group_command`), and the
busy loop's DP vote carries it: the same all-reduce as the other flags carries
``(ready_id, -ready_id, expired)``, where ``ready_id`` is the id derived from the command's
`request_id` (the same on every engine) if this rank holds it and is in `busy_loop`, or ``0`` if it
lacks the command or is inside `hold_round`. When ``head > 0`` and ``head == -neg_head``, every rank
is ready with the same command: all of them run it in that round through `dispatch_command`, held or
not (`_sync_dp_state` returns it with the other flags), then re-vote on the next round. The deadline
is decided by the reduced vote (never applied locally by one rank's clock alone), so a command that
is past it before every engine had it fails on all of them and runs on none; a late copy of any of
the last 64 expired commands is not held and is answered with the same error on arrival, so the caller
hears from every engine that nothing ran. An engine without a DP group just runs the command.

Direct, SHM, IPC and RDMA (``AsyncLLMEngine.receive_weights_rdma``) weight
updates are fenced sessions. The first bucket stops serving; CoreManager clears
the fence only after every DP engine completes the final bucket. Built-in
senders abort from ``finally`` if iteration stops early, and asynchronous
weight-update utility sends are rejected because they have no owner to finish
or abort them. ``AsyncLLMEngine.get_weight_sync_status()`` reports a fence, an
in-progress session, its last failure, and whether the weights are whole.

Every update carries the id of the sync it belongs to: one per
``weight_sync_session()`` until that sync finishes, and one per update sent
outside a session. A session whose update failed sends nothing more, and an
engine refuses the remaining updates and the finish of a failed or aborted
sync, so the rest of a failed sync cannot commit as a new one. Recovering takes
a new sync that rewrites every parameter: once a sync has failed or been
abandoned between buckets, the runners refuse to complete one that leaves any
parameter as it was. Weights may be resumed while fenced, since after
``sleep(level=2)`` only a resume gives released parameters storage again; the
fence keeps serving off until that complete sync commits.

What syncs the runners can take is asked once, at engine startup, when
``Config.weight_sync_runner`` says they answer ``get_worker_capabilities``
(``AsyncLLMEngine`` sets it); a runner that cannot answer fails startup. Each
engine reports the answer in its READY, and CoreManager refuses a reload that
any engine's runners cannot take before any engine runs it -- under PP, one
stage's runners alone may be the ones that cannot. Such a sync -- a model a
reload cannot rewrite in place, such as MLA, prefill context parallelism,
expert-parallel or redundant-expert MoE, or weights in a format a
full-precision write cannot produce -- writes nothing and fences nothing. The
engine and the runners refuse it too, before writing. A sync whose updates
every rank refused before writing, or that never reached a rank, leaves the
fence and the prefix cache as they were when the sync began. Weights a sleep
discards are not whole either: the engine stays fenced until a sync that
rewrites every parameter.

An IPC update sent with ``is_checkpoint_format=True`` carries the checkpoint's
own tensors -- FP8 weights with their scales, under the checkpoint's names --
and is written without requantizing (``atom.rollout.checkpoint_sync``). The
runners report it as its own capability, ``checkpoint_format_weight_update``,
which CoreManager and each engine check as they check a full-precision reload.
A runner leaves the capability out of its report, and refuses such a sync
before writing, under prefill context parallelism or pipeline parallelism, when
a layer cannot restore its load-time layout after it, or when the checkpoint
directory holds no safetensors. It also refuses one before writing when a
checkpoint tensor routes to a parameter the model does not have, and an update
in the other format than the sync it is writing, either way round. A
checkpoint-format sync completes only once every checkpoint tensor the load
read was resent; after a failed one, a new sync has to resend them all before
the fence lifts.

The runners also report which resources sleep can free. Before preemption,
each engine rejects a release during a weight sync or one that would free KV
storage held by a connector or a builder such as DeepSeek-V4.1. Level 2 checks
all stages and replicas before sending the joint release. If any would discard
weights it cannot reload, neither resource is released. Resident sleep keeps
the allocations and invalidates cached prefixes. It resets the shared KV
buffer and DeepSeek-V4 pools in place. The DeepSeek-V4.1 backend retains
its arena and initializes slots as they are reused.

Requests wait for the resources to return, for every pipeline stage to confirm
wake and for any required full weight reload to commit. A lost release reply
requires a reload only if weights might have been discarded. If the workers
agree that restoration failed, they drop rebuilt pools and retain their sizes
for retry. During token graph capture, the ranks use the minimum free memory
across their data, tensor and prefill context parallel groups to decide which
buckets fit. Restart the engine if a pipeline wake misses a stage or its
workers, the distributed vote fails or distributed graph recapture fails.
A single worker can discard partial recordings, reset the cache and continue eagerly
after an ordinary capture error. If host-to-device publication failed or
remains unfinished, even eager execution requires an engine restart.

An RDMA stream is decided by the runners. Each waits for every broadcast for
at most its weight group's ``timeout_s``, and the group is built to abort its
communicator on a timeout rather than end the process. So a trainer that dies
mid-stream fails the stream on every rank once that timeout has passed since
the last frame each rank received, and the group has been torn down. The group
then has to be joined again, and the engine stays fenced until a sync rewrites
every parameter. A caller that stops waiting before the engine answers does
not learn whether the stream was written, and the engine stays fenced the same
way. A stream's version is used up only once FINISH commits it, so a sync the
engine failed can be retried at the same version. The engine keeps each group's
committed version, and forgets it when the runners join that group anew or
leave it; so ``collective_rpc`` takes ``group_name`` only as a keyword for
``init_rdma_weight_group`` and ``destroy_rdma_weight_group``, and refuses
either call otherwise.

## Sequence lifecycle

The `Sequence` class (in `atom/model_engine/sequence.py`) is the central data structure tracking a single request through the engine.

**Key fields:**

| Field | Type | Purpose |
|---|---|---|
| `id` | `int` | Auto-incrementing unique identifier |
| `token_ids` | `list[int]` | Full token sequence (prompt + generated) |
| `num_prompt_tokens` | `int` | Length of the original prompt |
| `num_tokens` | `int` (property) | Total length including generated tokens |
| `block_table` | `list[int]` | KV cache block IDs allocated to this sequence |
| `state_slots` | `list[int]` | Every per-request stateful-attention slot the sequence holds: `[0]` committed, `[1:]` speculation rollback (Qwen3-Next / Qwen3.5 GDN layers, Kimi-K3 KDA, the DeepSeek-V4 compressor ring; future stateful attentions plug in via the same mechanism). Empty if unallocated or not a stateful-attention model |
| `state_slot` | `int` (property) | `state_slots[0]`, or `-1` — the slot the forward reads and writes |
| `status` | `SequenceStatus` | Current lifecycle state |
| `type` | `SequenceType` | Current execution type |
| `temperature` | `float` | Sampling temperature |
| `max_tokens` | `int` | Maximum completion length |
| `arrive_time` | `float` | Timestamp when request entered the system |
| `first_token_time` | `float` | Timestamp of first generated token (for TTFT) |
| `leave_time` | `float` | Timestamp when request finished (for TPOT) |
| `spec_token_ids` | `list[int]` | Speculative/draft token IDs for MTP |
| `stream_callback` | `Callable` | Optional per-token streaming callback |

**Status transitions:**

```text
WAITING ──(scheduled for prefill)──► RUNNING ──(stop condition met)──► FINISHED
   ▲                                    │
   └────────(preempted by scheduler)────┘
```

- `SequenceStatus.WAITING` — queued in the scheduler's waiting deque, awaiting block allocation.
- `SequenceStatus.RUNNING` — actively being processed (prefill or decode).
- `SequenceStatus.FINISHED` — stop condition met (EOS, stop token, stop sequence, or `max_tokens`). Blocks are deallocated.
- `SequenceStatus.EXIT_ENGINE` — sentinel status used to signal engine shutdown.

**Execution types:**

- `SequenceType.DUMMY` — initial state before scheduling.
- `SequenceType.PREFILL` — prompt processing phase (all prompt tokens in one batch).
- `SequenceType.DECODE` — autoregressive token generation (one or more tokens per step with MTP).

## Speculative decoding (MTP / EAGLE)

ATOM supports speculative decoding via `EagleProposer` (in `atom/spec_decode/eagle.py`), which uses Multi-Token Prediction (MTP) draft models to propose candidate tokens that are verified by the target model through rejection sampling.

### Supported MTP architectures

The `support_eagle_model_arch_dict` maps HuggingFace architecture keys to draft model implementations:

| Architecture key | Implementation | Used by |
|---|---|---|
| `DeepSeekMTPModel` | `atom.models.deepseek_mtp.DeepSeekMTP` | DeepSeek-R1, DeepSeek-V3 |
| `Qwen3NextMTPModel` | `atom.models.qwen3_next_mtp.Qwen3NextMTP` | Qwen3-Next |
| `Qwen3_5MTPModel` | `atom.models.qwen3_5_mtp.Qwen3_5MTP` | Qwen3.5 |

### Weight sharing

`EagleProposer.load_model()` shares weights between the draft and target models to save memory. It uses `_share_if_not_loaded()`, which checks whether a parameter key exists in the `loaded_weights_record` set returned by the model loader. If the key is absent (meaning the checkpoint did not contain that weight), the draft module's attribute is replaced with a reference to the target model's corresponding parameter. This avoids comparing tensor values and instead relies on the loader's bookkeeping of which weights were actually present in the checkpoint.

Two sharing patterns are handled:

- **Per-layer `shared_head.head`** (DeepSeek MTP) — each MTP layer has a `shared_head` whose `head` weight is shared with `target_base.lm_head` if not loaded from the checkpoint.
- **Top-level `lm_head`** (Qwen3.5 / Qwen3-Next MTP) — the draft model's `lm_head` is shared with the target if not loaded.

The `embed_tokens` layer is always shared when shapes match and pipeline parallelism is not used.

### Propose loop: metadata is the backend's, not the proposer's

`EagleProposer._propose()` (the flavor body `Drafter.propose` calls) iterates `mtp_k` draft steps. Every step calls
`runner.attn_metadata_builder.prepare_mtp_decode()` and merges the dict it
returns into `attn_metadata`, so *which* fields a step updates — `kv_indptr`
and `kv_indices` for MLA, `block_tables` and `context_lens` for MHA — is the
backend's answer and not a branch here. The proposer passes
`num_reject_tokens` on `i == 0` only, which is how the previous step's
rejected speculative tokens are taken back out.

One thing does branch, on a builder capability rather than a model family:
`fuse_mtp_decode_position_update`. Where a builder sets it, the per-step
position bump and the `context_lens` increment ride into its kernel through
`update_context_lens` / `positions_out`; where it does not, `_propose()` does
both itself before the call.

### `prepare_mtp_decode()`

Each attention backend provides its own `prepare_mtp_decode()` implementation:

- **`AiterMLAAttnMetadataBuilder`** (`atom/model_ops/attentions/aiter_mla.py`) — for MLA attention, increments `kv_indptr` by the cumulative query sequence lengths and regenerates `kv_indices` via `kv_indices_generate_triton`. Supports incremental updates (`only_update=True`) for persistent worker buffers used by AITER's paged attention.
- **`GDNAttnMetadataBuilder`** (`atom/model_ops/attentions/gdn_attn.py`) — for GDN hybrid models with paged KV cache, regenerates `kv_indices` for the new `max_seqlen_k` after each draft token. The `kv_indptr` (block count) stays unchanged since the page table is stable within a draft step. The `only_update` and `num_reject_tokens` parameters are unused — GDN always does a full `kv_indices` regeneration.

## Source files

| File | Description |
|------|-------------|
| `atom/model_engine/llm_engine.py` | `LLMEngine` user-facing API, `InputOutputProcessor` for tokenization/detokenization and TTFT/TPOT statistics |
| `atom/model_engine/engine_core.py` | `EngineCore` main execution loop, `DPEngineCoreProc` data-parallel variant, `EngineCoreRequestType` message protocol |
| `atom/model_engine/engine_core_mgr.py` | `CoreManager` ZMQ orchestration, process launching, load-balanced DP dispatch |
| `atom/model_engine/model_runner.py` | `ModelRunner` per-GPU execution (model loading, CUDA graph capture, forward pass), `tokenIDProcessor` deferred output handling |
| `atom/model_engine/model_hooks.py` | `DecodeRound`, the decode round a model's install may give DeepSeek-V4.1's metadata builder |
| `atom/model_engine/dp_routing/prefix_spread.py` | `PrefixSpreadRouter`: the `--dp-load-balance prefix_spread` prefix index and placement rule `CoreManager` calls under its load-balancing lock |
| `atom/model_engine/dp_routing/share_cache.py` | `ShareCacheRouter`: the `--dp-load-balance share_cache` placement over the prefix index. Default: the backlog rule with `ATOM_DP_LB_REQ_EQUIV` (`SharedWorkPlacement`). With `--dp-share-cache-lockstep` and a loading Mooncake Store on an aggregated engine (`LOCKSTEP_TIERS`): the rank where a request adds the least lockstep step time (reported prefill backlog, in-flight requests, the request's own wait: tier load and the prefill queued on that rank; `LockstepCostPlacement`) |
| `atom/model_engine/dp_routing/backlog.py` | `BacklogLedger`: per-rank prefill backlog as `CoreManager` sees it (reports plus the charges they do not cover yet) |
| `atom/model_engine/dp_routing/policies.py` | Stateless, session-affinity, prefix-spread and share-cache placement policies with common request lifecycle hooks |
| `atom/model_engine/dp_routing/route.py` | Placement rank, prefix credit, moved tokens and routing counter/label names |
| `atom/model_engine/dp_routing/topology.py` | Effective prefix-routing topology used by the manager and MP deployment checks |
| `atom/model_engine/scheduler.py` | `Scheduler` prefill-first scheduling, `ScheduledBatch` batch descriptor, `ScheduledBatchOutput` forward results |
| `atom/model_engine/engine_stats.py` | `EngineStats` — MTP acceptance, prefix-cache hits, and the periodic engine-status line, each on its own cadence |
| `atom/model_engine/sequence.py` | `Sequence` request state, `SequenceStatus` and `SequenceType` enums |
| `atom/model_engine/block_manager.py` | `BlockManager` KV cache block allocation with optional prefix caching |
| `atom/model_engine/request.py` | `RequestOutput` dataclass for streaming callbacks |
| `atom/model_engine/async_proc.py` | `AsyncIOProcManager` and `AsyncIOProc` for spawning and managing ModelRunner subprocesses |
| `atom/utils/forward_context.py` | `ForwardContext`, `Context`, `DPMetadata`, `SpecDecodeMetadata`, `AttentionMetaData` dataclasses and global accessors |
| `atom/config.py` | `Config` master configuration, `ParallelConfig`, `CompilationConfig`, `QuantizationConfig`, `SpeculativeConfig`, `KVCacheTensor` |
