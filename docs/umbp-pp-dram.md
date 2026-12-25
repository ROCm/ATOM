# UMBP multipart HBM/DRAM sharing for MiniMax-M3

MiniMax-M3's paged KV and index cache have no per-request replay state. They
can use `umbp_pool` without DeepSeek's STATE replay prerequisite. The pool
provider accepts MiniMax-M3, including its NVFP4 pages and draft pool.
This reuses the stateless-backend and model-enablement approach in
[ATOM #3886](https://github.com/ROCm/ATOM/pull/3886).

## Pool contract

- Attention TP1 and PCP1 are required. PP requires FABRIC and `share_ratio=1`.
- A PP engine has one slot table and one allocation part per stage. Stage 0
  schedules block IDs; downstream schedulers must not Open/reset the pool.
- Each stage binds its local PAGE regions and reports Commit with its part ID.
  A block becomes readable only after every part covers its write stamp.
- Final owner progress travels through the existing FIFO metadata channel after
  preceding forwards, including when the pipeline becomes idle.
- The default `layout: "partitioned"` includes PP size and layer partition in
  the format group. Opt-in `layout: "canonical"` instead identifies every PAGE
  by namespace, global layer, field, dimension, dtype and head-major runs. PP
  and DP can reuse a complete matching logical schema with different parts
  and allocation offsets. Sharded PAGE regions remain unsupported.
- Use [MORI #1119](https://github.com/ROCm/mori/pull/1119) with matching FABRIC
  API v3 and named-layout API v1. `UMBP_L1_PEER_SOURCE=1` enables multipart HBM
  peer copies; `0` selects DRAM-only sharing. Both use the same canonical
  fragment order, without payload staging.

Both tray DRAM owners can store either compatible group. Use an explicit group
that identifies the model revision, and identical KV/index/draft formats and
logical PAGE schema for readers of that group. Positional layouts also
require matching partition settings. Each worker uses the same GPU
ordinal as its local UMBP service. A matching native helper/runtime is required.

Publishing an unchanged, previously published allocation must not revive an
older slot after a duplicate prefix replaced it. Such a slot may still be read
by a DRAM writer, even if the replacement was later evicted. Publication history
therefore survives index remapping and is reset on explicit clear or recycling.
The native read-pin and in-flight-copy protections remain enforced.

## DSpark draft window kept as per-request state

MiniMax-M3.1's DSpark draft may keep its sliding window as one ring per
request (`--dspark-config '{"draft_window_state": true}'`), copy-checkpointed
into raw PAGE units (`PageUnitCheckpointStore`). The pool keeps it the way the
Mooncake Store's state tier does, without a worker half of its own:

- The ring is no PAGE region, so a prefix another pool hands over comes
  without it. No hit resumes without one: `BlockManager._gated_hit` keeps a hit
  only up to a boundary whose image this rank holds. The runner accepts the
  copy state over a pool other ranks read because its builder says so
  (`checkpoints_ride_shared_pool`, `kv_block_pool.shared_pool_state_refusal`);
  every other copy state is still refused.
- At a share ratio of 1 the UMBP part holds its slot 0 for good as the null
  page of zero-padded block tables (`UmbpL1Pool(null_slot=True)`), and the
  images live in raw units of that part: blocks UMBP granted, held and never
  published as KV (`reserve_units`). Below a share ratio of 1 the private part
  reserves block 0, and a reservation takes the private part first.
- Under PP a raw unit is written and read by copies the batches carry, while
  the head stamps what it decided for the batch it is building. The head then
  stamps each batch with its flush stamp (`ScheduledBatch.pool_progress_stamp`)
  and every stage caps the progress it reports at the newest stamp it has
  issued (`UmbpPoolMemory.writes_issued`, `fences_pipeline_progress`): what the
  head decided in pass P takes effect outside only once every stage has issued
  batch P, at any pipeline depth.
- A copied prefix past the last image resumes on a rebuilt ring, the rebuild
  rung of the Mooncake Store's joint load: the furthest hash-block boundary
  `StateRebuild.tokens` (4,224 for M3.1) or more before the prompt's end and
  past the blocks held before the copy, on a fresh slot, with no checkpoint
  below the floor `StateRebuild.resume_read_tokens` past it
  (`BlockManager._pool_rebuild`). The ask stops at that rung, or at an image
  held past it (`_pool_ask_bounds`): a linear conversation copies no decode tail
  the decode published, and its demand rung counts only the blocks held before
  the copy, as the Store's counts only the HBM walk.
- An image that leaves HBM (evicted for room, or orphaned with its boundary
  block) stays in the pool, as the Store's state tier keeps its images beyond
  HBM (`pool_state_images.PoolStateImages`). Its raw units are published under
  keys of their own (`state_offload.pool_image_unit_hashes`, a BLAKE2b of the
  Store's image key per unit) and released: cached like any block, written to
  the DRAM store as the pool writes blocks, never in the KV index. A demoted
  image (a successor took over) or one shorter than a ring is not kept. Before
  a request's admission an image past the rung it already has is claimed back
  while its units are still cached here (no copy, no RPC), or copied in with
  the prefix's copy: its units' keys are probed first, a short image leaves
  the catalogue, the KV the copy takes stops at the chosen image's boundary,
  and the image's units still cached here are held through the grant. It is
  adopted as a READY HBM checkpoint, held for the request until its admission
  (`ADMISSION_HOLD_S` at most), and restored as any other. A copy brings one
  image at most and lets every other candidate go as it is asked (or, with
  `ATOM_POOL_ASK_ASYNC`, as its answer comes in). A second request for an
  image a copy is bringing waits for that copy, and asks for the image itself
  once the copy is over without it (`image_reasks`). A copy that stops in its
  KV, before the image's units, says nothing of the image: it stays in the
  catalogue (`image_fetches_untried`); the pool's `blocks_fetched` count KV
  blocks only, and an image's units count apart (`image_units_fetched`).
- What differs from the Store: an image goes into the pool when it leaves HBM,
  not when it is READY; the pool moves whole units (under PP2 a unit spans
  both stages' parts, so an image costs `units_per_checkpoint` blocks of both,
  and stage 0's half travels with it); and only the process that kept an image
  finds it again, since the keys carry a random incarnation: another rank, or
  a restarted P, rebuilds the ring instead. Finding another process's images
  needs a per-key probe in MORI's L1 (`Fetch` with `probe_only` counts a
  leading run only).
- `ATOM_STATE_IMAGE_VERIFY=1` checks every restored ring against its image's
  sums as stored, on the stage holding the ring (a diagnostic).
- The checkpoint store weighs its images against the cached blocks of both
  parts (`next_reusable_release`): the UMBP part answers with its least
  recently released cached block, which is UMBP's eviction order
  (`UMBP_L1_KEEP_COPIES` aside).
- Set the window on both sides of a P/D pair: the canonical PAGE schema
  differs without it, and peers refuse the other.

## Canonical configuration

Set the following extras on both engines, together with their distinct local
`address`, `node_id` and `namespace`:

```json
{
  "transport": "fabric",
  "layout": "canonical",
  "group": "same-model-and-draft-revisions",
  "share_ratio": 1.0,
  "fetch": true
}
```

For P/D, P fetches prefixes while D normally uses `fetch: false` and publishes
its own completed KV. Use one integrated native L1/Store service per tray.
An HBM hit must report completed FABRIC bytes with no DRAM load; a DRAM control
must identify the remote Store owner and actual loaded slots. An HTTP success
or a prefix metric alone is insufficient evidence.

This is a PAGE mapping between attention-TP1 layouts, not arbitrary tensor
resharding. The model/hash/KV/index/draft contract must still match. Missing
PAGE identities or schema differences fail registration. Native completion
covers every destination part before ATOM may use the copied prefix.

## Optional prefill slot reservations

The producer can overlap dirty L1 eviction writes with work on other slots.
Deploy the matching L1 server and Python binding from
[ROCm/mori#1258](https://github.com/ROCm/mori/pull/1258) first. This requires
`reserve` and `wait_writable`, including the `drop_queued` argument for
best-effort saves. Both options default to off.

* Set `ATOM_UMBP_RESERVE=1` on the PP4 MoRIIO producer with FABRIC,
  `share_ratio=1` and decode context parallelism of one. The pool still
  holds all prompt slots up front. Probe and victim selection still run
  synchronously. For each prefill chunk the scheduler hook waits for
  outstanding slots through the end of the chunk. A final producer decode
  step waits for the entire table. The fetch worker waits on destinations
  before copying.
* Add `ATOM_UMBP_RESERVE_BEST_EFFORT=1` to allow an imminent compute or
  fetch to skip old cache saves that the writer has not claimed. A skipped
  save may lower the future prefix hit rate. Active reads still finish.
  Release, clear and shutdown do not request cancellation.

On uncertain copy completion, stop using the pool. Releasing a slot without
confirming completion can expose new KV to an earlier transfer. The decode
consumer continues to use the existing allocation API. Neither option changes
the scheduler policy or requires a change to the router.

## Final canonical validation

The integration contains main `43ef299b4b4e9e87a8d555b9d7a394d0a47dc1cf`.
After the final main update, selected pool/lifecycle/scheduler and P/D/PP
checks passed 573 tests and 7 subtests. NVFP4 and request-resource CPU checks
passed 282 tests. Together: 855 passed and two skipped. The optional NVFP4 GPU page-view
import needs a newer main AITER API than the model deployment provides;
the CPU suite skips that stack-dependent test. Changed Python formatting,
diff checks and the paired MORI Sphinx build passed.

Final MORI runtime `1c7691ed` includes main `7be264a3`. Its native GPU matrix
passed HBM 1→4, 4→1, 4→4 and DRAM 1→4, 4→1 with source HBM released first.
Each case checked 36 slots, 380 named fields and 191,324,160 payload bytes,
including reversed region order, guards and untouched suffix. Native pool,
backing-store, peer, RPC, page-backend and peer-pool suites, 24 helper tests,
and two GPU import orders also passed.

The model port at `016e42cf343357261401a9c9afa1d179f103b427` uses the same
canonical connection, PAGE identity and binding method ASTs as this tree.
With that port and the final MORI runtime, D=DP4/EP4 source and P=PP4/TP1
HBM target each completed four fixed five-shot GSM8K questions correctly.
P fetched 9 slots / 50,872,320 bytes, loaded zero DRAM slots and reused 768
prompt tokens per request. Four routed P/D requests also completed correctly;
consumer digests matched all 380 PAGE regions from four producer stages.
The router uses standard chat roles; it rejects the model-specific `root`
role used to isolate the first cache block in direct model controls.

After D exited, P and its Store restarted empty with peer HBM disabled. P
restored 9 slots / 50,872,320 bytes from D's DRAM (Store GET local=0, remote=9).
All four requests were correct and full messages matched the HBM controls.
All model/service processes exited 0, pools were empty and task GPU processes
and ports were gone; VRAM returned to approximately 179 MB per GPU.

These controls do not establish full-model execution of this PR's exact tree.
PP MORI-IO handoff still needs the supplied branch's compatible implementation,
as described below. The paired runtime's broader transfer suite also has two
local DeviceGather `invalid kernel file` failures (35 passed, 4 skipped).
The recipe disables that local kernel; separate strict FABRIC byte checks pass.

## Deployment dependencies and earlier positional validation

The full-model validation used the supplied M3.1 branch at `d62f6646be97f297117ca1b80c2688fd464b07c7`
with a local port of this integration, and AITER at `bbd61bd52bdec61dd75355265c9bc31e34c2601a`.
It is **not an end-to-end run of this PR's exact tree**. The supplied branch
provides PP stage addressing, layer mapping and completion aggregation for
MORI-IO FABRIC WRITE; this pool change does not transplant that P/D implementation.
Deploying PP4 to DP4 P/D also requires that compatible handoff implementation.

The checkpoint was `amd/MiniMax-M3.1-Flash-Quark-MXFP4` at
`8543e8e665210c6866f1f8e6ef93a3b9ebe5718c`. Configuration: P=PP4/TP1,
D=DP4/EP4 with attention TP1, NVFP4 sparse KV, FP4 index, block 128, real
DSpark K7, CUDA/PP token graphs, and 8 GiB DRAM per tray. DRAM reads used
strict FABRIC with host endpoints, zero staging/scratch and remote caching off.

| Check on the validation port | Result |
| --- | --- |
| Official full GSM8K, 5-shot chat/multiturn, C16 | 1,319/1,319 completed; flexible-extract 95.60%, strict 95.15%; recipe gate 94.5% |
| Arithmetic and parsed tool call | Passed |
| Long inputs, 4,216 / 8,314 / 16,506 / 24,698 tokens | 8/8 correct, no truncations |
| Finite 512 requests, C512, 64 neutral prefixes repeated eight times | 512/512 correct, no errors/truncations; 8,314 input tokens and output cap 1,024 |
| PP and DP remote DRAM reload after source models exited | Both directions loaded 6 slots / 33,914,880 bytes; each Store reported local=0, remote=6 |
| Earlier P/D data diagnostic | 466 transfers matched all 380 PAGE-region digests across four stages |
| Final shutdown | Model/Store/master/router exits 0; pools empty; no positive retained VRAM relative to the initial baseline |

Earlier concurrent runs exposed the slot-republication bug fixed here. After
the fix, the original instruction-like filler still truncated 21/512 outputs
with a 128-token cap and 1/512 with a 1,024-token cap. The final neutral filler
is a different synthetic input set; it does not erase those results.

These are bounded correctness checks, not sustained 512-session AgentX,
universal token determinism, or a performance comparison. These earlier results do not validate the newly added canonical path.
Canonical HBM/DRAM data checks and final model controls are recorded separately.
