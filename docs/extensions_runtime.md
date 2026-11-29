# Extension point: the runtime a plugin's kernels bind to

`atom/extensions/runtime.py` is a small read-only facade (contract version
`runtime.CONTRACT_VERSION`; `runtime.require(...)` is a plugin's probe). It has
contract tests in `tests/test_extension_runtime.py`, so a refactor of the forward
context, of AITER's parallel state or of the graph state fails in ATOM's
CI before it breaks a plugin. It imports neither torch, aiter nor mori at import time.

| function | what it says |
| --- | --- |
| `is_capturing()` | the code running now is recorded into a graph: ATOM's capture loop (its eager warmup forward included) or any stream capture |
| `capture_rows()` | while capturing, the pass's padded rows (`Context.running_tokens`), the bucket being recorded; else `None` |
| `valid_rows(padded)` | the `[1]` int32 device tensor with the pass's real row count, read in place by a captured kernel; `None` unless `padded` is the pass's whole rows, and outside a forward |
| `dp_rows()` | `DpRows(rows, per_rank, unified)`: what a collective inside the forward sizes by, not the local shape |
| `graph_single_stream()` | a graph window must stay on one stream (`ATOM_GRAPH_SIDE_STREAMS` off: a recorded fork is bound to a hardware queue and can run several times slower); a plugin forks only when it is False |
| `tp_group()`, `dp_group()`, `pcp_group()`, `ep_group()` | AITER's group coordinators (`ep_group()` is `None` without expert parallelism); the attributes to rely on: `world_size`, `rank_in_group`, `ranks`, `cpu_group`, `device_group`, `device_communicator` |
| `custom_comm(group)` | AITER's custom all-reduce object of the group, or `None` |
| `mori_heap(group=None)` | the MoRI symmetric heap, below |
| `release_graphs(runner)`, `recapture_graphs(runner)` | drop the runner's captured graphs; record them again (`capture_cudagraph`, whose events fire); a failed capture raises, it does not fall back to eager |

What stays a direct import of ATOM or AITER (a plugin's model is a second
implementation built from ATOM's components, not a generic interface):
`atom.model_ops.*`, `atom.models.*`, `atom.utils.forward_context` for the metadata
fields a model reads, `atom.mono.*` kernel building blocks. A plugin pins the ATOM
it was validated on and checks its imports with its own capability probe.

## The MoRI symmetric heap

`mori_heap(group)` is idempotent and process-global (it lives here, so it survives a
plugin module being imported again):

1. If the heap is up (a process group is registered as `"mori"`: aiter's
   all-to-all manager does it on the EP group), it is returned after checking that
   `group` has the heap's ranks (`MoriHeapIncompatible` otherwise; `None` means ATOM's
   EP group). The heap is never asked for its size before it exists: MoRI aborts the
   process then.
2. Where ATOM runs an all-to-all on the EP group, the heap is brought up by asking that
   communicator for its manager (`get_or_create_all2all_manager`), never by
   initializing shmem first: aiter's manager registers `"mori"` itself and raises
   if it is already registered.
3. Otherwise it is initialized once, on `group`: register the CPU group as `"mori"`,
   `shmem_torch_process_group_init("mori")`. Losing a registration race to aiter is the
   same as finding the group up.

Measured on 8 MI355X: the heap's whole size (`MORI_SHMEM_HEAP_SIZE`) is committed on
the device when it comes up (32 GiB less free memory on every rank right after init),
and `shmem_malloc` commits nothing more. So bring the heap up in `pre_warmup` (the KV
sizing then counts it) and treat what is left of it (`heap.remaining_bytes()`) as free:
a late tensor costs no device memory. Bringing it up after the sizing needs a
`late_allocation` of at least the heap's size. MoRI broadcasts its unique id from
global rank 0, so a group that does not start at global rank 0 cannot host the heap
(`MoriHeapError`); the heap's world is the whole job or a group that starts at rank 0.

Rules, enforced where they can be: allocations are collective over the heap's
world (same names, shapes and dtypes in the same order on every rank: each is
checked across the ranks); `heap.create_tensor(name, shape, dtype)` returns the
tensor it already made for a name; there is no free (MoRI's VMM mode returns
physical pages other ranks' mappings still name); the size is
`MORI_SHMEM_HEAP_SIZE`, read when the heap comes up, so set it in every process's
environment before; no allocation while a graph is recorded (MoRI synchronizes the
device).

## What a plugin may allocate, compile and create, and when

| when | what |
| --- | --- |
| `pre_warmup` (lifecycle) | allocate, JIT-compile, exchange IPC handles, create streams and communicators, bring up the heap: the KV sizing counts all of it, and it is before any capture |
| warmup | its forward may build lazily what it needs (counted too) |
| after `get_num_blocks` (`mark_kv_sized`) | a heap tensor only inside `with late_allocation(budget)` (collective, in a drained RPC; it costs no device memory while the heap has room); a heap bring-up, or any other device allocation, only within `late_headroom_bytes(group)` (the smallest free memory of any rank beyond ATOM's 2% margin) |
| capture | nothing: no allocation, no first collective of a group (NCCL connects peers on the first), no new stream, no device sync |
| serving | nothing |

Streams: ATOM creates its own (output copy, async execute, V4.1's alt streams, TBO's
communication stream, the Engram copy stream, KV transfer) before capture, and
creating one changes which hardware queue HIP gives a captured graph's branches; so a
plugin creates all of its streams and communicators in `pre_warmup`, in an order that
is the same on every rank, one side stream per device, and forks it in a recording
only when `graph_single_stream()` is False.

DP / EP: a collective inside the forward runs the same number of times, on the same
agreed rows (`dp_rows()`), on a dummy, a padded and an aligned-only step as on a real
one, whatever this rank's own data is.
