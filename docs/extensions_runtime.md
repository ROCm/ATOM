# Extension point: the runtime a plugin's kernels bind to

`atom/extensions/runtime.py` is a small read-only facade (contract version
`runtime.CONTRACT_VERSION`; `runtime.require(...)` is a plugin's probe). It has
contract tests in `tests/test_extension_runtime.py`, so a refactor of the forward
context, of AITER's parallel state or of the graph state fails in ATOM's
CI before it breaks a plugin. It imports neither torch nor aiter at import time.

| function | what it says |
| --- | --- |
| `is_capturing()` | the code running now is recorded into a graph: ATOM's capture loop (its eager warmup forward included) or any stream capture |
| `capture_rows()` | while capturing, the pass's padded rows (`Context.running_tokens`), the bucket being recorded; else `None` |
| `valid_rows(padded)` | the `[1]` int32 device tensor with the pass's real row count, read in place by a captured kernel; `None` unless `padded` is the pass's whole rows, and outside a forward |
| `dp_rows()` | `DpRows(rows, per_rank, unified)`: what a collective inside the forward sizes by, not the local shape |
| `graph_single_stream()` | a graph window must stay on one stream (`ATOM_GRAPH_SIDE_STREAMS` off: a recorded fork is bound to a hardware queue and can run several times slower); a plugin forks only when it is False |
| `tp_group()`, `dp_group()`, `pcp_group()`, `ep_group()` | AITER's group coordinators (`ep_group()` is `None` without expert parallelism); the attributes to rely on: `world_size`, `rank_in_group`, `ranks`, `cpu_group`, `device_group`, `device_communicator` |
| `custom_comm(group)` | AITER's custom all-reduce object of the group, or `None` |
| `release_graphs(runner)`, `recapture_graphs(runner)` | drop the runner's captured graphs; record them again (`capture_cudagraph`, whose events fire); a failed capture raises, it does not fall back to eager |

What stays a direct import of ATOM or AITER (a plugin's model is a second
implementation built from ATOM's components, not a generic interface):
`atom.model_ops.*`, `atom.models.*`, `atom.utils.forward_context` for the metadata
fields a model reads, `atom.mono.*` kernel building blocks. A plugin pins the ATOM
it was validated on and checks its imports with its own capability probe.
