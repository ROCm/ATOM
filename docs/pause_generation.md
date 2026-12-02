# Pausing generation: `pause_generation(mode=...)` / `resume_generation`

One hold state per engine, one resume. `CoreManager.pause_generation(mode, timeout)`
(and `AsyncLLMEngine.pause_generation`, named after vLLM's, which is idempotent) hold every engine and return a pause id;
`resume_generation(pause_id)` lets them go.

| mode | what happens |
| --- | --- |
| `"keep"` (default) | the engine schedules nothing from now; what runs waits (a weight update in between preempts it, and it recomputes on the new weights after the resume) |
| `"wait"` | each engine's scheduler stops **admitting requests that have not started** (they stay in its waiting queue, in order, and run after the resume); the running requests, a chunked prefill under way and a preempted request that has produced tokens keep being scheduled and finish; `pause_generation` polls every engine until none has a request left to finish and no KV transfer pending, then returns. The running requests get `timeout`; after it the engines are serving again (admission reopened) and the call raises `TimeoutError` |

- Nothing is queued beside the scheduler: a request that arrives during a `"wait"` is an ordinary waiting request that the
  scheduler does not start yet, so aborts, shutdown, metrics and the DP load accounting see it as one. Under data
  parallelism the engines keep stepping together (an engine with nothing to run takes dummy forwards while a peer still
  finishes), so no group-wide state is needed.
- With a KV connector (P/D, offload): a request whose remote-KV receive is **in flight** is already admitted (its
  blocks are allocated and the transfer writes into them), so the wait lets the receive land (the drain poll stays false
  until it does) and the pause returns only then; a request whose receive has landed (or failed) has produced no token
  and is held like any other: no path starts it (neither the admission pass nor the mixed-decode promotion) until the
  resume. The dedicated P/D prefill and decode instances (`PrefillEngineCore`, `DecodeEngineCore`) refuse `"wait"`
  but accept `"keep"` and its resume (their schedulers have no admission to close or reopen).
- A resume carries the pause id and reopens only the pause it belongs to: an engine held by another
  caller refuses it. A pause that an engine refuses (held already by another caller, in either mode;
  weights offloaded or a weight sync in progress; a P/D prefill or decode instance and
  pipeline parallelism, which do not support `"wait"`) reopens, with its own id, the engines it
  had closed, and only those. No id (callers that predate it): the resume reopens whatever holds the engine.
- There is no lease: the caller owns the resume (`paused()` guarantees it; if the process that holds the
  manager dies, the engines go with it).
- In tree, `AsyncLLMEngine.weight_sync_session(pause_mode="wait")` lets the running requests finish on the old
  weights instead of preempting them, and holds new ones until the session ends.
- Unlike vLLM, whose `"wait"` (and `"abort"`) reject new requests with `RetryableRequestError` until the resume (only
  `"keep"` queues them), `"wait"` here holds them and they run after the resume.
- Under pipeline parallelism `"keep"` also retires the batches in the pipeline (`_drain_pipeline`, within the
  deadline) before it returns; `"wait"` is refused there (the head's loop is not the base loop).
