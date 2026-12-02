# Pausing generation: `pause_generation(mode=...)` / `resume_generation`

One hold state per engine, one resume. `CoreManager.pause_generation(mode, timeout)`
(and `AsyncLLMEngine.pause_generation`, named after vLLM's, which is idempotent) hold every engine and return a pause id;
`resume_generation(pause_id)` lets them go; `with core_mgr.paused(mode):` does both and
resumes whatever the body did.

| mode | what happens |
| --- | --- |
| `"keep"` (default) | the engine schedules nothing from now; what runs waits (a weight update in between preempts it, and it recomputes on the new weights after the resume) |
| `"wait"` | the requests the scheduler has finish first; requests that arrive meanwhile are held and queue in the scheduler once the engine is held; the engine answers when it has no request left and no KV transfer pending (under DP, when every engine of the group is idle: the hold is taken together, on the round the group's vote shows no work); the running requests get `timeout`, then the engine goes on running (not held) and answers with an error |

- A resume carries the pause id and reopens only the pause it belongs to: an engine held by another
  caller refuses it. A pause that an engine refuses (held already by another caller, in either mode;
  weights offloaded or a weight sync in progress; a P/D prefill or decode instance and
  pipeline parallelism, which do not support `"wait"`) reopens, with its own id, the engines it
  had closed, and only those. No id (callers that predate it): the resume reopens whatever holds the engine.
- There is no lease: the caller owns the resume (`paused()` guarantees it; if the process that holds the
  manager dies, the engines go with it).
- A request aborted while it is held is finished at once, as the scheduler finishes a request it has not
  run yet; the requests still held when an engine stops are finished as aborted. While held (the wait phase
  only: afterwards they queue in the scheduler and are counted like any waiting request) they are not in the
  scheduler's queue metrics or the prefill backlog report; the manager still counts them as in flight, which is what DP
  routing load uses.
- In tree, `AsyncLLMEngine.weight_sync_session(pause_mode="wait")` lets the running requests finish on the old
  weights instead of preempting them, and holds new ones until the session ends.
- Unlike vLLM, whose `"wait"` (and `"abort"`) reject new requests with `RetryableRequestError` until the resume (only
  `"keep"` queues them), `"wait"` here holds them and they run after the resume.
- Under data parallelism the hold is group-wide (one held rank holds every rank), so the wait completes only on the
  round the DP vote shows no unfinished work anywhere; engines with less work keep running paired steps until then.
