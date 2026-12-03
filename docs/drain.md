# Draining the engines: `pause_generation(mode="drain")` and `with core_mgr.drained(timeout): ...`

`pause_generation` has the mode **`"drain"`**: the engine stops starting requests, the running ones finish, and the
requests that arrive meanwhile are **held, not rejected** (they run after `resume_generation`). It is the "let the
running requests finish" mode that was asked for in the first review round of the pause API. vLLM's
`pause_generation(mode="wait")` does the same for the running requests but **rejects** new ones with
`RetryableRequestError`; a drain holds them, so the mode has its own name. `mode="keep"` (the default) and
`resume_generation()` behave exactly as before; nothing under `atom/rollout/` changes.

`CoreManager.drained(timeout)` is the way to use it: a scope over the two existing commands,

```python
with core_mgr.drained(timeout=300):
    ...   # no request is running; new requests wait in the scheduler's queue
```

1. On enter it sends `pause_generation(mode="drain")` to every engine and sends it again (it is idempotent) until every
   engine's reply says `drained`: `scheduler.is_finished() and not engine.has_pending_kv_work()`, two existing
   predicates. At `timeout` it raises `TimeoutError`.
2. The body runs.
3. On exit, also on an exception or a timeout, it sends `resume_generation()`; what was held runs.

**Ownership is by construction.** There is no pause id and no owner check: the scope is the owner, and a second
`drained()` while one is active is refused (`RuntimeError`). An engine that is held (paused with `keep`, weights
offloaded, a weight sync in progress), a dedicated P/D prefill / decode instance and pipeline parallelism refuse the
drain (not supported for now): the `pause_generation(mode="drain")` handler answers `refused` (a reply, not an error, so the
manager learns which engines took it), and `drained()` raises. The `resume_generation` at the scope's exit (also on
a refusal, an exception or a timeout) is sent **only to the engines that accepted the drain**, so a `keep` pause of
someone else on a refusing engine survives, and when every engine refused no resume is sent at all. (If the first send
itself fails, so that which engines closed is unknown, the resume goes to all of them.)

- **Held requests are ordinary waiting requests.** The handler sets `scheduler.admission_closed`; while it is set a
  request that has produced no token stays in the scheduler's waiting queue, in order (`_held_back`), and Phase 2 steps
  over it with the existing `prefix_waiters` bookkeeping. `is_finished()` / `has_forward_work()` do not count it as
  work. Running requests, a chunked prefill under way and a preempted request that has produced tokens are scheduled as
  before, so they finish; an aborted request is reclaimed as always. Aborts, shutdown, metrics and the DP load
  accounting see a held request as a waiting one. Under data parallelism the engines keep stepping together (an engine
  with nothing to run takes dummy forwards while a peer still finishes), so no group-wide state is needed.
- **KV connector (P/D, offload).** A request whose remote-KV receive is in flight is already admitted (its blocks are
  allocated and the transfer writes into them), so the drain lets the receive land; a request whose receive has landed
  (or failed) has produced no token and is held like any other: neither the admission pass, the mixed-decode promotion
  nor page-pressure preemption starts it until the scope exits.
- **Caller**: the recapture of the recipe switch (`LLMEngine.recapture`, ROCm/ATOM#4080, which depends on this PR) runs
  its capture inside `with core_mgr.drained(timeout):`. Nothing in this PR calls it.
