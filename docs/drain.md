# Draining the engines: `with core_mgr.drained(timeout): ...`

`CoreManager.drained(timeout)` runs its body with every engine **drained**: the requests that were running have finished,
and the ones that arrive meanwhile are **held, not rejected** (they run after the scope exits). It is the only thing this
adds; `pause_generation(mode="keep")` / `resume_generation()` are untouched.

1. On enter, one synchronous command (`DRAIN_CMD`, `action="close"`) makes every engine close its scheduler's admission
   (`EngineCore.begin_drain`, then `Scheduler.close_admission`).
2. It then asks the same command (no action) until every engine answers drained
   (`scheduler.is_finished() and not engine.has_pending_kv_work()`, the same predicate `prepare_kv_change` waits on for
   KV transfers in flight), or raises `TimeoutError` at `timeout`.
3. On exit, also on an exception or a timeout, the same command reopens admission (`action="open"`); what was held runs.

- **Held requests are ordinary waiting requests.** While admission is closed a request that has produced no token stays
  in the scheduler's waiting queue, in order (`_held_back`); Phase 2 steps over it with the existing `prefix_waiters`
  bookkeeping, and `is_finished()` / `has_forward_work()` do not count it as work. Running requests, a chunked prefill
  under way and a preempted request that has produced tokens are scheduled as before, so they finish. An aborted request
  is reclaimed as always. Aborts, shutdown, metrics and the DP load accounting see a held request as a waiting one.
  Under data parallelism the engines keep stepping together (an engine with nothing to run takes dummy forwards while a
  peer still finishes), so no group-wide state is needed.
- **KV connector (P/D, offload).** A request whose remote-KV receive is in flight is already admitted (its blocks are
  allocated and the transfer writes into them), so the drain lets the receive land; a request whose receive has landed
  (or failed) has produced no token and is held like any other: neither the admission pass nor the mixed-decode
  promotion starts it until the scope exits.
- **One drain at a time, ownership by construction.** A second `drained()` while one is active is refused
  (`RuntimeError`), and an engine that is held (paused with `keep`, weights offloaded, a weight sync in progress) refuses.
  The dedicated P/D prefill and decode instances and pipeline parallelism refuse too (`EngineCore.begin_drain`,
  `PPEngineCoreProc.begin_drain`); the engines this drain had already closed are reopened.
- **Callers**: `AsyncLLMEngine.weight_sync_session(drain_timeout=...)` (the running requests finish on the old weights
  instead of being preempted, and new ones wait until the session ends), and the recapture of a recipe switch.
- Unlike vLLM, whose `pause_generation(mode="wait")` rejects new requests with `RetryableRequestError` until the resume,
  the drain holds them and they run after the scope.
