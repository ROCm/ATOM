# Draining the engines: `pause_generation(mode="drain")` and `with core_mgr.drained(timeout): ...`

`pause_generation` has the mode **`"drain"`**: the engine stops starting requests, the running ones finish, and the
requests that arrive meanwhile are **held, not rejected** (they run after `resume_generation(mode="drain")`). vLLM's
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
3. On exit, also on an exception or a timeout, it sends `resume_generation(mode="drain")` (which reopens
   `admission_closed` only, without disturbing a `keep` pause); what was held runs. Plain `resume_generation()`
   (`mode="keep"`, the default) leaves `admission_closed` untouched, so `keep` and `drain` do not cancel each other.
   Direct calls to `pause_generation(mode="drain")` outside `CoreManager.drained()` (including
   `AsyncLLMEngine.pause_generation(mode="drain")`) are refused with `ValueError`.

## Drain outcomes

Every engine ends a drain in exactly one of three states. A and B are success and the group moves on together; C is a
failure of the whole drain.

| case | examples | handling | why |
| --- | --- | --- | --- |
| **A. drained** | requests were running and finished | success: the engine reports `drained`; when **all** engines do, the body runs and **one** group `resume_generation` follows | the drain did what it is for |
| **B. already empty** | no running or waiting-to-start requests | success, counted as drained **at once** (a group with an idle engine does not wait on it) | nothing to wait for; admission is closed all the same, so the engine is part of the drain |
| **C. cannot drain** | the engine is occupied by another operation: paused with `keep` by another caller (its running requests are frozen and would never finish), weights offloaded / sleeping, a weight sync in progress; or the deployment is unsupported: P/D (RapidServe or a P/D connector node), pipeline parallelism | the **whole drain fails and exits**, `drained()` raises `RuntimeError`, **no state changes and no resume is sent** | a drain that cannot complete must not wait for requests that will not finish, and a resume would end someone else's `keep` pause |

How C is detected, and what it leaves behind:

- **P/D and PP** are refused by `CoreManager` from its config before any command is sent.
- **A held engine** is refused by the handler of `pause_generation(mode="drain")`, which checks the held states **first**: it
  answers `refused` (a reply, not an error, so the manager can tell which engines took the drain) and changes nothing,
  admission stays open. These states are group-wide, so normally every engine refuses together: exactly one
  `pause(drain)` was sent and nothing else, the other operation is untouched.
- **A mixed or mid-drain refusal** (some engines accepted, some refused; or an engine entered a held state on a later
  poll after accepting on an earlier one) reopens admission (`resume_generation(mode="drain")` with `_ranks`) on every
  engine that ever accepted during the drain — leaving any `keep` pause untouched — then raises. Engines that never
  accepted are sent nothing.
- **A failure of the drain's own change** is undone: a timeout after every engine accepted reopens admission on all of
  them (also not paused, so it only undoes the drain) and raises `TimeoutError`; so does an exception in the body (the
  scope's exit always resumes). If a poll itself fails, so that which engines closed is unknown, the resume goes
  to all of them.

**Ownership and mutual exclusion are by construction.** There is no pause id and no owner check: the scope is the
owner, a second `drained()` while one is active is refused (`RuntimeError`), and while a drain is active every command
in `DRAIN_EXCLUSIVE_UTILITY_CMDS` (`pause_generation(mode="keep")`, `weights_stopped`, `release_memory`,
`resume_memory`, `clear_kv_cache`, and `WEIGHT_UPDATE_UTILITY_CMDS`) is refused once at the engine's utility dispatch
(`EngineUtilityHandler._drain_refusal`, covering both sync and async senders) and fail-fast at
`CoreManager.broadcast_utility_command_sync` (`_drain_lock`). Conversely, if any of those operations started first,
`drained()` is refused on the first poll via `_is_engine_held()`.

- **Held requests are ordinary waiting requests.** The handler sets `scheduler.admission_closed`; while it is set a
  request that has produced no token stays in the scheduler's waiting queue, in order (`_held_back`), and Phase 2 steps
  over it with the existing `prefix_waiters` bookkeeping. `is_finished()` / `has_forward_work()` do not count it as
  work. Running requests, a chunked prefill under way and a preempted request that has produced tokens are scheduled as
  before, so they finish; an aborted request is reclaimed as always. Aborts, metrics and the DP load
  accounting see a held request as a waiting one; a shutdown does not wait for it. Under data parallelism the engines
  keep stepping together (an engine with nothing to run takes dummy forwards while a peer still finishes), so no
  group-wide state is needed. For the same reason "drained" means that no request runs, not that the runners are
  silent: a held request that is aborted while the body runs is reclaimed by a pass, which under data parallelism
  is a dummy forward on every engine.
- **KV connector (P/D, offload).** A request whose remote-KV receive or tier load is already in flight finishes and
  settles; a waiting request that has not started is held by `_held_back`: neither the admission pass, early-load
  prefetch (`_early_load_candidate`), mixed-decode promotion nor remote-KV page-pressure preemption starts it until the
  scope exits. Under offload page pressure, a held request whose tier load has already landed (`settled`) can still have
  its KV blocks reclaimed without starting it, so running decodes do not livelock.
- **Caller**: the recapture of the recipe switch (`LLMEngine.recapture`, ROCm/ATOM#4080, which depends on this PR) runs
  its capture inside `with core_mgr.drained(timeout):`. Nothing in this PR calls it.
