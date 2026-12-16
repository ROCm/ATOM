# Request stage trace (`ATOM_REQ_TRACE`)

One flag tells you where requests spend their time inside the engine: how long
each request waited in the scheduler queue and why, how long its KV transfer
took, when it was first scheduled, and how long each forward step ran. Use it
whenever throughput or TTFT is off and you need to know which stage holds
requests.

- **Off by default.** With the flag off every hook is a no-op function bound at
  import: nothing is installed, no file is opened, no thread runs.
- **Timestamps only.** No hook changes a scheduling decision. A hook that fails
  is swallowed (and counted in `req_trace._state["errors"]`).
- **Model-agnostic.** The hooks live in the scheduler, the engine cores and the
  Mooncake P/D connector, not in any model.

## Turning it on

```bash
export ATOM_REQ_TRACE=1
export ATOM_REQ_TRACE_DIR=/tmp/atom_req_trace   # default; one file per process
export ATOM_REQ_TRACE_FLUSH_S=2                 # default write interval
```

Set it on every P and D server. Each engine process writes
`$ATOM_REQ_TRACE_DIR/req_<pid>.jsonl` from a background thread (also at exit).
Collect every node's directory into one place before analysing.

Cost when on: one dict appended to an in-memory deque per event (a few per
request per stage, one per forward step). JSON encoding and file writes happen
in the writer thread.

## Record format

One JSON object per line:

| field | meaning |
|-------|---------|
| `t` | wall clock, `time.time()` |
| `pid` | emitting process |
| `ev` | event name (below) |
| `seq` | engine sequence id (unique within a process); `null` for KV-worker and step events |
| `req` | external request id, when the request carries one |
| `xfer` | P/D `transfer_id`: joins a prefill's records with its decode's |
| `dp`, `pp` | DP rank and PP stage of the emitting engine core |
| others | per-event fields |

## Events

| event | where | meaning |
|-------|-------|---------|
| `recv` | engine core input thread | the request reached the engine core |
| `dispatch` (`rank`, `hinted`, `session`, `parent`) | API process (CoreManager) | the DP rank a request was sent to, whether the router chose it (`hinted`), and its session lineage |
| `queued` | `Scheduler.add` / `extend` | entered the waiting queue |
| `defer` (`reason`) | scheduler waiting loop | passed over this pass, and why; written only when the reason changes |
| `sched_prefill` (`chunk`, `cached`) | scheduler | a prefill chunk scheduled (the first one ends the queue wait) |
| `park` (`parked`, `running`) | D scheduler | allocated and parked for its remote KV |
| `kv_done` | D scheduler | the connector reported the receive complete (all workers) |
| `kv_landed` | D scheduler | the receive was picked up by a scheduling pass |
| `sched_decode` | D scheduler | first decode scheduled after the receive |
| `tier_done` | scheduler | an offload-tier load completed |
| `prefill_done` | scheduler | the prompt's last prefill chunk completed |
| `first_tok` | scheduler postprocess | first output token |
| `finish` (`reason`, `ntok`) | scheduler | request finished |
| `send_done` | P scheduler | the connector reported every KV send done |
| `d_wreq` (`stage`) | D KV worker | write request queued to a P stage |
| `p_wreq` (`chunked`) | P KV worker (write listener) | P received D's write request |
| `p_sent` | P KV worker / send process | every write of the transfer finished |
| `step` (`dur`, `n_pre`, `tok_pre`, `n_dec`, `tok`, `waiting`, `running`, `inflight`) | engine core (every PP stage) | one forward call and its duration |
| `stepx` (`sched`, `conn`, `poll`, `post`, `sync`) | engine core, after a step's postprocess | host ms of the step outside the forward call: `schedule()`, the connector RPC, the KV progress poll, postprocess + output, and the DP state sync before it |
| `rfwd` (`rank`, `rows`, `prep`, `run`, `draft`, `post`, `wait`, `recv`, `swait`, `tail`, `gidle`, `tg`, `ids`) | model runner worker | host ms inside the runner's forward: inputs, model launch / graph replay, draft K/V, head + sampling + verify + propose + output hand-off; `wait` the part of it blocked on the previous step's sampled ids (the GPU), `recv` (PP stages after the first) the part blocked receiving the previous stage's tensors; `swait` the part of `prep` blocked on the previous verify's speculative status (0 when the step does not take it before its launch), `tail` the host ms of `prep` after that wait (the inputs built while the GPU may be idle); `gidle` GPU ms on the compute stream between the end of the forward two back and the model start of the previous one (uploads included): the device's wait on the host, reported one forward late, -1 when unknown; `tg` the prefill token-graph bucket the step replayed (`ATOM_PP_PREFILL_TOKEN_GRAPH`, rows), 0 when it ran eagerly; `ids` a prefill step's request ids, None otherwise |
| `p_rdma` (`t0`, `dur`, `n`, `nbytes`, `label`, `ret`; `req` is the connector request id) | P KV worker (in-process sender or send process) | one RDMA batch of a P->D send: started at `t0`, blocked `dur` s in `batch_transfer_sync_write` |
| `store_put` (`t0`, `dur`, `n`, `nbytes`, `draft`; `seq` is the save's request id) | Store offload worker | one Mooncake Store put of a save window |
| `pp_report` (`t0`, `dur`, `n`) | engine core, last PP stage | completions reported to the head: the wait for deferred sampled ids (`pp_collect_output`) plus the send |
| `pp_kvpoll` (`t0`, `dur`, `sent`) | engine core, PP stages after the first | KV status poll (workers' aggregation) and its report to the head; recorded only when it sent a report or took >= 1 ms |
| `core_gap` / `mgr_gap` / `http_gap` (`gap`) | engine core output / API process receive / SSE frame | a request's consecutive stream outputs at that layer were `gap` s apart (>= `ATOM_REQ_TRACE_GAP_MS`) |
| `outs` (`core`, `mgr`, `http`) | each process, every flush | stream outputs seen per layer since the last record |

Defer reasons: `running_full`, `parked_full`, `replay_parked_full` (seat caps),
`prefill_budget`, `resume_budget`, `resume_wait`, `token_budget`, `batch_seqs`,
`tick_cost`, `prefill_delayer`, `bypass_limit` (batch / loop limits),
`pd_admission`, `connector_not_ready`, `receive_hbm_room`, `hbm_probe`,
`alloc_failed`, `detach_declined`, `state_leg`, `joint_disown` (KV room and P/D
admission), `lookup_pending`, `early_load`, `held_back`, `shared_prefix`
(waiting on a lookup or load). A request queued behind the head is not
examined in that pass and gets no record; the analyser reports that time as
`not_reached`.

## Analysing

```bash
python tools/req_trace/analyze.py /path/to/traces [more dirs] --skip-s 120 --tail-s 30 --top 10
python tools/req_trace/analyze.py --compare runA_traces runB_traces --skip-s 120
```

It prints:

1. **Stage tables** for D (decode instance) and P (prefill or local): each stage
   between two consecutive milestones with n, mean, p50, p90, p99 and `L`,
   the mean number of requests in that stage (Little's law: total stage time /
   window). The stage with the largest `L` is where requests accumulate.
2. **Little's law check** per role: throughput X, mean latency W and L = X*W.
3. **D admission wait by defer reason**: the queued -> park time split by the
   reason in force.
4. **P/D transfer legs** joined by transfer id: D park -> D write request ->
   P sees it -> P's last write -> D's receive completes.
5. **Forward steps** per process: duration percentiles, by batch kind (pure
   decode vs with prefill rows) and by the number of KV receives open on that
   process during the step, plus the steps slower than twice the median
   (stalls) and how many of them overlapped a receive or had prefill rows.
6. **P prefill breakdown**: per request the queue (excluding the Store
   load), the Store load, the prefill span and the time to its send done;
   per PP stage its busy share and the gaps between its steps (bubbles), and
   how many requests and tokens each prefill forward packs (a prefill `step`
   carries its rows' `ids` and `ntok`).
6. **Stream output stalls by layer**: stalls of 100 ms or more where outputs
   leave the engine core, reach the API process and leave as SSE frames, per
   1k outputs. A stall first seen at a layer arose between it and the layer
   before; one the client sees but no layer does arose past the API server
   (the router).
8. **Slowest requests**: per request, every event's offset from its first one.

`--compare` prints the stage means and p90s of two runs side by side.

## Known gaps

- **The router / mesh is not traced.** The time from the client to the engine
  core (router queueing, the P -> router -> D hand-off) is outside these
  records. Compare the client's TTFT with D's `recv` -> `first_tok` to bound it.
- **Clocks.** P and D legs on different nodes compare wall clocks; cross-node
  legs (`d_wreq -> p_wreq`, `p_sent -> kv_done`) carry the nodes' clock offset.
- **PP stages.** Only the PP head schedules, so request events come from the
  head; every stage records its `step`s. A later stage's `step.dur` includes
  waiting for the stage before it, so it is not that stage's compute: use
  `rfwd.recv` for the host-side receive wait, and ATOM_PPTRACE (per-stage GPU
  events) for the compute and any wait the GPU does on a stream event.
  On the last stage, line `step` up with `pp_report`, `pp_kvpoll`, `p_rdma`
  and `store_put` (all `time.time()`; span start `t0`, end `t0 + dur`) to see
  which of sampling, KV status, the P->D send or a Store put overlapped a
  stall. `p_rdma` / `store_put` come from worker threads, so a long span there
  that coincides with a long `step` points at contention in that process.
- **Step duration** is the engine's forward call. With asynchronous scheduling it
  is the time the call blocked, not the GPU time.
