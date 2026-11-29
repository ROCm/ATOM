# Drain: stop admitting, let the running finish, then act

Something that needs the engines idle (a function every runner runs through
`collective_rpc`, a change of what the runners serve with) uses
`CoreManager.drain`:

```python
with core_mgr.drained(timeout=120, hold=600):
    core_mgr.collective_rpc("some_runner_method", ...)
```

`drain(timeout, hold)` sends the utility command `drain` to every engine
(`atom/model_engine/admission_drain.py`). An engine closes its admission: new
requests are still accepted and wait, in arrival order, inside the engine
(`EngineCore._held_reqs`); what the scheduler already has (running, or waiting to
run again after a preemption) is untouched, and the engine answers when the
scheduler has none left and no KV transfer is pending. `resume_admission()` (also
at the end of `drained`) opens the admission and the held requests reach the
scheduler in order. A held request can still be aborted; the scheduler finishes it
when the admission opens, like one aborted before it ever ran.

A caller that cannot finish never leaves an engine closed:

- an engine refuses (error reply, nothing changed) when it is already drained by
  another caller, when it is held (paused, sleeping, fenced by a weight sync), and
  when its engine class cannot: a P/D prefill or decode instance, pipeline
  parallelism;
- the running requests get `timeout` seconds; after that the engine opens its
  admission again and answers with an error;
- a drained engine opens by itself `hold` seconds after it answered, if no
  `resume_admission` came;
- `drain` sends `resume_admission` to every engine when one refused or timed out,
  and raises `DrainRefused`.

There is no preemption: a request that outlives `timeout` fails the drain. Under DP
the engines drain independently, and a drained one takes part in the group's lockstep
forwards like any idle engine. Without a drain the engine does what it did: the new
state is three class attributes, and the input pull checks one flag.
