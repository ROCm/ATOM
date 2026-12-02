# Optional early-producer lifecycle observations

This follow-up is separated from the early-handoff repair in #3976. It changes
observability, not admission, handoff timing, scheduling or transfer ownership.

An enabled Mooncake early producer reports `pd_early_*` values through the
connector's existing `get_statistics()` channel. MultiConnector already merges
that channel and allows at most one producer, so the owner's timestamp is not
summed across multiple producers. EngineUtility needs no new capability probe
or private allocator read. `BlockManager.live_slot_statistics()` owns the public
O(1) view of actual state slots, transfer scratch and orphan load ownership.

The existing per-rank scheduler snapshot retains these connector values. The
Prometheus collector emits one family only when an early producer actually
reports them:

```text
atom:pd_early_lifecycle{dp_rank="0",engine_role="default",kind="pinned_pages"}
atom:pd_early_lifecycle{dp_rank="0",engine_role="default",kind="state_slots_used"}
atom:pd_early_lifecycle{dp_rank="0",engine_role="default",kind="sample_timestamp_ms"}
```

The family is absent on D, flag-off P and non-P/D servers. Missing rank samples
are absent, not converted into zeros. The role label comes from the existing
scheduler snapshot; network P/D instances currently use `default`.

For a drain check, require the complete expected owner set and fresh owner
timestamps that advance after admissions stop. Re-exporting an API snapshot
does not advance `sample_timestamp_ms`, which is the Unix time in milliseconds
when the owner collected its connector statistics. Actual `state_slots_used`
excludes cached checkpoints on the allocator's free list; `slots_held` can
include reusable checkpoints and is not an equivalent drain measurement.

Capacity, timestamps and cumulative transfer-move/full counters do not need to
return to zero. Compare queues, pins, sources, claims, actual live state and
transfer scratch against zero independently. This follow-up does not establish
an end-to-end performance gain or substitute for GPU lifecycle validation.
