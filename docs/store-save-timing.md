# Store save timing

`OFFLOAD_PROFILE=1` enables request-level host timing for serial Store saves
and their actual Mooncake `batch_put_from` calls. The flag remains disabled
by default. This instrumentation leaves worker counts, pipeline selection,
source release, cancellation, slot settlement and retry policies unchanged.

## Coverage

| Path | New save events | New native call records |
| --- | --- | --- |
| `save_thread` with the save sender disabled | Covered | Covered |
| Save batch pipeline | Unrecorded | Unrecorded |
| `behind_forward` | Unrecorded | Unrecorded |
| State-image puts, startup probes and other direct client calls | Unrecorded | Unrecorded |

Existing `OFFLOAD-SAVE-PROF` fields retain their definitions. Its appended
`save_id` is `unrecorded` for uncovered paths. `save_generation` carries the
scheduler operation generation when available. The existing aggregate
`put_ms` can omit a raised call's duration. New native records include that
duration independently.

When profiling is disabled, submission and native invocation retain their
existing keyword arguments. No new profile clock, context or log record is
created. The save method delegates through a small implementation wrapper.

## Identity and clocks

Every submitted save has its own context, passed as an executor argument.
Its identity remains independent when two submissions use the same request
object. `save_id` and `put_id` are process-local monotonically increasing
integers. Readers qualify them by the capture, host, PID namespace and
process lifetime, then `pid`. A PID alone cannot identify a process across
containers or restarts.

Every record includes `req`, `save_generation`, Store `rank`, `dp_rank`,
`pid`, `native_tid`, `path=save_thread` and `clock=CLOCK_MONOTONIC`.
`native_tid` is Python's `threading.get_native_id()`, matching Linux
`gettid()`. The submit event belongs to the submitting thread. The remaining
save events belong to the save worker. Join save events by process and
`save_id`, without requiring the same thread for submit and entry.

All new timestamp fields use integer nanoseconds from `time.monotonic_ns()`.
On the supported Linux runtime this uses `clock_gettime(CLOCK_MONOTONIC)`.
These timestamps can be compared to explicit native `CLOCK_MONOTONIC`
timestamps on the same host. They cannot be compared directly between hosts
or to the legacy millisecond fields.

## Save events

`OFFLOAD-SAVE-TIMING` has `schema=1` and four phases.

| Phase | `mono_ns` boundary |
| --- | --- |
| `submit` | Immediately before the executor submission |
| `entry` | First profile timestamp in `_do_save_req` |
| `service` | After `_pin_in_place_stream`, adjacent to the existing service timer start |
| `end` | Save method exit, including its terminal report or exception |

Events also carry `submit_mono_ns`, `entry_mono_ns` and
`service_start_mono_ns`. An unavailable boundary is `unrecorded`.

The difference `entry_mono_ns - submit_mono_ns` measures submission through
worker function entry. It includes executor waiting, host scheduling, GIL
delays and the short executor/guard dispatch path. It does not independently
identify any one of those causes. The difference
`service_start_mono_ns - entry_mono_ns` measures entry preparation, including
the stream setup. Use matched events from one save for both differences.

The submit record is emitted after submission and job tracking, so a fast
worker can emit entry first. Entry and service records are formatted after
the service timestamp has been captured, keeping their output cost outside
the entry-preparation interval. Readers must use the recorded timestamps
and IDs for ordering and joins.

A direct `_do_save_req` invocation has entry and service timestamps but no
submission timestamp or submit event. An exception during entry preparation
emits entry and end, with an unrecorded service start. A permanently blocked
entry preparation has no entry record until it returns or raises. An
executor submission rejected before accepting work emits no save events.
Missing events must remain incomplete or unrecorded.

The end event's `status` follows the save outcome, including `ok`,
`put_failed`, `put_raised`, `put_refused`, and other existing failure kinds.
An empty save uses `empty`. An exception escaping the method uses `raised`.
Shutdown retains the existing executor drain. It emits completion only when
the corresponding work actually completes.

## Native calls

`OFFLOAD-NATIVE-PUT-PROF` has `schema=1`. Each completed or raised native call
produces one record with its parent `save_id` and independent `put_id`.

| Field | Meaning |
| --- | --- |
| `mono_start_ns`, `mono_end_ns` | Python boundary immediately around the actual `batch_put_from` call |
| `run_start`, `run_stop` | Half-open chunk range supplied by this save segment |
| `key_count` | Number of keys passed to the call |
| `attempted_bytes` | Sum of requested buffer sizes, including calls that fail |
| `native_status` | `returned` or `raised` at the binding boundary |
| `result_status` | `ok`, `failed_codes`, `invalid_result`, or `raised` |
| `return_count` | Number of converted return codes, or `unrecorded` |
| `failed_keys` | Count of nonzero return codes, or `unrecorded` |
| `first_bad_code` | First nonzero code, or `none` |
| `error_type` | Exception class name, or `none` |

Preflight failures such as duplicate keys or rejected group configuration
produce no native record because no native call occurred. A returned short
code list or conversion failure uses `native_status=returned` and
`result_status=invalid_result`. Native exceptions, including `BaseException`
subclasses, retain their elapsed time and propagate through the existing
failure handling.

The end timestamp is captured before return-code conversion, accounting and
log output. The worker reads its existing buffer-safety `CallClock` before
publishing the new record. Log-output delay therefore does not extend that
safety duration. CPU tests include a simulated 70-second output delay to
check this boundary. Logging exceptions from the new record writer are
contained.

A native call that remains blocked has no completed record. It must not be
counted as a zero-duration call. The accompanying native phase instrumentation
also emits its final record on scope exit. Diagnosing a call that remains
blocked requires thread stacks or other live measurements. For completed
cross-layer attribution, match the same
process and `native_tid` and require exactly one native operation fully
contained in the Python interval. Reject ambiguous matches. Native phase
durations, successful bytes and transport traffic retain their own units
and populations.

## Validation and measurement limits

CPU tests use the real client wrapper and native-free Store fakes. They cover
controlled submission and preparation delays, thread identity, repeated
request objects, multi-segment saves, failed codes, empty and invalid native
returns, native exceptions, preflight refusals, shutdown, missing timing,
disabled profiling and buffer-safety timing isolation.

Profiling adds host work and log output. The new timestamps isolate native
call duration and entry preparation from that output. Legacy `put_ms`, the
new save service interval and the save's total elapsed time can include
instrumentation output overhead. CPU tests do not
measure GPU byte correctness, native throughput or performance improvement.
