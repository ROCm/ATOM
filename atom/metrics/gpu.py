"""Per-forward metrics of a worker: how each real forward ran (a captured
CUDA graph replayed, or eager), and opt-in nonblocking, bounded device-event
timing of real target-model forwards."""

import logging
import math
import time
from collections import OrderedDict, deque
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps

from prometheus_client import Counter, Histogram

from atom.metrics.histogram import LATENCY_BUCKETS
from atom.utils import envs

logger = logging.getLogger("atom")


@dataclass
class _RequestTiming:
    req_id: int
    chunks: int = 0
    pending: int = 0
    final: bool = False
    valid: bool = True
    total: float = 0.0


@dataclass
class _ForwardLaunch:
    """What `ForwardLaunchLog` keeps of a launch until its GPU time is known."""

    number: int
    began_at: float  # wall clock, s
    host_ms: float
    cpu_ms: float
    done_at_return: bool
    num_tokens: int
    num_reqs: int


class ForwardLaunchLog:
    """`ATOM_FORWARD_LAUNCH_LOG`: one log line per timed target forward, written
    once its device events complete."""

    def __init__(self, engine_role, dp_rank, pp_rank, tp_rank):
        self.rank_name = f"{engine_role} dp{dp_rank} pp{pp_rank} tp{tp_rank}"
        # Dummy forwards count too: under DP lockstep the same number is the same
        # pass on every rank of one engine role.
        self.num_forwards = 0
        self.launches = deque()  # one per `GPUForwardMetrics.pending` entry

    @staticmethod
    def clocks():
        return time.time(), time.perf_counter(), time.thread_time()

    def launched(self, begin, batch, end):
        """The launch that began at the `clocks` ``begin`` has returned; ``end``
        is the event recorded behind it."""
        began_at, host_began, cpu_began = begin
        _, host, cpu = self.clocks()
        self.launches.append(
            _ForwardLaunch(
                number=self.num_forwards,
                began_at=began_at,
                host_ms=(host - host_began) * 1e3,
                cpu_ms=(cpu - cpu_began) * 1e3,
                done_at_return=end.query(),
                num_tokens=batch.total_tokens_num,
                num_reqs=len(batch.req_ids),
            )
        )

    def write(self, launch, gpu_ms):
        logger.info(
            "fwd launch: %s n=%d t0=%.6f host=%.1f cpu=%.1f gpu=%.1f "
            "done_at_return=%d tokens=%d reqs=%d",
            self.rank_name,
            launch.number,
            launch.began_at,
            launch.host_ms,
            launch.cpu_ms,
            gpu_ms,
            launch.done_at_return,
            launch.num_tokens,
            launch.num_reqs,
        )


def _is_real(batch) -> bool:
    """A forward with requests: not a dummy DP step, not an empty one."""
    return batch is not None and not batch.is_dummy_run and bool(batch.req_ids)


class GPUForwardMetrics:
    """The runner's one per-forward metrics object. On TP rank 0 it counts
    each real forward's route (`count_target`, `count_draft`) in plain ints
    that `poll` publishes; with an ``event_factory`` it also times the target
    forwards (and keeps the launch log)."""

    def __init__(
        self,
        event_factory=None,
        max_pending=256,
        max_requests=4096,
        *,
        dp_rank=0,
        pp_rank=0,
        tp_rank=0,
        engine_role="default",
        registry=None,
    ):
        self.event_factory = event_factory
        self.is_timed = event_factory is not None
        self.max_pending = max_pending
        self.pending = deque()
        self.free = []
        labels = {
            "dp_rank": str(dp_rank),
            "pp_rank": str(pp_rank),
            "tp_rank": str(tp_rank),
            "engine_role": engine_role,
        }
        self._init_route_counts(labels, registry)
        self.launch_log = None
        self.max_requests = max_requests
        self.requests = OrderedDict()
        if not self.is_timed:
            return
        self.steps = Histogram(
            "atom:gpu_forward_seconds",
            "Per-worker target forward step device-event duration, including stream communication/waits; excludes input preparation, sampling and drafting.",
            labels,
            buckets=LATENCY_BUCKETS,
            registry=registry,
        ).labels(**labels)
        self.prefill_requests = Histogram(
            "atom:prefill_request_gpu_forward_seconds",
            "Per-worker sum of participating batch device durations across a request's initial local prefill chunks; once after all chunks complete, not exclusive request compute time.",
            labels,
            buckets=LATENCY_BUCKETS,
            registry=registry,
        ).labels(**labels)
        self.launch_log = (
            ForwardLaunchLog(engine_role, dp_rank, pp_rank, tp_rank)
            if envs.ATOM_FORWARD_LAUNCH_LOG
            else None
        )

    def _init_route_counts(self, labels, registry):
        # TP rank 0 alone, so a count is forwards, not forwards times TP ranks.
        self.route_counts = None
        self._target_slot = self._draft_slot = None
        if labels["tp_rank"] != "0":
            return
        steps = Counter(
            "atom:forward_steps",
            "Real forwards by model, step phase and whether they replayed a "
            "captured CUDA graph.",
            ["dp_rank", "pp_rank", "engine_role", "model", "phase", "cudagraph"],
            registry=registry,
        )
        # Every series exists from startup, so a zero reads as zero, not absent.
        # Slot = 4 * model + 2 * phase + is_cudagraph.
        self._route_series = [
            steps.labels(
                labels["dp_rank"],
                labels["pp_rank"],
                labels["engine_role"],
                model,
                phase,
                cudagraph,
            )
            for model in ("target", "draft")
            for phase in ("prefill", "decode")
            for cudagraph in ("false", "true")
        ]
        self.route_counts = [0] * len(self._route_series)

    def begin(self, batch, is_prefill: bool) -> None:
        """Open a step's route counts for a real forward; any other forward
        (dummy, empty) closes them, so its routes are not counted."""
        slot = None
        if self.route_counts is not None and _is_real(batch):
            slot = 0 if is_prefill else 2
        self._target_slot = slot
        self._draft_slot = None if slot is None else slot + 4

    def count_target(self, is_cudagraph: bool) -> None:
        """The open step's target forward took its route. Once per step: the
        first route counted stands."""
        slot = self._target_slot
        if slot is not None:
            self.route_counts[slot + is_cudagraph] += 1
            self._target_slot = None

    def count_draft(self, is_cudagraph: bool) -> None:
        """One draft pass of the open step took its route."""
        slot = self._draft_slot
        if slot is not None:
            self.route_counts[slot + is_cudagraph] += 1

    def _publish_route_counts(self):
        counts = self.route_counts
        if counts is None:
            return
        for i, n in enumerate(counts):
            if n:
                self._route_series[i].inc(n)
                counts[i] = 0

    def _discard_request(self, req_id):
        state = self.requests.pop(req_id, None)
        if state is not None:
            state.valid = False

    def _request_chunks(self, batch):
        states = []
        for req_id, chunk, final in getattr(batch, "prefill_gpu_requests", ()):
            if chunk == 1:
                # Request IDs may be reused; pending events keep the old state
                # object and must never finish a newly admitted request.
                self._discard_request(req_id)
                if len(self.requests) >= self.max_requests:
                    self._discard_request(next(iter(self.requests)))
                self.requests[req_id] = _RequestTiming(req_id)
            state = self.requests.get(req_id)
            if state is None:
                continue  # Missing/evicted first chunk: never publish a partial sum.
            if chunk != state.chunks + 1 or state.final:
                self._discard_request(req_id)
                continue
            state.chunks = chunk
            state.pending += 1
            state.final = final
            states.append(state)
            self.requests.move_to_end(req_id)
        return states

    def poll(self):
        """Publish the route counts and the device timings that completed."""
        self._publish_route_counts()
        self._poll_events()

    def _poll_events(self):
        # Stop at the first unfinished event instead of scanning the backlog.
        # Other streams may finish sooner; their samples wait for the head.
        while self.pending:
            start, end, requests = self.pending[0]
            if not end.query():
                break
            self.pending.popleft()
            log = self.launch_log
            launch = None if log is None else log.launches.popleft()
            seconds = start.elapsed_time(end) / 1000
            if not math.isfinite(seconds) or seconds < 0:
                logger.warning(
                    "Invalid GPU forward duration %r; discarding %d request timings",
                    seconds,
                    len(requests),
                )
                for state in requests:
                    if self.requests.get(state.req_id) is state:
                        self._discard_request(state.req_id)
                self.free.append((start, end))
                continue
            self.steps.observe(seconds)
            if launch is not None:
                log.write(launch, seconds * 1e3)
            for state in requests:
                state.pending -= 1
                if not state.valid:
                    continue
                state.total += seconds
                # Publish only once every chunk has been measured.
                if state.final and state.pending == 0:
                    self.prefill_requests.observe(state.total)
                    del self.requests[state.req_id]
            self.free.append((start, end))

    @contextmanager
    def measure(self, batch):
        if not self.is_timed:
            yield
            return
        self._poll_events()
        log = self.launch_log
        if log is not None:
            log.num_forwards += 1
        if not _is_real(batch):
            yield
            return
        requests = self._request_chunks(batch)
        if len(self.pending) >= self.max_pending:
            for state in requests:
                self._discard_request(state.req_id)
            yield
            return
        start, end = (
            self.free.pop()
            if self.free
            else (self.event_factory(), self.event_factory())
        )
        begin = None if log is None else log.clocks()
        start.record()
        try:
            yield
            end.record()
            if log is not None:
                log.launched(begin, batch, end)
        except BaseException:
            for state in requests:
                self._discard_request(state.req_id)
            # No pending sample owns this pair; record() replaces its state
            # when the next forward reuses it.
            self.free.append((start, end))
            raise
        self.pending.append((start, end, requests))


def build_forward_metrics(config, rank, is_timed, event_factory):
    """The runner's metrics object: route counts on TP rank 0 always, device
    timing opt-in on every rank; None on a rank that does neither."""
    if not (is_timed or rank == 0):
        return None
    return GPUForwardMetrics(
        event_factory if is_timed else None,
        dp_rank=config.parallel_config.data_parallel_rank,
        pp_rank=config.parallel_config.pipeline_parallel_rank,
        tp_rank=rank,
        engine_role=(
            ("decode" if config.disagg_is_decode else "prefill")
            if config.enable_rapidserve
            else "default"
        ),
    )


def record_gpu_forward(func):
    @wraps(func)
    def wrapped(self, input_ids, batch=None):
        metrics = getattr(self, "gpu_forward_metrics", None)
        if metrics is None or not metrics.is_timed:
            return func(self, input_ids, batch)
        with metrics.measure(batch):
            return func(self, input_ids, batch)

    return wrapped
