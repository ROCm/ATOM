# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The single-launch step's runner: per-width objects, the bound pointer tables, one launch a step.

What ``ModelRunner`` asks of it on a served step (``ModelRunner._single_step``):
- ``run_step(running_bs, forward_context)``: the step metadata (``write_step_meta`` / ``write_draft_step_meta``) and the
  one launch, on the current stream (graph-capturable: every pointer it binds stays put);
- ``verify_outputs(bs)``: the rejection sampler's ``(output_token_ids [bs, k + 1] int32, -1 past the emitted tokens;
  verdict [3, bs] int32: accepted drafts, rejected drafts, anchor row)``;
- ``draft_ids(bs)``: the next step's draft tokens, as ``Drafter.propose`` returns them.

Construction (collective over the TP group, ``LazyRunner``): the prebuilt objects' manifest, the scratch
(``buffers.scratch_bytes``, once at the widest step), the peer receive buffers (``SymmetricPeerBuffer``), the weight and
step tables, then every covered width's objects (``prepare``). A refusal on any rank is ``MonoUnsupported`` on every
rank; the step was planned by then, so ``SingleStepModel`` makes it an error (``dispatch.refused_after_planning``).
"""

import contextlib
import logging
import os
import threading
import time
import weakref

import torch
from aiter.dist.parallel_state import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)

from atom.model_engine.output_transfer import attach_host_mirror
from atom.model_ops.engram.device.staging import EngramStagedRows
from atom.models.deepseek_v41.mono.gfx1250 import abi, buffers, xnack
from atom.models.deepseek_v41.mono.gfx1250.abi import TP
from atom.models.deepseek_v41.mono.gfx1250.abi import dims as D
from atom.models.deepseek_v41.mono.gfx1250.config import (
    MAX_REQUESTS,
    NDR,
    NL,
    ROWS_PER_REQ,
    SPEC_TOKENS,
)
from atom.models.deepseek_v41.mono.gfx1250.inputs import (
    StepInputs,
    forced_acceptance_words,
)
from atom.models.deepseek_v41.mono.gfx1250.poll_watch import OutputGuard, StepTimeout
from atom.models.deepseek_v41.mono.gfx1250.tables import StepTables
from atom.mono.runtime import prebuilt_co
from atom.mono.runtime.consensus import MonoUnsupported, tp_uniform_local_validation
from atom.mono.runtime.peer_memory import SymmetricPeerBuffer
from atom.utils.forward_context import RoundService, get_forward_context

logger = logging.getLogger("atom")


# The widest step the serving config runs (``dims.SERVE_MAX_ROWS``); a width up to it with no object is declined
# (``prepare``), and every declined or wider step takes the production path.
MAX_STEP_ROWS = D.SERVE_MAX_ROWS
NUM_ROTATIONS = 4  # (TP8) the cluster rotations (whole-cluster shifts 0..3 reach every split of the 8 cluster groups)


LAUNCH_NOTE_S = 30  # a host call of the launch path blocked this long: one line every LAUNCH_NOTE_S (``_blocked``), whichever call it is
LAUNCH_WATCHDOG_S = 30  # a previous launch still running after this long: report the stop sites and fail the run (the host's 18 s gate only runs after the launch returns)
# a failed run (a STOP, a launch > 18 s, a launch not returning) must not free the buffers its queued launches still use: the
# error leaves the runner only after the stream drained (bounded by STOP_DRAIN_S, an event query: never a blocking synchronize); this rank's
# STOP word is set by the host first when no device wait had set it (STOP_HOST_GEN: bit 31 clear, unlike a device generation), so every
# STOP-aware wait of the queued launches ends at its next cold round. A stream that does not drain (a wait the STOP word cannot end: an LDS
# wait without the STOP read, a hardware barrier / counter wait) ends the process with os._exit: the driver destroys the queues before it
# frees their memory, where the Python teardown freed the peer / scratch buffers under the running kernel (a no-retry page
# fault hours after the STOP).
STOP_DRAIN_S = 60
STOP_HOST_GEN = 0x7FFFFFFF
POLL_EXPIRY_OFF = (
    8 << 20
)  # bytes into the pinned outh: the expiry words of device.poll_fail (the step kernel tmo_ctx)
_POLL_SITES = (
    None  # the names come from the registry (device._SITE_NAMES), read at report time
)


def _site_name(i):
    device_constants = abi.device
    nm = device_constants._SITE_NAMES.__dict__.get(str(i))
    if nm:
        return f"{nm}(site {i})" if i >= 64 else nm
    return f"wait_count/get/wait_flags site {i - 32}" if 32 <= i < 64 else "?"


def _sample_clock_offset(self, exit_ticks):
    """one device -> host clock sample: the host's perf_counter (CLOCK_MONOTONIC, one clock for the node's ranks) when it saw the
    launch's STOP copy complete, minus the launch's last CTA exit stamp (100 MHz steady counter). The copy's lag only adds, so the offset is estimated by
    the minimum; after 32 samples the min / median / p90 - min are logged once (the precision of the cross-rank failure order).
    """
    t = self._stop_seen_time
    if t is None or exit_ticks <= 0:
        return
    sm = self._clock_offsets
    if len(sm) < 256:
        sm.append(t - exit_ticks * 1e-8)
        if len(sm) == 32:
            o = sorted(sm)
            logger.info(
                "V4.1 device clock -> host perf_counter offset (rank %d): min %.6f s, median %.6f, p90 - min %.1f us (32 samples)",
                self.rank,
                o[0],
                o[16],
                (o[28] - o[0]) * 1e6,
            )


def _clock_offset(self):
    sm = self._clock_offsets
    return (min(sm), len(sm)) if sm else (None, 0)


_WATCHED_WAITS = (
    "the previous launch's event (verify_ready)",
    "the STOP reading at hand-out (settle_outputs)",
)  # the watch thread's unbounded waits


def _stop_area_live(self):
    """this rank's STOP area (16 words) + [16] the number of CTAs with a first-failure record (pfdefer v6: written at the
    failure itself) + [17] a checksum of those records (their clocks change while waits keep running out: a crawl), read NOW by copies
    on a stream of their own (beside a running kernel); zeros on a failed read."""
    try:
        device_constants = abi.device
        side = torch.cuda.Stream()
        buf = torch.zeros(16, dtype=torch.int32, pin_memory=True)
        so_ = self.K["step"].stop_off() + device_constants.FFS_OFF
        ffb = torch.zeros(256 * 4, dtype=torch.int32, pin_memory=True)
        with torch.cuda.stream(side):
            buf.copy_(self._stop, non_blocking=True)
            ffb.copy_(
                self.peer.storage[so_ : so_ + 256 * 16].view(torch.int32),
                non_blocking=True,
            )
        side.synchronize()
        return [int(x) for x in buf] + [
            int((ffb.view(256, 4)[:, 1] != 0).sum()),
            int(ffb.to(torch.int64).mul(torch.arange(1, 1025)).sum()),
        ]
    except _STEP_ERRORS as ex:
        logger.error("V4.1 stopsafe: live STOP-area read failed: %r", ex)
        return [0] * 18


# What a diagnostic read or a report raises (torch / HIP, a constant the manifest lacks, a malformed record): the report
# or the STOP drain goes on. The loading of the step's objects catches MonoUnsupported alone.
_STEP_ERRORS = (
    MonoUnsupported,
    RuntimeError,
    OSError,
    ValueError,
    TypeError,
    AttributeError,
    LookupError,
    ArithmeticError,
)


def _flush_logs():
    for lg_ in (logger, logging.getLogger()):
        for h_ in lg_.handlers:
            with contextlib.suppress(
                Exception
            ):  # (a handler that cannot flush is skipped)
                h_.flush()


def _poll_expiry_report(self, why, stop_words=None):
    """Name the waits that ran out (the production hang report): this rank's own expiry words (pinned outh + 8 MB: site -> launch epoch), the site each rank stopped at (the STOP area every failing rank wrote on every rank's receive buffer) and
    this rank's per-CTA first-failure records (written at the failure itself, read through a side stream), with their host-time order. The per-CTA decoders (wait map, failure / bar-stamp tsv, union and UG fingerprints, mid_ll) are not part of the product.
    """
    try:
        w = self.scratch["outh"][POLL_EXPIRY_OFF : POLL_EXPIRY_OFF + 64 * 4].view(
            torch.int32
        )
        hit = [(i, int(w[i])) for i in range(64) if int(w[i]) != 0]
        sw = stop_words if stop_words is not None else [int(x) for x in self._stop_host]
        ranks = [
            f"rank {r_}: {_site_name(sw[4 + r_] - 1)}"
            for r_ in range(min(D.TP, 12))
            if sw[4 + r_] != 0
        ]
        logger.error(
            "V4.1 single-launch step (rank %d, %s): own expiry words %s; stopped sites by rank: %s (STOP word %#x)",
            self.rank,
            why,
            ", ".join(f"{_site_name(i)}(site {i})=epoch {v}" for i, v in hit) or "none",
            "; ".join(ranks) or "none",
            sw[0] & 0xFFFFFFFF,
        )
        try:  # the per-CTA first-failure records written at the failure itself, in this rank's receive buffer past its STOP word (a side-stream copy: the kernel may still be running)
            device_constants = abi.device
            so_ = self.K["step"].stop_off() + device_constants.FFS_OFF
            side_ = torch.cuda.Stream()
            ffb = torch.zeros(256 * 4, dtype=torch.int32, pin_memory=True)
            with torch.cuda.stream(side_):
                ffb.copy_(
                    self.peer.storage[so_ : so_ + 256 * 16].view(torch.int32),
                    non_blocking=True,
                )
            side_.synchronize()
            ffr = ffb.view(256, 4)
            ffl, fft = [], []
            off_, n_ = _clock_offset(self)
            for cta in range(256):
                ex_, hi_, clo_, chi_ = (int(x) & 0xFFFFFFFF for x in ffr[cta])
                if hi_:
                    ck_ = (chi_ << 32) | clo_
                    ffl.append(
                        f"CTA {cta} {_site_name((hi_ & 0xFFF) - 1)} wave {(hi_ >> 12) & 15} extra {ex_:#x} clk {ck_}"
                    )
                    fft.append((ck_, cta))
            if ffl:
                logger.error(
                    "V4.1 first-failure words (rank %d, pfdefer): %s",
                    self.rank,
                    "; ".join(ffl[:32]),
                )
            if fft:
                fft.sort()
                logger.error(
                    "V4.1 first failure across ranks (host-time order) rank %d: first CTA %d at host %s (device %d ticks; offset from %d samples); %d CTAs failed, last at +%.1f us",
                    self.rank,
                    fft[0][1],
                    f"{fft[0][0] * 1e-8 + off_:.6f}" if off_ is not None else "n/a",
                    fft[0][0],
                    n_,
                    len(fft),
                    (fft[-1][0] - fft[0][0]) / 100.0,
                )
        except _STEP_ERRORS as e_:
            logger.error("V4.1 first-failure words: unreadable (%s)", e_)
    except _STEP_ERRORS as ex:
        logger.error("V4.1 poll expiry report failed: %r", ex)


def _base_model(model):
    for m in model.modules():
        if (
            hasattr(m, "embed")
            and hasattr(m, "head")
            and hasattr(m, "norm")
            and hasattr(m, "layers")
        ):
            return m
    raise MonoUnsupported("no V4.1 base model")


# the receive buffer: two parity halves (rows.RECV_HALF_FOR: the TP regions of D.RECV_SLOTS slots of TPTG() words, then the tail: sampling, draft context, Markov and look words, all from D.TP and
# SERVE_MAX_ROWS) and the STOP word past them (step.STOP_OFF = 2 halves), 2 MB-rounded
# (idx-dedup rank split: the step kernel's IXR_OFF = STOP + WMAP_OFF + WMAP_BYTES, past the pfdefer first-failure records and the
# waitmap) the selections' exchange area: [SERVE_MAX_ROWS + 24 rows][512] LL words, zeroed once (its tags carry the step epoch).
# Allocated whatever the gate (host only); unread while the gate is off
IXR_BYTES = abi.K["step"].IXR_BYTES
_WAITMAP_END = abi.device.WMAP_OFF + abi.device.WMAP_BYTES  # past the STOP word
RECV_BYTES = (
    (2 * abi.recv_half() + _WAITMAP_END + IXR_BYTES + (2 << 20) - 1)
    // (2 << 20)
    * (2 << 20)
)


class SingleStepRunner(StepInputs):
    def __init__(self, model, drafter, atom_config, cache=None) -> None:
        # ``xnack_off_codegen`` selects which prebuilt object variant matches this host (nothing is built at run time)
        self._xnack_off = xnack.xnack_off_codegen()
        # host state the launch path, the input preparation (``StepInputs``) and the watch thread keep between steps
        self._layer_ids_c = None  # the layers' ids, target then draft (``_layer_ids``)
        self._wkey = self._gk = None  # the window geometry: its key and words
        self._dgeom_key = None  # the words last copied to the device
        self._ctx_rope = None  # the draft's RoPE rows in f32 (``_ctx_rope_rows``)
        self._sp_pin = None  # the sampling words' pinned staging (``_sp_pin_rows``)
        self._sp_static = None  # the request set's static sampling columns
        self._step_no = 0  # the sampling noise's step counter
        self._qrow, self._qrow_next = {}, {}  # request -> its row in the kernel's q
        self._precheck_why = None  # the last refusal kind logged (``precheck``)
        self._preparation_engram_rows = (
            None  # the Engram stage the preparation launch runs
        )
        self._launch_stream = None  # the launches' stream (``_call_launcher``)
        self._stop_seen_time = None  # host time a STOP copy was seen complete
        self._clock_offsets = (
            []
        )  # device to host clock samples (``_sample_clock_offset``)
        self._recent_launches = ()  # the last launches' (rows, adv)
        self._code_end_rows = None  # the width of the recorded code end PCs
        self._reported_hint_expiries = self._reported_tag_waits = (
            self._reported_tag_checks
        ) = 0  # counters last reported
        self._num_rotation_changes = 0
        self._englook_set = False  # the Engram lookup words are written
        self._verdict_anchors = self._verdict_ref = None  # the last verify's verdict
        if get_tensor_model_parallel_world_size() != TP:
            raise MonoUnsupported(
                f"TP {get_tensor_model_parallel_world_size()} (the step kernel is TP{TP})"
            )
        self.rank = get_tensor_model_parallel_rank()
        # forced acceptance (--spec-decode-acceptance-length / -rate): the kernel's verify draws it (``_sampling``)
        spec = atom_config.speculative_config
        self.forced_acceptance = forced_acceptance_words(
            None if spec is None else spec.synthetic_acceptance_rates
        )
        if self.forced_acceptance is not None:
            logger.info(
                "V4.1 single-launch step: forced acceptance, %d drafts then one with probability %.4f",
                *self.forced_acceptance,
            )
        self.device = torch.device("cuda", torch.cuda.current_device())
        # the serving cache: passed at startup (``SingleStepModel.startup``), else the forward's (a deployment without
        # graph capture makes the runner at its first decode step)
        if cache is None:
            cache = get_forward_context().attn_metadata.cache
        window = cache.geometry.window(0, cache.num_pages)
        # the step is the prebuilt objects (prebuilt/: .co + .json each, index.json). The constants the host tables share
        # with them are the manifest's (abi); any mismatch of manifest or build key is refused here (MonoUnsupported)
        self.K = abi.K
        self._manifest = prebuilt_co.load_manifest(abi.PREBUILT_DIR)
        abi.constants()
        # the kernel's ring slots (window + block width) and pool row width (bf16 elements) are compile-time constants
        AS = self.K["attention"]
        if int(window.ring_slots) != AS.KG_RING:
            raise MonoUnsupported(
                f"window ring {window.ring_slots} slots (the step kernel's: {AS.KG_RING})"
            )
        # the index plane's format is compiled in (a build key parameter): FP8 tiles, or FP4 natural rows + scales
        self.index_fp4 = cache.geometry.index_fp4
        if self.index_fp4 and cache.geometry.index_layout != "natural":
            raise MonoUnsupported(
                f"FP4 index layout {cache.geometry.index_layout} (natural only)"
            )
        # the KV format is compiled in too: BF16 rows in the one pool, or (FP4) the main pool's E2M1 rows and the window
        # rings' MXFP8 rows, each source its own data / scale planes (cache.main_view / ring_view), row-addressed
        g = cache.geometry
        self.kv_fp4 = g.kv_dtype == "fp4"
        if g.kv_dtype not in ("bf16", "fp4"):
            raise MonoUnsupported(f"kv cache {g.kv_dtype}")
        if self.kv_fp4:
            src = (
                getattr(cache, "main_sources", None),
                getattr(cache, "window_sources", None),
            )
            if not (
                g.packed
                and g.window_fp8
                and g.main_row_bytes == AS.KG_MAIN_FP4_BYTES
                and g.window_row_bytes == AS.KG_WIN_FP8_BYTES
                and g.head_dim == AS.HD
                and src[0] is not None
                and src[1] is not None
                and window.ring_start == 0
                and window.slot_rows == window.ring_slots
            ):
                raise MonoUnsupported(
                    f"FP4 KV geometry: main row {g.main_row_bytes} B, window row {g.window_row_bytes} B, "
                    f"ring start {window.ring_start}, slot rows {window.slot_rows} (planar sources expected)"
                )
        miss = buffers.check_catalog(self.K)
        if miss:
            raise MonoUnsupported(f"pointer catalog out of date: {miss[:4]}")
        self.scratch = {
            n: torch.zeros(b, dtype=torch.uint8, device=self.device)
            for n, b in buffers.scratch_bytes(self.K, NL + NDR).items()
        }
        # the verify's outputs for the host (sample: outh, outsl's 2-slot pair) in pinned host memory, each slot readable
        # after its event (``verify_outputs``): ModelRunner reads sampled ids and spec status there instead of copying
        # them D2H on its copy stream -- a request whose main stream got ordered behind those copies started every
        # draft ~40 us late (the copies themselves did not slow)
        # (poll unification) the CTA-local waits that run out store one 4-byte expiry word each at outh + 8 MB + 4 * site (device.poll_fail): the pinned allocation covers it
        # (the verify words are at its start), read by ``_poll_expiry_report``
        self.scratch["outh"] = torch.zeros(
            max(
                self.scratch["outh"].numel(),
                POLL_EXPIRY_OFF
                + (
                    65536 + 40 * 256 * 32 + 256 * 16 * 4 * 4
                    if abi.plan_constants.params.barstamp
                    else (
                        65536 + 40 * 256 * 32
                        if abi.plan_constants.params.awsplit
                        else 16896
                    )
                ),
            ),
            dtype=torch.uint8,
            pin_memory=True,
        )
        self._outh_ready = (torch.cuda.Event(), torch.cuda.Event())
        # fine-grained, not uncached: the step's few-word peer pushes (Markov, sampling) waited ~80-100 us each for an
        # uncached store to become visible (fine-grained receive buffers did not). A TP group over two hosts maps fabric
        # memory instead (``SymmetricPeerBuffer``)
        self.peer = SymmetricPeerBuffer(
            RECV_BYTES,
            rank=self.rank,
            npes=TP,
            group=get_tp_group().cpu_group,
            fine_grained=True,
            transport="fabric" if atom_config.is_multinode_tp else "ipc",
        )
        self.recv = [int(a) for a in self.peer.addresses.tolist()]
        self._rotated_receive_addresses = [
            self.recv[(self.rank + k) % TP] for k in range(TP)
        ]  # the kernel's receive list, this rank's first
        # the STOP word, past the kernel's two parity halves (the manifest's step.STOP_OFF): zeroed once, never
        # a step; a kernel poll that times out writes it on every rank, and the host fails the run at the next launch
        STOP_OFF = self.K["step"].stop_off()
        if STOP_OFF + 64 > RECV_BYTES:
            raise MonoUnsupported("receive buffer too small for the STOP word")
        # the STOP word: zeroed before the first launch (the construction's collectives order it before any peer's
        # write); its host copy is taken after each verify (``verify_outputs``) and checked at the next launch
        # the STOP word (+0) and, from +16, one word a rank: the site + 1 that rank's poll_fail stopped the step at (device.poll_fail writes it on every rank's buffer)
        self._stop = self.peer.storage[STOP_OFF : STOP_OFF + 64].view(torch.int32)
        self._stop.zero_()
        exchange_offset = self.K[
            "step"
        ].IXR_OFF  # (idx-dedup) the rank split's exchange area: zeroed once (no stale tag of another process can match)
        if exchange_offset + IXR_BYTES > RECV_BYTES:
            raise MonoUnsupported(
                "receive buffer too small for the indexer exchange area"
            )
        self.peer.storage[exchange_offset : exchange_offset + IXR_BYTES].zero_()
        self._stop_host = torch.zeros(16, dtype=torch.int32, pin_memory=True)
        # (the output guard) a ring of pinned readings of the STOP area, one a served step, kept until that step's ids are handed out
        # (``settle_outputs``): a step that timed out hands no token out
        self._guard = OutputGuard(
            self.rank,
            TP,
            [
                (
                    torch.zeros(16, dtype=torch.int32, pin_memory=True),
                    torch.cuda.Event(),
                )
                for _ in range(4)
            ],
        )
        self._stop_ready = torch.cuda.Event()
        self._stop_ready.record()
        # an in-rank poll that timed out (a local producer's ready never came) leaves no STOP (in-rank polls stay as
        # small as before: code size is the step's cost), but costs its launch >= POLL_TICKS: the step's GPU time
        # bounds it (POLL_TICKS 20 s; a normal step is ~4 ms)
        # the previous target launch's steady-counter stamps (prep's entry, each CTA's exit: sample.COM_T0 / COM_EXIT),
        # copied with the STOP word after its verify (``verify_outputs``) and checked at the next launch: no timing events
        # on the step's stream (each record there cost the GPU ~3 us between the step's operations, E0)
        SPF = self.K["sample"]
        if SPF.COM_NEXIT < self.K["attention"].CTAS:
            raise MonoUnsupported("tcom: fewer exit stamps than the step's CTAs")
        self._timestamp_words = (SPF.COM_T0, SPF.COM_EXIT + SPF.COM_NEXIT)
        self._timestamps_host = torch.zeros(
            self._timestamp_words[1] - self._timestamp_words[0],
            dtype=torch.int64,
            pin_memory=True,
        )
        self._has_unread_timestamps = False
        self._has_unread_rotation_stamps = False
        (
            self._rot,
            self._rotation_votes,
            self._num_rotation_votes_left,
            self._voted_request_ids,
        ) = (
            0,
            [],
            (self.NUM_ROTATION_VOTES if D.TP == 8 else 0),
            None,
        )  # (TP8: the step's cluster rotation; this request's votes; votes left; the request. TP4: rot stays 0)
        if D.TP == 8:
            self._rotation_stamps_host = torch.zeros(
                256, dtype=torch.int32, pin_memory=True
            )  # (kt-lite stamps: the receive buffer past the STOP word)
            lo_ = self.K["step"].stop_off() + self.K["step"].LITE_PAD
            if lo_ + 1024 > RECV_BYTES:
                raise MonoUnsupported("receive buffer too small for the kt-lite stamps")
            self._rotation_stamps_source = self.peer.storage[lo_ : lo_ + 1024].view(
                torch.int32
            )
        logger.info(
            "V4.1 single-launch step: %.1f MB scratch, %.1f MB receive (rank %d)",
            sum(t.numel() for t in self.scratch.values()) / 2**20,
            RECV_BYTES / 2**20,
            self.rank,
        )
        self.tables = StepTables(
            self.K,
            model,
            drafter,
            self.scratch,
            self.recv,
            self.rank,
            get_tp_group().device_group,
        )
        logger.info(
            "V4.1 single-launch step tables: fp %d, tp %d, ctx %d pointers, %d layer rows, %d derived tensors "
            "(%.2f GiB) (rank %d)",
            self.tables.fptab.numel(),
            self.tables.tp.numel(),
            self.tables.ctxtab.numel(),
            len(self.tables.rows),
            len(self.tables.reg.items),
            self.tables.reg.product_bytes() / 2**30,
            self.rank,
        )
        self.model, self.drafter = model, drafter
        self.base = _base_model(model)
        self.loaded_object_names = (
            {}
        )  # rows -> the width's (target, draft) object names
        self._widths = abi.format_widths(
            self.kv_fp4
        )  # the widths the manifest has objects for in this KV format
        self._declined_logged = False
        # the step's device preparation and first launch are captured as one graph a width (``launch``): the ~20 small
        # preparation operations cost ~0.3 ms of host time and GPU gaps a step otherwise
        self._graphs, self._seen = {}, {}
        self._fast = {}  # rows -> the width's two Launchers (``prepare``)
        self._preparation_launchers = (
            {}
        )  # the preparation launch's build key -> its Launcher (``_preparation_launcher``)
        self.num_serve_time_loads = 0  # loads after startup (``_preparation_launcher``): 0 when startup loaded every key
        self._first_launches = (
            set()
        )  # (rows, part) launched once (``_call_launcher``: the first launch's per-rank stamps)
        # the step is two launches (``prepare``): target .. verification, then the draft; the verdict's copies and the
        # output D2H wait for the first only (``verify_outputs`` / ``verify_ready``)
        self._ev_verify = torch.cuda.Event()
        # (host watchdog, log only) what the launch path's host thread is blocked in, and since when: a daemon thread names it every
        # LAUNCH_NOTE_S while a blocking call (the previous launch's event wait, the STOP copy wait, the
        # launch itself) does not return, so a hung step says whether the HOST is stuck (in which call) or its kernel is (the host is then
        # past them, in the STOP wait). Two attribute writes a call; nothing else on the path.
        self._blocked_call = (0.0, "", 0)
        # a stop is final (``_stop_run``): ``launch`` and ``launch_draft`` read ``_is_stopped`` and issue nothing once
        # it is set. The first caller of ``_stop_run`` (``_stopping_thread``) stops and drains; ``_stop_drained`` is set
        # when its drain is over
        self._is_stopped = False
        self._stop_claim = threading.Lock()
        self._stopping_thread = None
        self._stop_drained = threading.Event()
        # ModelRunner's output D2H waits for it (its ``forward_done_event`` on a served step; marked as this runner's)
        self.verify_ready = torch.cuda.Event()
        # the stream the verdict's copies run on: ModelRunner's output D2H waits for it, not for the draft launch
        self.output_stream = self._verify_stream = torch.cuda.Stream()
        self._eng_rows = None
        self._eng_staged = None
        self._is_advance_step = self._has_pending_advance = self._has_kernel_commit = (
            False
        )
        # the verify's outputs for the host: a 2-slot pair the kernel writes (sample.OUT_SLOT_*), the step's slot in sparam
        # row OUT_SLOT_ROW word 7 (``_sampling``); the draft launch waits until the step's output copies are queued
        # (``launch_draft``: SingleStepRound.committed, else draft_ids, else the next launch)
        SPF = self.K["sample"]
        if MAX_STEP_ROWS > SPF.OUT_SLOT_ROW:
            raise MonoUnsupported("sparam row of the output slot is a served row")
        self._out_slot = 1
        self._draft_pending = None
        # each request's first position of the step (its preparation writes it): where the decode round's next step
        # advances from (``round.SingleStepRound``)
        self.first_positions = torch.zeros(
            buffers.T_MAX // ROWS_PER_REQ, dtype=torch.int32, device="cuda"
        )
        # every covered width's objects found, checked and loaded now, then agreed on by every rank (``prepare``), not on
        # the width's first step. The runner is made at startup (``SingleStepModel.startup``), before the first request.
        # the zeroed receive buffer words settled before any rank can pass the widths' agreement below and launch
        # (a runner made inside a forward has no startup synchronize after it)
        torch.cuda.current_stream().synchronize()
        t0 = time.perf_counter()
        for rows in range(ROWS_PER_REQ, buffers.T_MAX + 1, ROWS_PER_REQ):
            if rows in self._widths:  # (any other width is declined at its step)
                self.prepare(rows)
        self.served_widths = frozenset(
            self.loaded_object_names
        )  # the decode round reads it a step
        logger.info(
            "V4.1 single-launch step: %d widths loaded in %.1f s (rank %d)",
            len(self.loaded_object_names),
            time.perf_counter() - t0,
            self.rank,
        )
        # holds the runner weakly: a runner refused later (``prepare``) or dropped is freed and the thread ends
        threading.Thread(
            target=_launch_watch,
            args=(weakref.ref(self),),
            name="v41-launch-watch",
            daemon=True,
        ).start()

    def prepare(self, rows: int) -> bool:
        if rows % ROWS_PER_REQ or not 0 < rows <= MAX_STEP_ROWS:
            return False
        if rows not in self._widths:
            # declined, step by step (the native path serves it; mono stays on for the covered widths): same on every rank (the manifest's)
            if not self._declined_logged:
                self._declined_logged = True
                logger.info(
                    "V4.1 single-launch step: no prebuilt objects for %d rows in KV %s (covered: %s); such steps take the native path",
                    rows,
                    "fp4" if self.kv_fp4 else "bf16",
                    sorted(self._widths),
                )
            return False
        if rows not in self.loaded_object_names:
            # The width's two launches (target .. verification, then the draft; the host reads the verdict between) are
            # prebuilt objects of this (tp, rows, rs_shape, part): found by build key in the manifest (the key carries the
            # build key; one object serves every rank, the rank is a value in the fp table (ATAB "rank"): only the indexer rank split's
            # row-count shape, ``abi.rs_shape``, is rank dependent), its gate and sha256 checked, then loaded. Then every
            # rank's verdict agreed on the TP group's CPU group before any rank serves the width: a width any rank has no
            # matching object for is refused on every rank (MonoUnsupported), never a mixed set.
            t_pre = time.perf_counter()
            key = {
                "tp": TP,
                "TR": rows,
                "NL": NL,
                "ndr": NDR,
                "trd": rows // ROWS_PER_REQ * SPEC_TOKENS,
                "index_fp4": self.index_fp4,
                "kv_fp4": self.kv_fp4,
            }
            fns = launch = error = None
            try:
                ents = [
                    xnack.find_object(
                        self._manifest,
                        bool(self._xnack_off),
                        part=pt,
                        rs_shape=abi.rs_shape(rows, self.rank, pt),
                        **key,
                    )
                    for pt in ("target", "draft")
                ]
                for ent in ents:
                    self._manifest.gate(ent)
                fns = [self._manifest.load(ent) for ent in ents]
                launch = tuple(ent["name"] for ent in ents)
            # a refusal is agreed on by every rank; any other exception is a bug and raises
            except MonoUnsupported as ex:
                error = ex
            self._agreed_refuse(error, f"the {rows}-row step's prebuilt objects")
            self._fast[rows] = fns
            self.loaded_object_names[rows] = launch
            logger.info(
                "V4.1 single-launch step: %d rows prepared (loaded, agreed) in %.2f s (rank %d)",
                rows,
                time.perf_counter() - t_pre,
                self.rank,
            )
        return True

    def _agreed_refuse(self, error, what: str) -> None:
        """Every TP rank's verdict on ``what`` (collective over the CPU group): a refusal on any rank raises
        ``MonoUnsupported`` on every rank naming each refusing rank and why.
        """
        tp_uniform_local_validation(
            error, group=get_tp_group().cpu_group, world_size=TP, context=what
        )

    def _agreed(self, error, what: str) -> None:
        """Every TP rank's verdict on ``what`` (collective over the CPU group; ``error``: this rank's failure or None): a
        failure on any rank raises a RuntimeError on every rank, naming each failing rank and why -- not
        MonoUnsupported, which ``LazyRunner`` takes as "mono off" (the production path, silently).
        """
        try:
            tp_uniform_local_validation(
                error, group=get_tp_group().cpu_group, world_size=TP, context=what
            )
        except MonoUnsupported as why:
            raise RuntimeError(f"V4.1 single-launch step: {why}") from (error or why)

    def prepare_startup(self, input_ids, md, builder) -> None:
        """Before the first request (``SingleStepModel.startup``, after the graph captures): the preparation launch's
        objects (the prep kernel, keyed by its buffers' integer widths, the Engram stage and the device round's advance:
        ``_preparation_arguments``) loaded for both advances, from a decode capture batch's metadata on the serving buffers
        (``md``; ``input_ids`` the serving buffer) -- the same buffers, hence the same key, a served step names -- and
        agreed on by every rank. The Engram stage's inputs are the builder's for a served decode step
        (``_engram_step``: its fixed buffers). A served step whose key this did not foresee loads its object then, counted and
        logged (``_preparation_launcher``)."""
        t0 = time.perf_counter()
        error = None
        try:
            if (
                self.tables.idx and self.tables.comp
            ):  # (the one-launch preparation: ``_device_inputs``)
                step, cache = md.step, md.cache
                geom = cache.geometry
                window = geom.window(0, cache.num_pages)
                rows = input_ids.numel()
                src = None
                engram = builder.engram
                staging = None if engram is None else engram.host.overlap
                if staging is not None and self.tables.engram:
                    est = builder._engram_step(step, cache, input_ids, True)
                    if est is not None and self._runs_engram_stage(est, staging):
                        src = (est, staging, rows)
                for adv in (False, True):
                    pkey, args, _ = self._preparation_arguments(
                        input_ids,
                        step,
                        geom,
                        window,
                        rows,
                        rows // ROWS_PER_REQ,
                        src,
                        adv,
                    )
                    self._load_preparation_launcher(pkey, geom, args)
        except MonoUnsupported as ex:
            logger.error(
                "V4.1 single-launch step: the preparation launch's prebuilt object: %s (rank %d)",
                ex,
                self.rank,
            )
            error = ex
        self._agreed_refuse(error, "the preparation launch's prebuilt objects")
        logger.info(
            "V4.1 single-launch step: startup ready, %d widths, %d preparation objects %s, in %.2f s (rank %d)",
            len(self._fast),
            len(self._preparation_launchers),
            sorted((bool(k[1]), k[2]) for k in self._preparation_launchers),
            time.perf_counter() - t0,
            self.rank,
        )

    def _launch_args(self) -> tuple:
        T_ = self.tables
        return (
            *self._rotated_receive_addresses[
                :4
            ],  # (the kernel's four receive arguments, ROTATED: recv0 this rank's, recv k rank (rank + k) % TP's; ranks past 4: the pointer table, rotated the same)
            self.scratch["cnt"].data_ptr(),
            float(self.base.layers[0].attn.softmax_scale),
            T_.fptab.data_ptr(),
            T_.tp.data_ptr(),
            0,  # lo / hi: the target layer range of a split launch (one launch: every layer)
            len(self.base.layers),
            self._rot,  # (the launch's cluster rotation: TP8 votes it per request, TP4 keeps 0)
        )

    def _layer_ids(self):
        ids = self._layer_ids_c
        if ids is None:
            ids = [blk.attn.spec.layer_id for blk in self.tables.target_blocks]
            ids = self._layer_ids_c = ids + [
                blk.attn.spec.layer_id for blk in self.tables.draft_blocks
            ]
        return ids

    def _prepare_before_wait(self, input_ids, forward_context, batch):
        """The host-private part of the launch's preparation, before the wait for the previous
        launch: (sampling-words array, Engram rows, graph key). None = not hoistable (the width not loaded yet, the cache
        geometry changing: the in-line order runs); an exception the in-line order would raise is returned, raised after the
        wait. Writes no buffer a running launch reads: the sampling words reach the pinned staging only at the publish step
        (after the wait); the host inputs write a device buffer only on a geometry change, excluded here.
        """
        rows = input_ids.numel()
        if rows not in self.loaded_object_names or batch is None:
            return None
        cache = forward_context.attn_metadata.cache
        if (
            self.tables._geom_key != (cache.pool.data_ptr(), cache.num_pages)
            or self._dgeom_key is None
        ):
            return None
        wk = (id(cache.geometry), cache.num_pages, cache.num_slots)
        if wk != self._wkey:
            return None
        try:
            if not self.prepare(rows):
                return MonoUnsupported(f"single-launch step: {rows} rows")
            sp = self._prepare_sampling(batch, rows // ROWS_PER_REQ)
            engs, key = self._host_inputs(input_ids, forward_context)
        except MonoUnsupported as ex:
            return ex
        return sp, engs, key

    def launch_draft(self) -> None:
        """The step's draft launch, held back by ``launch`` until the host queued the copies of the step's outputs
        (ModelRunner's sampled-id and status D2H on its copy stream, ``verify_outputs``' copies): queued after the draft,
        a copy stream that shares the main stream's hardware queue ran them -- and every later operation -- after the
        draft (profiler: +30 us a step between the draft's end and the next target)."""
        if self._is_stopped:
            self._refuse_stopped()
        p = self._draft_pending
        if p is None:
            return
        self._draft_pending = None
        self._blocked_call = (time.perf_counter(), "the draft launcher's call", p[2])
        self._call_launcher(p[2], 1, p[0], p[1])
        self._blocked_call = (0.0, "", 0)

    def _call_launcher(self, rows, part, fn, args) -> None:
        """A launcher's call; a width's FIRST real (eager) call of each launcher (part 0 target, 1 draft) stamped per rank:
        time.time() and perf_counter() (CLOCK_MONOTONIC: one clock for the node's ranks) before and after the
        call -- the ranks' stamps of a width's first launch must be < 1 s apart, and the call itself takes ms, not
        seconds (its ``Launcher`` was loaded by ``prepare``)."""
        self._launch_stream = args[-1]  # the launches' stream (the drain event's)
        if (
            rows,
            part,
        ) in self._first_launches or torch.cuda.is_current_stream_capturing():
            fn(*args)
            return
        self._first_launches.add((rows, part))
        w0, p0 = time.time(), time.perf_counter()
        fn(*args)
        p1 = time.perf_counter()
        logger.info(
            "V4.1 single-launch step: first launch of %d rows, %s (rank %d): wall %.3f, perf_counter %.6f -> %.6f (call %.3f s)",
            rows,
            ("target", "draft")[part],
            self.rank,
            w0,
            p0,
            p1,
            p1 - p0,
        )

    def _blocked_watch(self, noted: float) -> float:
        """One check of the launch watch (``_launch_watch``); -> the time of the last note."""
        since, what, rows = self._blocked_call
        now = time.perf_counter()
        if since and now - max(since, noted) >= LAUNCH_NOTE_S:
            noted = now
            logger.warning(
                "V4.1 single-launch step: launch of %d rows still blocked in %s after %.0f s (rank %d)",
                rows,
                what,
                now - since,
                self.rank,
            )
        if (
            since
            and what in _WATCHED_WAITS
            and now - since >= LAUNCH_WATCHDOG_S
            and not self._is_stopped
        ):
            self._is_stopped = True  # before the report: a main thread that wakes meanwhile issues nothing
            # the main thread waits in an unbounded event wait behind a launch that does not return (the
            # _wait_stop_ready watchdog is never reached from there): name the sites from the live STOP area, set STOP, drain
            with torch.cuda.device(
                self._stop.device
            ):  # (this thread's device: the runner's)
                _poll_expiry_report(
                    self,
                    f"launch not returning after {LAUNCH_WATCHDOG_S} s ({what})",
                    _stop_area_live(self),
                )
                self._stop_run(f"launch not returning ({what})")
        return noted

    def _stop_run(self, why) -> None:
        """The run fails (why): before the error leaves the runner -- and the process frees the buffers the queued launches
        still use -- nothing more is launched, this rank's STOP word is set if no device wait set it (a side-stream copy beside the running
        kernel: the queued launches' STOP-aware waits end at their next cold round), and the launches' stream is drained, bounded by
        STOP_DRAIN_S. Not drained: os._exit (after the diagnostic hold, see STOP_DRAIN_S) instead of a teardown that frees memory under the
        running kernel. A later call waits for the first one's drain and drains what was queued since (``_drain_again``).
        Nothing while a graph captures."""
        if torch.cuda.is_current_stream_capturing():
            return
        self._is_stopped = True
        self._draft_pending = None
        with self._stop_claim:
            first = self._stopping_thread is None
            if first:
                self._stopping_thread = threading.get_ident()
        if not first:
            self._drain_again(why)
            return
        try:
            self._stop_and_drain(why)
        finally:
            self._stop_drained.set()

    def _drain_again(self, why) -> None:
        """A stop after the first: wait for the first one's drain (bounded: its reads and its STOP write have no bound of
        their own), then drain the launches' stream for anything queued since. Either running out ends the process, as an
        undrained first stop does."""
        if not self._stop_drained.is_set():
            if self._stopping_thread == threading.get_ident():
                return  # called from inside this thread's own stop, which goes on to drain
            if not self._stop_drained.wait(2 * STOP_DRAIN_S):
                logger.critical(
                    "V4.1 stopsafe (rank %d, %s): the first stop has not finished its drain after %d s; the process exits "
                    "without freeing the buffers the kernel may still use",
                    self.rank,
                    why,
                    2 * STOP_DRAIN_S,
                )
                _flush_logs()
                os._exit(70)
        with torch.cuda.device(self._stop.device):
            drained = self._drain_launches(time.perf_counter())
        if not drained:
            logger.critical(
                "V4.1 stopsafe (rank %d, %s): work queued after the first drain is NOT DRAINED after %d s; the process "
                "exits without freeing the buffers the kernel still uses",
                self.rank,
                why,
                STOP_DRAIN_S,
            )
            _flush_logs()
            os._exit(70)

    def _drain_launches(self, t0: float) -> bool:
        """Whether what is queued on the launches' stream now has run by ``t0 + STOP_DRAIN_S`` (an event query)."""
        st = self._launch_stream or torch.cuda.current_stream()
        ev = torch.cuda.Event()
        ev.record(st)
        while not ev.query():
            if time.perf_counter() - t0 > STOP_DRAIN_S:
                return False
            time.sleep(0.05)
        return True

    def _refuse_stopped(self) -> None:
        """A launch asked for after a stop: wait for the stop's drain (and drain again), then raise."""
        self._stop_run("a launch after a stop")
        raise RuntimeError(
            f"V4.1 single-launch step: the run has stopped (rank {self.rank}): nothing more is launched"
        )

    def _stop_and_drain(self, why) -> None:
        """The first stop (``_stop_run``): STOP set, the launches' stream drained, else the process ends."""
        t0 = time.perf_counter()
        with torch.cuda.device(self._stop.device):
            words = _stop_area_live(self)
            if words[0] == 0:
                try:
                    side = torch.cuda.Stream()
                    src = torch.tensor([STOP_HOST_GEN], dtype=torch.int32).pin_memory()
                    with torch.cuda.stream(side):
                        self._stop[0:1].copy_(src, non_blocking=True)
                    side.synchronize()
                # the stop must go on to the drain
                except _STEP_ERRORS as ex:
                    logger.error(
                        "V4.1 stopsafe (rank %d): the host STOP write failed: %r",
                        self.rank,
                        ex,
                    )
            logger.error(
                "V4.1 stopsafe (rank %d, %s): live STOP word %#x (%s), first-failure CTAs %d; draining the launches' stream (<= %d s)",
                self.rank,
                why,
                words[0] & 0xFFFFFFFF,
                (
                    "no device wait had failed: set by the host"
                    if words[0] == 0
                    else "set by a device wait"
                ),
                words[16],
                STOP_DRAIN_S,
            )
            if self._drain_launches(t0):
                logger.error(
                    "V4.1 stopsafe (rank %d): the launches' stream drained %.1f s after the failure",
                    self.rank,
                    time.perf_counter() - t0,
                )
                return
        w2 = _stop_area_live(self)
        crawl = w2[16] != words[16] or w2[17] != words[17]
        logger.critical(
            "V4.1 stopsafe (rank %d, %s): NOT DRAINED %d s after STOP (a wait the STOP word cannot end); live STOP word %#x; "
            "first-failure records %s during the drain (%d -> %d CTAs): %s; the process exits without freeing the buffers the "
            "kernel still uses",
            self.rank,
            why,
            STOP_DRAIN_S,
            w2[0] & 0xFFFFFFFF,
            "CHANGED" if crawl else "unchanged",
            words[16],
            w2[16],
            (
                "CRAWL (waits without the STOP read still running out one by one)"
                if crawl
                else "STUCK (no wait ran out: a hardware barrier / counter wait, or one wait longer than the drain)"
            ),
        )
        _flush_logs()
        os._exit(70)

    def _wait_stop_ready(self):
        """Wait for the previous launch's STOP copy; a launch that has not returned after LAUNCH_WATCHDOG_S (a wait the STOP word cannot end: this rank's kernel is stuck) reads the STOP area of this rank's receive buffer by a copy on its own
        stream (it runs beside the stuck kernel), names the sites every rank stopped at, and fails the run instead of blocking in the synchronize.
        """
        import time as _t

        t0 = _t.perf_counter()
        self._stop_seen_time = None  # a fresh observation of the copy's completion (the loop waited, still in its spin phase): a device -> host clock sample
        if not self._stop_ready.query():
            while not self._stop_ready.query():
                if _t.perf_counter() - t0 > 0.005:
                    break
            else:
                self._stop_seen_time = _t.perf_counter()
        while not self._stop_ready.query():
            dt = (
                _t.perf_counter() - t0
            )  # (a step's launch normally returns within a few ms: spin on the event for the first 5 ms -- a 1 ms sleep quantum added ~0.5-1 ms of rank skew a step -- then back off to 0.2 ms sleeps)
            if dt > LAUNCH_WATCHDOG_S:
                try:
                    side = torch.cuda.Stream()
                    buf = torch.zeros(16, dtype=torch.int32, pin_memory=True)
                    with torch.cuda.stream(side):
                        buf.copy_(self._stop, non_blocking=True)
                    side.synchronize()
                    words = [int(x) for x in buf]
                except _STEP_ERRORS as ex:
                    words = [0] * 16
                    logger.error("V4.1 watchdog STOP-area read failed: %r", ex)
                _poll_expiry_report(
                    self, f"launch not returning after {LAUNCH_WATCHDOG_S} s", words
                )
                self._stop_run("launch not returning (STOP copy)")
                raise RuntimeError(
                    f"V4.1 single-launch step: the previous launch did not return within {LAUNCH_WATCHDOG_S} s (rank {self.rank}; a wait the STOP word cannot end)"
                )
            if dt > 0.005:
                _t.sleep(0.0002)

    def launch(self, input_ids, forward_context, batch=None) -> None:
        self.launch_draft()  # (a step whose draft no hook launched: before this step's target, in stream order)
        self._out_slot ^= 1
        # the previous step's first launch done (``verify_ready``: its outputs and the pinned inputs it read are free; never
        # waited for while a graph captures). Its STOP word and stamps, copied behind it on the verify stream, are checked
        # just before this step's launch (below): those copies wait for GPU room behind the running draft launch, and this
        # step's host preparation, which needs none of them, now runs meanwhile (a 16-wave draft head: the
        # draft end -> next target gap shrinks; the 8-wave head's unchanged)
        pre = None
        if not torch.cuda.is_current_stream_capturing():
            # the host-private half of the step's preparation -- the checks, the sampling words, the
            # graph key -- runs BEFORE the wait for the previous target launch, in the shadow of that launch and of the draft
            # behind it: after the wait only the pinned staging write, the STOP check and the replay stay on the critical path
            # (stream order and every value unchanged)
            pre = self._prepare_before_wait(input_ids, forward_context, batch)
        if not torch.cuda.is_current_stream_capturing():
            self._blocked_call = (
                time.perf_counter(),
                "the previous launch's event (verify_ready)",
                input_ids.numel(),
            )
            self.verify_ready.synchronize()
            self._blocked_call = (0.0, "", 0)
        if self._is_stopped:  # (the watch thread stops a launch this wait was behind)
            self._refuse_stopped()
        rows = input_ids.numel()
        if pre is not None:
            if isinstance(pre, BaseException):
                raise pre  # (what the in-line order raises, after the same wait)
            sp, engs, key = pre
            self._sampling_publish(sp)
        else:
            if not self.prepare(rows):
                raise MonoUnsupported(f"single-launch step: {rows} rows")
            self._sampling(batch, rows // ROWS_PER_REQ)
            engs, key = self._host_inputs(input_ids, forward_context)
        launches = self._fast[rows]

        er = self._eng_rows
        if self._eng_staged is not None:
            self._englook(self._eng_staged)

        def first():  # the step's device preparation (the Engram stage first) and its first launch
            self._preparation_engram_rows = None
            if er is not None:
                # (englook) the entry hashes the snapshot and looks the rows up itself: of the Engram stage only the
                # snapshot and the cursor advance
                st = er.staging
                # a verify step on the one-launch preparation (the prep kernel): its compress and snapshot run in that
                # launch (no cursor advance in between: a verify step's _advance_cursor launches nothing)
                self._preparation_engram_rows = (
                    er if self._runs_engram_stage(er.staging.step, er.staging) else None
                )
                st.stage_without_lookup(
                    er.width, snapshot=self._preparation_engram_rows is None
                )
                # join Engram's side stream BEFORE the launch: the step kernel occupies every WGP and spins on its peers,
                # so a side-stream collective (the embedding all-gather) queued behind it on one GPU while its peers' step
                # kernels wait for this GPU's is a cross-GPU circular wait; the launch also reads the embedding rows
                self._blocked_call = (
                    time.perf_counter(),
                    "Engram's side-stream join",
                    rows,
                )
                er.join()
                self._blocked_call = (0.0, "", 0)
            self._device_inputs(input_ids, forward_context, engs)
            self._blocked_call = (
                time.perf_counter(),
                "the target launcher's call",
                rows,
            )
            self._call_launcher(
                rows,
                0,
                launches[0],
                (*self._launch_args(), torch.cuda.current_stream()),
            )  # (args read here: a TP8 capture per rotation binds its own rot)
            self._blocked_call = (0.0, "", 0)

        # the device round's advance runs in this step's preparation (``advances``): its own object, so its own graph
        # (only on the device-round step the round laid out for it: a flag left by a step the launch did not serve lapses)
        md = forward_context.attn_metadata
        adv = self._is_advance_step = (
            bool(self._has_pending_advance)
            and md.served_by_round is RoundService.DEVICE
        )
        self._has_pending_advance = False
        gk = (rows, adv)
        self._recent_launches = (self._recent_launches + (gk,))[
            -4:
        ]  # the last launches' (rows, adv): a STOP seen here was written by step N-1's target or step N-2's draft

        # the STOP / stamps readout below is one closure: in-line (TP8 / graph capture) or else after this
        # step's launch is issued -- the check then reads the same previous launch's copy one launch-issue later (a STOP stops the run
        # one issue later; the ts / STOP buffers are only rewritten by this step's own output copies, queued after launch() returns).
        def _readout():
            # the previous step's STOP copy (never waited for while a graph captures -- the check then runs at the next eager
            # launch), before this step's launch
            if not torch.cuda.is_current_stream_capturing():
                self._blocked_call = (
                    time.perf_counter(),
                    "the previous launch's STOP copy (_wait_stop_ready)",
                    rows,
                )
                self._wait_stop_ready()
                self._blocked_call = (0.0, "", 0)
            stop = int(self._stop_host[0])
            hint_expiries = int(
                self._stop_host[12]
            )  # the arrival flags' hint-bound expiries so far (device.hint_miss): > 0 = a 20 ms fallback happened
            if hint_expiries != self._reported_hint_expiries:
                logger.error(
                    "V4.1 rflag hint expiries (rank %d): %d so far (+%d since the last report; each cost up to 20 ms)",
                    self.rank,
                    hint_expiries,
                    hint_expiries - self._reported_hint_expiries,
                )
                self._reported_hint_expiries = hint_expiries
            tag_waits, tag_checks = int(self._stop_host[13]), int(
                self._stop_host[14]
            )  # recv_owner (a') waves that waited the LDS tag / checks
            if (
                tag_checks != self._reported_tag_checks
                and tag_checks - self._reported_tag_checks >= 4096
            ):
                logger.warning(
                    "V4.1 aprdiag (rank %d): (a') misses %d / checks %d (+%d / +%d)",
                    self.rank,
                    tag_waits,
                    tag_checks,
                    tag_waits - self._reported_tag_waits,
                    tag_checks - self._reported_tag_checks,
                )
                self._reported_tag_waits, self._reported_tag_checks = (
                    tag_waits,
                    tag_checks,
                )
            # the previous target launch's GPU time, prep's entry to its last CTA's exit (its stamps were copied with the STOP
            # word, waited for just above: a hung launch still blocks there, as its end event did; a timed-out poll ends it)
            if (
                self._has_unread_timestamps
                and not torch.cuda.is_current_stream_capturing()
            ):
                self._has_unread_timestamps = False
                ts = self._timestamps_host
                ms = (int(ts[1:].max()) - int(ts[0])) / 1e5  # (steady counter: 100 MHz)
                _sample_clock_offset(self, int(ts[1:].max()))
                if (
                    ms > 18000.0
                ):  # (a timed-out poll costs >= POLL_TICKS = 20 s; the first launch's module-load rank skew stays below it)
                    _poll_expiry_report(self, "launch > 18 s")
                    self._stop_run("launch > 18 s")
                    raise RuntimeError(
                        f"V4.1 single-launch step: a step took {ms:.0f} ms on the GPU (a device poll timed out, "
                        f"rank {self.rank}, STOP word {stop & 0xFFFFFFFF:#x}); its outputs are invalid"  # (the STOP word below never printed once this fired)
                    )
            if stop != 0:
                logger.error(
                    "V4.1 single-launch step (rank %d): STOP seen at the launch of %s; the stopped launch is step N-1's target or step N-2's draft, (rows, adv) oldest..this step: %s",
                    self.rank,
                    gk,
                    list(self._recent_launches),
                )
                _poll_expiry_report(self, "STOP word")
                self._stop_run("STOP word")
                # a step's poll timed out (a peer's message never came): its outputs are not this step's; stop the run
                raise RuntimeError(
                    f"V4.1 single-launch step: a device poll timed out (STOP generation {stop & 0x7FFFFFFF:#x}, "
                    f"rank {self.rank}); the step's outputs are invalid"
                )
            if (
                D.TP == 8
            ):  # (TP8 cluster rotation: kt-lite stamps vote the request's class; not deferred: the graph key below needs the vote)
                rid = (
                    tuple(batch.req_ids[: rows // ROWS_PER_REQ])
                    if batch is not None
                    else None
                )
                if (
                    rid != self._voted_request_ids
                ):  # (a new request: the hardware queue drew its split anew; vote its first steps' classes)
                    (
                        self._voted_request_ids,
                        self._rotation_votes,
                        self._num_rotation_votes_left,
                        self._has_unread_rotation_stamps,
                    ) = (rid, [], self.NUM_ROTATION_VOTES, False)
                if (
                    self._has_unread_rotation_stamps
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    self._has_unread_rotation_stamps = False
                    self._vote_rotation(self._rotation_stamps_host)

        _defer = D.TP != 8 and not torch.cuda.is_current_stream_capturing()
        if not _defer:
            _readout()
        # the launches record their code's end PC in the cyc scratch (the step kernel CODE_END_OFF: +0 target, +8 draft, +24 a
        # stage entry) for the next run's L2 code prefetch (device.code_prefetch: bounded only by that record). Each width is its
        # own code object: a record another width left is not a bound for this one's (the draft entry prefetched past its code
        # object from a 6-row record, the first 12-row draft launch after a 6-row step: an illegal memory access) -- cleared at
        # every width change, stream-ordered after the previous draft launch (queued first in this ``launch``)
        if (
            self._code_end_rows not in (None, rows)
            and not torch.cuda.is_current_stream_capturing()
        ):
            off = self.K["step"].CODE_END_OFF
            self.scratch["cyc"][off : off + 32].zero_()
        self._code_end_rows = rows
        graph_key = gk
        if D.TP == 8:
            graph_key = graph_key + (
                self._rot,
            )  # (TP8: a graph a rotation: the launch's rot argument is baked into it)
        g = self._graphs.get(graph_key)
        if g is not None and g[0] == key:
            g[1].replay()
            self._has_kernel_commit = g[2]
        elif self._seen.get(graph_key) == key:
            # the same addresses / shapes as the width's previous (eager) step: capture its preparation and first
            # launch, then replay -- a key change (a reallocation, a geometry or plan-capacity change) recaptures
            t_cap = time.perf_counter()
            if D.TP == 8:
                cur = self._rot
                for rot in range(
                    NUM_ROTATIONS
                ):  # every rotation at once: a later switch replays a graph that exists (the capture only records)
                    self._rot = rot
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr, capture_error_mode="thread_local"):
                        first()
                    self._graphs[graph_key[:-1] + (rot,)] = (
                        key,
                        gr,
                        self._has_kernel_commit,
                    )
                self._rot = cur
            else:
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr, capture_error_mode="thread_local"):
                    first()
                self._graphs[graph_key] = (key, gr, self._has_kernel_commit)
            dt_cap = time.perf_counter() - t_cap
            # (the capture's host time and its start on the node's one clock, perf_counter = CLOCK_MONOTONIC: once per
            # (rows, adv), each well under the kernel polls' bound, the ranks' starts close)
            logger.info(
                "V4.1 single-launch step: captured the preparation graph of %d rows (rank %d): adv %d, %.1f ms, perf_counter %.6f",
                rows,
                self.rank,
                adv,
                dt_cap * 1e3,
                t_cap,
            )
            self._graphs[graph_key][1].replay()
        else:
            self._seen[graph_key] = key
            first()
        if _defer:
            _readout()
        # the verdict is ready here (and the target launch's stamps); the draft launch follows on the same stream
        self._ev_verify.record()
        self._draft_pending = (
            launches[1],
            (*self._launch_args(), torch.cuda.current_stream()),
            rows,
        )
        self._qrow = self._qrow_next

    # The step's 16 clusters (256 CTAs) are dispatched by the hardware queue to two halves of the GPU. Which clusters share a half
    # is set whenever the queue starts again after it was drained (drawn anew each time; steady while the queue stays busy), and
    # the step runs 3-5% slower for some splits (layers 1800 / 1840 / 1890 us). The launch's ``rot`` argument rotates the kernel's
    # role index by whole clusters (role cluster = (hardware cluster + rot) % 16); every role computes what
    # it always did. Each target launch stamps every CTA's start (the steady counter is the same on every XCD): the 8 cluster
    # groups' mean start offsets show 4 early / 4 late groups (+-0.1 us); the late window's first group is the class c (0..7).
    # Rotation (-c) % 4 puts the late window on the groups {0..3} | {4..7}, the fastest split. The last NUM_ROTATION_VOTES steps' classes vote
    # (a single step's class is wrong ~3 % of the time).
    NUM_ROTATION_VOTES = 5

    def _vote_rotation(self, w) -> None:
        import numpy as np

        a = w.numpy().astype(np.int64) & 0xFFFFFFFF
        if (a == 0).any():
            return
        sk = (
            (a - a[0] + 2**31) & 0xFFFFFFFF
        ) - 2**31  # (start offsets, 10 ns: later = larger; wrap-safe)
        sk = sk - np.median(sk)
        g = (
            sk.reshape(16, 16).mean(1).reshape(2, 8).mean(0)
        )  # (the 8 cluster groups: cluster % 8)
        g = g - g.mean()
        win = np.array(
            [[1 if ((k - s) % 8) < 4 else -1 for k in range(8)] for s in range(8)],
            dtype=np.float64,
        )
        c = int(
            np.argmax(
                win @ g / (np.linalg.norm(win, axis=1) * np.linalg.norm(g) + 1e-12)
            )
        )
        h = self._rotation_votes
        h.append(c % 4)
        self._num_rotation_votes_left -= 1
        p = max(range(4), key=h.count)
        if (
            h.count(p) >= 3 or len(h) >= self.NUM_ROTATION_VOTES
        ):  # (decided: the request's split is steady from here on)
            self._num_rotation_votes_left = 0
            d = (-p) % 4
            self._num_rotation_changes = self._num_rotation_changes + int(
                d != self._rot
            )
            logger.info(
                "V4.1 single-launch step: cluster class %d, rotation %d -> %d (rank %d, %d rotation changes so far)",
                p,
                self._rot,
                d,
                self.rank,
                self._num_rotation_changes,
            )
            self._rot = d

    def _englook(self, er) -> None:
        """(englook) The entry's Engram lookup inputs, once: engram.LW int64 words a slot -- the layer's hash constants
        (multipliers, column sizes / offsets, pad id), this rank's page-locked host shard (codes, scales, first row) and
        the staging snapshot's address (fixed: graph-captured)."""
        if self._englook_set:
            return
        ES = self.K["step"].ES
        st = er.staging
        host, tabs = st.host, st.uva.hash_tables
        lids = sorted(self.tables.engram)
        if (
            list(host.layer_ids) != lids
            or len(lids) != ES.NSLOT
            or tabs.ngram != ES.NGR
            or tabs.heads != ES.NCOL
            or host.local_heads != ES.HPR
            or host.head_start != self.rank * ES.HPR
            or st.snapshot.shape[1] != ES.NGR
        ):
            raise MonoUnsupported(
                "engram: staging geometry (the step kernel's lookup: 4-grams, 24 columns, ES.HPR a rank)"
            )
        w = torch.zeros(ES.NSLOT, ES.LW, dtype=torch.int64)
        for s_, lid in enumerate(lids):
            mult, sizes, offs = (
                x.detach().cpu().to(torch.int64) for x in tabs.layers[lid]
            )
            table = host.prefetcher._tables[lid]
            if table.head_dim != 256 or (table.block_size or 0) != 32:
                raise MonoUnsupported(
                    f"engram: table rows {table.head_dim} / blocks {table.block_size}"
                )
            weight, scales, row0, _ = table.registered_shard()
            w[s_, ES.LW_MULT : ES.LW_MULT + ES.NGR] = mult[: ES.NGR]
            w[s_, ES.LW_SIZE : ES.LW_SIZE + ES.NCOL] = sizes[: ES.NCOL]
            w[s_, ES.LW_OFF : ES.LW_OFF + ES.NCOL] = offs[: ES.NCOL]
            w[s_, ES.LW_PAD] = int(tabs.pad_id)
            w[s_, ES.LW_ROW0] = int(row0)
            w[s_, ES.LW_WP] = weight.data_ptr()
            w[s_, ES.LW_SP] = scales.data_ptr()
            w[s_, ES.LW_SNAP] = st.snapshot.data_ptr()
        self.scratch["englook"].view(torch.int64)[: w.numel()].copy_(w.view(-1))
        torch.cuda.current_stream().synchronize()
        self._englook_set = True

    def run_step(self, input_ids, running_bs: int, forward_context, batch) -> None:
        """The served step: one launch (target layers, head, sampling, verify, draft layers, Markov drafts)."""
        if input_ids.numel() != running_bs * ROWS_PER_REQ:
            raise MonoUnsupported(
                f"single-launch step: {input_ids.numel()} rows for {running_bs} requests"
            )
        # what the production forward opens and closes around its layers (runtime.v41_begin_forward / end_forward): the
        # Engram stage -- its history snapshot, each verify prefix's cursor candidate (the TentativeState staging that
        # commit_tentative picks from by the verdict's anchors) and the embedding rows' lookup on its side stream
        md = forward_context.attn_metadata
        rows = md.engram_embeddings
        staged = isinstance(rows, EngramStagedRows) and not getattr(
            md, "staged_outside_forward", False
        )
        # the Engram stage (its lookups, the side-stream gather and the join) runs inside the launch's preparation graph
        # (``launch``): issued op by op here it was ~0.26 ms of host time between the verdict and the next launch
        self._eng_rows = rows if staged else None
        # (englook) the staging whose snapshot the entry hashes (staged here or, outside the forward, already)
        self._eng_staged = rows if isinstance(rows, EngramStagedRows) else None
        self.launch(input_ids, forward_context, batch)

    def verify_outputs(self, bs: int):
        """``(output_token_ids [bs, 6] int32, -1 past the emitted tokens; verdict [3, bs] int32: accepted drafts,
        rejected drafts, anchor row)`` -- the kernel's verify (tail), in place: the step's slot of the 2-slot pair the
        verify writes (the next launch writes the other; the one after reuses this, by when the host received every copy
        of it). Produced on the caller's stream: its readers there need no wait. The output stream waits for the target
        launch (``verify_ready``), takes the STOP word and the stamps. Both tensors carry a host mirror (``attach_host_mirror``: the
        pinned copy the step writes, readable once ``host_ready`` has completed): ModelRunner reads that instead of copying them D2H.
        """
        SPF = self.K["sample"]
        sl = self._out_slot
        ob = self.scratch["outsl"]
        out = (
            ob[sl * SPF.OUT_SLOT_BYTES : (sl + 1) * SPF.OUT_SLOT_BYTES]
            .view(torch.int32)
            .view(MAX_REQUESTS, ROWS_PER_REQ)[:bs]
        )
        vo = 2 * SPF.OUT_SLOT_BYTES + sl * SPF.VER_SLOT_BYTES
        verdict = (
            ob[vo : vo + SPF.VER_SLOT_BYTES]
            .view(torch.int32)
            .view(3, MAX_REQUESTS)[:, :bs]
        )
        with torch.cuda.stream(self._verify_stream):
            self._verify_stream.wait_event(self._ev_verify)
            self.verify_ready.record()
            self._outh_ready[sl].record()
            self._stop_host.copy_(self._stop, non_blocking=True)
            self._guard.start(self._stop)
            a_, b_ = self._timestamp_words
            self._timestamps_host.copy_(
                self.scratch["tcom"].view(torch.int64)[a_:b_], non_blocking=True
            )
            if (
                D.TP == 8 and self._num_rotation_votes_left > 0
            ):  # (TP8 kt-lite stamps: only while this request's classes are being voted)
                self._rotation_stamps_host.copy_(
                    self._rotation_stamps_source, non_blocking=True
                )
                self._has_unread_rotation_stamps = True
            self._has_unread_timestamps = True
            self._stop_ready.record()
        hb = self.scratch["outh"]
        # the host copy of the outputs (pinned, written by the step), readable once the event ``host_ready`` has completed
        attach_host_mirror(
            out,
            hb[sl * SPF.OUT_SLOT_BYTES : (sl + 1) * SPF.OUT_SLOT_BYTES]
            .view(torch.int32)
            .view(MAX_REQUESTS, ROWS_PER_REQ)[:bs],
            self._outh_ready[sl],
        )
        attach_host_mirror(
            verdict,
            hb[vo : vo + SPF.VER_SLOT_BYTES]
            .view(torch.int32)
            .view(3, MAX_REQUESTS)[:, :bs],
            self._outh_ready[sl],
        )
        # the anchors this launch's verify committed in the kernel (``committed_in_kernel``) and that its successor's
        # preparation may advance from (``advances``): the slot's row, as the round hands them back
        self._verdict_anchors = verdict[2].data_ptr() if bs else None
        self._verdict_ref = verdict
        return out, verdict

    def settle_outputs(self, deferred: bool) -> None:
        """``ModelRunner.postprocess`` is about to hand token ids out (every forward): wait for the STOP reading of the step those
        ids belong to (the previous forward's when ``deferred``) and raise if a poll of it timed out -- a timed-out step's ids never
        leave. The launch-start check of the previous step's STOP stays (it stops the run at the next launch).
        """
        self._blocked_call = (
            time.perf_counter(),
            _WATCHED_WAITS[1],
            0,
        )  # its reading's event wait is unbounded: the watch thread's
        try:
            self._guard.handed_out(deferred)
        except StepTimeout:
            self._blocked_call = (0.0, "", 0)
            _poll_expiry_report(self, "STOP word at hand-out")
            self._stop_run("STOP word at hand-out")
            raise
        self._blocked_call = (0.0, "", 0)

    def committed_in_kernel(self, anchors) -> bool:
        """Whether the last launch's verify committed the Engram cursors at ``anchors`` (sample.commit: its preparation
        staged every request's candidates, int64 rows) -- the runner's own verdict, as ``verify_outputs`` gave it.
        """
        return bool(
            self._has_kernel_commit
            and anchors is not None
            and anchors.data_ptr() == self._verdict_anchors
        )

    def advances(self, anchors, requests: int) -> bool:
        """The next launch's preparation advances its positions from the last launch's verdict (the prep kernel adv; in
        place of ``device_round.advance``) when ``anchors`` are that verdict's (still in the scratch: no launch since)
        and the preparation is the one-launch kind."""
        ok = bool(
            self.tables.idx
            and self.tables.comp
            and anchors is not None
            and anchors.data_ptr() == self._verdict_anchors
            and tuple(anchors.shape) == (requests,)
        )
        self._has_pending_advance = ok
        return ok

    def draft_ids(self, bs: int):
        """The next step's drafts [bs, 5] int64 (the kernel's Markov block sampling, mids64), as ``Drafter.propose``
        returns: a view (the next draft launch rewrites it, after the next step's preparation has read it).
        """
        self.launch_draft()
        return (
            self.scratch["mids64"]
            .view(torch.int64)[: MAX_REQUESTS * SPEC_TOKENS]
            .view(MAX_REQUESTS, SPEC_TOKENS)[:bs]
        )


def _launch_watch(ref) -> None:
    """The launch watch thread: every 5 s one ``_blocked_watch`` check of the runner ``ref`` names; ends once the runner is
    gone (a startup refused after ``__init__`` or a dropped runner), so it never keeps the runner's buffers alive.
    """
    noted = 0.0
    while True:
        time.sleep(5.0)
        runner = ref()
        if runner is None:
            return
        noted = runner._blocked_watch(noted)
        del runner
