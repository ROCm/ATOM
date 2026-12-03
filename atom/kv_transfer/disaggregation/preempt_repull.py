# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Re-pull a preempted P/D request from its producer (``--preemption-mode repull``).

By default a decode that preempts a request it received from a prefill
instance recomputes the whole context itself (``recompute``). That is a
prefill of tens of thousands of tokens on an instance sized for decode, and
under DP attention with expert-parallel MoE every EP rank waits on it
(LLM-Booster #864). With ``repull`` the decode rank asks the producer for a
fresh hand-off instead, the way the router's prefill leg does:

* ``start``: the preempted request has already freed its blocks. It parks here
  while a background thread POSTs ``/v1/completions`` to the producer: the
  prompt plus every committed output token as the prompt, ``max_tokens=1``,
  ``kv_transfer_params={"do_remote_decode": true}``, and the request's own
  temperature / top-k / top-p / ignore_eos. The producer computes only what its
  prefix cache lacks (the decoded tokens on top of a prompt whose KV and state
  anchor it kept) and answers with a hand-off at the new end.
* ``settle``: an answered request gets that hand-off merged into its
  ``kv_transfer_params`` (``do_remote_prefill`` set again) and goes back to the
  scheduler. The scheduler admits it like any remote-prefill receive: the
  decode's own prefix hit is kept, the producer writes the rest of the KV plus
  the per-request state into this rank's blocks, and the first decode appends
  the producer's sampled token, the next output token, as a hand-off's T0.
* Anything that goes wrong hands the request back for ``recompute``: no answer
  within ``ATOM_PD_REPULL_TIMEOUT_S``, an HTTP error, or an answer without a
  hand-off. A re-pulled receive that fails does the same (`note_failed_receive`).

The producer gives every request its own id and sequence (the transfer id), so
a re-pull never reuses one. The decode rank that preempted is the rank that
asks for the push, so the hand-off lands on the same DP rank.

A producer keeps a hand-off's blocks and state slot until the decode releases
it. A request that goes away mid re-pull (aborted, timed out, rejected before
its receive was asked for) therefore releases a hand-off the producer still
made, over the connector's side channel (``release_handoff``).

Not re-pulled (recomputed as before): a request with no producer hand-off
behind it, one that returns logprobs, a constrained one (JSON schema, required
tool channel), a multimodal one, and one already re-pulled
``ATOM_PD_REPULL_MAX_PER_SEQ`` times.
"""

from __future__ import annotations

import http.client
import json
import logging
import socket
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any
from urllib.parse import urlsplit

from atom.utils import envs

logger = logging.getLogger("atom")

# Fields of the previous hand-off that describe that transfer alone.
_TRANSFER_FIELDS = (
    "transfer_id",
    "remote_block_ids",
    "remote_slot_index",
    "first_token_id",
    "draft_token_ids",
    "local_slot_index",
    "num_computed_blocks",
    "chunked_transfer",
    "prefix_cache_hit_tokens",
)

_COMPLETIONS_PATH = "/v1/completions"


class RepullError(RuntimeError):
    """The producer did not answer a re-pull with a usable hand-off."""


def merge_handoff(old: dict[str, Any] | None, new: dict[str, Any]) -> dict[str, Any]:
    """``old`` re-armed with the producer's new hand-off ``new``.

    Keeps what the router added to the first hand-off (``remote_dp_size``,
    ``remote_pp_hosts``, ...), replaces what described that transfer, and fills
    in the two fields the router derives from a prefill's answer
    (``remote_tp_size`` from ``tp_size``, ``remote_dp_rank`` from ``dp_rank``).
    """
    merged = {k: v for k, v in (old or {}).items() if k not in _TRANSFER_FIELDS}
    merged.update(new)
    merged["do_remote_prefill"] = True
    merged["do_remote_decode"] = False
    if new.get("tp_size") is not None:
        merged["remote_tp_size"] = new["tp_size"]
    if new.get("dp_rank") is not None:
        merged["remote_dp_rank"] = new["dp_rank"]
    return merged


def usable_handoff(answer: Any) -> dict[str, Any]:
    """The hand-off in a ``/v1/completions`` answer, or raise `RepullError`."""
    handoff = answer.get("kv_transfer_params") if isinstance(answer, dict) else None
    if not isinstance(handoff, dict):
        raise RepullError("the answer carries no kv_transfer_params")
    missing = [
        name
        for name in ("transfer_id", "remote_block_ids", "first_token_id")
        if handoff.get(name) is None
    ]
    if missing or not handoff.get("do_remote_prefill"):
        raise RepullError(f"the answer's hand-off is not one (missing {missing})")
    return handoff


def drop_unsent_t0(seq: Any) -> bool:
    """Drop a hand-off's T0 that was never streamed; False if it cannot be.

    The scheduler emits a received T0 with the first decode's tokens
    (`Scheduler._schedule_first_decode_after_remote_kv`, ``_injected_t0``). A
    request preempted before that decode ran still holds it unsent, and the
    re-pull's answer brings a T0 of its own: the producer samples that position
    again instead, so the client sees exactly one token there. False when the
    tail does not look like that T0 (the request is recomputed, which emits it).
    """
    t0 = getattr(seq, "_injected_t0", None)
    if t0 is None:
        return True
    n = seq.num_tokens
    if (
        n <= seq.num_prompt_tokens
        or len(seq.token_ids) != n
        or not len(seq.output_tokens)
        or int(seq.token_ids[n - 1]) != int(t0)
    ):
        return False
    del seq.token_ids[-1]
    del seq.output_tokens[-1]
    seq.num_tokens = n - 1
    seq._injected_t0 = None
    return True


def producer_stage0_host(params: dict[str, Any]) -> str | None:
    """The host of the producer's stage 0, which runs its scheduler and API.

    ``remote_host`` is the producer scheduler's ``get_ip()``; a multi-node PP
    producer also lists every stage's node (``remote_pp_hosts``, from
    ``--pipeline-parallel-node-ips``), and its first entry is the address the
    deployment gave the head node.
    """
    hosts = params.get("remote_pp_hosts") or ()
    if int(params.get("remote_pp_size", 1) or 1) > 1 and hosts:
        return str(hosts[0])
    host = params.get("remote_host")
    return str(host) if host else None


class _Call:
    """One re-pull in flight: its request, future and socket."""

    def __init__(self, seq: Any, url: str, sent_tokens: int, started: float):
        self.seq = seq
        self.url = url
        self.sent_tokens = sent_tokens
        self.started = started
        self.future: Future | None = None
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._aborted = False

    def attach(self, sock: socket.socket | None) -> None:
        """Called by the thread with its connected socket, and None when done.
        A socket attached after `abort` is shut down at once."""
        with self._lock:
            self._sock = sock
            if sock is not None and self._aborted:
                _shutdown(sock)

    def abort(self) -> None:
        """Stop the call. A producer that is still computing sees the client go
        and aborts its request, so it keeps no hand-off for it."""
        with self._lock:
            self._aborted = True
            if self._sock is not None:
                _shutdown(self._sock)
        if self.future is not None:
            self.future.cancel()


def _shutdown(sock: socket.socket) -> None:
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def post_completion(
    url: str,
    body: dict[str, Any],
    timeout_s: float,
    call: _Call,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """POST ``body`` to the producer's ``/v1/completions``; the decoded answer."""
    parts = urlsplit(url)
    path = parts.path.rstrip("/")
    if not path.endswith(_COMPLETIONS_PATH):
        path += _COMPLETIONS_PATH
    conn = http.client.HTTPConnection(
        parts.hostname, parts.port or 80, timeout=timeout_s
    )
    try:
        conn.connect()
        call.attach(conn.sock)
        conn.request(
            "POST",
            path,
            body=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        response = conn.getresponse()
        data = response.read()
    finally:
        call.attach(None)
        conn.close()
    if response.status != 200:
        raise RepullError(f"HTTP {response.status}: {data[:200]!r}")
    return json.loads(data)


class PreemptRepull:
    """The re-pulls of one decode scheduler (one DP rank)."""

    def __init__(
        self,
        connector: Any,
        *,
        url: str = "",
        port: int = 0,
        timeout_s: float = 30.0,
        max_inflight: int = 16,
        max_per_seq: int = 4,
        post: Callable[..., dict[str, Any]] = post_completion,
        clock: Callable[[], float] = time.monotonic,
    ):
        if not url and not port:
            raise ValueError("a re-pull needs the producer's URL or API port")
        self.connector = connector
        self.url = url.rstrip("/")
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self.max_per_seq = int(max_per_seq)
        self.max_inflight = max(1, int(max_inflight))
        self._post = post
        self._clock = clock
        self._executor = ThreadPoolExecutor(
            max_workers=self.max_inflight, thread_name_prefix="atom-repull"
        )
        self._calls: dict[int, _Call] = {}
        # Calls given up on (aborted, timed out) until they end: one the
        # producer still answered left a hand-off it holds until released.
        self._given_up: list[_Call] = []
        self.stats: Counter = Counter()

    @classmethod
    def from_config(cls, config: Any, connector: Any) -> PreemptRepull | None:
        """The re-pulls ``--preemption-mode repull`` asks for, else None.

        Refuses to start with repull asked for but unusable: no consumer that
        supports it, or no way to reach the producer's API.
        """
        mode = getattr(config, "preemption_mode", "recompute")
        if mode != "repull":
            return None
        if (
            connector is None
            or getattr(connector, "is_producer", True)
            or not getattr(connector, "supports_preempt_repull", False)
        ):
            raise ValueError(
                "--preemption-mode repull needs a P/D consumer that supports it "
                f"(moriio kv_consumer); this instance has {type(connector).__name__}"
            )
        url = envs.ATOM_PD_REPULL_PREFILL_URL
        port = envs.ATOM_PD_REPULL_PREFILL_PORT
        if url:
            parts = urlsplit(url)
            if parts.scheme != "http" or not parts.hostname:
                raise ValueError(
                    f"ATOM_PD_REPULL_PREFILL_URL={url!r} is not an http://host:port URL"
                )
        elif port <= 0:
            raise ValueError(
                "--preemption-mode repull needs the producer's API: set "
                "ATOM_PD_REPULL_PREFILL_URL=http://<producer head host>:<port> "
                "(one producer), or ATOM_PD_REPULL_PREFILL_PORT=<port> to reach "
                "each hand-off's producer at its stage-0 host"
            )
        repull = cls(
            connector,
            url=url,
            port=port,
            timeout_s=envs.ATOM_PD_REPULL_TIMEOUT_S,
            max_inflight=envs.ATOM_PD_REPULL_MAX_INFLIGHT,
            max_per_seq=envs.ATOM_PD_REPULL_MAX_PER_SEQ,
        )
        logger.info(
            "Preemption mode repull: a preempted P/D request is re-pulled from %s "
            "(timeout %.0f s, %d in flight, %d per request)",
            url or f"its producer's stage-0 host, port {port}",
            repull.timeout_s,
            repull.max_inflight,
            repull.max_per_seq,
        )
        return repull

    def __len__(self) -> int:
        """Preempted requests waiting for their producer's answer."""
        return len(self._calls)

    def __contains__(self, seq_id: int) -> bool:
        return seq_id in self._calls

    def busy(self) -> bool:
        """Work left: an answer to wait for, or a hand-off to release."""
        return bool(self._calls or self._given_up)

    def producer_url(self, params: dict[str, Any]) -> str | None:
        """Where to re-pull a request with hand-off ``params`` from."""
        if self.url:
            return self.url
        host = producer_stage0_host(params)
        if not host:
            return None
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"http://{host}:{self.port}"

    def _ineligible(self, seq: Any) -> str | None:
        params = seq.kv_transfer_params or {}
        if params.get("transfer_id") is None or params.get("do_remote_prefill"):
            return "not_received"
        if getattr(seq, "return_logprobs", False):
            return "logprobs"
        if (
            getattr(seq, "json_schema", None) is not None
            or getattr(seq, "required_channel", None) is not None
            or getattr(seq, "structured_tool_format", None) is not None
        ):
            return "constrained"
        if getattr(seq, "cache_seed", -1) != -1:
            return "multimodal"
        if getattr(seq, "_repull_attempts", 0) >= self.max_per_seq:
            return "max_per_seq"
        if self.producer_url(params) is None:
            return "no_producer"
        return None

    def start(self, seq: Any) -> bool:
        """Re-pull preempted ``seq`` (its blocks already freed); False when it
        is not eligible and should be recomputed."""
        reason = self._ineligible(seq)
        if reason is None and not drop_unsent_t0(seq):
            reason = "unsent_t0"
        if reason is not None:
            self.stats[f"recompute_{reason}"] += 1
            return False
        params = seq.kv_transfer_params
        url = self.producer_url(params)
        tokens = [int(t) for t in seq.token_ids[: seq.num_tokens]]
        body = {
            "prompt": tokens,
            "max_tokens": 1,
            "stream": False,
            "temperature": float(seq.temperature),
            "top_p": float(seq.top_p),
            "top_k": int(seq.top_k),
            "ignore_eos": bool(seq.ignore_eos),
            "kv_transfer_params": {
                "do_remote_decode": True,
                "do_remote_prefill": False,
            },
        }
        headers = {}
        if getattr(seq, "dp_session_id", None):
            headers["X-Session-ID"] = str(seq.dp_session_id)
        # The previous transfer is over; the producer names a new one.
        forget = getattr(self.connector, "forget_transfer", None)
        if callable(forget):
            forget(seq)
        seq._repull_attempts = getattr(seq, "_repull_attempts", 0) + 1
        call = _Call(seq, url, len(tokens), self._clock())
        call.future = self._executor.submit(
            self._post, url, body, self.timeout_s, call, headers
        )
        self._calls[seq.id] = call
        self.stats["started"] += 1
        logger.debug(
            "[repull] seq %s: preempted at %d tokens (%d generated), asking %s",
            seq.id,
            len(tokens),
            seq.num_completion_tokens,
            url,
        )
        return True

    def settle(self) -> list[tuple[Any, bool]]:
        """The requests whose re-pull ended, in the order they were preempted:
        ``(seq, True)`` re-armed with a fresh hand-off, ``(seq, False)`` to
        recompute."""
        settled = []
        now = self._clock()
        self._release_given_up()
        for seq_id, call in list(self._calls.items()):
            future = call.future
            if not future.done():
                if now - call.started < self.timeout_s:
                    continue
                call.abort()
                del self._calls[seq_id]
                self._given_up.append(call)
                self._fall_back(call, "timeout", f"no answer in {self.timeout_s:.0f} s")
                settled.append((call.seq, False))
                continue
            del self._calls[seq_id]
            try:
                handoff = usable_handoff(future.result())
            except Exception as error:  # noqa: BLE001 - any failure recomputes
                self._fall_back(call, "error", str(error) or type(error).__name__)
                settled.append((call.seq, False))
                continue
            seq = call.seq
            seq.kv_transfer_params = merge_handoff(seq.kv_transfer_params, handoff)
            # Verify the producer's drafts in full, as after any hand-off.
            seq.dspark_next_ell = None
            producer_ms = (now - call.started) * 1e3
            seq._repull_receive = (call.started, producer_ms)
            self.stats["answered"] += 1
            self.stats["producer_ms"] += producer_ms
            self.stats["sent_tokens"] += call.sent_tokens
            producer_hit = int(handoff.get("prefix_cache_hit_tokens") or 0)
            self.stats["producer_computed_tokens"] += max(
                0, call.sent_tokens - producer_hit
            )
            logger.info(
                "[repull] seq %s: producer answered in %.1f ms: sent %d tokens "
                "(%d generated), producer hit %d (computed %d), transfer %s, T0 %s [%s]",
                seq.id,
                producer_ms,
                call.sent_tokens,
                seq.num_completion_tokens,
                producer_hit,
                max(0, call.sent_tokens - producer_hit),
                handoff.get("transfer_id"),
                handoff.get("first_token_id"),
                self.summary(),
            )
            settled.append((seq, True))
        return settled

    def _fall_back(self, call: _Call, kind: str, why: str) -> None:
        self.stats[f"recompute_{kind}"] += 1
        logger.warning(
            "[repull] seq %s: re-pull from %s failed after %.1f ms (%s); "
            "recomputing it [%s]",
            call.seq.id,
            call.url,
            (self._clock() - call.started) * 1e3,
            why,
            self.summary(),
        )

    def abort(self, seq_id: int) -> Any | None:
        """Drop the re-pull of an aborted request; the request, or None when
        it has none in flight."""
        call = self._calls.pop(seq_id, None)
        if call is None:
            return None
        call.abort()
        self.stats["aborted"] += 1
        # A producer still computing aborts its request when the socket goes;
        # one that answered holds the hand-off until `_release_given_up`.
        self._given_up.append(call)
        self._release_given_up()
        return call.seq

    def drop_unreceived(self, seq: Any) -> None:
        """``seq`` leaves before its re-armed hand-off was asked for (aborted
        or rejected while waiting for admission): release that hand-off."""
        params = seq.kv_transfer_params or {}
        if self.receiving(seq) and params.get("do_remote_prefill"):
            seq._repull_receive = None
            self._release(seq.id, params)

    def _release_given_up(self) -> None:
        """Release the hand-off of every given-up call the producer answered."""
        for call in list(self._given_up):
            future = call.future
            if not future.done():
                continue
            self._given_up.remove(call)
            if future.cancelled() or future.exception() is not None:
                continue
            try:
                handoff = usable_handoff(future.result())
            except RepullError:
                continue
            self._release(call.seq.id, handoff)

    def _release(self, seq_id: int, handoff: dict[str, Any]) -> None:
        """Have the producer drop a hand-off no request here will take."""
        release = getattr(self.connector, "release_handoff", None)
        try:
            if not callable(release):
                raise RepullError("the connector cannot release a hand-off")
            release(handoff)
        except Exception as error:  # noqa: BLE001 - the producer keeps it
            self.stats["unclaimed"] += 1
            logger.warning(
                "[repull] seq %s: could not release transfer %s (%s); the "
                "producer keeps it [%s]",
                seq_id,
                handoff.get("transfer_id"),
                error,
                self.summary(),
            )
            return
        self.stats["released"] += 1
        logger.info(
            "[repull] seq %s: released unclaimed transfer %s on the producer [%s]",
            seq_id,
            handoff.get("transfer_id"),
            self.summary(),
        )

    def receiving(self, seq: Any) -> bool:
        """Whether ``seq`` is receiving a re-pulled hand-off."""
        return getattr(seq, "_repull_receive", None) is not None

    def note_received(self, seq: Any, local_hit_tokens: int, block_size: int) -> None:
        """Log a re-pulled receive that completed; ``local_hit_tokens`` were
        this decode's own prefix hit, the rest came from the producer."""
        record = getattr(seq, "_repull_receive", None)
        if record is None:
            return
        seq._repull_receive = None
        started, producer_ms = record
        total_ms = (self._clock() - started) * 1e3
        received = max(0, seq.num_tokens - local_hit_tokens)
        self.stats["received"] += 1
        self.stats["received_tokens"] += received
        self.stats["local_hit_tokens"] += local_hit_tokens
        self.stats["total_ms"] += total_ms
        logger.info(
            "[repull] seq %s: received %d tokens (%d blocks) on top of a local "
            "hit of %d; re-pull took %.1f ms (producer %.1f ms) [%s]",
            seq.id,
            received,
            -(-received // max(1, block_size)),
            local_hit_tokens,
            total_ms,
            producer_ms,
            self.summary(),
        )

    def note_failed_receive(self, seq: Any) -> None:
        """A re-pulled receive failed; the scheduler recomputes the request.

        Its transfer is over: drop the consumer's mapping here, on the
        connector this re-pull holds, as `start` does. The scheduler reads no
        repull-only member off its connector, which may be a forwarding shell
        (offload, multi) that does not carry one.
        """
        seq._repull_receive = None
        forget = getattr(self.connector, "forget_transfer", None)
        if callable(forget):
            forget(seq)
        self.stats["recompute_receive_failed"] += 1
        logger.warning(
            "[repull] seq %s: the re-pulled receive failed; recomputing it [%s]",
            seq.id,
            self.summary(),
        )

    def summary(self) -> str:
        s = self.stats
        answered = max(1, s["answered"])
        received = max(1, s["received"])
        fallbacks = sum(v for k, v in s.items() if k.startswith("recompute_"))
        return (
            f"repulls {s['started']}, answered {s['answered']}, received "
            f"{s['received']}, recomputed {fallbacks}, aborted {s['aborted']}, "
            f"released {s['released']}, unclaimed {s['unclaimed']}, "
            f"in flight {len(self._calls)}; mean producer "
            f"{s['producer_ms'] / answered:.0f} ms, mean total "
            f"{s['total_ms'] / received:.0f} ms"
        )

    def close(self) -> None:
        for call in self._calls.values():
            call.abort()
        self._calls.clear()
        self._given_up.clear()
        self._executor.shutdown(wait=False, cancel_futures=True)
