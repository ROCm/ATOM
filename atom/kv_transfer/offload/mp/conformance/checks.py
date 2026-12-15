# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The conformance checks: ATOM's use of a backend, replayed with failures.

Each ``check_*`` takes a `Harness`, builds fresh backends, and raises
``AssertionError`` naming the broken rule of `mp.api`. They assume nothing
about the server beyond what the harness hooks expose.
"""

from __future__ import annotations

from collections.abc import Callable

from .. import api
from .fakes import native_layout, page_layout, transfer_request
from .harness import Harness

_SESSION = "conformance:7"


def _expect(condition: bool, rule: str) -> None:
    if not condition:
        raise AssertionError(rule)


def _raises(call: Callable[[], object], kind: type[BaseException], rule: str):
    try:
        call()
    except kind as exc:
        return exc
    except BaseException as exc:
        raise AssertionError(f"{rule}: raised {type(exc).__name__}: {exc}") from exc
    raise AssertionError(f"{rule}: did not raise {kind.__name__}")


def _prompt(backend: api.LookupBackend, chunks: int) -> list[int]:
    return list(range(chunks * int(backend.chunk_tokens)))


# -- protocol shape ------------------------------------------------------------


def check_versions_and_shapes(h: Harness) -> None:
    """Both halves expose the attributes ATOM reads, with sane values."""
    lookup = h.make_lookup()
    transfer = h.make_transfer()
    try:
        for backend in (lookup, transfer):
            _expect(
                type(backend.chunk_tokens) is int and backend.chunk_tokens > 0,
                "chunk_tokens is a positive int known after the handshake",
            )
        _expect(
            isinstance(lookup.static_caps, api.StaticCaps),
            "LookupBackend.static_caps is an api.StaticCaps",
        )
        _expect(
            isinstance(transfer.runtime_caps, api.RuntimeCaps),
            "TransferBackend.runtime_caps is an api.RuntimeCaps",
        )
        _expect(
            lookup.chunk_tokens == transfer.chunk_tokens,
            "both halves agree on the chunk size",
        )
        _expect(isinstance(lookup.stats(), dict), "LookupBackend.stats() is a dict")
        _expect(isinstance(transfer.stats(), dict), "TransferBackend.stats() is a dict")
    finally:
        lookup.close()
        transfer.close()


def check_hasher(h: Harness) -> None:
    """A hasher chains chunk by chunk and refuses a partial chunk."""
    lookup = h.make_lookup()
    try:
        hasher = lookup.hasher
        if hasher is None:
            return
        chunk = int(hasher.chunk_tokens)
        _expect(chunk == lookup.chunk_tokens, "the hasher uses the server's chunk")
        tokens = list(range(2 * chunk))
        both = hasher.chain(tokens, 0, None)
        _expect(
            len(both) == 2 * api.CHUNK_HASH_BYTES,
            "chain returns CHUNK_HASH_BYTES per complete chunk",
        )
        first = hasher.chain(tokens[:chunk], 0, None)
        second = hasher.chain(tokens[chunk:], 1, first)
        _expect(both == first + second, "chaining chunk by chunk equals one call")
        _raises(
            lambda: hasher.chain(tokens[: chunk + 1], 0, None),
            ValueError,
            "a partial chunk is a caller bug (ValueError)",
        )
    finally:
        lookup.close()


# -- registration ----------------------------------------------------------------


def check_registration(h: Harness) -> None:
    """A valid layout registers once; an invalid one is refused before anything
    is registered."""
    transfer = h.make_transfer()
    try:
        transfer.register(page_layout())
    finally:
        transfer.close()

    mixed = page_layout()
    groups = list(mixed.groups)
    groups[-1] = api.KernelGroup(
        tensor_names=groups[-1].tensor_names,
        engine_group_id=0,
        tokens_per_block=groups[-1].tokens_per_block,
        tp_replicas=2,
    )
    mixed = api.StoreLayout(
        tensors=mixed.tensors, groups=tuple(groups), num_blocks=mixed.num_blocks
    )
    transfer = h.make_transfer(world_size=2)
    try:
        if not transfer.runtime_caps.separate_object_groups:
            _raises(
                lambda: transfer.register(mixed),
                ValueError,
                "groups sharing an object group must carry the same factors",
            )
    finally:
        transfer.close()

    _raises(
        lambda: api.validate_replication(6, 4),
        ValueError,
        "tp_replicas must be a multiple of dcp_shards",
    )


def check_owner_rule(h: Harness) -> None:
    """Submitters are LMCache's owner(w), and the server agrees."""
    for world, tp, dcp in ((1, 1, 1), (4, 4, 1), (8, 8, 1), (8, 4, 2), (8, 8, 8)):
        expected = [w for w in range(world) if w - w % tp + w % dcp == w]
        _expect(
            list(api.kv_submitters(world, tp, dcp)) == expected,
            f"kv_submitters({world}, {tp}, {dcp}) follows owner(w)",
        )
        server = h.server_submitters(world, tp, dcp)
        _expect(
            server is None or list(server) == expected,
            f"the server keys ({world}, {tp}, {dcp}) by owner(w), got {server}",
        )
    layout = page_layout(tp_replicas=4)
    _expect(
        [w for w in range(4) if layout.submits(w)] == [0],
        "StoreLayout.submits follows owner(w)",
    )


# -- lookups ---------------------------------------------------------------------


def check_lookup_two_phase(h: Harness) -> None:
    """Ack first, then the answer; repeated polls and submits are stable."""
    lookup = h.make_lookup()
    try:
        prompt = _prompt(lookup, 3)
        ticket = lookup.submit_lookup(_SESSION, prompt)
        _expect(ticket.fresh, "the first submit of a session sends a lookup")
        _expect(h.lookups_sent(_SESSION) == 1, "exactly one lookup reached the server")
        again = lookup.submit_lookup(_SESSION, prompt)
        _expect(
            not again.fresh and h.lookups_sent(_SESSION) == 1,
            "a session already in flight sends nothing more",
        )
        if lookup.static_caps.async_lookup:
            _expect(not ticket.acked(), "not acked before the server acknowledged")
            h.ack(_SESSION)
        _expect(ticket.acked(), "acked once the server acknowledged")
        if lookup.static_caps.async_lookup:
            _expect(lookup.poll_lookup(ticket) is None, "no answer before the server's")
        h.answer(_SESSION, 2)
        hit = None
        for _ in range(4):
            hit = lookup.poll_lookup(ticket)
            if hit is not None:
                break
        _expect(hit == 2 * lookup.chunk_tokens, "the hit is in tokens")
        _expect(lookup.poll_lookup(ticket) == hit, "polling again gives the same hit")
        lookup.release_locks(_SESSION, prompt, 0, hit)
        _expect((0, hit) in h.released(_SESSION), "release_locks reaches the server")
        lookup.cleanup(_SESSION)
        lookup.cleanup(_SESSION)
        lookup.end_session(_SESSION)
        lookup.end_session(_SESSION)
        fresh = lookup.submit_lookup(_SESSION, prompt)
        _expect(fresh.fresh, "after cleanup the session may look up again")
    finally:
        lookup.close()


def check_lookup_failures(h: Harness) -> None:
    """A failed ack holds nothing and allows a fresh lookup; a failed status
    query can be asked again."""
    lookup = h.make_lookup()
    try:
        if not lookup.static_caps.async_lookup:
            return
        prompt = _prompt(lookup, 2)
        ticket = lookup.submit_lookup(_SESSION, prompt)
        h.ack(_SESSION, fail=True)
        _raises(ticket.acked, Exception, "a failed ack raises from acked()")
        retry = lookup.submit_lookup(_SESSION, prompt)
        _expect(retry.fresh, "a failed ack leaves the session free to look up again")
        _expect(h.lookups_sent(_SESSION) == 2, "the retry reached the server")

        h.ack(_SESSION)
        _expect(retry.acked(), "the retry is acknowledged")
        h.answer(_SESSION, 1, fail=True)
        _raises(lambda: lookup.poll_lookup(retry), Exception, "a failed status raises")
        lookup.requery_lookup(retry)
        h.answer(_SESSION, 1)
        hit = None
        for _ in range(4):
            hit = lookup.poll_lookup(retry)
            if hit is not None:
                break
        _expect(hit == lookup.chunk_tokens, "a re-queried status answers")
        lookup.end_session(_SESSION)
    finally:
        lookup.close()


def check_lookup_refusal(h: Harness) -> None:
    """Caller hashes a backend cannot take are refused, never sent."""
    lookup = h.make_lookup()
    try:
        if lookup.hasher is not None:
            return
        prompt = _prompt(lookup, 1)
        _raises(
            lambda: lookup.submit_lookup(
                _SESSION, prompt, hashes=b"\0" * api.CHUNK_HASH_BYTES
            ),
            api.SubmissionRefused,
            "hashes without a hasher are refused",
        )
        _expect(h.lookups_sent(_SESSION) == 0, "a refused lookup sent nothing")
    finally:
        lookup.close()


# -- transfers -------------------------------------------------------------------


def _registered(h: Harness, layout: api.StoreLayout | None = None, **kwargs):
    layout = layout or page_layout()
    transfer = h.make_transfer(native_state=layout.native_state, **kwargs)
    transfer.register(layout)
    return transfer, layout


def check_transfer_lifecycle(h: Harness) -> None:
    """Handles are polled, never waited on; they settle once, report ranges,
    and become releasable."""
    transfer, _ = _registered(h)
    try:
        chunk = transfer.chunk_tokens
        save = transfer.submit_save(
            _SESSION, transfer_request(start=0, end=2 * chunk), h.fence()
        )
        load = transfer.submit_load(
            _SESSION, transfer_request(start=0, end=chunk), h.fence()
        )
        for handle in (save, load):
            _expect(not handle.done(), "a fresh handle is not terminal")
            _expect(
                not handle.releasable(),
                "a handle that is not terminal is not releasable",
            )
            _expect(
                isinstance(handle.take_completed_ranges(), list),
                "take_completed_ranges returns a list",
            )
        h.complete(save, ok=True, ranges=[(0, chunk)])
        if transfer.runtime_caps.reports_completed_ranges:
            _expect(
                (0, chunk) in [tuple(r) for r in save.take_completed_ranges()],
                "completed sub-ranges are reported",
            )
        _expect(save.done() and save.ok(), "a finished save is terminal and ok")
        h.complete(load, ok=False)
        _expect(load.done() and not load.ok(), "a failed load is terminal, not ok")
        _expect(load.done() and not load.ok(), "terminal state is stable")
        h.release_backend_references()
        _expect(
            save.releasable() and load.releasable(),
            "terminal handles become releasable",
        )
    finally:
        transfer.close()
        transfer.close()


def check_close_drains(h: Harness) -> None:
    """``close`` drains outstanding transfers: their handles turn terminal and
    then releasable, though the server never finished them on its own."""
    transfer, _ = _registered(h)
    try:
        chunk = transfer.chunk_tokens
        save = transfer.submit_save(
            _SESSION, transfer_request(start=0, end=chunk), h.fence()
        )
        load = transfer.submit_load(
            _SESSION, transfer_request(start=0, end=chunk), h.fence()
        )
        for handle in (save, load):
            _expect(
                not handle.done() and not handle.releasable(),
                "an outstanding handle is neither terminal nor releasable",
            )
        transfer.close()
        h.release_backend_references()
        for handle in (save, load):
            _expect(handle.done(), "close() drains: every handle is terminal after it")
            _expect(handle.releasable(), "a handle close() drained is releasable")
    finally:
        transfer.close()


def check_request_validation(h: Harness) -> None:
    """A request that breaks the protocol is a caller bug: ``ValueError``,
    never ``SubmissionRefused``, from ``submit_save`` and ``submit_load``."""
    transfer, _ = _registered(h)
    try:
        chunk = transfer.chunk_tokens
        one_hash = b"\0" * api.CHUNK_HASH_BYTES
        for submit in (transfer.submit_save, transfer.submit_load):
            # One chunk hash for a range of four complete chunks.
            _raises(
                lambda submit=submit: submit(
                    _SESSION,
                    transfer_request(start=0, end=4 * chunk, hashes=one_hash),
                    h.fence(),
                ),
                ValueError,
                "a hash chain that is not end // chunk_tokens long is a ValueError",
            )
            # Two chunk hashes for a range of one complete chunk.
            _raises(
                lambda submit=submit: submit(
                    _SESSION,
                    transfer_request(start=0, end=chunk, hashes=one_hash * 2),
                    h.fence(),
                ),
                ValueError,
                "a hash chain longer than end // chunk_tokens is a ValueError",
            )
    finally:
        transfer.close()


def check_transfer_refusal(h: Harness) -> None:
    """What the backend cannot convert is refused before sending; a transport
    failure is never reported as a refusal."""
    transfer, _ = _registered(h)
    try:
        chunk = transfer.chunk_tokens
        if not transfer.runtime_caps.caller_chunk_hashes:
            _raises(
                lambda: transfer.submit_save(
                    _SESSION,
                    transfer_request(
                        start=0, end=chunk, hashes=b"\0" * api.CHUNK_HASH_BYTES
                    ),
                    h.fence(),
                ),
                api.SubmissionRefused,
                "caller hashes the server cannot take are refused",
            )
        _raises(
            lambda: transfer.submit_load(
                _SESSION,
                transfer_request(start=0, end=chunk, state_units=(1, 2, 3)),
                h.fence(),
            ),
            api.SubmissionRefused,
            "a state image without an image layout is refused",
        )
        h.fail_next_submit()
        exc = _raises(
            lambda: transfer.submit_save(
                _SESSION, transfer_request(start=0, end=chunk), h.fence()
            ),
            Exception,
            "a transport failure raises",
        )
        _expect(
            not isinstance(exc, api.SubmissionRefused),
            "a transport failure may have reached the server: not a refusal",
        )
        # The same operation again, as ATOM retries a failed save: an
        # independent handle.
        retry = transfer.submit_save(
            _SESSION, transfer_request(start=0, end=chunk), h.fence()
        )
        _expect(not retry.done(), "a retried save gets a fresh handle")
        h.complete(retry)
        _expect(retry.done() and retry.ok(), "the retry settles on its own")
    finally:
        transfer.close()


def check_native_block_ids(h: Harness) -> None:
    """A native transfer is expanded exactly as NativeStateSpec says."""
    lookup = h.make_lookup()
    chunk = lookup.chunk_tokens
    lookup.close()
    layout = native_layout(chunk_tokens=chunk, block_size=chunk // 4 or 1)
    transfer, layout = _registered(h, layout)
    try:
        block = layout.groups[0].tokens_per_block
        units = (13, 14, 15)
        request = transfer_request(
            start=0, end=2 * chunk, block_size=block, state_units=units
        )
        per_chunk = chunk // block
        handle = transfer.submit_save(_SESSION, request, h.fence())
        expected = layout.native_state.expand_block_ids(
            request.block_ids, units, 2, blocks_per_chunk=per_chunk
        )
        _expect(
            h.sent_block_ids(handle) == expected,
            "native block ids follow NativeStateSpec.expand_block_ids",
        )
        page_only = transfer.submit_load(
            _SESSION, transfer_request(start=0, end=chunk, block_size=block), h.fence()
        )
        _expect(
            h.sent_block_ids(page_only) == [list(range(chunk // block))],
            "a transfer without units names PAGE alone",
        )
        for blocks in (request.block_ids[:-1], request.block_ids + (99,)):
            _raises(
                lambda blocks=blocks: transfer.submit_save(
                    _SESSION,
                    api.TransferRequest(
                        block_ids=blocks,
                        start=0,
                        end=2 * chunk,
                        token_ids=list(range(2 * chunk)),
                        state_units=units,
                    ),
                    h.fence(),
                ),
                ValueError,
                "PAGE block ids that are not num_chunks * blocks_per_chunk long "
                "are a ValueError",
            )
        h.complete(handle)
        h.complete(page_only)
    finally:
        transfer.close()


def check_abort_and_preempt(h: Harness) -> None:
    """A request that ends while its transfers run: session cleanup on the
    scheduler side does not settle the worker's handles; they still settle
    only when the server finishes."""
    lookup = h.make_lookup()
    transfer, _ = _registered(h)
    try:
        chunk = transfer.chunk_tokens
        prompt = _prompt(lookup, 1)
        ticket = lookup.submit_lookup(_SESSION, prompt)
        if lookup.static_caps.async_lookup:
            h.ack(_SESSION)
        ticket.acked()
        load = transfer.submit_load(
            _SESSION, transfer_request(start=0, end=chunk), h.fence()
        )
        lookup.cleanup(_SESSION)
        lookup.end_session(_SESSION)
        _expect(not load.done(), "ending the session does not settle a transfer")
        h.complete(load, ok=False)
        _expect(load.done() and not load.ok(), "it settles when the server does")
    finally:
        lookup.close()
        transfer.close()


ALL_CHECKS: tuple[Callable[[Harness], None], ...] = (
    check_versions_and_shapes,
    check_hasher,
    check_registration,
    check_owner_rule,
    check_lookup_two_phase,
    check_lookup_failures,
    check_lookup_refusal,
    check_transfer_lifecycle,
    check_close_drains,
    check_request_validation,
    check_transfer_refusal,
    check_native_block_ids,
    check_abort_and_preempt,
)


def run_conformance(h: Harness) -> None:
    """Run every check; raises at the first broken rule."""
    for check in ALL_CHECKS:
        check(h)


__all__ = ["ALL_CHECKS", "run_conformance"] + [c.__name__ for c in ALL_CHECKS]
