# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Prehashed LMCache saves for the in-process offload path.

On the token path every save ships the request's whole token prefix to each TP
worker, whose save thread re-hashes it chunk by chunk to skip the chunks already
saved: O(context) Python per save that holds the GIL against the forward thread.
Here the scheduler hashes each prompt once, with the lookup client's own
``ChunkedTokenDatabase.process_tokens``, keeps the chunk hashes on the sequence,
answers the tier lookup from them and ships a save as the hashes of the chunks
it adds. The worker hands those to LMCache's hash-keyed
``LMCacheEngine.store(hashes=, offsets=)``, which stores them as it stores a
token save's chunks: the same keys, allocation, statistics and put.

What this takes from LMCache beyond the token path (the offload README lists
each under what to re-check when the LMCache pin moves):

* ``store(hashes=, offsets=)`` numbers the chunks it is handed from token 0
  (``process_tokens`` starts its hash branch at ``start_idx = 0``) wherever they
  sit in the prompt. The worker says where that is (``range_base``) and ATOM's
  ``BlockGPUConnector.batched_from_gpu`` adds it, so the block table and the
  source-safe reports see prompt positions, as on the token path.
* The same form reads ``kwargs["slot_mapping"]`` (the vLLM connectors' token
  slots) and makes a tensor of it. ATOM's page table is ``block_ids``, so the
  worker passes an empty one.
* Its KV events carry a slice of the hash list where the token form carries the
  chunk's tokens, so a deployment with LMCache KV events on keeps token saves.
* ``LMCacheLookupClient.lookup`` has no hash-keyed form. The scheduler sends
  that method's message, ``[hashes, offsets, lookup_id, request_configs]``,
  through the client's transport and reads the answer as it does.

The mixins assume only a ``ChunkedOffloadSchedulerBase`` scheduler over that
lookup client, sequences that take a new attribute (the engine's ``Sequence``;
the vLLM plugin's slotted ``SeqView`` would have to declare it) and a
``DenseOffloadConnector`` worker. The MiniMax-M3 layout mixes them in
(``hybrid/m3/connector.py``): its 512K-token prompts are where the token save's
cost was measured. The dense, Kimi-K3 and Qwen in-process layouts keep token
saves.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass

from atom.kv_transfer.offload._offload_common import tier_cache_salt
from atom.kv_transfer.offload.metadata import LMCacheReqMeta, SaveSpec

logger = logging.getLogger("atom")


@dataclass
class PrehashedReqMeta(LMCacheReqMeta):
    """A request of a layout whose saves may name their chunks by LMCache hash.

    ``save_chunk_hashes[i]`` is LMCache's prefix-chained hash of the chunk that
    covers tokens ``[skip + i * chunk, skip + (i + 1) * chunk)``, where ``skip``
    is the save's chunk-aligned ``save_spec.skip_leading_tokens``: the chunks
    the save adds, hashed by the scheduler. Such a save carries no
    ``token_ids``. None for a load, and for a save that ships its tokens.
    """

    save_chunk_hashes: tuple[int, ...] | None = None


class PrehashedSaveSchedulerMixin:
    """Scheduler half: a prompt's chunk hashes, computed once, for its lookups
    and its saves.

    Mixed in ahead of a ``ChunkedOffloadSchedulerBase`` subclass. Where
    :meth:`_prehash_token_database` finds no token database to hash with,
    lookups and saves stay the parent's.
    """

    _request_meta_type = PrehashedReqMeta

    def __init__(self, config) -> None:
        super().__init__(config)
        # None: lookups and saves ship tokens.
        self._prehash_tdb = self._prehash_token_database()

    def _prehash_token_database(self):
        """The lookup client's token database, or None where saves ship tokens."""
        client = self._lookup_client
        tdb = getattr(client, "token_database", None)
        if tdb is None or getattr(client, "transport", None) is None:
            # No client, a client of another transport, or one of the wrappers
            # LMCache puts around its own (hit limit, chunk statistics), which a
            # message sent past `lookup` would bypass.
            reason = "no in-process LMCache lookup client"
        elif client.enable_blending:
            reason = "LMCache blending looks up tokens, not hashes"
        elif client.config.enable_kv_events:
            # The hash-keyed `store` has no tokens to put in its events.
            reason = "LMCache KV events carry each chunk's tokens"
        elif os.environ.get("PYTHONHASHSEED", "random") in ("", "random"):
            # LMCache asks for a fixed seed wherever chunk hashes cross
            # processes: it takes the chain's first hash from vLLM's
            # `init_none_hash` where vLLM is importable. A key hashed here must
            # be the one a worker hashes on retrieve.
            reason = "PYTHONHASHSEED is not fixed"
        else:
            logger.info(
                "LMCache offload scheduler: prehashed saves on (chunk=%d)",
                int(self.chunk_size),
            )
            return tdb
        logger.info("LMCache prehashed saves off: %s; saves ship tokens", reason)
        return None

    def _prompt_chunks(self, seq) -> tuple[list[int], list[int]]:
        """LMCache's chunking of ``seq``'s prompt: each chunk's hash and tokens.

        What ``LMCacheLookupClient.lookup`` computes for the same prompt, hashed
        once per sequence and kept on it (``_lmcache_prompt_chunks``): its
        prompt never changes, and its lookups and saves all need these hashes.
        """
        num_prompt = int(seq.num_prompt_tokens)
        cached = getattr(seq, "_lmcache_prompt_chunks", None)
        if cached is not None and cached[0] == num_prompt:
            return cached[1], cached[2]
        t0 = time.perf_counter()
        hashes: list[int] = []
        offsets: list[int] = []
        for start, end, chunk_hash in self._prehash_tdb.process_tokens(
            self._lookup_token_ids(seq), make_key=False
        ):
            hashes.append(chunk_hash)
            offsets.append(end - start)
        self._perf_bump("prehash_us", int((time.perf_counter() - t0) * 1e6))
        self._perf_bump("prehash_chunks", len(hashes))
        seq._lmcache_prompt_chunks = (num_prompt, hashes, offsets)
        return hashes, offsets

    def _tier_lookup(self, seq, sid: str) -> int | None:
        """``LMCacheLookupClient.lookup`` past its hashing: the same message
        over the client's transport, the same reading of the answer."""
        if self._prehash_tdb is None:
            return super()._tier_lookup(seq, sid)
        hashes, offsets = self._prompt_chunks(seq)
        if not hashes:
            # `lookup`: no chunk is a hit of 0, with no message sent.
            return 0
        client = self._lookup_client
        transport = client.transport
        configs = self._tier_lookup_kwargs(seq).get("request_configs")
        responses = transport.send_and_recv_all(
            [hashes, offsets, sid, json.dumps(configs) if configs else ""]
        )
        if not responses:
            # `lookup` answers 0, not None, when the transport failed.
            return 0
        hits = [int.from_bytes(response, "big") for response in responses]
        if len(hits) != transport.world_size:
            raise RuntimeError(
                f"LMCache lookup {sid}: {len(hits)} of {transport.world_size} "
                "ranks answered"
            )
        if len(set(hits)) > 1:
            logger.debug(
                "LMCache prehashed lookup %s: hits differ across ranks %s", sid, hits
            )
        hit = min(hits)
        client.reqs_status[sid] = hit
        return hit

    def _save_chunk_hashes(
        self, seq, saved: int, aligned: int
    ) -> tuple[int, ...] | None:
        """LMCache's hashes of the chunks covering ``[saved, aligned)``, or
        None where a save of that range ships its tokens.

        The hash-keyed ``store`` takes whole chunks of the hashed prompt; the
        token path floors a ragged range itself.
        """
        if self._prehash_tdb is None:
            return None
        chunk = int(self.chunk_size)
        first, last = saved // chunk, aligned // chunk
        if saved % chunk or aligned % chunk or first >= last:
            return None
        hashes, offsets = self._prompt_chunks(seq)
        # Only the prompt's last chunk can be short, so a full chunk `last - 1`
        # means every chunk before it is full too.
        if last > len(hashes) or offsets[last - 1] != chunk:
            return None
        return tuple(hashes[first:last])

    def _build_save_request(
        self,
        seq,
        saved: int,
        aligned: int,
        operation,
        block_ids: list[int],
        is_last_prefill: bool,
    ) -> LMCacheReqMeta | None:
        hashes = self._save_chunk_hashes(seq, saved, aligned)
        if hashes is None:
            return super()._build_save_request(
                seq, saved, aligned, operation, block_ids, is_last_prefill
            )
        self._perf_bump("prehashed_saves")
        return self._request_meta_type(
            req_id=seq.id,
            token_ids=[],
            block_ids=block_ids,
            save_spec=SaveSpec(skip_leading_tokens=saved, can_save=True),
            is_last_prefill=is_last_prefill,
            save_operation=operation,
            cache_salt=tier_cache_salt(seq),
            save_chunk_hashes=hashes,
        )


class PrehashedSaveWorkerMixin:
    """Worker half: a save shipped as chunk hashes goes to LMCache's hash-keyed
    ``store``.

    Mixed in ahead of ``DenseOffloadConnector`` (or a subclass), in the layout
    whose scheduler mixes in :class:`PrehashedSaveSchedulerMixin`: every request
    it is handed is then a :class:`PrehashedReqMeta`. A save that ships tokens
    takes the parent's path unchanged.
    """

    def _do_save_req(self, req: PrehashedReqMeta, *, producer_event) -> None:
        hashes = req.save_chunk_hashes
        if hashes is None:
            return super()._do_save_req(req, producer_event=producer_event)
        chunk = int(self.chunk_size)
        start = int(req.save_spec.skip_leading_tokens)
        if start % chunk != 0:
            raise ValueError(
                f"prehashed save of {req.req_id} starts off a chunk boundary: "
                f"{start} % {chunk}"
            )
        t_total0 = time.perf_counter()
        store_ms = self._fenced_store(
            req,
            producer_event,
            hashes=list(hashes),
            offsets=[chunk] * len(hashes),
            # `store` numbers these chunks from token 0; the GPU connector
            # reads them where they sit in the prompt.
            range_base=start,
            # `store` reads it whenever it is given hashes: the vLLM
            # connectors' token slots. ATOM's page table is `block_ids`.
            slot_mapping=(),
        )
        self._log_save_profile(
            req, start + len(hashes) * chunk, start, store_ms, t_total0
        )
        self._record_store_terminal(req, True)


__all__ = [
    "PrehashedReqMeta",
    "PrehashedSaveSchedulerMixin",
    "PrehashedSaveWorkerMixin",
]
