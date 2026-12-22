# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A served step's inputs: the host checks (``precheck``), the step tables' host-to-device refills and the device
preparation the launch's graph captures (``_host_inputs`` / ``_device_inputs``), and each target row's sampling
parameters (``_sampling``). ``SingleStepRunner`` inherits them."""

import logging

import numpy as np
import torch

from atom.models.deepseek_v41.mono.gfx1250 import xnack
from atom.models.deepseek_v41.mono.gfx1250.abi import TP
from atom.models.deepseek_v41.mono.gfx1250.config import ROWS_PER_REQ, SPEC_TOKENS
from atom.models.deepseek_v41.mono.gfx1250.step_shape import step_shape_refusal
from atom.models.deepseek_v41.mono.gfx1250.tables import BCOLS, ENG_W
from atom.models.deepseek_v41.mono.gfx1250.tables import T as T_MAX
from atom.mono.runtime.consensus import MonoUnsupported
from atom.sampling_params import SAMPLER_EPS, is_greedy

logger = logging.getLogger("atom")

# the prob drafter's temperature as a multiple of the request's (T_d = T * scale; single launch only: the production
# DSpark sampler drafts at the request's temperature). Lossless for any value: the drafts are sampled from q = softmax(z / T_d) and verified
# against that same q. Fixed at 1 (T_d = T).
DRAFT_TEMPERATURE_SCALE = 1.0

# forced acceptance's marker in a request's bonus row (the value the sample kernel tests for; that row verifies no draft, so its
# sp words 5..7 -- hasq, qsrc, seed_acc -- are free)
FORCED_ACCEPTANCE_MAGIC = 0x53494D41


def static_sampling_columns(temps, top_ps, rows=T_MAX, draft_temperature_scale=1.0):
    """The sampling columns that hold while a step's request set and their parameters do (``_prepare_sampling``), each
    request's over its ``ROWS_PER_REQ`` verify tokens: the inverse temperature (column 0, and 4 for the drafts), the
    top-p (1) and the greedy flag (3); tokens past the batch greedy. Greedy is ``is_greedy``; a sampled token's inverse
    temperature is ``1 / max(T, SAMPLER_EPS)`` in fp32, on the clamp ``ModelRunner`` makes.
    """
    greedy = is_greedy(temps)
    sp = np.zeros((rows, 8), dtype=np.float32)
    sp[:, 0], sp[:, 1], sp[:, 4] = 1.0, 1.0, 1.0
    sp.view(np.int32)[:, 3] = 1
    clamped = np.maximum(temps, np.float32(SAMPLER_EPS), dtype=np.float32)
    inv_t = np.where(greedy, np.float32(1), np.float32(1) / clamped)
    n = len(temps) * ROWS_PER_REQ
    for c, v in (
        (0, inv_t),
        (1, np.where(greedy, np.float32(1), top_ps)),
        (4, inv_t / np.float32(draft_temperature_scale)),
    ):
        sp[:n, c] = np.repeat(v, ROWS_PER_REQ)
    sp.view(np.int32)[:n, 3] = np.repeat(greedy.astype(np.int32), ROWS_PER_REQ)
    return sp


def forced_acceptance_words(rates, drafts=SPEC_TOKENS):
    """ATOM's forced acceptance (``SpeculativeConfig.synthetic_acceptance_rates``: per-position *unconditional* rates,
    ``rejection_sampler.acceptance_length_to_rates``) -> the kernel's ``(nf, fr)``: the conditional rate of draft p is 1
    for p < nf, fr at p = nf, 0 past it -- what ``rejection_synthetic_sample_kernel`` walks (``_get_synthetic_cond_rates``).
    None -> None (real verification). Any other curve shape is refused (the kernel holds two words, not a curve).
    """
    if rates is None:
        return None
    rates = [float(r) for r in rates]
    if len(rates) != drafts:
        raise MonoUnsupported(
            f"forced acceptance over {len(rates)} positions (the step verifies {drafts} drafts)"
        )
    cond, prev = [], 1.0
    for r in rates:
        cond.append(r / prev if prev > 0.0 else 0.0)
        prev = r
    nf = 0
    while nf < drafts and cond[nf] >= 1.0:
        nf += 1
    fr = cond[nf] if nf < drafts else 0.0
    if not 0.0 <= fr < 1.0 or any(c != 0.0 for c in cond[nf + 1 :]):
        raise MonoUnsupported(
            f"forced acceptance curve {rates} (only 1 .. 1, f, 0 .. 0)"
        )
    return nf, np.float32(fr)


def prep_key(pkey) -> str:
    """The preparation launch's build key as the manifest names it: the integer widths of its buffers (bytes), the Engram
    stage (ngram; compress and snapshot on) or none, the device round's advance."""
    widths, eng, adv = pkey
    w = ",".join(f"{k}{v}" for k, v in widths)
    return f"w:{w}|eng:{'none' if eng is None else eng[0]}|adv:{int(bool(adv))}"


class StepInputs:
    """``SingleStepRunner``'s per-step input preparation (it owns ``tables``, ``scratch``, ``drafter``)."""

    def precheck(self, batch, forward_context) -> bool:
        """Can the kernel serve this step's request shapes (no device work, nothing staged)? Checked
        (``step_shape.step_shape_refusal``) before the step commits to the kernel (an
        exception after the Engram rows are staged left the worker without a fallback: a 4.4k-token prompt with 4096
        outputs past the index bound). Identical on every rank (the batch and its spans are).
        """
        md = forward_context.attn_metadata
        why = step_shape_refusal(batch, md.cache.geometry.block_size, md.step.requests)
        if why is None:
            self._precheck_why = None
        else:
            if (
                why.split()[0] != self._precheck_why
            ):  # once a kind (the bound values change a step)
                self._precheck_why = why.split()[0]
                logger.warning(
                    "V4.1 single-launch step: not served (%s), the production path runs (rank %d)",
                    why,
                    self.rank,
                )
            return False
        return True

    def _host_inputs(self, input_ids, forward_context):
        """The step's host-side checks and the rare host-to-device refills (geometry), before the device preparation;
        returns (the Engram layers' embedding rows, the key of every address / shape ``_device_inputs`` captures).
        """
        md = forward_context.attn_metadata
        cache, step = md.cache, md.step
        rows = input_ids.numel()
        S = self.tables.step
        geom = cache.geometry
        self.tables.set_geometry(cache, self._layer_ids())
        # the window geometry key, recomputed only when the cache's geometry / page count changes (geom.window() every
        # step was most of this function's host time)
        wk = (id(geom), cache.num_pages, cache.num_slots)
        if wk != self._wkey:
            window = geom.window(0, cache.num_pages)
            self._wkey, self._gk = wk, (
                geom.window_size,
                window.slot_rows,
                window.ring_slots,
                cache.num_slots,
            )
        gk = self._gk
        if (
            gk != self._dgeom_key
        ):  # (static for a cache: an H2D copy only when it changes)
            self._dgeom_key = gk
            S["dgeom"][:4].copy_(torch.tensor(gk, dtype=torch.int32))
        self._ctx_rope_rows()
        key = [rows, input_ids.data_ptr(), gk, geom.block_size, self.tables._geom_key]
        if self.tables.idx:
            bt = step.block_tables
            key += [
                t.data_ptr()
                for t in (
                    step.positions,
                    step.slots,
                    step.batch_ids,
                    step.visible[1],
                    step.visible[2],
                )
            ]
            key += [bt.data_ptr(), tuple(bt.shape), bt.stride(0)]
        # the Engram layers' embedding rows (staged on Engram's side stream: ``get`` makes this stream wait for them)
        emb = getattr(md, "engram_embeddings", None)
        engs = {}
        for k in self.tables.engram:
            e = (
                (dict.get(emb, k) if self._eng_rows is not None else emb.get(k))
                if emb is not None
                else None
            )
            if e is None or e.shape[-2] < rows or e.shape[-1] != ENG_W:
                raise MonoUnsupported(
                    f"engram layer {k}: embedding rows {None if e is None else tuple(e.shape)}"
                )
            engs[k] = e
            key += [e.data_ptr(), tuple(e.shape)]
        er = self._eng_rows
        if self.tables.engram and self._eng_staged is None:
            # (englook) the entry hashes the staging's snapshot and looks the rows up itself
            raise MonoUnsupported(
                "engram: no staged rows (the step kernel reads their snapshot)"
            )
        if (
            er is not None
        ):  # the staged Engram inputs the graph captures (fixed addresses: EngramStep)
            st = er.staging.step
            key += [er.width, id(er.staging)] + [
                None if t_ is None else t_.data_ptr()
                for t_ in (
                    st.input_ids,
                    st.live,
                    st.dead,
                    st.batch_ids,
                    st.cu_seqlens,
                    st.positions,
                    st.cursor,
                    st.history_index,
                    st.candidates,
                )
            ]
        return engs, tuple(key)

    def _device_inputs(self, input_ids, forward_context, engs):
        """Every device operation of the step's preparation: from fixed addresses only (captured in the width's
        graph, ``launch``), sizes fixed by the key of ``_host_inputs``."""
        md = forward_context.attn_metadata
        cache, step = md.cache, md.step
        rows = input_ids.numel()
        req = rows // ROWS_PER_REQ
        geom = cache.geometry
        window = geom.window(0, cache.num_pages)
        # the sampling parameters, the step metadata, the plans and the per-row copies / fills: one launch (the prep
        # kernel)
        self._launch_preparation(input_ids, step, geom, window, rows, req)

    def _ctx_rope_rows(self):
        """f32 copies of the draft's RoPE rows, made once (a gather a step otherwise)."""
        if self._ctx_rope is None:
            rope = self.drafter.model.rope
            self._ctx_rope = (
                rope.cos_cache.view(-1, 32).float(),
                rope.sin_cache.view(-1, 32).float(),
            )
        return self._ctx_rope

    def _sp_pin_rows(self):
        """The pinned staging of each target row's sampling words (``_sampling`` fills it, ``_device_inputs`` copies it)."""
        if self._sp_pin is None:
            self._sp_pin = torch.empty(
                (self.K["sample"].SP_ROWS, 8), dtype=torch.float32, pin_memory=True
            )
        return self._sp_pin

    def _runs_engram_stage(self, est, staging) -> bool:
        """Whether the prep kernel's launch runs the Engram stage's compress and snapshot (``EngramStaging._snapshot``):
        a verify step (cursor candidates staged) on the one-launch preparation, integer rows of 4 / 8 bytes. ``est``: the
        step's Engram inputs (``EngramStep``), ``staging``: the staging (``EngramStaging``).
        """
        st = est
        if (
            not (self.tables.idx and self.tables.comp)
            or st is None
            or st.candidates is None
            or st.dead is None
        ):
            return False
        ts = (
            st.input_ids,
            st.live,
            st.dead,
            st.batch_ids,
            st.cu_seqlens,
            st.positions,
            st.cursor,
            st.history_index,
            st.candidates,
        )
        return all(
            t.element_size() in (4, 8) and not t.dtype.is_floating_point for t in ts
        ) and (
            staging.compressed.dtype == torch.int32
            and staging.snapshot.dtype == torch.int64
        )

    def _launch_preparation(self, input_ids, step, geom, window, rows, req) -> None:
        """the prep kernel's launch (idx and comp tables): its object keyed by the integer widths of its buffers."""
        er = self._preparation_engram_rows
        src = None if er is None else (er.staging.step, er.staging, er.width)
        # the device round's advance in this launch (``round.SingleStepRound.laid_out``: this step's positions are the
        # previous verdict's, the host laid them out as if no draft had been rejected)
        adv = self._is_advance_step
        pkey, args, num_commit_requests = self._preparation_arguments(
            input_ids, step, geom, window, rows, req, src, adv
        )
        self._has_kernel_commit = num_commit_requests > 0
        self._preparation_launcher(pkey, geom, args)(*args)

    def _preparation_launcher(self, pkey, geom, args):
        """The preparation launch's ``Launcher`` for ``pkey``: loaded at startup (``prepare_startup``); a key it did not
        foresee is found, checked and loaded here, before its first launch, counted (``num_serve_time_loads``) and logged
        -- a serve-time load, which startup exists to avoid."""
        fn = self._preparation_launchers.get(pkey)
        if fn is None:
            self.num_serve_time_loads += 1
            logger.warning(
                "V4.1 single-launch step: the preparation launch (engram %s, adv %d) loaded while serving, not at startup "
                "(rank %d, %d serve-time loads)",
                pkey[1],
                pkey[2],
                self.rank,
                self.num_serve_time_loads,
            )
            fn = self._load_preparation_launcher(pkey, geom, args)
        return fn

    def _load_preparation_launcher(self, pkey, geom, args):
        """The preparation launch's prebuilt object for ``pkey`` = (widths, eng, adv): found in the manifest by its key
        string (``prep_key``) and TP, its gate checked, then loaded. No entry (a width / Engram layout the export did not foresee) refuses
        mono: the message carries the key to export."""
        ent = xnack.find_object(
            self._manifest,
            bool(self._xnack_off),
            part="prep",
            prep_key=prep_key(pkey),
            **self._manifest.prep_scope(TP),
        )
        self._manifest.gate(ent)
        fn = self._manifest.load(ent)
        self._preparation_launchers[pkey] = fn
        return fn

    def _preparation_arguments(
        self, input_ids, step, geom, window, rows, req, src, adv
    ):
        """the prep kernel's launch for a step: ``(build key, arguments, requests whose Engram commit the target's
        verify makes)``. ``src``: the Engram stage's inputs ``(EngramStep, EngramStaging, width)`` when this launch runs
        it (``_runs_engram_stage``), else None; ``adv``: the device round's advance in this launch. The one computation of
        the key, for a served step (``_launch_preparation``) and for startup (``prepare_startup``).
        """
        S = self.tables.step
        ids = input_ids.view(-1)
        bt = step.block_tables
        nbt, cc = bt.shape[0], min(bt.shape[1], BCOLS)
        bufs = {
            "pos": step.positions,
            "ids": ids,
            "bids": step.batch_ids,
            "slots": step.slots,
            "bt": bt,
            "rpos": S["rpos"],
            "firstp": self.first_positions,
            "tids": S["tids"],
            "dids": S["dids"],
            "ctxkvw": S["ctx_kvw"],
            "ibat": S["ibat"],
            "btab": S["btab"],
            "slotsd": S["slots"],
            "vis": S["ibound1"],
        }
        eng, ex = None, (0,) * 10 + (0, 0, 0, 0)
        # the target's verify commits the accepted prefix's Engram cursor (sample.commit: ATOM's _commit_cursors) when
        # this launch stages the candidates of every request of the step, int64 rows (``committed_in_kernel``)
        commit_cursor_pointer, num_commit_requests, commit_cursor_width = 0, 0, 0
        if src is not None:
            # the Engram stage (EngramStaging._snapshot: engram_compress + engram_snapshot) in this launch
            est, staging, w_ = src
            tabs = staging.uva.hash_tables
            hist = est.cursor[:, 1:]
            bufs.update(
                eids=est.input_ids,
                elive=est.live,
                edead=est.dead,
                ecu=est.cu_seqlens,
                ehist=hist,
                ehidx=est.history_index,
                ecand=est.candidates,
            )
            if (
                est.batch_ids.data_ptr() != step.batch_ids.data_ptr()
                or est.positions.data_ptr() != step.positions.data_ptr()
            ):
                raise MonoUnsupported(
                    "engram: the staging's batch ids / positions are not the step's"
                )
            eng = (int(tabs.ngram), True, True)
            cand, cur = est.candidates, est.cursor
            if (
                cand.dtype == torch.int64
                and cur.dtype == torch.int64
                and cur.stride(1) == 1
                and cand.stride(2) == 1
                and cur.shape[1] <= self.K["sample"].COM_WMAX
                and cand.shape[2] == cur.shape[1]
                and step.scheduled_bs == req
            ):
                commit_cursor_pointer, num_commit_requests, commit_cursor_width = (
                    cur.data_ptr(),
                    req,
                    int(cur.shape[1]),
                )
            ex = (
                tabs.lookup.data_ptr(),
                est.input_ids.data_ptr(),
                est.live.data_ptr(),
                est.dead.data_ptr(),
                staging.compressed.data_ptr(),
                est.cu_seqlens.data_ptr(),
                hist.data_ptr(),
                est.history_index.data_ptr(),
                staging.snapshot.data_ptr(),
                est.candidates.data_ptr(),
                hist.stride(0),
                w_,
                est.candidates.stride(0),
                est.candidates.stride(1),
            )
        widths = tuple(sorted((k, v.element_size()) for k, v in bufs.items()))
        for k, v in bufs.items():
            if v.element_size() not in (4, 8) or v.dtype.is_floating_point:
                raise MonoUnsupported(f"step preparation: {k} {v.dtype}")
        sp_pin = self._sp_pin_rows()
        assert (
            S["kvw"].element_size() == 4
            and S["kmeta"].element_size() == 4
            and S["dgeom"].element_size() == 4
        )
        assert all(
            S[f"{p}{r}"].dtype == torch.int32
            for p in ("cplan", "wplan")
            for r in (1, 2)
        )
        assert S["ibound2"].dtype == S["ibound1"].dtype and sp_pin.is_pinned()
        cnt = self.scratch["cnt"].view(torch.int32)
        ss = self.scratch["ss"].view(torch.int32)
        mbest = self.scratch["mbest"].view(torch.int64)
        cos, sin = self._ctx_rope_rows()
        P = lambda x: x.data_ptr()
        args = (
            P(step.positions),
            P(ids),
            P(step.batch_ids),
            P(step.slots),
            P(cos),
            P(sin),
            P(bt),
            P(S["kvw"]),
            P(S["kmeta"]),
            P(S["ibound1"]),
            P(S["ibound2"]),
            P(S["cplan1"]),
            P(S["wplan1"]),
            P(S["cplan2"]),
            P(S["wplan2"]),
            P(sp_pin),
            P(S["sparam"]),
            P(S["rpos"]),
            P(self.first_positions),
            P(S["tids"]),
            P(S["dids"]),
            P(S["dgeom"]),
            P(S["ctx_kvw"]),
            P(S["ctx_rcos"]),
            P(S["ctx_rsin"]),
            P(S["ibat"]),
            P(S["btab"]),
            P(S["slots"]),
            P(cnt),
            P(ss),
            P(mbest),
            rows,
            req,
            nbt,
            cc,
            bt.stride(0),
            int(window.slot_rows),
            int(window.ring_slots),
            int(geom.window_size),
            cnt.numel(),
            ss.numel(),
            mbest.numel(),
            sp_pin.numel(),
            *ex,
            P(self.scratch["tcom"]),
            commit_cursor_pointer,
            num_commit_requests,
            commit_cursor_width,
            P(self.scratch["verdict"]),
            torch.cuda.current_stream(),
        )
        return (widths, eng, adv), args, num_commit_requests

    def _sampling(self, batch, req) -> None:
        self._sampling_publish(self._prepare_sampling(batch, req))

    def _sampling_publish(self, sp) -> None:
        # staged in a fixed pinned buffer; ``_device_inputs`` copies it (non-blocking: a pageable copy waited for the
        # stream to drain -- the previous step's draft launch -- stalling this step's host preparation). Rewritten a
        # step later only after that step's first launch, which follows the copy, has completed (``verify_ready``).
        self._sp_pin_rows().numpy()[:] = sp

    def _prepare_sampling(self, batch, req):
        """The host-private half of ``_sampling``: fills the cached host array, returns it; ``_sampling_publish``
        writes it into the pinned staging (the only part that must wait for the previous launch, ``verify_ready``).
        Each target row's sampling from its request (``ScheduledBatch`` temperatures / top_ps / top_ks), as the
        recipe's prob drafting + block verification (``dspark_prob_sample``, PROB_DRAFT / BLOCK_VERIFY): greedy
        (``is_greedy``) -> argmax drafts and the argmax match; else the drafts are sampled from q (logits / temperature) and verified against p (the top-p set of logits / temperature) by the
        probability ratio. q is the kernel's own (``qlog``) when the request's drafts came from the last kernel launch
        (``hasq``, its row there ``qsrc``), else the one-hot rule. Noise seeds mix a step counter and the batch row.
        Top-k is not in the kernel (``step_shape_refusal``)."""
        if batch is None:
            raise MonoUnsupported(
                "single-launch step: no batch for the sampling parameters"
            )
        temps = np.asarray(batch.temperatures[:req], dtype=np.float32)
        top_ps = np.asarray(batch.top_ps[:req], dtype=np.float32)
        rids = list(batch.req_ids[:req])
        self._step_no = self._step_no + 1
        n = req * ROWS_PER_REQ
        # the batch's static columns (inverse temperatures, top-p, greedy) cached by request set: in steady decode only
        # the seeds and the draft-source columns change a step (rebuilding all with numpy was ~0.06 ms of host time
        # after the verdict)
        skey = (req, tuple(rids), temps.tobytes(), top_ps.tobytes())
        sc = self._sp_static
        if sc is None or sc[0] != skey:
            rr = np.repeat(np.arange(req, dtype=np.int64), ROWS_PER_REQ)
            sc = self._sp_static = (
                skey,
                static_sampling_columns(
                    temps, top_ps, self.K["sample"].SP_ROWS, DRAFT_TEMPERATURE_SCALE
                ),
                rr * 0x85EBCA77,
                rr * 0x27D4EB2F + 0x165667B1,
            )
        sp = sc[1]
        ints = sp.view(np.int32)
        prev = self._qrow
        ints[:n, 5] = np.repeat(
            np.array([r in prev for r in rids], dtype=np.int32), ROWS_PER_REQ
        )
        ints[:n, 6] = np.repeat(
            np.array([prev.get(r, 0) for r in rids], dtype=np.int32), ROWS_PER_REQ
        )
        ints[:n, 2] = ((self._step_no * 0x9E3779B1 + sc[2]) & 0x7FFFFFFF).astype(
            np.int32
        )
        ints[:n, 7] = ((self._step_no * 0xC2B2AE35 + sc[3]) & 0x7FFFFFFF).astype(
            np.int32
        )
        # the output slot of this launch (``SingleStepRunner.verify_outputs``; sample.OUT_SLOT_ROW: never a served row)
        ints[self.K["sample"].OUT_SLOT_ROW, 7] = self._out_slot
        sim = self.forced_acceptance
        if sim is not None:
            # forced acceptance: each request's bonus row carries (FORCED_ACCEPTANCE_MAGIC, nf, fr) -- it verifies no draft, so the
            # three words are its own sampling's unused ones (hasq, qsrc, seed_acc); rewritten each step (above)
            b = slice(SPEC_TOKENS, n, ROWS_PER_REQ)
            ints[b, 5] = FORCED_ACCEPTANCE_MAGIC
            ints[b, 6] = sim[0]
            sp[b, 7] = sim[1]
        # this launch's drafts (and their q in qlog / qids) by request: committed once the launch is issued
        self._qrow_next = {r: i for i, r in enumerate(rids)}
        return sp

    def forget_drafts(self, req_ids) -> None:
        """The production drafter drew these requests' next drafts: their verification has no kernel q."""
        for r in req_ids:
            self._qrow.pop(r, None)
