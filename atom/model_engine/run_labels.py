"""Profiler ``record_function`` label taxonomy for forward passes.

Kept in its own dependency-free module so the label contract is unit-testable
without importing the heavy ``model_runner`` chain (aiter kernels, config, …).

Kinds (label prefix — groups in Perfetto UI, greppable):
  - ``prefill``             real prefill (eager)
  - ``decode``             real decode via CUDAGraph
  - ``eager_decode``       real decode forced eager
  - ``dummy_decode``       DP-sync dummy (CUDAGraph path)
  - ``dummy_eager_decode`` DP-sync dummy forced eager
  - ``dummy_prefill``      warmup dummy prefill

Fields (``key=value`` inside brackets):
  - ``bs``   the scheduled (real) batch size; on the CUDAGraph path shown as
             ``<real>/<graph>`` when the replayed graph is padded above the real
             batch (e.g. ``bs=117/128``). ``parse_trace.py`` reads the leading
             ``\\d+`` so the real batch is still what it extracts.
  - ``tok``  total scheduled tokens
  - ``ctx``  per-seq context lengths (prefill/eager paths; truncated if many)
  - ``p``/``d``  prefill / decode seq counts (cudagraph decode path)
  - ``spec`` speculative steps (when > 0)
  - ``ov``   RapidServe only: ``1`` if a prefill forward was running on this
             GPU concurrently with this decode step, ``0`` if it ran solo.
             ABSENT when nobody stamped it -- every non-rapidserve path, and
             the rapidserve dummy steps -- so ``ov=0`` means "known solo" and
             no field at all means "not known", which are different things
             when the question being asked IS which steps overlapped.
  - ``thr=1`` RapidServe only: the prefill-straggler throttle capped this decode
             batch, so ``bs`` is a policy decision rather than the rank's real
             demand. Present only when it fired -- a comparison grouped on batch
             size has to be able to exclude these.
  - ``tbo=1`` appended when the step ran Two-Batch-Overlap ubatches

NOTE: ``tools/parse_trace.py`` selects real steps via ``startswith("prefill[")``
/ ``startswith("decode[")``. The ``dummy_`` / ``eager_`` prefixes deliberately
fall outside those, so dummies never pollute the prefill/decode statistics.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from atom.model_engine.scheduler import ScheduledBatch


def build_run_label(
    *,
    is_prefill: bool,
    use_cudagraph: bool,
    is_dummy: bool,
    tbo_on: bool,
    scheduled_bs: int,
    batch: ScheduledBatch | None,
    running_bs: int,
    detailed_suffix: str = "",
    prefill_overlap: bool | None = None,
) -> str:
    """Build the ``record_function`` label for one forward pass.

    Pure function (no runtime state) — see module docstring for the taxonomy.

    ``detailed_suffix`` is an already-formatted ``" key=value ..."`` fragment
    (empty on the normal path) appended inside the brackets; see
    ``ModelRunner._detailed_label_suffix``.

    ``prefill_overlap`` is tri-state on purpose. Under rapidserve the decode
    engine knows, per step, whether a prefill forward was running beside it
    (``DecodeEngineCore._process_engine_step`` stamps the all-reduced
    ``group.busy`` onto the batch), and that bit is the one the trace is being
    read to answer. ``None`` means nothing stamped it, and is NOT the same
    claim as ``False``: a trace full of unstamped steps should not read as a
    trace full of solo ones.

    Both batch sizes are required: every step has both, and a step that ran
    padded is exactly the one worth seeing in a trace. The cudagraph path
    reports ``running_bs`` -- what actually ran -- and prefixes the real
    ``scheduled_bs`` as ``bs=<real>/<graph>`` when the two differ. The eager
    path reports ``scheduled_bs``, because eager attention runs the scheduled
    rows even where MoE pads past them.
    """
    if use_cudagraph:
        kind = "dummy_decode" if is_dummy else "decode"
        if running_bs > scheduled_bs:
            label = f"{kind}[bs={scheduled_bs}/{running_bs}"
        else:
            # `decide` ceils to a captured size, so not-greater means equal.
            label = f"{kind}[bs={running_bs}"
        if batch is not None:
            label += f" tok={batch.total_tokens_num}"
            if batch.total_seqs_num_prefill > 0:
                label += f" p={batch.total_seqs_num_prefill}"
            label += f" d={batch.total_seqs_num_decode}"
            if batch.num_spec_step > 0:
                label += f" spec={batch.num_spec_step}"
    else:
        if is_prefill:
            kind = "dummy_prefill" if is_dummy else "prefill"
        else:
            kind = "dummy_eager_decode" if is_dummy else "eager_decode"
        label = f"{kind}[bs={scheduled_bs}"
        if batch is not None:
            ctx = batch.context_lens
            if len(ctx) == 1:
                ctx_str = str(ctx[0])
            elif len(ctx) <= 5:
                ctx_str = str(ctx.tolist())
            else:
                ctx_str = f"{ctx[:3].tolist()}...+{len(ctx) - 3}"
            label += f" tok={batch.total_tokens_num} ctx={ctx_str}"
            if is_prefill and not is_dummy:
                # Attention work of the chunk: sum over seqs of new tokens x the
                # mean context they attend (prior context + half the chunk).
                n = getattr(batch, "num_scheduled_tokens", None)
                if n is not None and len(n) == len(ctx):
                    n = n.astype("float64")
                    span = (n * (ctx - n / 2)).sum()
                    label += f" nctx={span / 1e6:.1f}M"
    label += detailed_suffix
    if prefill_overlap is not None:
        label += f" ov={1 if prefill_overlap else 0}"
    if batch is not None and getattr(batch, "decode_throttled", False):
        # Emitted only when it fired, unlike `ov=`. A step that was not
        # throttled is the normal case and needs no field; a step that WAS
        # cannot be recognised any other way, because the throttle's whole
        # effect is a smaller batch and the trace is read by grouping on batch
        # size. Without this, `/analyze-decode-overlap` would bucket a
        # throttled step with the naturally small ones and compare neither.
        label += " thr=1"
    if tbo_on:
        label += " tbo=1"
    label += "]"
    return label
