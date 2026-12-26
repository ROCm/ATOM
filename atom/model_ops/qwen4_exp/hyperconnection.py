"""Qwen3.8-Flash-Next Hyper-Connections: `hc_count` parallel residual streams.

Parity-tested against Transformers' Qwen4ExpTextGatedResidual.

There is NO `input_layernorm` / `post_attention_layernorm` in this checkpoint.
The hyper-connection carries the norm (`hc_norm`) and replaces the classic
residual outright, so the tensor threaded between layers is the FLAT
`[tokens, hc_count * hidden_size]` stream bundle (HC outer, hidden inner --
the checkpoint-native layout), not `[tokens, hidden_size]`.

    mixed, residual = hc.mix(hidden)             # [T, hc*H] -> [T, H]
    hidden = hc.combine(sublayer_out, residual)  # -> [T, hc*H]

`combine` uses the NORMALIZED input for its injection gate and adds the result
to the ORIGINAL residual; the two calls must be paired per sub-layer. The final `hyper_connection_mixer` is
built with `has_block_inject=False` and only `mix()` is ever called on it; the
checkpoint's `block_inject_weight` for that module is skipped at load.

Parameters are replicated, not TP-sharded: ~13 MB per module.
"""

import functools
import logging

import torch
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.tuned_gemm import tgemm
from torch import nn

from atom.model_ops.linear import ReplicatedLinear
from atom.model_ops.qwen4_exp.ops.gated import (
    combine_inject,
    mix_gated_mean,
    scaled_silu,
)
from atom.model_ops.qwen4_exp.ops.hc_fused import (
    hc_combine_norm,
    hc_gated_mean,
    hc_gated_mean_quant,
    hc_row_chunks,
    hc_rows,
)

# The fused path is the only one the served model takes: `process_weights_after_loading`
# always builds the `[down | inject]` weight and the decoder layer always defers the
# combine into the next mix. `mix`/`combine` stay for the MTP drafter, which mixes and
# combines in two separate calls.
# Up to this many tokens the two fused kernels beat norm + GEMMs; each row
# re-reads the (cache resident) weights, so the cost grows with the batch.
HC_ROWS_MAX = 2
# Up to this many tokens `mix_fused_quant` emits the FP8 activation from the
# gated-mean kernel itself (see `hc_gated_mean_quant`); above it the consumer
# GEMM quantizes the BF16 output on its own, and so it does for the MFMA mixes
# (up to `HC_MFMA_ROWS_MAX` tokens in CUDA-graph forwards), which return no FP8
# activation.
HC_QUANT_ROWS_MAX = 1024
# Mixes of HC_ROWS_MAX + 1 .. this many tokens in CUDA-graph forwards take the
# two FlyDSL MFMA launches of `hc_mfma` (combine + norm + [down | inject] +
# scaled SiLU, then up + gated mean) instead of five; target model only, see
# `_bind_route`. `hc_mfma.MAX_ROWS`, the most its kernels are built for.
HC_MFMA_ROWS_MAX = 36
from atom.model_ops.triton_gemma_rmsnorm import gemma_rmsnorm_triton
from atom.model_ops.utils import atom_parameter
from atom.utils import envs
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")


@functools.cache
def _aiter_gr():
    """aiter's FlyDSL gated-residual op, if it takes packed decode weights."""
    try:
        from aiter.ops.flydsl.kernels import hyper_connection_gated_residual as gr
    except ImportError:
        return None
    return gr if hasattr(gr, "pack_gr_decode_weights") else None


@functools.cache
def _aiter_gr_fits(hidden_size: int, hc_count: int, hc_lowrank: int) -> bool:
    """Whether aiter's op covers this geometry here. Its split-K decode path
    is routed on 80-CU gfx942 (MI308X) only."""
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx

    return (
        get_gfx() == "gfx942"
        and get_cu_num() == 80
        and hc_count in (1, 2, 4)
        and hidden_size % 512 == 0
        and hc_lowrank % 32 == 0
        and 0 < hc_lowrank <= 512
        and _aiter_gr() is not None
    )


@functools.cache
def _mfma_target() -> bool:
    """Whether this process may build MFMA mixes: the switch and the arch,
    read once (`hc_mfma` is compiled for gfx950)."""
    return envs.ATOM_QWEN4_EXP_HC_MFMA and get_gfx_runtime() == "gfx950"


@functools.cache
def _log_no_row_kernel(hidden_size: int, hc_count: int) -> None:
    logger.info(
        "Hyper-connection of %d x %d has no fused row kernel: "
        "small batches take norm + GEMMs",
        hc_count,
        hidden_size,
    )


@functools.cache
def _log_aiter_hc(on: bool, hidden_size: int, hc_count: int, hc_lowrank: int) -> None:
    logger.info(
        "Hyper-connection of %d x %d, low rank %d: aiter gated-residual mix %s",
        hc_count,
        hidden_size,
        hc_lowrank,
        (
            f"up to {envs.ATOM_QWEN4_EXP_AITER_HC_ROWS} rows"
            if on
            else "off (needs 80-CU gfx942, this geometry and pack_gr_decode_weights)"
        ),
    )


class Qwen4ExpGroupedRMSNorm(nn.Module):
    """Per-HC-stream Gemma norm, with checkpoint-native full-width weights."""

    def __init__(self, hidden_size: int, group_size: int, eps: float = 1e-6):
        super().__init__()
        if group_size <= 0 or hidden_size % group_size:
            raise ValueError("group_size must divide hidden_size")
        self.weight = atom_parameter(torch.zeros(hidden_size))
        self.group_size = group_size
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return gemma_rmsnorm_triton(
            x, self.weight, self.variance_epsilon, None, self.group_size
        )


class _MfmaWeights:
    """What `hc_mfma` reads, as plain attributes. An ATOM class, not a
    `SimpleNamespace`: the weight cache ships the objects loading creates only
    when their class is one of ATOM's."""

    def __init__(self, **attrs):
        self.__dict__.update(attrs)


class Qwen4ExpHyperConnection(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        hc_count: int,
        hc_lowrank: int,
        has_block_inject: bool = True,
        eps: float = 1e-6,
        prefix: str = "",
        drafter: bool = False,
    ) -> None:
        """`drafter`: a hyper-connection of the MTP drafter, which keeps the
        five-launch path (`_bind_route`)."""
        super().__init__()
        self.drafter = drafter
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        self.hc_dim = hc_count * hidden_size
        # 0 where the fused row kernels do not cover this geometry: one- and
        # two-token batches then take norm + GEMMs like the larger ones
        self.row_chunks = hc_row_chunks(hidden_size, hc_count)
        self.rows_max = HC_ROWS_MAX if self.row_chunks else 0
        if not self.row_chunks:
            _log_no_row_kernel(hidden_size, hc_count)
        # (rows_max, aiter_rows_max] take aiter's op; see `_mix_aiter`.
        rows = envs.ATOM_QWEN4_EXP_AITER_HC_ROWS
        fits = rows and _aiter_gr_fits(hidden_size, hc_count, hc_lowrank)
        self.aiter_rows_max = rows if fits else 0
        if rows:
            _log_aiter_hc(bool(fits), hidden_size, hc_count, hc_lowrank)
        self.aiter_weights = None
        # The MFMA mix's weights (`process_weights_after_loading`), and the
        # most tokens `_mix_fused` routes off the norm + GEMMs (`_bind_route`).
        self._mfma = None
        self.small_rows_max = self.rows_max
        self.hc_norm = Qwen4ExpGroupedRMSNorm(
            self.hc_dim, group_size=hidden_size, eps=eps
        )

        # Parented, because `prefix` is the key `get_layer_quant_config` looks
        # a layer up by and the string every GEMM error message prints. Bare
        # names would make all 97 of these modules the same three layers.
        def name(leaf: str) -> str:
            return f"{prefix}.{leaf}" if prefix else leaf

        self.input_mix_weight_down = ReplicatedLinear(
            self.hc_dim, hc_lowrank, bias=False, prefix=name("input_mix_weight_down")
        )
        self.input_mix_weight_up = ReplicatedLinear(
            hc_lowrank, self.hc_dim, bias=False, prefix=name("input_mix_weight_up")
        )
        self.block_inject_weight = (
            ReplicatedLinear(
                self.hc_dim, hc_count, bias=False, prefix=name("block_inject_weight")
            )
            if has_block_inject
            else None
        )

    def mix(
        self, hyper_input: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """RMSNorm -> low-rank silu/sigmoid gate -> gated mean over streams.

        Only the two low-rank projections are GEMMs; the sigmoid, the
        broadcast multiply and the mean over streams are one fused pass.
        """
        normed = self.hc_norm(hyper_input)
        gate = scaled_silu(
            self.input_mix_weight_down(normed, otype=normed.dtype), self.hc_count
        )
        gate = self.input_mix_weight_up(gate, otype=gate.dtype)
        mixed = mix_gated_mean(normed, gate, self.hc_count)
        return mixed.to(hyper_input.dtype), (hyper_input, normed)

    def combine(
        self,
        block_output: torch.Tensor,
        residuals: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Inject the sub-layer output into every stream with a learned gate."""
        if self.block_inject_weight is None:
            raise RuntimeError("combine was disabled for this hyper-connection")
        hyper_input, normed = residuals
        raw = self.block_inject_weight(normed, otype=normed.dtype)
        return combine_inject(hyper_input, block_output, raw, self.hc_count).to(
            hyper_input.dtype
        )

    def _fused_parameters(self) -> list[nn.Parameter]:
        parts = [self.input_mix_weight_down.weight]
        if self.block_inject_weight is not None:
            parts.append(self.block_inject_weight.weight)
        return parts

    def release_weight_memory(self) -> None:
        # A row a full sync will not rewrite keeps the original storage.
        if not any(p.numel() for p in self._fused_parameters()):
            self.fused_w_cat = None

    def resume_weight_memory(self) -> None:
        if self.fused_w_cat is None:
            self.process_weights_after_loading()
        else:
            # Sleep may have stopped after detaching only some parameters.
            # Reconnect them without moving a live graph's weight.
            self._bind_fused_rows(self.fused_rank)

    def _bind_fused_rows(self, rank: int) -> None:
        self.input_mix_weight_down.weight.data = self.fused_w_cat[:rank]
        if self.block_inject_weight is not None:
            self.block_inject_weight.weight.data = self.fused_w_cat[rank:]

    def process_weights_after_loading(self) -> None:
        """Concatenate `[down | inject]` into one GEMM weight.

        The source parameters become row views of it, so the weight is stored
        once and `mix` / `combine` (the MTP drafter's unfused path) still work.
        """
        parts = [p.data for p in self._fused_parameters()]
        rank = parts[0].shape[0]
        self.fused_w_cat = torch.cat(parts, 0).contiguous()
        self._bind_fused_rows(rank)
        self.fused_rank = rank
        if self.aiter_rows_max and fused.dtype == torch.bfloat16:
            # ~15 MB at hidden 2048: the op reads only these.
            self.aiter_weights = self._aiter_copies()
        self._bind_route()

    def _aiter_copies(self):
        """aiter's op weights: the folded merged `[down | inject]` weight, and
        its MFMA-packed copies with the up weight's."""
        gr = _aiter_gr()
        inject = self.block_inject_weight
        folded = gr.fold_norm_weight(
            gr.merge_gr_two_stage_weight(
                self.input_mix_weight_down.weight,
                None if inject is None else inject.weight,
                self.hc_count,
            ),
            self.hc_norm.weight,
            self.hc_count,
        )
        packed = gr.pack_gr_decode_weights(
            folded, self.input_mix_weight_up.weight, self.hc_count
        )
        return folded, packed

    def _bind_route(self) -> None:
        """The route of a mix by its token count, set once at load:

        - 1 .. `rows_max` (2; 0 without row kernels): `hc_rows`.
        - `rows_max` + 1 .. `aiter_rows_max` (ATOM_QWEN4_EXP_AITER_HC_ROWS) on
          80-CU gfx942 with aiter's packed weights: aiter's gated-residual op
          (`_mix_aiter`), eager or graph, set in `__init__`.
        - `rows_max` + 1 .. `HC_MFMA_ROWS_MAX` (36): `hc_mfma` in CUDA-graph
          forwards, for a hyper-connection built with `_mfma`; eager forwards
          take the norm + GEMMs.
        - Above `small_rows_max`: the norm + GEMMs.

        `_mfma` is built for the target model's hyper-connections of the
        Qwen3.8-Flash-Next geometry (4 x 2560 BF16 streams, rank 320, which
        `hc_mfma` is compiled for) on gfx950 with ATOM_QWEN4_EXP_HC_MFMA on.
        Not for the MTP drafter (`drafter`): its 16-token draft steps at batch
        16 made the decode step 3.5% slower on MI355X with it.
        """
        self._mfma = None
        if (
            not self.drafter
            and self.hc_count == 4
            and self.hidden_size == 2560
            and self.fused_rank == 320
            and self.fused_w_cat.dtype == torch.bfloat16
            and _mfma_target()
        ):
            # hc_mfma takes raw pointers: an f32 copy of the norm weight, made
            # by the first mix that takes the MFMA path (`_mix_fused`), so a
            # server whose forwards never take it (eager, the SGLang / RTP-LLM
            # plugins, whose forward contexts do not set `in_hipgraph`) holds
            # none. The `[down | inject]` and up weights are read from this
            # module at each call, so they are the ones the five-launch path
            # reads.
            self._mfma = _MfmaWeights(
                hc_norm=_MfmaWeights(
                    weight=None, variance_epsilon=self.hc_norm.variance_epsilon
                )
            )
        self.small_rows_max = (
            HC_MFMA_ROWS_MAX if self._mfma is not None else self.rows_max
        )

    # The hook refreshes the f32 norm copy where it is, so a weight cache
    # `load` may run it again (`post_load_refusal`).
    post_load_in_place = True

    # The copy is made in the capture loop (`capture_cudagraph`), under
    # inference mode, so only inference mode may write it in place.
    @torch.inference_mode()
    def after_weight_update(self) -> None:
        """A rollout weight sync, or a weight cache daemon's load (`post_load`,
        from `ModelRunner.weights_changed`), rewrote the parameters in place:
        refresh the f32 norm-weight copy in place too, since the captured MFMA
        mixes hold its pointer. They read the `[down | inject]` and up weights
        from this module, as the five-launch path does."""
        mfma = self._mfma
        if mfma is not None and mfma.hc_norm.weight is not None:
            mfma.hc_norm.weight.copy_(self.hc_norm.weight.data)
        if self.aiter_weights is not None:
            # aiter's copies too, where its captured mixes read them.
            (folded, packed), (new_folded, new_packed) = (
                self.aiter_weights,
                self._aiter_copies(),
            )
            folded.copy_(new_folded)
            for old, new in zip(packed, new_packed):
                old.copy_(new)

    post_load = after_weight_update

    def mix_fused(
        self,
        hyper_input: torch.Tensor,
        pending: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor | None]]:
        """`combine` of the previous sub-layer (deferred as `pending`) + `mix`.

        `pending` is `(block_output, inject_logits)` from the previous
        hyper-connection. Returns the mixed activation and `(streams,
        inject_logits)`; the logits are None when there is no block injection.
        `hyper_input` must be contiguous, as every caller's streams are (the
        `.repeat` of the embeddings and the mixes' own dense outputs).
        """
        mixed, _, residuals = self._mix_fused(hyper_input, pending, None)
        return mixed, residuals

    def mix_fused_quant(
        self,
        hyper_input: torch.Tensor,
        pending: tuple[torch.Tensor, torch.Tensor] | None,
        quant_dtype: torch.dtype,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor] | None,
        tuple[torch.Tensor, torch.Tensor | None],
    ]:
        """`mix_fused` that also returns `(fp8, scale)`, the per-token quant of
        the mixed activation, for a per_Token FP8 consumer. None outside
        (`rows_max`, HC_QUANT_ROWS_MAX] and for the MFMA mixes (up to
        `HC_MFMA_ROWS_MAX` tokens in CUDA-graph forwards), where that consumer
        quantizes for itself."""
        if hyper_input.shape[0] > HC_QUANT_ROWS_MAX:
            quant_dtype = None
        return self._mix_fused(hyper_input, pending, quant_dtype)

    def mix_fused_rows(
        self,
        hyper_input: torch.Tensor,
        pending: tuple[torch.Tensor, torch.Tensor] | None,
        rows: slice,
        *,
        mixed_out: torch.Tensor,
        h_out: torch.Tensor,
        raw_out: torch.Tensor | None,
    ) -> None:
        """`mix_fused` of `hyper_input[rows]` only (every op is per row), with
        `pending = (block_output[rows], inject_logits)`. Writes the mixed rows to
        `mixed_out` and that range of the streams and of the logits to `h_out`
        and `raw_out` (full-size); without `pending` the streams are
        `hyper_input` and `h_out` is not written."""
        if pending is not None:
            pending = (pending[0], pending[1][rows])
            h_out = h_out[rows]
        else:
            h_out = None
        mixed, _, (h, raw) = self._mix_fused(
            hyper_input[rows], pending, None, h_out=h_out, mixed_out=mixed_out
        )
        if mixed.data_ptr() != mixed_out.data_ptr():
            mixed_out.copy_(mixed)
        if h_out is not None and h.data_ptr() != h_out.data_ptr():
            h_out.copy_(h)
        if raw_out is not None:
            raw_out[rows].copy_(raw)

    def _mix_fused(self, hyper_input, pending, quant_dtype, h_out=None, mixed_out=None):
        block_out, raw_prev = pending if pending is not None else (None, None)
        if (
            self.aiter_weights is not None
            and self.rows_max < hyper_input.shape[0] <= self.aiter_rows_max
            and h_out is None
            and mixed_out is None
        ):
            return self._mix_aiter(hyper_input, block_out, raw_prev)
        has_inject = self.block_inject_weight is not None
        w_up = self.input_mix_weight_up.weight
        eps = self.hc_norm.variance_epsilon
        rows = hyper_input.shape[0]
        # One check for the GEMM sizes; `small_rows_max` is `rows_max` for a
        # hyper-connection without `_mfma` (`_bind_route`).
        if rows <= self.small_rows_max:
            if rows <= self.rows_max:
                h, mixed, raw = hc_rows(
                    hyper_input,
                    self.hc_norm.weight,
                    self.fused_w_cat,
                    w_up,
                    eps,
                    self.hc_count,
                    has_inject,
                    self.row_chunks,
                    block_out,
                    raw_prev,
                )
                return mixed, None, (h, raw)
            # Only in the cudagraph capture loop (`in_hipgraph`, its warmup
            # forward included): the MFMA mix was measured end to end in graph
            # forwards, with eager steps (small prefill extends) on the five
            # launches. `hc_mfma` calls each launcher through a compiled FlyDSL
            # handle, so a call costs ~0.04 ms of host time; the first call of
            # each token count compiles its kernels or loads them from
            # FlyDSL's disk cache.
            if (
                get_forward_context().in_hipgraph
                and mixed_out is None  # not `mix_fused_rows`, which passes it
                and w_up.is_contiguous()
                and (
                    pending is None
                    or (block_out.is_contiguous() and raw_prev.is_contiguous())
                )
            ):
                return self._mix_mfma(hyper_input, pending)
        h, normed = hc_combine_norm(
            hyper_input,
            self.hc_norm.weight,
            eps,
            self.hc_count,
            block_out,
            raw_prev,
            h_out=h_out,
        )
        rank = self.fused_rank
        d = tgemm.mm(normed, self.fused_w_cat, otype=normed.dtype)
        gate = scaled_silu(d[:, :rank], self.hc_count)
        up = tgemm.mm(gate, w_up, otype=gate.dtype)
        quantized = None
        if quant_dtype is None:
            mixed = hc_gated_mean(normed, up, self.hc_count, out=mixed_out)
        else:
            mixed, mixed_q, mixed_scale = hc_gated_mean_quant(
                normed, up, self.hc_count, quant_dtype
            )
            quantized = (mixed_q, mixed_scale)
        raw = d[:, rank : rank + self.hc_count] if has_inject else None
        return mixed, quantized, (h, raw)

    def _mix_aiter(self, hyper_input, block_out, raw_prev):
        """`_mix_fused` as aiter's gated-residual op: the pending combine, norm,
        both low-rank GEMMs and the gated mean in two or three launches. The
        consumer quantizes the mixed activation itself."""
        gr = _aiter_gr()
        folded, packed = self.aiter_weights
        inject = self.block_inject_weight
        args = (
            self.hc_norm.weight,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
            None if inject is None else inject.weight,
            self.hc_count,
            self.hc_norm.variance_epsilon,
        )
        kwargs = {"w_down_merged": folded, "fold_w": True, "packed_weights": packed}
        if block_out is None:
            h, mixed, raw = gr.flydsl_gr_two_stage_mix(hyper_input, *args, **kwargs)
        else:
            h, mixed, raw = gr.flydsl_gr_two_stage_combine_and_mix(
                hyper_input, block_out.contiguous(), raw_prev, *args, **kwargs
            )
        return mixed, None, (h, raw)

    def _mix_mfma(self, hyper_input, pending):
        from atom.model_ops.qwen4_exp.ops import hc_mfma

        norm32 = self._mfma.hc_norm
        if norm32.weight is None:  # the capture loop's first warmup mix
            norm32.weight = self.hc_norm.weight.data.float().contiguous()
        weights = _MfmaWeights(
            hc_norm=norm32,
            block_inject_weight=self.block_inject_weight,
            fused_w_cat=self.fused_w_cat,
            input_mix_weight_up=self.input_mix_weight_up,
        )
        # No fused FP8 quant: the consumer GEMM quantizes the BF16 mix.
        mixed, (h, raw) = hc_mfma.mix_fused(weights, hyper_input, pending)
        return mixed, None, (h, raw)

    def apply_pending(
        self, hyper_input: torch.Tensor, pending: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        """Materialize a deferred combine without mixing."""
        block_out, raw = pending
        return combine_inject(hyper_input, block_out, raw, self.hc_count)
