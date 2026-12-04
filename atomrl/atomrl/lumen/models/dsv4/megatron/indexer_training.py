# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DSV4 C4-layer attention modes and the indexer KL loss.

``config.dsv4_csa_mode`` picks how the C4 layers attend to the compressed rows:

* ``dense``: every visible compressed row, the indexer is not called and is frozen;
* ``warmup``: attention as in ``dense``; the main model is frozen and the indexer is
  trained on the KL over every visible compressed row;
* ``sparse``: the indexer's top-k rows; with ``dsa_indexer_loss_coeff > 0`` the indexer
  is trained on the KL over the selected rows, its inputs detached (DeepSeek-V3.2).

The KL target is the attention's own distribution: per head
``exp(scale * q_h . k_j - LSE_h)`` with the LSE the sparse attention kernel returns
(window, compressed rows and sink in the denominator), summed over heads and normalized
over the compressed rows. Compressed rows are given as ``rows`` ``[b, s, R]``: local row
ids, ``-1`` where a slot holds none.
"""

from __future__ import annotations

import torch

__all__ = [
    "DSV4_INDEXER_COVERAGE_MIN_POSITION",
    "DSV4GradCoverageCheck",
    "DSV4IndexerLossLogger",
    "attach_indexer_loss",
    "dsv4_indexer_loss",
    "freeze_for_dsv4_csa_mode",
    "indexer_kl",
    "indexer_kl_target",
    "indexer_scores",
    "indexer_topk_coverage",
    "install_dsv4_indexer_loss_logging",
    "set_dsv4_indexer_loss_scale",
]

# Coverage is logged from here on: before it, a 4K token sees at most 512 compressed rows.
DSV4_INDEXER_COVERAGE_MIN_POSITION = 2048
# Elements of the largest [tokens, heads, rows] FP32 block computed at once.
_CHUNK_ELEMENTS = 1 << 25
_NO_ROW_SCORE = -1e30


def _chunk(per_token: int) -> int:
    return max(1, _CHUNK_ELEMENTS // max(1, per_token))


class _IndexerScores(torch.autograd.Function):
    """``sum_h w[t,h] * relu(q[t,h] . k[j])`` over ``[ks, ke)``, ``-inf`` elsewhere.

    Computed by token chunks in both passes so the ``[tokens, heads, rows]`` product is
    never stored.
    """

    @staticmethod
    def forward(ctx, q, k, weights, cu_ks, cu_ke):
        s, b, h, _ = q.shape
        p = k.shape[0]
        out = torch.empty((b, s, p), device=q.device, dtype=torch.float32)
        step = _chunk(h * p)
        for bi in range(b):
            kb = k[:, bi].float()
            for t0 in range(0, s, step):
                t1 = min(s, t0 + step)
                dot = torch.einsum("chd,pd->chp", q[t0:t1, bi].float(), kb)
                out[bi, t0:t1] = (
                    dot.relu_() * weights[t0:t1, bi].float().unsqueeze(-1)
                ).sum(1)
        cols = torch.arange(p, device=q.device)
        valid = (cols >= cu_ks[:, None]) & (cols < cu_ke[:, None])
        out.masked_fill_(~valid, float("-inf"))
        ctx.save_for_backward(q, k, weights, valid)
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, weights, valid = ctx.saved_tensors
        s, b, h, d = q.shape
        p = k.shape[0]
        grad = grad.masked_fill(~valid, 0.0)
        dq = torch.zeros(q.shape, device=q.device, dtype=torch.float32)
        dk = torch.zeros((p, b, d), device=k.device, dtype=torch.float32)
        dw = torch.zeros(weights.shape, device=weights.device, dtype=torch.float32)
        step = _chunk(h * p)
        for bi in range(b):
            kb = k[:, bi].float()
            for t0 in range(0, s, step):
                t1 = min(s, t0 + step)
                qc = q[t0:t1, bi].float()
                g = grad[bi, t0:t1]
                dot = torch.einsum("chd,pd->chp", qc, kb)
                dw[t0:t1, bi] = torch.einsum("chp,cp->ch", dot.relu(), g)
                d_dot = (
                    (dot > 0)
                    * g.unsqueeze(1)
                    * weights[t0:t1, bi].float().unsqueeze(-1)
                )
                dq[t0:t1, bi] = torch.einsum("chp,pd->chd", d_dot, kb)
                dk[:, bi] += torch.einsum("chp,chd->pd", d_dot, qc)
        return dq.to(q.dtype), dk.to(k.dtype), dw.to(weights.dtype), None, None


def indexer_scores(q, k, weights, cu_ks, cu_ke) -> torch.Tensor:
    """Differentiable indexer scores ``[b, s, P]`` FP32 from ``q [s,b,H,D]``, ``k [P,b,D]``,
    ``weights [s,b,H]``; ``[cu_ks, cu_ke)`` bound each token's rows."""
    return _IndexerScores.apply(q, k, weights, cu_ks, cu_ke)


@torch.no_grad()
def indexer_kl_target(q, kv_compress, lse, rows, scale):
    """The attention's distribution over ``rows``, summed over heads and normalized.

    ``q [b,s,H,D]`` is the attention query, ``kv_compress [b,P,D]`` the compressed rows,
    ``lse [b,s,H]`` the kernel's LSE. Returns ``(target [b,s,R], has_rows [b,s])``.
    """
    b, s, h, d = q.shape
    p = kv_compress.shape[1]
    r = rows.shape[-1]
    valid = rows >= 0
    safe = rows.clamp(min=0).long()
    gather_kv = r * d < h * p
    step = _chunk(h * r + r * d if gather_kv else h * (p + r))
    target = torch.zeros((b, s, r), device=q.device, dtype=torch.float32)
    for bi in range(b):
        kvb = kv_compress[bi].float()
        for t0 in range(0, s, step):
            t1 = min(s, t0 + step)
            qc = q[bi, t0:t1].float()
            idx = safe[bi, t0:t1]
            if gather_kv:
                logits = torch.einsum("chd,crd->chr", qc, kvb[idx])
            else:
                logits = torch.einsum("chd,pd->chp", qc, kvb).gather(
                    2, idx.unsqueeze(1).expand(-1, h, -1)
                )
            target[bi, t0:t1] = torch.exp(
                logits * scale - lse[bi, t0:t1].float().unsqueeze(-1)
            ).sum(1)
    target.masked_fill_(~valid, 0.0)
    total = target.sum(-1, keepdim=True)
    has_rows = total.squeeze(-1) > 0
    return target / torch.where(total > 0, total, torch.ones_like(total)), has_rows


def _scores_on_rows(index_scores, rows):
    valid = rows >= 0
    picked = index_scores.gather(-1, rows.clamp(min=0).long())
    return torch.where(valid, picked, torch.full_like(picked, _NO_ROW_SCORE))


def indexer_kl(index_scores, target, rows, has_rows) -> torch.Tensor:
    """Mean over tokens with rows of KL(target || softmax of the indexer scores on ``rows``)."""
    logp = torch.log_softmax(_scores_on_rows(index_scores, rows), dim=-1)
    kl = (torch.xlogy(target, target) - target * logp).sum(-1)
    kl = torch.where(has_rows, kl, torch.zeros_like(kl))
    return kl.sum() / has_rows.sum().clamp(min=1)


@torch.no_grad()
def indexer_topk_coverage(index_scores, target, rows, tokens, topk):
    """Mean target mass on the indexer's top-``topk`` rows over ``tokens [b,s]``; None if empty."""
    if not bool(tokens.any()):
        return None
    scores = _scores_on_rows(index_scores.detach(), rows)
    top = scores.topk(min(topk, scores.shape[-1]), dim=-1).indices
    mass = target.gather(-1, top).sum(-1)
    return mass[tokens].mean()


def dsv4_indexer_loss(
    *,
    q,
    kv_compress,
    lse,
    scale,
    index_scores,
    compress_topk_idxs,
    offset,
    q_positions,
    coverage_topk=None,
):
    """KL of one C4 layer and, with ``coverage_topk``, the indexer's top-k coverage.

    ``compress_topk_idxs [b,s,R]`` are the attention's compressed-row indices (offset by
    ``offset`` into the concatenated KV, ``-1`` for none).
    """
    rows = torch.where(compress_topk_idxs >= 0, compress_topk_idxs - offset, -1)
    target, has_rows = indexer_kl_target(q, kv_compress, lse, rows, scale)
    kl = indexer_kl(index_scores, target, rows, has_rows)
    coverage = None
    if coverage_topk:
        tokens = has_rows & (
            q_positions >= DSV4_INDEXER_COVERAGE_MIN_POSITION
        ).unsqueeze(0)
        coverage = indexer_topk_coverage(
            index_scores, target, rows, tokens, coverage_topk
        )
    return kl, coverage


class DSV4IndexerLossLogger:
    """Per-layer indexer KL and top-k coverage, summed over micro batches until logged.

    Replaces Megatron's ``DSAIndexerLossLoggingHelper.track_indexer_metrics``, which
    averages over every layer, also those without an indexer.
    """

    num_layers: int = 0
    values: torch.Tensor | None = (
        None  # [layers, 4]: KL sum, KL count, coverage sum, coverage count
    )

    @classmethod
    def _values(cls, device) -> torch.Tensor:
        if cls.values is None:
            cls.values = torch.zeros(
                (cls.num_layers, 4), device=device, dtype=torch.float32
            )
        return cls.values

    @classmethod
    def save(
        cls, layer_id: int, kl: torch.Tensor, coverage: torch.Tensor | None
    ) -> None:
        row = cls._values(kl.device)[layer_id]
        row[0] += kl.detach().float()
        row[1] += 1
        if coverage is not None:
            row[2] += coverage.float()
            row[3] += 1

    @staticmethod
    def track(
        loss_scale,
        iteration,
        writer,
        wandb_writer=None,
        total_loss_dict=None,
        per_layer_logging=False,
    ):
        """Reduce over pipeline and data parallel ranks, log, and reset."""
        from megatron.core import parallel_state

        values = DSV4IndexerLossLogger._values(
            torch.device("cuda", torch.cuda.current_device())
        )
        torch.distributed.all_reduce(
            values, group=parallel_state.get_pipeline_model_parallel_group()
        )
        torch.distributed.all_reduce(
            values,
            group=parallel_state.get_data_parallel_group(with_context_parallel=False),
        )
        metrics = DSV4IndexerLossLogger.metrics(values)
        values.zero_()
        if not metrics:
            return
        if total_loss_dict is not None:
            for name in ("indexer kl", "indexer top-k coverage"):
                if name in metrics:
                    value = torch.tensor(metrics[name], device=values.device)
                    total_loss_dict[name] = total_loss_dict.get(name, 0) + value
        for name, value in metrics.items():
            if writer is not None:
                writer.add_scalar(name, value, iteration)
        if wandb_writer is not None:
            wandb_writer.log(metrics, iteration)

    @staticmethod
    def metrics(values: torch.Tensor) -> dict[str, float]:
        out = {}
        layers = (values[:, 1] > 0).nonzero().flatten().tolist()
        if not layers:
            return out
        kl = values[:, 0] / values[:, 1].clamp(min=1)
        out["indexer kl"] = kl[layers].mean().item()
        for i in layers:
            out[f"indexer kl/layer {i}"] = kl[i].item()
        cov_layers = (values[:, 3] > 0).nonzero().flatten().tolist()
        if cov_layers:
            cov = values[:, 2] / values[:, 3].clamp(min=1)
            out["indexer top-k coverage"] = cov[cov_layers].mean().item()
            for i in cov_layers:
                out[f"indexer top-k coverage/layer {i}"] = cov[i].item()
        return out


def install_dsv4_indexer_loss_logging(num_layers: int) -> None:
    """Route Megatron's indexer-loss logging (on with ``dsa_indexer_loss_coeff > 0``) here."""
    from megatron.core.transformer.experimental_attention_variant import dsa

    DSV4IndexerLossLogger.num_layers = num_layers
    dsa.DSAIndexerLossLoggingHelper.track_indexer_metrics = staticmethod(
        DSV4IndexerLossLogger.track
    )


def set_dsv4_indexer_loss_scale(config) -> None:
    """Backward scale of the indexer loss, as Megatron's schedules set the MTP loss's."""
    from megatron.core.num_microbatches_calculator import get_num_microbatches
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        DSAIndexerLossAutoScaler,
    )

    one = torch.ones(1, device=torch.cuda.current_device())
    scale = config.grad_scale_func(one) if config.grad_scale_func is not None else one
    if not config.calculate_per_token_loss:
        scale = scale / get_num_microbatches()
    DSAIndexerLossAutoScaler.set_loss_scale(scale)


def attach_indexer_loss(output, kl, coeff: float, layer_id: int, coverage=None):
    """Log the layer's KL and make ``coeff * kl`` part of the backward of ``output``."""
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        DSAIndexerLossAutoScaler,
    )

    DSV4IndexerLossLogger.save(layer_id, kl, coverage)
    return DSAIndexerLossAutoScaler.apply(output, kl * coeff)


def _is_indexer_param(name: str) -> bool:
    return ".indexer." in f".{name}"


def _chunks(model):
    return list(model) if isinstance(model, (list, tuple)) else [model]


def freeze_for_dsv4_csa_mode(model) -> list[str]:
    """Freeze what ``config.dsv4_csa_mode`` does not train; returns the frozen names.

    Call before the optimizer is built (frozen parameters stay out of it). ``dense``
    freezes the indexers; ``warmup`` everything but the indexers, and makes the embedding
    output require grad so the recomputed layers still run their backward.
    """
    frozen = []
    for chunk in _chunks(model):
        mode = getattr(chunk.config, "dsv4_csa_mode", "sparse")
        if mode == "sparse":
            continue
        for name, param in chunk.named_parameters():
            if _is_indexer_param(name) == (mode == "dense") and param.requires_grad:
                param.requires_grad_(False)
                frozen.append(name)
        if mode == "warmup" and getattr(chunk, "embedding", None) is not None:
            chunk.embedding.register_forward_hook(_require_grad_hook)
    return frozen


def _require_grad_hook(_module, _inputs, output):
    if isinstance(output, torch.Tensor) and not output.requires_grad:
        return output.requires_grad_()
    return output


class DSV4GradCoverageCheck:
    """Checks after the first backward which trainable parameters received a gradient.

    The indexers get one only with ``dsa_indexer_loss_coeff > 0``; every other trainable
    parameter must get one, except the routed experts: an expert gets a gradient only from the
    tokens routed to it, and a trained router (a run resumed from a checkpoint) can route none to
    one expert of one EP rank for a whole step, which is not a defect. The check is for parameters
    that cannot receive a gradient at all (a zero-initialised factor, a detached branch).
    Frozen parameters are not trainable and are not checked.
    """

    def __init__(self, model):
        self.flags: dict[str, torch.Tensor] = {}
        self.expect_indexer_grad = {}
        self.handles = []
        for chunk_id, chunk in enumerate(_chunks(model)):
            coeff = float(getattr(chunk.config, "dsa_indexer_loss_coeff", None) or 0.0)
            for name, param in chunk.named_parameters():
                if not param.requires_grad or ".mlp.experts." in name:
                    continue
                key = f"{chunk_id}.{name}"
                self.expect_indexer_grad[key] = (
                    coeff > 0 if _is_indexer_param(name) else None
                )
                self.handles.append(param.register_hook(self._hook(key)))

    def _hook(self, key):
        def hook(grad):
            flag = (grad != 0).any()
            self.flags[key] = flag if key not in self.flags else self.flags[key] | flag
            return grad

        return hook

    def check(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []
        missing, unexpected = [], []
        for key, indexer_expect in self.expect_indexer_grad.items():
            got = bool(self.flags[key]) if key in self.flags else False
            expect = True if indexer_expect is None else indexer_expect
            if got and not expect:
                unexpected.append(key)
            elif expect and not got:
                missing.append(key)
        self.flags = {}
        if missing or unexpected:
            raise RuntimeError(
                "DSV4 gradient coverage after the first backward: "
                f"{len(missing)} trainable parameters without a gradient {missing[:8]}, "
                f"{len(unexpected)} indexer parameters with one {unexpected[:8]}"
            )
