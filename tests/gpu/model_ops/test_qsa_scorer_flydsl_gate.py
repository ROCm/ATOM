# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Production ATOM scorer dispatch, real GPU kernels and an independent oracle."""

import pytest
import torch
from aiter.ops import qsa as aiter_qsa

from atom.model_ops.qwen4_exp.ops import qsa as atom_qsa
from atom.model_ops.qwen4_exp.ops.qsa import qsa_paged_mqa_logits


class _LaunchRecorder:
    """Observe a real launch object's identity, not an ambiguous kernel name."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.calls = 0

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def run(*args, **kwargs):
            self.calls += 1
            return launch(*args, **kwargs)

        return run


class _CallRecorder:
    """Observe real Python launch-helper calls without relying on profiler records."""

    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.fn(*args, **kwargs)


def _unexpected_aiter_path(*args, **kwargs):
    raise AssertionError("ATOM dispatched to AITER's dispatcher/native scorer")


@pytest.mark.arch("gfx942", "gfx950")
@pytest.mark.parametrize("use_binding", [False, True], ids=["standalone", "bound"])
@pytest.mark.parametrize(
    "heads,head_dim,compress_ratio,page_size,strided_table,expected_flydsl",
    [
        (4, 128, 4, 16, False, True),
        (8, 128, 4, 16, False, False),
        (4, 64, 4, 16, False, False),
        (4, 128, 2, 16, False, False),
        (4, 128, 4, 32, False, False),
        (4, 128, 4, 16, True, False),
    ],
    ids=["supported", "heads-8", "dim-64", "ratio-2", "page-32", "strided-table"],
)
def test_production_scorer_dispatch_matches_native_and_cpu_oracle(
    heads,
    head_dim,
    compress_ratio,
    page_size,
    strided_table,
    expected_flydsl,
    use_binding,
    record_property,
    monkeypatch,
):
    num_tokens, num_pages, num_columns = 257, 16, 53
    generator = torch.Generator(device="cuda").manual_seed(4278)
    query = (
        torch.randn(num_tokens, heads, head_dim, device="cuda", generator=generator)
        * 0.1
    ).bfloat16()
    cache = (
        torch.randn(
            num_pages, page_size, 1, head_dim, device="cuda", generator=generator
        )
        * 0.1
    ).bfloat16()
    table = torch.tensor([[9, 1, 7, 2, 5, 0, 3, 8]], device="cuda", dtype=torch.int32)
    if strided_table:
        storage = torch.full((1, 16), -1, device="cuda", dtype=torch.int32)
        storage[:, ::2] = table
        table = storage[:, ::2]
    positions = torch.arange(num_tokens, device="cuda", dtype=torch.int32)
    requests = torch.zeros(num_tokens, device="cuda", dtype=torch.int32)
    contexts = torch.tensor([num_tokens], device="cuda", dtype=torch.int32)
    starts = torch.full((num_tokens,), -17, device="cuda", dtype=torch.int32)

    if use_binding or not expected_flydsl:
        monkeypatch.setattr(aiter_qsa, "qsa_paged_mqa_logits", _unexpected_aiter_path)
    monkeypatch.setattr(
        aiter_qsa, "_triton_qsa_paged_mqa_logits", _unexpected_aiter_path
    )
    scorer = None
    if use_binding:
        scorer = aiter_qsa.bind_qsa_paged_mqa_logits_flydsl(
            query[::2], cache, compress_ratio
        )
        assert not scorer.supports(query[::2], table)
        assert scorer.supports(query, table) is expected_flydsl
    # Neither ordinary dispatch nor a reused binding constructs another object.
    monkeypatch.setattr(
        aiter_qsa, "bind_qsa_paged_mqa_logits_flydsl", _unexpected_aiter_path
    )

    def score(allow_flydsl):
        return qsa_paged_mqa_logits(
            query,
            cache,
            table,
            requests,
            positions,
            contexts,
            compress_ratio=compress_ratio,
            score_divisor=7.0,
            max_columns=num_columns,
            row_starts=starts,
            allow_flydsl=allow_flydsl,
            flydsl_scorer=scorer,
        )

    native, native_visible = score(False)
    score(True)  # Compile before recording the actual execution path.
    torch.cuda.synchronize()
    if use_binding:
        # A reused layer binding must not probe static geometry again.
        monkeypatch.setattr(
            aiter_qsa, "_flydsl_geometry_problem", _unexpected_aiter_path
        )
    native_mfma = _LaunchRecorder(atom_qsa._scorer_mfma)
    native_scalar = _LaunchRecorder(atom_qsa._qsa_paged_mqa_logits_kernel)
    flydsl_bound = _CallRecorder(aiter_qsa._flydsl_launch)
    flydsl_standalone = _CallRecorder(aiter_qsa.qsa_paged_mqa_logits_flydsl)
    monkeypatch.setattr(atom_qsa, "_scorer_mfma", native_mfma)
    monkeypatch.setattr(atom_qsa, "_qsa_paged_mqa_logits_kernel", native_scalar)
    monkeypatch.setattr(aiter_qsa, "_flydsl_launch", flydsl_bound)
    monkeypatch.setattr(aiter_qsa, "qsa_paged_mqa_logits_flydsl", flydsl_standalone)
    starts.fill_(-17)
    actual, visible = score(True)
    torch.cuda.synchronize()
    assert flydsl_bound.calls == int(expected_flydsl and use_binding)
    assert flydsl_standalone.calls == int(expected_flydsl and not use_binding)
    assert native_mfma.calls + native_scalar.calls == int(not expected_flydsl)
    record_property("flydsl_launches", flydsl_bound.calls + flydsl_standalone.calls)
    record_property("atom_native_launches", native_mfma.calls + native_scalar.calls)
    assert actual.shape == (num_tokens, num_columns)
    assert actual.dtype == torch.float32
    assert visible.shape == (num_tokens,) and visible.dtype == torch.int32
    torch.testing.assert_close(visible, native_visible, rtol=0, atol=0)
    expected_visible = torch.minimum(
        (positions + 1) // compress_ratio, contexts[0] // compress_ratio
    )
    torch.testing.assert_close(visible, expected_visible, rtol=0, atol=0)
    torch.testing.assert_close(starts, torch.zeros_like(starts), rtol=0, atol=0)

    # Gather the actual physical pages on CPU; no backend scorer supplies this oracle.
    columns = torch.arange(num_columns)
    keys = cache.cpu()[
        table.cpu()[0, columns // page_size].long(), columns % page_size, 0
    ].float()
    expected = (
        torch.einsum("rhd,kd->rhk", query.cpu().float(), keys).relu().sum(1) / 7.0
    )
    mask = columns[None, :] < expected_visible.cpu()[:, None]
    torch.testing.assert_close(
        actual.cpu()[mask], native.cpu()[mask], rtol=2e-5, atol=1e-5
    )
    torch.testing.assert_close(actual.cpu()[mask], expected[mask], rtol=2e-5, atol=1e-5)

    if use_binding and expected_flydsl:
        # A different head geometry cannot reuse the binding. The public
        # operator must execute its own native scorer.
        changed_query = query.repeat(1, 2, 1)
        assert not scorer.supports(changed_query, table)
        changed, changed_visible = qsa_paged_mqa_logits(
            changed_query,
            cache,
            table,
            requests,
            positions,
            contexts,
            compress_ratio=compress_ratio,
            score_divisor=7.0,
            max_columns=num_columns,
            row_starts=starts,
            allow_flydsl=True,
            flydsl_scorer=scorer,
        )
        assert native_mfma.calls == 1
        torch.testing.assert_close(changed_visible, visible, rtol=0, atol=0)
        torch.testing.assert_close(
            changed.cpu()[mask], 2 * expected[mask], rtol=2e-5, atol=1e-5
        )
        rebound_cache = cache.clone()
        rebound, rebound_visible = qsa_paged_mqa_logits(
            query,
            rebound_cache,
            table,
            requests,
            positions,
            contexts,
            compress_ratio=compress_ratio,
            score_divisor=7.0,
            max_columns=num_columns,
            row_starts=starts,
            allow_flydsl=True,
            flydsl_scorer=scorer,
        )
        assert native_mfma.calls == 2
        torch.testing.assert_close(rebound_visible, visible, rtol=0, atol=0)
        torch.testing.assert_close(
            rebound.cpu()[mask], expected[mask], rtol=2e-5, atol=1e-5
        )
