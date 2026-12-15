# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The build gate (``StepKernels``: no kernel addressing scratch) on the K2
builds a TP8 Kimi-K3 server makes with the MLA folds on (``ATOM_MONO_MLA_POST``
and ``ATOM_MONO_MLA_PREP``, the default).

K2 sits at its 256-VGPR limit with 100+ SGPRs spilled to VGPR lanes, and the
fold builds add to it. A fold build that spills VGPRs is refused by the gate,
which sends its whole step down the original path: the folds would then cost
that step its mono path.

Compile-only: every K2 key of a step (the model's 93 layers, folds on the 24
MLA layers) through ``StepKernels``, as the server builds it. The step must be
served, every build past the gate. Slow (a minute or more a step), so opt-in:
``ATOM_MONO_FOLD_SCRATCH_WIDTHS=8,16`` (the server's 1- and 2-request steps at
DSpark 7; any of 1 .. 16 rows), with a GPU or ``ARCH=gfx950``.
"""

import os

import pytest

WIDTHS = [
    int(w) for w in os.environ.get("ATOM_MONO_FOLD_SCRATCH_WIDTHS", "").split(",") if w
]
LAYERS = 93
MLA = [*range(3, LAYERS - 1, 4), LAYERS - 1]


def test_folds_stop_at_16_rows():
    """Wider steps (18, 24, ... rows at query length 6) build no fold: their
    K2s are the default builds, so the folds cannot cost them anything."""
    post = pytest.importorskip("atom.models.kimi_k3.mono.kernels.stages.mla_post_plan")
    prep = pytest.importorskip("atom.models.kimi_k3.mono.kernels.stages.mla_prep")
    assert post.MAX_ROWS == prep.MAX_ROWS == 16


def server_k2_keys(rows: int, w8: bool) -> dict:
    """``K3Plan.k2_keys`` at ``rows`` with every MLA layer's post
    and prep (the build-key fields that shape the code; the model's eps values
    only change constants), o_proj / the shared experts bf16 or FP8 (``w8``)."""
    from atom.models.kimi_k3.mono.config import layer_block
    from atom.models.kimi_k3.mono.kernels import layer as k2
    from atom.models.kimi_k3.mono.kernels.stages import mla_prep as k2pr

    keys = {}
    for layer in range(1, LAYERS):
        blocks, write_idx = layer_block(layer)
        kw = {"mla_post": layer in MLA and rows <= 16}
        prep_blocks = layer_block(layer + 1)[0]
        if layer + 1 in MLA and rows <= 16 and k2pr.red_fits(rows, prep_blocks + 1):
            kw.update(mla_prep=True, prep_nblocks=prep_blocks)
        nblocks = blocks + (write_idx >= 0)
        keys[layer] = k2.K2Build(tokens=rows, nblocks=nblocks, w8=w8, **kw)
    return keys


@pytest.mark.skipif(not WIDTHS, reason="opt-in: ATOM_MONO_FOLD_SCRATCH_WIDTHS")
@pytest.mark.parametrize("w8", [False, True])
@pytest.mark.parametrize("rows", WIDTHS)
def test_the_servers_fold_builds_pass_the_scratch_guard(rows, w8, caplog):
    pytest.importorskip("flydsl", reason="K2 builds need FlyDSL")
    pytest.importorskip("aiter", reason="the K3 mono runner imports aiter.dist")
    if not os.environ.get("ARCH"):
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("compile-only needs a GPU or ARCH (e.g. gfx950)")
    from atom.mono.runtime import code_objects, kernels
    from atom.mono.runtime.step_kernels import StepKernels

    keys = server_k2_keys(rows, w8)
    steps = StepKernels(
        lambda step: keys.values(), None, "Kimi-K3 mono", code_objects.COMPILED_CODE
    )
    caplog.set_level("INFO", logger="atom")
    assert steps.prepare((rows, 1)), caplog.text
    folds = sorted(layer for layer, key in keys.items() if key.mla_post or key.mla_prep)
    print(f"\n{rows} rows, w8={w8}: folds on K2 of layers {folds}")
    # every key the step named, as the gate read it (``kernels.launcher``
    # holds the launcher it compiled)
    for key in sorted(set(keys.values()), key=str):
        launcher = kernels.launcher(key)
        assert code_objects.gate_refusal(key) is None, key
        print(
            f"  {code_objects.kernel_names(launcher)[0]}: scratch "
            f"{code_objects.used_scratch_bytes(launcher)} B"
        )
