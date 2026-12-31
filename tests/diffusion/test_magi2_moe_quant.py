# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Which pipelines take ``DiffusionConfig.moe_quant``."""

import pytest

from atom.diffusion.config import DiffusionConfig

MAGI2 = "atom.diffusion.models.magi2.pipeline.Magi2Pipeline"
OTHER = "atom.diffusion.pipeline.ComposedPipeline"


def config(pipeline_class, moe_quant):
    return DiffusionConfig(
        model_path="unused",
        pipeline_class=pipeline_class,
        num_inference_steps=1,
        moe_quant=moe_quant,
    )


def test_magi2_takes_mxfp8():
    assert config(MAGI2, "mxfp8").moe_quant == "mxfp8"


@pytest.mark.parametrize("pipeline_class,quant", [(MAGI2, "fp4"), (OTHER, "mxfp8")])
def test_an_unsupported_precision_is_refused(pipeline_class, quant):
    with pytest.raises(ValueError, match="moe_quant"):
        config(pipeline_class, quant)
