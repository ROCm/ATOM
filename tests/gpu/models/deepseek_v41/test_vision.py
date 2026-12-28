# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The vision tower against the pinned released reference, on the device. The
host-side preprocessing and span arithmetic are in
tests/models/deepseek_v41/test_vision.py, which also holds `configs`."""

import os
import sys

import torch
from PIL import Image

from atom.models.deepseek_v41.image_processing import (
    image_token_types,
    preprocess_image,
)
from atom.models.deepseek_v41.weights import (
    CheckpointReader,
    build_weight_manifest,
    checkpoint_schema,
)
from tests.models.deepseek_v41.test_vision import configs


def test_real_vision_checkpoint_matches_reference(reference, single_rank):
    # `single_rank` because the tower's layers are ATOM's now, and those read
    # the process group at construction where `nn.Linear` read nothing.
    # The tower's layers are ATOM's, which reach AITER and need a GPU at
    # import, so the imports live here.
    from atom.models.deepseek_v41.multimodal import DeepseekV41MultimodalModel
    from atom.models.deepseek_v41.vision import Aligner, ViT

    config, vision_config, args = configs()
    official = sys.modules[reference.__package__ + ".vision"]
    # Only the 1.1 GB vision scope: no text model or Engram allocation.
    with torch.device("cuda"):
        target = torch.nn.Module()
        target.vision = ViT(vision_config)
        target.aligner = Aligner(vision_config, config.hidden_size)
        for name in ("image_start", "image_end", "image_newline"):
            target.register_parameter(
                name,
                torch.nn.Parameter(
                    torch.empty(config.hidden_size, dtype=torch.bfloat16)
                ),
            )
        expected_vision = official.ViT(args).to(torch.bfloat16)
        expected_aligner = official.Aligner(args).to(torch.bfloat16)
    # Copied here rather than through `load_model`, which would want the whole
    # checkpoint and a model to put it in. The vision scope is unquantized,
    # untiled BF16 whose schema names are the module names, so reading the
    # slice and copying it is the entire operation; the set comparison is what
    # keeps that from silently covering less than the stub declares.
    schema = checkpoint_schema(config)
    manifest = build_weight_manifest(schema, scopes=("vision",))
    parameters = dict(target.named_parameters())
    assert parameters.keys() == {entry.target for entry in manifest}
    with CheckpointReader(os.environ["ATOM_DSV41_REFERENCE"], schema) as reader:
        for entry in manifest:
            parameters[entry.target].data.copy_(reader.read(entry))
    expected_vision.load_state_dict(target.vision.state_dict())
    expected_aligner.load_state_dict(target.aligner.state_dict())
    images = [Image.new("RGB", (315, 224), "red"), Image.new("RGB", (111, 333), "blue")]
    values = [preprocess_image(im, vision_config) for im in images]
    patches = torch.cat([v[0] for v in values]).cuda()
    grids = torch.tensor([(1, v[1], v[2]) for v in values])
    expected = []
    with torch.inference_mode(), torch.device("cuda"):
        for data in values:
            patch, h, w, lh, lw = data
            hidden = expected_aligner(expected_vision(patch.cuda(), h, w), h, w)
            types = image_token_types(lh, lw).cuda()
            rows = torch.empty(len(types), config.hidden_size, dtype=torch.bfloat16)
            for kind, parameter in [
                (0, target.image_start),
                (2, target.image_newline),
                (3, target.image_end),
            ]:
                rows[types == kind] = parameter
            rows[types == 1] = hidden
            expected.append(rows)
        actual = DeepseekV41MultimodalModel.get_vision_embeddings(
            target, patches, grids
        )
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, torch.cat(expected), rtol=0, atol=0)
