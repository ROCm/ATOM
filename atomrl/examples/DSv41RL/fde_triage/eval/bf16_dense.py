# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM's DeepSeek-V4.1 load for a checkpoint whose trained dense linears are BF16 without a ``.scale``
(export_fullparam.py lists them in bf16_dense.json). Without that file in the directory nothing
changes. ATOM alone refuses such a directory: its reader checks names and dtypes against the released
checkpoint's, and its loader would round the BF16 weights to FP8.

The schema then expects BF16 and no scale for the listed names, and before the load each linear they
belong to gets the BF16 weight that ATOM_NATIVE_GROUP32_BF16=1 gives it after the load anyway
(atom/model_ops/linear.py, _settle_native_group32), so the loader writes it as a weight sync does. A
linear that would run in FP8, or of which only some parts are listed, is an error.
../train/hook/sitecustomize.py installs this with DSV41_BF16_DENSE=1."""

from __future__ import annotations

import dataclasses
import json
import os

LIST = "bf16_dense.json"


def listed(directory):
    path = os.path.join(str(directory), LIST)
    if not os.path.isfile(path):
        return frozenset()
    with open(path) as f:
        d = json.load(f)
    if d.get("format") != 1 or not d.get("tensors"):
        raise ValueError(f"{path}: not a list this version reads")
    return frozenset(d["tensors"])


def narrowed(schema, names):
    out = dict(schema)
    for n in names:
        spec = schema.get(n)
        scale = n.removesuffix(".weight") + ".scale"
        if (
            spec is None
            or spec.dtype != "F8_E4M3"
            or spec.block != (32, 32)
            or scale not in schema
        ):
            raise ValueError(f"{LIST}: {n} is not a native FP8 linear of this model")
        out[n] = dataclasses.replace(spec, dtype="BF16", block=None, dequantize=False)
        del out[scale]
    return out


def _patch_weights(module):
    cls = module.CheckpointReader
    init = cls.__init__

    def __init__(self, directory, schema):
        names = listed(directory)
        init(self, directory, narrowed(schema, names) if names else schema)

    cls.__init__ = __init__


def widen(model, names):
    """Give the linears of *names* their BF16 weight. Returns the parameters' names."""
    import torch

    from atom.model_ops.utils import atom_parameter

    packed, parts = model.packed_modules_mapping, {}
    for n in names:
        hit = [(src, dst) for src, (dst, _) in packed.items() if src in n]
        if len(hit) > 1:
            raise ValueError(f"{n} matches {hit}")
        parts.setdefault(n.replace(*hit[0]) if hit else n, set()).add(n)
    for target, have in parts.items():
        layer = model.get_submodule(target.removesuffix(".weight"))
        whole = len(getattr(layer, "output_sizes", None) or [0])
        if len(have) != whole:
            raise ValueError(f"{target}: {len(have)} of its {whole} parts are BF16")
        if not getattr(layer, "runs_bf16", False):
            raise ValueError(
                f"{target} does not run in BF16 here: set ATOM_NATIVE_GROUP32_BF16=1, the trained weight would be rounded to FP8"
            )
        old = layer.weight
        if old.dtype != torch.float8_e4m3fn or old.is_meta:
            raise ValueError(
                f"{target} is {old.dtype} on {old.device}, not a native FP8 weight before its load"
            )
        layer.weight = atom_parameter(
            torch.zeros(old.shape, dtype=torch.bfloat16, device=old.device)
        )  # zeros: a padded pair's pad
        layer.weight.weight_loader = layer.weight_loader
        layer.weight.weight_loader_process = layer.weight_loader_process
        layer.weight_scale = None
    return set(parts)


def _patch_loader(module):
    load = module.load_weights_into_model

    def load_weights_into_model(*args, **kw):
        path = kw["model_name_or_path"] if "model_name_or_path" in kw else args[1]
        names = listed(path)
        if not names or kw.get("load_dummy"):
            return load(*args, **kw)
        if kw.get(
            "spec_decode"
        ):  # a drafter: its layers do not train and are the base's
            return load(*args, **kw)
        if kw.get("groups") is not None:
            raise NotImplementedError(f"{LIST}: not with a weight cache")
        wide = widen(kw["model"] if "model" in kw else args[0], names)
        done = load(*args, **kw)
        missing = {kw.get("prefix", "") + n for n in wide} - done
        if missing:
            raise RuntimeError(
                f"{len(missing)} BF16 linears were not loaded: {sorted(missing)[:4]}"
            )
        print(
            f"bf16_dense: {len(names)} tensors into {len(wide)} BF16 linears, none through FP8",
            flush=True,
        )
        return done

    module.load_weights_into_model = load_weights_into_model


HOOKS = {
    "atom.models.deepseek_v41.weights": _patch_weights,
    "atom.model_loader.loader": _patch_loader,
}
