# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Opt-in test observer at the SGLang wrapper, outside Native traced code.

Put this directory first on the P worker's PYTHONPATH and set
ATOM_PREFIX_PROBE_DIR. Only requests whose rid starts with ``shape_`` are
recorded. GPU synchronization and CPU tensor copies make this unsuitable for
performance measurements. No model, scheduler, cache, or sampling state is
changed. ATOM_PREFIX_PROBE_BOUNDARY defaults to 4992.
"""

import functools
import hashlib
import importlib.abc
import importlib.machinery
import json
import os
import sys
from pathlib import Path

_EVENT = None
_STEP = 0
_TARGETS = {
    "atom.plugin.sglang.qwen4_exp_bridge",
    "atom.plugin.sglang.models.qwen4_exp",
}


def _states(native, batch, row, slot, boundary):
    """Canonical logical prefix order, independent of physical page/slot IDs."""
    import torch

    request_pool = batch.req_to_token_pool
    pool = batch.token_to_kv_pool
    page_size = pool.page_size
    if boundary % page_size:
        raise ValueError("The state probe requires a page-aligned boundary")
    request_slot = int(batch.req_pool_indices[row].item())
    locations = request_pool.req_to_token[request_slot, :boundary].long()
    pages = locations[::page_size] // page_size
    tensors = {}
    for (
        field,
        tensor,
        _,
        layer_id,
    ) in request_pool.mamba_pool._iter_transfer_state_entries():
        tensors[f"mamba.{field}.{layer_id}"] = tensor[slot].detach().cpu().clone()
    for layer in native.modules():
        if getattr(layer, "is_qsa_attention", False):
            layer_id = int(layer.layer_num)
            for kind, tensor in zip(("k", "v"), pool.get_kv_buffer(layer_id)):
                tensors[f"kv.{layer_id}.{kind}"] = (
                    tensor.index_select(0, locations).detach().cpu()
                )
    planes, layer_ids = pool._atom_pd_qsa
    half = len(planes) // 2
    for i, (tensor, layer_id) in enumerate(zip(planes, layer_ids)):
        kind = "raw" if i < half else "compressed"
        tensors[f"qsa.{layer_id}.{kind}"] = tensor.index_select(0, pages).detach().cpu()
    torch.cuda.synchronize()
    return tensors


def _metadata_hook(module):
    original = module.qwen4_exp_metadata_from_forward_batch

    @functools.wraps(original)
    def observed(config, batch, positions, *, model, gdn_metadata):
        global _EVENT, _STEP
        result = original(
            config, batch, positions, model=model, gdn_metadata=gdn_metadata
        )
        from sglang.srt.runtime_context import get_disagg, get_parallel

        if get_disagg().disaggregation_mode != "prefill":
            return result
        if module._is_draft_forward():
            return result
        if not batch.forward_mode.is_extend_without_speculative():
            return result
        rids = list(getattr(batch, "rids", None) or [])
        if not any(rid.startswith("shape_") for rid in rids):
            return result
        boundary = int(os.environ.get("ATOM_PREFIX_PROBE_BOUNDARY", "4992"))
        ple = result.ple_metadata
        if ple is None:
            raise RuntimeError("Prefix state probe requires Native PLE metadata")
        _STEP += 1
        starts = ple.query_start_loc.cpu().tolist()
        ids = batch.input_ids.detach().cpu().tolist()
        rows = []
        tensors = {}
        for row, rid in enumerate(rids):
            length = int(batch.extend_seq_lens_cpu[row])
            prefix = int(batch.extend_prefix_lens_cpu[row])
            query = ids[starts[row] : starts[row] + length]
            slot = int(ple.state_indices_in[row].item())
            rows.append(
                {
                    "rid": rid,
                    "prefix": prefix,
                    "extend": length,
                    "slot": slot,
                    "query_sha256": hashlib.sha256(
                        json.dumps(query).encode()
                    ).hexdigest(),
                }
            )
            if rid.startswith("shape_") and prefix == boundary:
                tensors[f"before:{rid}"] = _states(model, batch, row, slot, boundary)
        record = {
            "step": _STEP,
            "rank": int(get_parallel().tp_rank),
            "rows": rows,
            "input_shape": list(batch.input_ids.shape),
            "query_start_loc": starts,
            "boundary": boundary,
        }
        _EVENT = (record, tensors, model, batch, ple)
        return result

    module.qwen4_exp_metadata_from_forward_batch = observed


def _forward_hook(module):
    original = module.Qwen4ExpForConditionalGeneration.forward

    @functools.wraps(original)
    def observed(self, *args, **kwargs):
        global _EVENT
        _EVENT = None
        output = original(self, *args, **kwargs)
        if _EVENT is None:
            return output
        record, tensors, native, batch, ple = _EVENT
        _EVENT = None
        boundary = record["boundary"]
        for i, row in enumerate(record["rows"]):
            if not row["rid"].startswith("shape_"):
                continue
            if row["prefix"] + row["extend"] == boundary:
                slot = int(ple.state_indices_out[i].item())
                tensors[f"after:{row['rid']}"] = _states(
                    native, batch, i, slot, boundary
                )
        targets = getattr(ple, "sglang_checkpoint_targets", None)
        if targets is not None:
            rows, slots, offsets = [tensor.cpu().tolist() for tensor in targets]
            for i, slot, offset in zip(rows, slots, offsets):
                row = record["rows"][i]
                if row["prefix"] + offset == boundary and row["rid"].startswith(
                    "shape_"
                ):
                    tensors[f"checkpoint:{row['rid']}"] = _states(
                        native, batch, i, slot, boundary
                    )
        logits = getattr(output, "next_token_logits", None)
        if logits is not None:
            tensors["next_token_logits"] = logits.detach().cpu().clone()
        root = Path(os.environ["ATOM_PREFIX_PROBE_DIR"])
        root.mkdir(parents=True, exist_ok=True)
        stem = f"{os.getpid()}.{record['step']:06d}.tp{record['rank']}"
        record["tensor_file"] = stem + ".pt"
        import torch

        torch.save(tensors, root / record["tensor_file"])
        (root / (stem + ".json")).write_text(json.dumps(record, indent=2) + "\n")
        return output

    module.Qwen4ExpForConditionalGeneration.forward = observed


class _Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in _TARGETS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None:
            return None
        execute = spec.loader.exec_module

        def install(module):
            execute(module)
            (_metadata_hook if name.endswith("qwen4_exp_bridge") else _forward_hook)(
                module
            )

        spec.loader.exec_module = install
        return spec


if os.environ.get("ATOM_PREFIX_PROBE_DIR"):
    sys.meta_path.insert(0, _Hook())
