# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Offline plan builder: probe both sides, join, plan, cache."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Sequence
from typing import Any

from mori.pull.plan.plan import merge_plans, plan_rounds

from atomrl.mori_pull import hooks, registry
from atomrl.mori_pull.derive.join import correspond
from atomrl.mori_pull.derive.source_map import CheckpointIndex, checkpoint_map


def _log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def code_versions(adapters=()) -> dict:
    """Versions that change the plan when the probe code or engines change.

    ``adapters`` are the trainer and rollout adapters in use: each names the files it
    owns (``code_paths``) and reports its engine's package versions (``versions()``).
    """
    import mori.pull.plan.plan as pull_plan
    import torch

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paths = (
        "derive/source_map.py",
        "derive/trainer_probe_worker.py",
        "derive/trainer_probe.py",
        "derive/join.py",
        "planning/builder.py",
        *(p for a in adapters for p in a.code_paths),
        pull_plan.__file__,
    )
    h = hashlib.sha1()
    for rel in paths:
        path = os.path.join(root, rel)
        if os.path.isdir(path):
            for dirpath, _, files in os.walk(path):
                for f in sorted(files):
                    if f.endswith(".py"):
                        with open(os.path.join(dirpath, f), "rb") as fh:
                            h.update(fh.read())
        elif os.path.isfile(path):
            with open(path, "rb") as fh:
                h.update(fh.read())
    out = {"mori_pull_sources": h.hexdigest(), "torch": torch.__version__}
    for a in adapters:
        out.update(a.versions())
    return out


def _config_digest(model_dir: str) -> str:
    """Hash of ``config.json``: it changes what loads (e.g. ``tie_word_embeddings``)
    without changing a tensor name, shape or dtype."""
    path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(path):
        return ""
    with open(path, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


def cache_key(
    index: CheckpointIndex,
    model_dir: str,
    trainer: dict,
    rollout: dict,
    adapters=(),
    build: dict | None = None,
) -> str:
    """``build`` is every knob of the plan itself: replica count, round and piece
    sizes, interleaving."""
    blob = {
        "checkpoint": index.fingerprint(),
        "model": os.path.abspath(model_dir),
        "config": _config_digest(model_dir),
        "build": build or {},
        "trainer": trainer,
        "rollout": rollout,
        "code": code_versions(adapters),
    }
    return hashlib.sha1(
        json.dumps(blob, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]


def _view_summary(m) -> list[dict]:
    views = (m.meta or {}).get("views") or {}
    return [
        {"name": n, **{k: v for k, v in view.items() if k != "perm"}}
        for n, view in list(views.items())[:8]
    ]


def _add_casts(views: dict, casts: dict[str, str], params) -> None:
    """Make each cast (rollout param -> its sources' dtype) a view the reader stages:
    read in the source dtype into a slot and placed with ``copy_``, through the
    param's own view or, unpermuted, the identity."""
    for n, s in casts.items():
        p = params[n]
        identity = {"sizes": [math.prod(p.shape)], "strides": [1], "offset": 0}
        views[n] = {**views.get(n, identity), "cast_from": s, "cast_to": p.dtype}


def _require_full_coverage(report: dict, ranks: list[int]) -> None:
    """Raise if a parameter the plan claims to sync would not be fully written: the
    runtime and the startup check only see planned reads, so a gap would go unnoticed.
    """
    gaps = {
        "no source for some elements": sorted(report["missing_elements"]),
        "map is not unit-step runs (raw ids or strided)": report["unsupported_dst"],
        "dtype differs from its trainer source": report["dtype_mismatch"],
        "dtype the plan cannot copy (e.g. int8)": report["unsupported_dtype"],
    }
    gaps = {why: names for why, names in gaps.items() if names}
    if gaps:
        detail = "; ".join(
            f"{why}: {len(names)}, e.g. {names[:5]}" for why, names in gaps.items()
        )
        raise RuntimeError(
            f"rollout ranks {ranks}: cannot plan every synced parameter ({detail})"
        )


def _not_synced(classes, synced, derived, params, ranks) -> list[str]:
    """Names the plan leaves to the engine: parameters the rollout computes itself
    (``computed``) or changes in a way that is not a view (``changed``). A parameter
    that is a plain copy or a view but is missing from the probed map, or whose map is
    invalid, was dropped by accident, so it fails the build rather than being excused.
    """
    skipped = set(classes) - set(synced) - set(derived)
    if params is not None:
        lost = sorted(
            n
            for n in skipped
            if classes[n] in ("identity", "view")
            and not (n in params and params[n].valid)
        )
        if lost:
            raise RuntimeError(
                f"rollout ranks {ranks}: {len(lost)} copied parameters have no usable "
                f"map and would never be synced, e.g. {lost[:5]}"
            )
    return sorted(skipped)


def _choose_device(requested: str, n_ranks: int) -> str:
    import torch

    if requested in ("cpu", "cuda"):
        return requested
    if torch.cuda.is_available() and n_ranks <= max(1, torch.cuda.device_count()):
        return "cuda"
    return "cpu"


def build_plan(
    *,
    model_dir: str,
    trainer: tuple[str, dict],
    rollout: tuple[str, dict],
    n_trainer: int,
    n_vllm: int = 1,
    cache_dir: str,
    device: str = "auto",
    verify: bool = False,
    round_mb: int = 512,
    max_piece_mb: int = 32,
    interleave: bool = False,
    all_trainer_ranks: bool = False,
    threads: int = 32,
    rollout_prepare: Sequence[str] = (),
    trainer_factory: str | None = None,
) -> dict[str, Any]:
    """Build or load a cached plan. Returns ``{plan, key, cached, report?}``.

    ``rollout_prepare`` are the framework's ``"module:function"`` hooks that patch the
    rollout engine before it loads (``atomrl.mori_pull.hooks``); the probe runs them too.
    ``trainer_factory`` is the framework's ``"module:Class"`` ``TrainerModelFactory``,
    which builds each trainer rank with the framework's own code; None uses the
    trainer adapter's own.
    """
    t0 = time.time()
    trainer_name, trainer_cfg = trainer
    rollout_name, rollout_cfg = rollout
    trainer_a = registry.get(registry.TRAINERS, trainer_name)()
    rollout_a = registry.get(registry.ROLLOUTS, rollout_name)()

    rollout_a.validate(rollout_cfg, model_dir)
    # Reads only the safetensors headers; the global ids every map is built on come
    # from this numbering.
    index = CheckpointIndex.from_dir(model_dir)
    t_key = trainer_a.layout_key(trainer_cfg, n_trainer, model_dir)
    r_key = rollout_a.layout_key(rollout_cfg, model_dir)
    quant = rollout_a.online_quantization(rollout_cfg)
    prepare = tuple(rollout_prepare)
    if trainer_factory:
        t_key = {**t_key, "factory": hooks.identity([trainer_factory])}
    key = cache_key(
        index,
        model_dir,
        t_key,
        {**r_key, "prepare": hooks.identity(prepare)},
        (trainer_a, rollout_a),
        build={
            "n_vllm": int(n_vllm),
            "round_mb": int(round_mb),
            "max_piece_mb": int(max_piece_mb),
            "interleave": bool(interleave),
        },
    )
    cache_dir = os.path.expanduser(cache_dir)
    out = os.path.join(cache_dir, key)
    plan_path = os.path.join(out, "plan.pt")
    verified_path = os.path.join(out, "verified")
    # A plan built without ``verify`` is not proof for a caller that asks for it:
    # that call rebuilds, checks, and only then publishes the plan.
    if os.path.isfile(plan_path) and (not verify or os.path.isfile(verified_path)):
        _log(f"cache hit {plan_path}", t0)
        return {"plan": plan_path, "key": key, "cached": True}

    os.makedirs(out, exist_ok=True)
    report: dict = {"model": model_dir, "key": key, "device": device}
    report["checkpoint"] = {
        "tensors": len(index.tensors),
        "elements": index.total,
        "passes": index.passes,
    }
    _log(f"checkpoint: {len(index.tensors)} tensors, {index.passes} passes", t0)

    # Distinct-shard counts drive the device choice.
    world_r = rollout_a.world_size(r_key)
    chosen = _choose_device(device, max(n_trainer, world_r))
    report["device_chosen"] = chosen

    t_start = time.time()
    tmap, tmeta = trainer_a.capture_maps(
        model_dir,
        trainer_cfg,
        n_trainer,
        out,
        all_trainer_ranks,
        factory=trainer_factory,
    )
    report["trainer"] = {
        "build_s": round(time.time() - t_start, 1),
        "layout": tmeta["layout"],
        **tmap.stats(),
    }
    tmap.save(os.path.join(out, "trainer_map.pt"))
    _log(f"trainer map: {report['trainer']}", t0)

    t_start = time.time()
    groups = rollout_a.capture_maps(
        model_dir, rollout_cfg, out, threads=threads, prepare=prepare
    )
    report["rollout"] = {
        "build_s": round(time.time() - t_start, 1),
        "prepare": list(prepare),
        "groups": [{"ranks": g["ranks"], **g["map"].stats()} for g in groups],
    }
    _log(f"rollout maps: {len(groups)} groups, {report['rollout']['build_s']}s", t0)

    online = bool(quant)
    plans = []
    t_start = time.time()
    for g in groups:
        if online:
            g["ckpt"] = checkpoint_map(g["map"], index)
            synced = sorted(g["ckpt"].params)
            classes, views = {n: "identity" for n in synced}, {}
            copies = correspond(tmap, g["ckpt"], synced)
            if copies.report["casts"]:
                copies.report["dtype_mismatch"] += sorted(copies.report["casts"])
            short = copies.report["missing_elements"]
            if short:
                raise RuntimeError(
                    f"trainer holds no source for {len(short)} checkpoint tensors, "
                    f"e.g. {sorted(short)[:5]}"
                )
        else:
            classes = g["classes"]
            views = g["map"].meta.get("views", {})
            params = g["map"].params
            synced = sorted(
                n
                for n, c in classes.items()
                if c in ("identity", "view") and n in params and params[n].valid
            )
            copies = correspond(tmap, g["map"], synced)
        _require_full_coverage(copies.report, g["ranks"])
        if copies.report["overlapping_src_runs"]:
            raise RuntimeError(
                f"{copies.report['overlapping_src_runs']} trainer runs overlap"
            )
        plan = plan_rounds(
            copies,
            n_trainer,
            len(g["ranks"]) * n_vllm,
            round_mb << 20,
            max_piece_mb << 20,
            holders={n: tmeta["holders"][n] for n in copies.src_names},
            interleave=interleave,
        )
        plan.meta["src_local_names"] = {
            n: tmeta["local_names"][n] for n in plan.src_names
        }
        # Views of another parameter are not read: the engine fills them from their
        # ``src`` once it is synced (often they alias it and need nothing).
        derived = {
            n: v
            for n, v in views.items()
            if "src" in v and v["src"] in synced and classes.get(v["src"]) == "identity"
        }
        plan.meta["views"] = {
            **{n: views[n] for n in synced if classes[n] == "view"},
            **derived,
        }
        _add_casts(plan.meta["views"], copies.report["casts"], g["map"].params)
        if copies.report["casts"]:
            casts = sorted(copies.report["casts"].items())
            _log(
                f"plan group ranks {g['ranks']}: {len(casts)} casts, e.g. {casts[:2]}",
                t0,
            )
        plan.meta["not_synced"] = _not_synced(
            classes,
            synced,
            derived,
            g["map"].params if not online else None,
            g["ranks"],
        )
        plans.append((plan, copies))
        _log(f"plan group ranks {g['ranks']}: {copies.report['copies']} copies", t0)

    world = max((max(g["ranks"]) for g in groups), default=0) + 1
    # Prefer the probed world when sharded
    if any(len(g["ranks"]) > 1 or max(g["ranks"]) > 0 for g in groups):
        world = max(world, max(max(g["ranks"]) + 1 for g in groups))
        # full world from layout
        world = max(world, world_r)

    plan = merge_plans(
        [(p, g["ranks"]) for (p, _), g in zip(plans, groups)], world, n_vllm
    )
    plan.meta["key"] = key
    if online:
        dst = set(plan.dst_names)
        plan.meta["quantization"] = quant
        plan.meta["staged_checkpoint"] = {
            t.name: {"shape": list(t.shape), "dtype": t.dtype_name}
            for t in index.tensors
            if t.name in dst
        }
    # Written beside the final name and renamed in once it is accepted, so a plan that
    # failed (or never finished) verification is never read as a cache hit.
    tmp_path = plan_path + ".tmp"
    plan.save(tmp_path)
    report["plan"] = {
        "build_s": round(time.time() - t_start, 1),
        "world": world,
        "replicas": n_vllm,
        "traffic": plan.meta["traffic"],
    }
    report["total_s"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(report, f, indent=1, default=str)

    if verify:
        from atomrl.mori_pull.planning.verify import verify_checkpoint_plan, verify_plan

        src = trainer_a.real_states(
            model_dir,
            out,
            trainer_cfg,
            n_trainer,
            all_trainer_ranks,
            factory=trainer_factory,
        )
        if online:
            res = verify_checkpoint_plan(plan, src, groups, world, model_dir)
        else:
            ranks, single = rollout_a.verify_reference(
                r_key, model_dir, out, threads, prepare=prepare
            )
            res = verify_plan(plan, src, ranks, single, world)
        report["verify"] = res
        with open(os.path.join(out, "report.json"), "w") as f:
            json.dump(report, f, indent=1, default=str)
        if res.get("mismatch") or res.get("coverage_short") or res.get("unplanned"):
            os.remove(tmp_path)
            raise RuntimeError(
                f"verify failed: mismatch {res.get('mismatch', [])[:5]}, "
                f"coverage_short {res.get('coverage_short', [])[:5]}, "
                f"unplanned {res.get('unplanned', [])[:5]}"
            )
        _log(f"verify: {res.get('equal')}/{res.get('params')} equal", t0)
        open(verified_path, "w").close()

    os.replace(tmp_path, plan_path)
    _log(f"plan.pt -> {plan_path} ({report['total_s']}s)", t0)

    return {"plan": plan_path, "key": key, "cached": False, "report": report}
