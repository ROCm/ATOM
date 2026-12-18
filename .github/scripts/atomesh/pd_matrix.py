#!/usr/bin/env python3
"""Expand ATOMesh real P/D benchmark YAML into workflow matrix cells."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml

ENV_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def deep_merge(*items: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for item in items:
        for key, value in (item or {}).items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = deep_merge(merged[key], value)
            else:
                merged[key] = copy.deepcopy(value)
    return merged


def normalize_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def parse_int_list(value: Any, field_name: str) -> list[int]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        raw_values = [item for item in re.split(r"[,\s]+", value.strip()) if item]
    else:
        raw_values = normalize_list(value)
    try:
        return [int(item) for item in raw_values]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a list of integers") from exc


def parse_set_filter(value: str | None) -> set[str] | None:
    if not value:
        return None
    items = {
        item.strip()
        for item in value.split(",")
        if item.strip() and item.strip().lower() != "all"
    }
    return items or None


def model_path_env_key(model_name: str) -> str:
    suffix = re.sub(r"[^A-Za-z0-9]+", "_", model_name).strip("_").upper()
    return f"ATOMESH_MODEL_PATH_{suffix}"


def resolve_model_path(
    model_name: str, model_cfg: dict[str, Any], slurm_submit_runner: str = ""
) -> str:
    env_value = os.environ.get(model_path_env_key(model_name), "").strip()
    runner_path = model_cfg.get("model_path_by_runner", {}).get(slurm_submit_runner)
    model_path = env_value or str(runner_path or model_cfg["model_path"])
    return resolve_env_refs(model_path) if "${" in model_path else model_path


def resolve_env_refs(value: str, preserve_names: set[str] | None = None) -> str:
    preserve_names = preserve_names or set()

    def expand_env(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in preserve_names:
            return match.group(0)
        if name not in os.environ:
            raise ValueError(f"Environment variable {name} is not set")
        return os.environ[name].strip()

    return ENV_REF_RE.sub(expand_env, value)


def resolve_env_refs_in_value(
    value: Any, preserve_names: set[str] | None = None
) -> Any:
    if isinstance(value, str) and "${" in value:
        return resolve_env_refs(value, preserve_names)
    if isinstance(value, list):
        return [resolve_env_refs_in_value(item, preserve_names) for item in value]
    if isinstance(value, dict):
        return {
            key: resolve_env_refs_in_value(item, preserve_names)
            for key, item in value.items()
        }
    return value


def resolve_nodes(value: Any) -> list[str]:
    nodes: list[str] = []
    for item in normalize_list(value):
        text = str(item).strip()
        expanded = resolve_env_refs(text)
        nodes.extend(node.strip() for node in expanded.split(",") if node.strip())
    return nodes


def resolve_runner(runner_cfg: dict[str, Any]) -> dict[str, Any]:
    runner = copy.deepcopy(runner_cfg)
    for key in ("slurm_account", "slurm_partition", "slurm_submit_runner", "log_root"):
        value = runner.get(key)
        if isinstance(value, str):
            runner[key] = resolve_env_refs(value)
    if runner.get("slurm_submit_runner") == "atomesh-cicd-mi350":
        runner["slurm_account"] = ""
        runner["slurm_partition"] = ""
    return runner


PIPELINE_SIZE_RE = re.compile(r"--pipeline-parallel-size(?:=|\s+)(\d+)")
GPUS_PER_NODE = 8


def worker_gpu_count(role_cfg: dict[str, Any]) -> int:
    match = PIPELINE_SIZE_RE.search(str(role_cfg.get("extra_args", "")))
    return int(role_cfg.get("tp", 8)) * (int(match.group(1)) if match else 1)


def packed_node_count(prefill_cfg: dict[str, Any], decode_cfg: dict[str, Any]) -> int:
    """Mirror pd_server_atom.sh: fill nodes P-first; no worker spans two nodes."""
    nodes, used = 1, 0
    for role_cfg in (prefill_cfg, decode_cfg):
        gpus = worker_gpu_count(role_cfg)
        if gpus > GPUS_PER_NODE:
            raise ValueError("packed_nodes workers must fit on one 8-GPU node")
        for _ in range(int(role_cfg.get("workers", 1))):
            if used + gpus > GPUS_PER_NODE:
                nodes, used = nodes + 1, 0
            used += gpus
    return nodes


def role_nodes(role_cfg: dict[str, Any]) -> int:
    """Nodes one worker of this role spans: one DP-attention instance cut across them."""
    return int(role_cfg.get("nodes_per_worker", 1))


def validate_role_nodes(
    cell_name: str, role: str, pd_worker_layout: str, role_cfg: dict[str, Any]
) -> None:
    """A worker spans nodes only as whole-node slices of one DP-attention instance."""
    nodes = role_nodes(role_cfg)
    if nodes < 1:
        raise ValueError(f"{cell_name}: {role}.nodes_per_worker must be at least 1")
    if nodes == 1:
        return
    prefix = f"{cell_name}: {role}.nodes_per_worker={nodes}"
    if pd_worker_layout != "multi_node":
        raise ValueError(
            f"{prefix} needs pd_worker_layout multi_node, not {pd_worker_layout}"
        )
    if int(role_cfg.get("tp", 8)) != GPUS_PER_NODE:
        raise ValueError(
            f"{prefix} needs tp {GPUS_PER_NODE}: every node runs a whole-node slice"
        )
    if "--enable-dp-attention" not in str(role_cfg.get("extra_args", "")).split():
        raise ValueError(
            f"{prefix} needs --enable-dp-attention in {role}.extra_args: "
            "DP attention is what splits one instance across nodes"
        )


def required_node_count(
    pd_worker_layout: str,
    prefill_cfg: dict[str, Any],
    decode_cfg: dict[str, Any],
    aggregated: bool = False,
) -> int:
    if pd_worker_layout == "single_node":
        return 1
    if aggregated:
        # The aggregated server is configured by the decode block.
        return role_nodes(decode_cfg)
    if pd_worker_layout == "packed_nodes":
        return packed_node_count(prefill_cfg, decode_cfg)
    if pd_worker_layout == "prefill_single_node":
        return 1 + int(decode_cfg.get("workers", 1))
    if pd_worker_layout == "decode_single_node":
        return int(prefill_cfg.get("workers", 1)) + 1
    prefill_nodes = int(prefill_cfg.get("workers", 1)) * role_nodes(prefill_cfg)
    decode_nodes = int(decode_cfg.get("workers", 1)) * role_nodes(decode_cfg)
    return prefill_nodes + decode_nodes


def slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-").lower()


AGGREGATED_TOPOLOGY_RE = re.compile(r"^agg", re.IGNORECASE)


def is_disaggregated(topology: str) -> bool:
    """Whether `topology` names a prefill/decode split.

    The name carries this: `<P>p<D>d[_variant]` is a split, anything starting
    with `agg` is one aggregated server. Keying off the whole `agg` prefix
    rather than an exact spelling means no way of writing it reads as P/D by
    accident, which would otherwise publish numbers measured in the wrong mode.
    """
    return not AGGREGATED_TOPOLOGY_RE.match(topology)


def format_display_topology(
    topology: str,
    suite_cfg: dict[str, Any],
    prefill_cfg: dict[str, Any],
    decode_cfg: dict[str, Any],
) -> str:
    if "display_topology" in suite_cfg:
        return str(suite_cfg["display_topology"])

    parts = [
        part.upper()
        for part in re.split(r"[_-]+", topology)
        if part and not re.fullmatch(r"tp\d*", part, re.IGNORECASE)
    ]
    prefill_tp = prefill_cfg.get("tp")
    decode_tp = decode_cfg.get("tp")
    if prefill_tp is not None and decode_tp is not None:
        if prefill_tp == decode_tp:
            parts.append(f"TP{prefill_tp}")
        else:
            parts.append(f"TP{prefill_tp}-TP{decode_tp}")

    return "-".join(parts)


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def merged_role_env(
    defaults: dict[str, Any],
    backend_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    suite_cfg: dict[str, Any],
    role: str,
    slurm_submit_runner: str = "",
) -> dict[str, Any]:
    """A role's env layers merged in precedence order, references unresolved."""
    # env_by_runner.<runner> overrides every plain env layer, so a hardware
    # limit set on the model (e.g. host memory per NUMA node) also caps values
    # that individual suites set.
    model_runner_env = model_cfg.get("env_by_runner", {}).get(slurm_submit_runner, {})
    suite_runner_env = suite_cfg.get("env_by_runner", {}).get(slurm_submit_runner, {})
    return deep_merge(
        defaults.get("env", {}).get("common", {}),
        backend_cfg.get("env", {}).get("common", {}),
        model_cfg.get("env", {}).get("common", {}),
        suite_cfg.get("env", {}).get("common", {}),
        backend_cfg.get("env", {}).get(role, {}),
        model_cfg.get("env", {}).get(role, {}),
        suite_cfg.get("env", {}).get(role, {}),
        model_runner_env.get("common", {}),
        suite_runner_env.get("common", {}),
        model_runner_env.get(role, {}),
        suite_runner_env.get(role, {}),
    )


def role_env(
    defaults: dict[str, Any],
    backend_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    suite_cfg: dict[str, Any],
    role: str,
    slurm_submit_runner: str = "",
) -> dict[str, str]:
    env = merged_role_env(
        defaults, backend_cfg, model_cfg, suite_cfg, role, slurm_submit_runner
    )
    # ROLE_IP and HANDSHAKE_PORT are filled in by pd_server_atom.sh at
    # launch time (host IP and 6301 + ATOMESH_SERVICE_PORT_OFFSET).
    env = resolve_env_refs_in_value(env, preserve_names={"ROLE_IP", "HANDSHAKE_PORT"})
    return {str(key): str(value) for key, value in env.items()}


def cell_kv_connector(
    cfg: dict[str, Any], model_cfg: dict[str, Any], suite_cfg: dict[str, Any]
) -> str:
    """The KV connector a cell runs, read from the env layers it gets.

    Needs none of the checks building the cell runs, so a connector filter can
    drop a cell before its node count or layout is validated.
    """
    defaults = cfg.get("defaults", {})
    backend_name = str(model_cfg.get("backend", "atom"))
    backend_cfg = cfg.get("backends", {}).get(backend_name) or {}
    runner_cfg = resolve_runner(
        deep_merge(defaults.get("runner", {}), suite_cfg.get("runner", {}))
    )
    env = merged_role_env(
        defaults,
        backend_cfg,
        model_cfg,
        suite_cfg,
        "common",
        str(runner_cfg.get("slurm_submit_runner", "")),
    )
    # Unset, pd_server_atom.sh transfers the KV over Mooncake.
    return resolve_env_refs(str(env.get("KV_CONNECTOR", "mooncake")))


def build_cell(
    *,
    cfg: dict[str, Any],
    model_name: str,
    model_cfg: dict[str, Any],
    suite_name: str,
    suite_cfg: dict[str, Any],
    override_image: str | None,
    override_benchmark_concurrency: list[int] | None,
    override_eval_concurrency: list[int] | None,
) -> dict[str, Any]:
    defaults = cfg.get("defaults", {})
    backend_name = str(model_cfg.get("backend", "atom"))
    backend_cfg = cfg.get("backends", {}).get(backend_name)
    if backend_cfg is None:
        raise ValueError(
            f"Model {model_name} references unknown backend {backend_name}"
        )
    if backend_name != "atom":
        raise ValueError(
            f"Only atom backend is currently supported, got {backend_name}"
        )

    prefill_cfg = deep_merge(
        backend_cfg.get("service", {}).get("prefill", {}),
        model_cfg.get("service", {}).get("prefill", {}),
        suite_cfg.get("prefill", {}),
    )
    decode_cfg = deep_merge(
        backend_cfg.get("service", {}).get("decode", {}),
        model_cfg.get("service", {}).get("decode", {}),
        suite_cfg.get("decode", {}),
    )
    router_cfg = deep_merge(
        backend_cfg.get("service", {}).get("router", {}),
        model_cfg.get("service", {}).get("router", {}),
        suite_cfg.get("router", {}),
    )
    pd_worker_layout = str(suite_cfg.get("pd_worker_layout", "multi_node"))
    single_node_pd = pd_worker_layout == "single_node"
    prefill_single_node_pd = pd_worker_layout == "prefill_single_node"
    runner_cfg = resolve_runner(
        deep_merge(defaults.get("runner", {}), suite_cfg.get("runner", {}))
    )
    cell_name = str(suite_cfg.get("name", model_name))
    aggregated = not is_disaggregated(str(suite_cfg["topology"]))
    if aggregated and role_nodes(prefill_cfg) != 1:
        raise ValueError(
            f"{cell_name}: the decode block configures an aggregated server, "
            "so set decode.nodes_per_worker instead of prefill's"
        )
    for role, role_cfg in (("prefill", prefill_cfg), ("decode", decode_cfg)):
        validate_role_nodes(cell_name, role, pd_worker_layout, role_cfg)
    required_nodes = required_node_count(
        pd_worker_layout, prefill_cfg, decode_cfg, aggregated=aggregated
    )
    slurm_submit_runner = str(runner_cfg.get("slurm_submit_runner", ""))
    allow_auto_nodes = slurm_submit_runner in {
        "atomesh-cicd",
        "atomesh-cicd-mi350",
        "atomesh-cicd-mi355-crusoe",
    }
    requires_explicit_candidate_nodes = slurm_submit_runner == "atomesh-cicd-mi350"

    single_node_override = os.environ.get("ATOMESH_SINGLE_NODE", "").strip()
    if single_node_pd and single_node_override not in ("", "auto"):
        nodes = resolve_nodes(single_node_override)
        if len(nodes) != 1:
            raise ValueError("ATOMESH_SINGLE_NODE must specify exactly one node")
    else:
        nodes = resolve_nodes(suite_cfg.get("nodes"))
        if slurm_submit_runner == "atomesh-cicd-mi355-crusoe":
            nodes = []
    if allow_auto_nodes and requires_explicit_candidate_nodes:
        if not nodes:
            raise ValueError(
                f"{suite_cfg.get('name', model_name)} needs a non-empty "
                "Spur nodelist"
            )
        if len(nodes) < required_nodes:
            raise ValueError(
                f"{suite_cfg.get('name', model_name)} needs at least "
                f"{required_nodes} node(s)"
            )
    elif single_node_pd:
        if not nodes and not allow_auto_nodes:
            raise ValueError(
                f"{suite_cfg.get('name', model_name)} needs at least one node"
            )
        nodes = nodes[:1]
    elif prefill_single_node_pd:
        if nodes and len(nodes) < required_nodes:
            raise ValueError(
                f"{suite_cfg.get('name', model_name)} needs at least "
                f"{required_nodes} node(s)"
            )
        if not nodes and not allow_auto_nodes:
            raise ValueError(
                f"{suite_cfg.get('name', model_name)} needs at least "
                f"{required_nodes} node(s)"
            )
        nodes = nodes[:required_nodes]
    elif nodes and len(nodes) < required_nodes or not nodes and not allow_auto_nodes:
        raise ValueError(
            f"{suite_cfg.get('name', model_name)} needs at least "
            f"{required_nodes} node(s)"
        )
    # Held submit (pd_held_submit.sh): one list for every cell. A cell's ranks
    # take its first nodes in order, the prefill side first.
    held_nodes = resolve_nodes(os.environ.get("ATOMESH_HELD_NODES", "").strip())
    if held_nodes:
        if len(held_nodes) < required_nodes:
            raise ValueError(
                f"{suite_cfg.get('name', model_name)} needs {required_nodes} "
                f"held node(s), ATOMESH_HELD_NODES names {len(held_nodes)}"
            )
        nodes = held_nodes[:required_nodes]
    num_nodes = (
        required_nodes if not nodes or requires_explicit_candidate_nodes else len(nodes)
    )

    server_args = deep_merge(
        model_cfg.get("server", {}).get("common_args", {}),
        suite_cfg.get("server", {}).get("common_args", {}),
    )
    server_args = resolve_env_refs_in_value(server_args)
    benchmark_cfg = deep_merge(
        defaults.get("benchmark", {}),
        suite_cfg.get("benchmark", {}),
    )
    benchmark_cfg = resolve_env_refs_in_value(benchmark_cfg)
    accuracy_cfg = deep_merge(
        model_cfg.get("accuracy", {}), suite_cfg.get("accuracy", {})
    )

    concurrency = override_benchmark_concurrency or parse_int_list(
        suite_cfg.get("concurrency"), "concurrency"
    )
    isl = [int(value) for value in normalize_list(suite_cfg.get("isl"))]
    if not concurrency or not isl:
        raise ValueError(
            f"{suite_cfg.get('name', model_name)} must define isl and concurrency"
        )
    eval_concurrency = (
        override_eval_concurrency
        or suite_cfg.get("eval_concurrency")
        or accuracy_cfg.get("eval_concurrency")
        or concurrency
    )
    accuracy_concurrency = parse_int_list(eval_concurrency, "eval_concurrency")

    topology = str(suite_cfg["topology"])
    display_topology = format_display_topology(
        topology, suite_cfg, prefill_cfg, decode_cfg
    )
    cell_id = slug(f"{model_name}-{suite_cfg.get('name', topology)}-{suite_name}")
    image = override_image or str(backend_cfg.get("image"))
    eval_only = bool(suite_cfg.get("eval_only", False))
    if eval_only and not suite_cfg.get("run_eval", False):
        raise ValueError("eval_only requires run_eval=true")
    if eval_only and accuracy_cfg.get("task", "gsm8k") not in {
        "gsm8k",
        "mmmu_val",
        "swebench_lite",
    }:
        raise ValueError("eval_only requires a supported accuracy task")
    env = {
        role: role_env(
            defaults, backend_cfg, model_cfg, suite_cfg, role, slurm_submit_runner
        )
        for role in ("common", "prefill", "decode", "router")
    }
    # pd_server_atom.sh checks the connector with only env.common applied, and
    # each server then re-applies its role env: a per-role value skips that check.
    for role in ("prefill", "decode"):
        connector = env[role].get("KV_CONNECTOR")
        if connector != env["common"].get("KV_CONNECTOR"):
            raise ValueError(
                f"{cell_name}: env.{role} sets KV_CONNECTOR={connector!r}; "
                "set it in env.common only"
            )
    return {
        "id": cell_id,
        "suite": suite_name,
        "name": str(suite_cfg.get("name", cell_id)),
        "model": model_name,
        "backend": backend_name,
        "image": image,
        "model_path": resolve_model_path(model_name, model_cfg, slurm_submit_runner),
        "precision": str(model_cfg.get("precision", "")),
        "topology": topology,
        "display_topology": display_topology,
        "pd_worker_layout": pd_worker_layout,
        # Derived, not authored: the layout says where workers run, the topology
        # says whether there is a prefill/decode split to place at all.
        "disaggregated": is_disaggregated(topology),
        "nodes": nodes,
        "num_nodes": num_nodes,
        "isl": isl,
        "osl": int(suite_cfg["osl"]),
        "concurrency": concurrency,
        "concurrency_x": "x".join(str(value) for value in concurrency),
        "random_range_ratio": str(benchmark_cfg.get("random_range_ratio", 0.8)),
        "request_rate": str(benchmark_cfg.get("request_rate", "inf")),
        "num_prompts_multiplier": int(benchmark_cfg.get("num_prompts_multiplier", 10)),
        "wait_server_timeout": int(benchmark_cfg.get("wait_server_timeout", 5000)),
        "wait_router_timeout": int(benchmark_cfg.get("wait_router_timeout", 300)),
        "benchmark": benchmark_cfg,
        "runner": runner_cfg,
        "service": {
            "prefill": prefill_cfg,
            "decode": decode_cfg,
            "router": router_cfg,
        },
        "server_args": server_args,
        "env": env,
        "run_eval": bool(suite_cfg.get("run_eval", False)),
        "eval_only": eval_only,
        "accuracy": {
            "task": str(accuracy_cfg.get("task", "gsm8k")),
            "metric": str(accuracy_cfg.get("metric", "exact_match,flexible-extract")),
            "fewshot": int(accuracy_cfg.get("fewshot", 3)),
            "limit": suite_cfg.get("eval_limit", accuracy_cfg.get("limit")),
            "concurrency": accuracy_concurrency,
            "model_type": str(accuracy_cfg.get("model_type", "local-completions")),
            "endpoint": str(accuracy_cfg.get("endpoint", "completions")),
            "batch_size": accuracy_cfg.get("batch_size"),
            "max_gen_toks": accuracy_cfg.get("max_gen_toks"),
            "model_args": accuracy_cfg.get("model_args"),
            "gen_kwargs": accuracy_cfg.get("gen_kwargs"),
            "apply_chat_template": bool(accuracy_cfg.get("apply_chat_template", False)),
            "fewshot_as_multiturn": bool(
                accuracy_cfg.get("fewshot_as_multiturn", False)
            ),
            "threshold": accuracy_cfg.get("threshold"),
            "agent_workers": accuracy_cfg.get("agent_workers"),
            "agent_step_limit": accuracy_cfg.get("agent_step_limit"),
            "case_timeout": accuracy_cfg.get("case_timeout"),
            "agent_timeout": accuracy_cfg.get("agent_timeout"),
            "score_timeout": accuracy_cfg.get("score_timeout"),
            "max_workers": accuracy_cfg.get("max_workers"),
            "instance_timeout": accuracy_cfg.get("instance_timeout"),
        },
    }


def build_cells(
    cfg: dict[str, Any],
    *,
    suite: str,
    model_filter: set[str] | None,
    case_filter: set[str] | None,
    benchmark_kind_filter: set[str] | None,
    override_image: str | None,
    override_benchmark_concurrency: list[int] | None,
    override_eval_concurrency: list[int] | None,
    kv_connector_filter: set[str] | None = None,
) -> list[dict[str, Any]]:
    cells = []
    for model_name, model_cfg in (cfg.get("models") or {}).items():
        if model_filter and model_name not in model_filter:
            continue
        suites = model_cfg.get("suites", {})
        for suite_cfg in normalize_list(suites.get(suite)):
            if case_filter and str(suite_cfg.get("name", "")) not in case_filter:
                continue
            benchmark_cfg = deep_merge(
                cfg.get("defaults", {}).get("benchmark", {}),
                suite_cfg.get("benchmark", {}),
            )
            benchmark_kind = str(benchmark_cfg.get("kind", "random"))
            if benchmark_kind_filter and benchmark_kind not in benchmark_kind_filter:
                continue
            if kv_connector_filter and (
                cell_kv_connector(cfg, model_cfg, suite_cfg) not in kv_connector_filter
            ):
                continue
            cells.append(
                build_cell(
                    cfg=cfg,
                    model_name=str(model_name),
                    model_cfg=model_cfg,
                    suite_name=suite,
                    suite_cfg=suite_cfg,
                    override_image=override_image,
                    override_benchmark_concurrency=override_benchmark_concurrency,
                    override_eval_concurrency=override_eval_concurrency,
                )
            )
    return cells


def write_github_outputs(cells: list[dict[str, Any]]) -> None:
    output = os.environ.get("GITHUB_OUTPUT")
    if not output:
        return
    matrix = {"include": cells}
    with Path(output).open("a", encoding="utf-8") as handle:
        handle.write(f"matrix_json={json.dumps(matrix, separators=(',', ':'))}\n")
        handle.write(f"has_matrix={'true' if cells else 'false'}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=".github/benchmark/models_atomesh.yaml")
    parser.add_argument("--suite", default=os.environ.get("SUITE", "smoke"))
    parser.add_argument(
        "--model",
        default=os.environ.get("MODEL_NAME") or None,
        help="Optional model filter: one model name, comma-separated model names, or all",
    )
    parser.add_argument(
        "--case",
        default=os.environ.get("ATOMESH_CASE_NAME") or None,
        help="Optional case filter: one case name, comma-separated case names, or all",
    )
    parser.add_argument(
        "--benchmark-kind",
        default=os.environ.get("ATOMESH_BENCHMARK_KIND") or None,
        help="Optional benchmark kind filter: one kind, comma-separated kinds, or all",
    )
    parser.add_argument(
        "--kv-connector",
        default=os.environ.get("ATOMESH_KV_CONNECTOR") or None,
        help="Optional KV connector filter: one connector, comma-separated connectors, or all",
    )
    parser.add_argument("--image", default=os.environ.get("ATOMESH_IMAGE") or None)
    parser.add_argument(
        "--benchmark-concurrency",
        default=os.environ.get("ATOMESH_BENCHMARK_CONCURRENCY") or None,
        help="Optional comma-separated benchmark concurrency override",
    )
    parser.add_argument(
        "--eval-concurrency",
        default=os.environ.get("ATOMESH_EVAL_CONCURRENCY") or None,
        help="Optional comma-separated lm_eval concurrency override",
    )
    parser.add_argument("--output", help="Optional output JSON path")
    parser.add_argument("--github-output", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    benchmark_concurrency = parse_int_list(
        args.benchmark_concurrency, "benchmark_concurrency"
    )
    eval_concurrency = parse_int_list(args.eval_concurrency, "eval_concurrency")
    cells = build_cells(
        config,
        suite=args.suite,
        model_filter=parse_set_filter(args.model),
        case_filter=parse_set_filter(args.case),
        benchmark_kind_filter=parse_set_filter(args.benchmark_kind),
        override_image=args.image,
        override_benchmark_concurrency=benchmark_concurrency or None,
        override_eval_concurrency=eval_concurrency or None,
        kv_connector_filter=parse_set_filter(args.kv_connector),
    )
    print(f"Generated {len(cells)} ATOMesh benchmark cell(s) for suite={args.suite}")
    for cell in cells:
        print(
            f"  {cell['id']}: {cell['model']} {cell['display_topology']} "
            f"nodes={','.join(cell['nodes'])} isl={cell['isl']} osl={cell['osl']} "
            f"conc={cell['concurrency']} eval_conc={cell['accuracy']['concurrency']}"
        )

    if args.output:
        Path(args.output).write_text(
            json.dumps({"include": cells}, indent=2), encoding="utf-8"
        )
    if args.github_output:
        write_github_outputs(cells)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
