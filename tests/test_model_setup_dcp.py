# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Run the real setup functions while recording only device/process boundaries."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _source_function(relative, name, namespace):
    path = ROOT / relative
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            function,
        ],
        type_ignores=[],
    )
    exec(  # noqa: S102 - Execute only these trusted local setup functions.
        compile(ast.fix_missing_locations(module), str(path), "exec"), namespace
    )
    return namespace[name]


def _initialize(pp, dcp, pp_rank=0, managed_environ=None):
    """``managed_environ``: the process environment of a managed-store launch
    (None: not one); what AITER's setter is asked to write is recorded."""
    calls = []
    logger = SimpleNamespace(info=lambda *a, **k: None, debug=lambda *a, **k: None)
    pp_namespace = {
        "logger": logger,
        "set_custom_all_reduce": lambda enabled: None,
        "init_distributed_environment": lambda **kwargs: None,
        "ensure_model_parallel_initialized": lambda *args, **kwargs: calls.append(
            (
                "pp" if args[1] > 1 else "non_pp",
                kwargs["decode_context_model_parallel_size"],
            )
        ),
    }
    pp_init = _source_function(
        "atom/distributed/pp_comm.py", "init_pp_aware_dist_env", pp_namespace
    )

    namespace = {
        "init_pp_aware_dist_env": pp_init,
        "logger": logger,
        "os": SimpleNamespace(
            environ={} if managed_environ is None else managed_environ
        ),
        "torch": SimpleNamespace(
            device=lambda name: name,
            cuda=SimpleNamespace(
                device_count=lambda: 8, set_device=lambda device: None
            ),
            distributed=SimpleNamespace(
                is_initialized=lambda: False,
                init_process_group=lambda **kwargs: None,
            ),
        ),
        "update_environment_variables": lambda values: calls.append(
            ("aiter_env", values)
        ),
        "managed_store_client": lambda config: None,
        "set_current_atom_config": lambda config: None,
        "sp_is_enabled": lambda: False,
        "reject_simulated_tp": lambda *args: None,
        "local_device_index": lambda config, rank: pp_rank * 4 + rank,
        "get_distributed_init_method": lambda *args: "recorded-rendezvous",
        "raise_timeout_if_dp_spans_nodes": lambda config: None,
        "raise_timeout_if_model_spans_nodes": lambda config: None,
        # One node: the DPxPPxPCPxTP global rank of the worker.
        "worker_global_rank": lambda config, rank: (
            (
                config.parallel_config.data_parallel_rank
                * config.pipeline_parallel_size
                + config.parallel_config.pipeline_parallel_rank
            )
            * config.tp_world_size
            * config.pcp_group_size
            + rank
        ),
        "apply_simulated_tp": lambda config: None,
        # Collective over the PP group, which this process does not have.
        "agree_pp_layer_partition": lambda num_hidden_layers: None,
    }
    init = _source_function(
        "atom/model_engine/model_setup.py", "init_model_env", namespace
    )
    config = SimpleNamespace(
        tensor_parallel_size=4,
        tp_world_size=4,
        pcp_group_size=1,
        pipeline_parallel_size=pp,
        decode_context_parallel_size=dcp,
        disable_custom_all_reduce=False,
        master_addr="127.0.0.1",
        port=0,
        parallel_config=SimpleNamespace(
            data_parallel_rank_local=0,
            data_parallel_rank=0,
            data_parallel_size=1,
            pipeline_parallel_rank=pp_rank,
            decode_context_parallel_size=1,
            data_parallel_master_ip="127.0.0.1",
            data_parallel_base_port=0,
            _managed_distributed_store=managed_environ is not None,
        ),
        is_multinode_tp=False,
        is_multinode_pp=False,
        hf_config=SimpleNamespace(num_hidden_layers=8),
    )
    init(config, rank=0)
    return calls


@pytest.mark.parametrize(
    "pp,dcp,pp_rank,route",
    [(2, 4, 0, "pp"), (2, 4, 1, "pp"), (2, 1, 0, "pp"), (1, 4, 0, "non_pp")],
    ids=["pp-dcp-first", "pp-dcp-last", "pp-default-dcp", "non-pp-dcp"],
)
def test_model_initialization_preserves_dcp_width(pp, dcp, pp_rank, route):
    assert _initialize(pp, dcp, pp_rank) == [(route, dcp)]


def test_a_managed_store_sets_the_device_list_through_aiter_when_unset():
    """The group ATOM preinitializes skips AITER's own setup, which names the
    world's devices when HIP_VISIBLE_DEVICES is unset; ATOM asks AITER's setter
    for the same, and for nothing when the variable is set."""
    unset = _initialize(1, 1, managed_environ={})
    assert unset[0] == ("aiter_env", {"HIP_VISIBLE_DEVICES": "0,1,2,3"})
    already = _initialize(1, 1, managed_environ={"HIP_VISIBLE_DEVICES": "4,5,6,7"})
    assert all(call[0] != "aiter_env" for call in already)
