# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A MoRIIO prefill's source is freed once each of its TP ranks pushed it or heard
that the request is done. Which ranks a decode rank tells, on the AITER stand-ins."""

import unittest
from types import SimpleNamespace

import pytest
import torch
from test_moriio_fabric import MoRIIOConnector, build_worker, make_config

from atom.kv_transfer.disaggregation.types import ConnectorMetadata


def decode_rank(case, mode, tp_rank, tp_size, prefill_tp):
    """A decode rank of an MLA model that started one receive, and its MoRI."""
    config = make_config(
        {"kv_role": "kv_consumer", "moriio_mode": mode, "handshake_port": 7401},
        tensor_parallel_size=tp_size,
    )
    conn, mori = build_worker(case, config, cls=MoRIIOConnector, tp_rank=tp_rank)
    cache = SimpleNamespace(k_cache=torch.zeros(1600, 4), v_cache=None)
    cache.per_request_state = False
    conn.register_kv_caches({"layer": cache})
    conn._remote_agents["10.0.0.1:7301_dp0"] = {"agent"}
    conn._get_or_build_sessions = lambda _: ([({(0, 0): None}, {})], None)
    mori.read_remote_data.return_value.Succeeded.return_value = False
    mori.read_remote_data.return_value.Failed.return_value = False
    answer = {
        "transfer_id": 5,
        "tp_size": prefill_tp,
        "remote_host": "10.0.0.1",
        "remote_handshake_port": 7301,
        "remote_block_ids": [0],
    }
    step = ConnectorMetadata()
    step.request_id_to_transfer_id[1] = 5
    step.add_new_req_to_recv(1, [0], answer)
    conn.start_load_kv(step)
    return conn, mori


@pytest.mark.parametrize(
    "mode, prefill_tp, told",
    [
        ("read", 2, [[0, 1]]),
        ("write", 2, [[1]]),  # rank 0 pushed it
        ("read", None, [[0], [1]]),  # an answer without a TP size: the decode's own
        # No prefill rank for decode rank 1: that port is the next DP rank's.
        ("read", 1, [[0], None]),
        ("write", 1, [[], None]),
    ],
)
def test_the_decode_ranks_tell_each_prefill_rank_once(mode, prefill_tp, told):
    case = unittest.TestCase()
    for tp_rank, ranks in enumerate(told):
        conn, mori = decode_rank(case, mode, tp_rank, len(told), prefill_tp)
        output = conn.get_finished()
        assert output.failed_recving == (set() if ranks is not None else {1})
        assert not output.finished_recving and not mori.send_notify.called
        if ranks is None:
            assert not mori.read_remote_data.called and not mori.send_message.called
            continue
        mori.read_remote_data.return_value.Succeeded.return_value = True
        conn._write_reports[1] = True
        assert conn.get_finished().finished_recving == {1}
        ports = [port for (_, _, port), _ in mori.send_notify.call_args_list]
        assert ports == [7301 + rank for rank in ranks]
    case.doCleanups()
