# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Execute real connector methods without importing the GPU serving stack."""

import ast
import logging
import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import msgpack
import pytest


def connector():
    path = Path(__file__).resolve().parents[1] / (
        "atom/kv_transfer/disaggregation/moriio/moriio_connector.py"
    )
    tree = ast.parse(path.read_text())
    original = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "MoRIIOConnector"
    )
    names = {
        "_block_pairs",
        "_kept_prefix_blocks",
        "_source_covers",
        "_request_write",
        "_write_blocks",
        "_collect_write_reports",
        "_record_write_report",
        "_merge_stage_digests",
        "_service_write_requests",
    }
    methods = [
        n for n in original.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    assert {n.name for n in methods} == names
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            ast.ClassDef(
                name="Connector", bases=[], keywords=[], body=methods, decorator_list=[]
            ),
        ],
        type_ignores=[],
    )
    namespace = {
        "time": time,
        "msgpack": msgpack,
        "queue": queue,
        "logger": logging.getLogger("atom"),
        "MoRIIOConstants": SimpleNamespace(WRITE_REQ=b"write_req"),
        "envs": SimpleNamespace(ATOM_PD_FAILED_WRITE_HOLD_S=3),
    }
    # Execute only this checkout's selected methods; no user-provided code.
    exec(  # noqa: S102
        compile(ast.fix_missing_locations(module), str(path), "exec"), namespace
    )
    c = namespace["Connector"]()
    c._verify_kv = False
    c._write_reports_lock = threading.Lock()
    c._write_reports = {}
    c._write_reports_expected = {}
    c._write_report_counts = {}
    c._stage_digests = {}
    c._write_state_digests = {}
    c._write_page_digests = {}
    return c


@pytest.mark.parametrize("kept", [0, 1, 3])
def test_actual_request_preserves_full_producer_suffix_for_all_pp_stages(kept):
    c = connector()
    c.tp_size, c.tp_rank, c.dp_rank = 8, 3, 0
    c.dcp_size, c.dcp_rank, c.dcp_interleave = 8, 3, 1
    c.kv_cache_block_size = 128
    c._regions, c._state_tensors = None, {}
    c.local_ip, c.base_handshake_port, c._write_timeout_s = "decode", 6300, 30
    c._awaiting_write, c.request_id_to_transfer_id = {}, {}
    c._peer_tp_rank = Mock(return_value=0)
    c._producer_stage_address = lambda meta, stage, *rest: (
        f"stage{stage}",
        6400 + stage,
    )
    c._fail_before_transfer = Mock()
    offers = {stage: {"slots": [stage], "epoch": 27} for stage in range(8)}
    c._token_landing = SimpleNamespace(
        receiver=object(),
        defer=Mock(return_value=False),
        begin=Mock(
            return_value=({"token_layout_version": 1, "write_nonce": 13}, offers)
        ),
        unasked=Mock(),
    )
    c.moriio_wrapper = SimpleNamespace(send_message=Mock())
    meta = SimpleNamespace(
        num_computed_blocks=kept,
        local_block_ids=[6, 1, 9],
        remote_block_ids=list(range(19)),
        remote_dcp_size=1,
        src_block_skip_factor=1,
        tp_size=1,
        remote_pp_size=8,
        remote_pp_hosts=[f"stage{i}" for i in range(8)],
        transfer_id=17,
    )
    c._request_write("req", meta)
    c._fail_before_transfer.assert_not_called()
    assert c.moriio_wrapper.send_message.call_count == 8
    for stage, call in enumerate(c.moriio_wrapper.send_message.call_args_list):
        parts, host, port = call.args
        wire = msgpack.loads(parts[1])
        assert wire["src_block_ids"] == list(range(19))[kept * 8 :]
        assert wire["dst_block_ids"] == [6, 1, 9][kept:]
        assert wire["token_landing"] == offers[stage]
        assert (host, port) == (f"stage{stage}", 6400 + stage)
    assert c._write_reports_expected["req"] == 8


def test_actual_write_dispatch_does_not_truncate_token_source_for_whole_page_writer():
    c = connector()
    c._state_writes = Mock(return_value=[])
    c._token_landing = SimpleNamespace(write=Mock(return_value=["native-token-status"]))
    request = {
        "token_layout_version": 1,
        "src_block_ids": [1, 2, 3],
        "dst_block_ids": [4],
    }
    assert c._write_blocks(request, "decode") == ["native-token-status"]
    c._token_landing.write.assert_called_once_with(request, "decode")


def test_token_write_preserves_kda_statuses_and_validates_them_before_any_post():
    c = connector()
    c._token_landing = SimpleNamespace(write=Mock(return_value=["token-status"]))
    c._state_writes = Mock(return_value=[("state-session", [8], [16], [32])])
    c.moriio_wrapper = SimpleNamespace(
        write_remote_data_status=Mock(return_value="state-status")
    )
    request = {"token_layout_version": 1}
    assert c._write_blocks(request, "decode") == ["token-status", "state-status"]
    assert request["_state_writes_started"] is True
    c.moriio_wrapper.write_remote_data_status.assert_called_once_with(
        [8], [16], [32], "state-session"
    )
    c._token_landing.write.reset_mock()
    c.moriio_wrapper.write_remote_data_status.reset_mock()
    c._state_writes.side_effect = ValueError("bad KDA geometry")
    with pytest.raises(ValueError, match="bad KDA geometry"):
        c._write_blocks(request, "decode")
    c._token_landing.write.assert_not_called()
    c.moriio_wrapper.write_remote_data_status.assert_not_called()


def test_failed_kda_status_waits_for_pending_token_sender_before_done():
    c = connector()
    c._write_requests = queue.Queue()
    c._pending_writes = []
    c._forget_finished_writes = Mock()
    c._write_engine_id = Mock(return_value="decode")
    c._forget_peer, c._finish_write = Mock(), Mock()
    c._backend_name = "fabric"
    token = SimpleNamespace(
        Succeeded=Mock(return_value=False), Failed=Mock(return_value=False)
    )
    state = SimpleNamespace(
        Succeeded=lambda: False,
        Failed=lambda: True,
        Message=lambda: "state post failed",
        Code=lambda: "native-failure",
    )
    request = {"transfer_id": 17}
    c._sending_writes = {"key": ([token, state], request)}
    c._service_write_requests()
    c._finish_write.assert_not_called()
    token.Succeeded.return_value = True
    c._service_write_requests()
    c._finish_write.assert_called_once_with(request, ok=False)


def test_expired_token_request_waits_for_scatter_report_before_release():
    c = connector()
    meta = SimpleNamespace(remote_pp_size=8)
    c._awaiting_write = {"req": (time.time() - 10, meta)}
    c._token_landing = SimpleNamespace(expire=Mock(return_value=True))
    c._hold_failure, c._notify_producer = Mock(), Mock()
    done, failed = set(), set()
    c._collect_write_reports(done, failed)
    assert not done and not failed and "req" in c._awaiting_write
    c._notify_producer.assert_not_called()
    # The real LandingReceiver callback supplies this report only after drain.
    c._write_reports["req"] = False
    c._collect_write_reports(done, failed)
    c._hold_failure.assert_called_once_with("req")
    c._notify_producer.assert_called_once_with("req", meta)
    assert "req" not in c._awaiting_write


@pytest.mark.parametrize(
    "plane,second,ok", [("state", 11, True), ("state", 12, False), ("page", 12, False)]
)
def test_pp_source_digest_conflict_cannot_be_masked_by_last_report(plane, second, ok):
    c = connector()
    c._verify_kv = True
    c._write_reports_expected["req"] = 2
    for stage, value in enumerate([11, second]):
        state = {"replayssm.write_pos": value} if plane == "state" else None
        page = [value, value, [value], [3]] if plane == "page" else None
        c._record_write_report("req", True, state, page, stage=stage)
    assert c._write_reports["req"] is ok
    if plane == "state":
        assert c._write_state_digests["req"]["replayssm.write_pos"] == 11
