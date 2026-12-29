# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The transfer ids P/D prefills answer with (`transfer_id.py`)."""

import json
import secrets

import pytest

from atom.kv_transfer.disaggregation.transfer_id import (
    make_transfer_id,
    new_start_id,
    own_req_id,
)


@pytest.mark.parametrize("req_id", [0, 1, 2**31 - 1])
@pytest.mark.parametrize("draw", [0, 2**22 - 2])
def test_only_the_start_that_answered_knows_its_request(monkeypatch, draw, req_id):
    monkeypatch.setattr(secrets, "randbelow", lambda n: min(draw, n - 1))
    start = new_start_id()
    assert start  # the metadata that carries it must count as work
    transfer_id = make_transfer_id(req_id, start)
    assert own_req_id(transfer_id, start) == req_id
    assert own_req_id(transfer_id, start - 1) is None
    # Before the workers know their start, and for an id of another kind.
    assert own_req_id(transfer_id, None) is None
    assert own_req_id(f"xfer-{transfer_id}", start) is None
    # A relay may hold JSON numbers as doubles.
    assert int(float(json.dumps(transfer_id))) == transfer_id
