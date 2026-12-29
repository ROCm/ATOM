# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`Teller`: the values that arrive are the launch's own, of whatever a stream did
since; the queues of the runner hand them out as they hand out copies."""

import pytest
import torch

from atom.model_engine.output_transfer import D2HQueue
from atom.spec_decode.status import SpecStatusQueue
from atom.utils.host_words import MAX_VALUE, Teller


def _step(g, n, width=6, room=20):
    """A verify's counts, a slice of a wider tensor, and its ids."""
    counts = torch.randint(0, width, (3, room), generator=g, dtype=torch.int32)
    ids = torch.randint(-1, MAX_VALUE + 1, (n, width), generator=g, dtype=torch.int32)
    ids[0, 0], ids[-1, -1] = MAX_VALUE, -1
    return counts.cuda()[:2, :n], ids.cuda()


@pytest.mark.parametrize("n", [1, 3, 20])
def test_the_values_arrive(n):
    teller, g = Teller(20 * 8), torch.Generator().manual_seed(n)
    held = []
    for _ in range(40):
        counts, ids = _step(g, n)
        want = counts.cpu(), ids.cpu()
        told = teller.tell(counts, ids)
        ids.fill_(5)  # behind the launch on its stream
        held.append((told, want))
        if len(held) > 2:  # some are read late, never out of order
            old, (a, b) = held.pop(0)
            old.synchronize()
            old.synchronize()
            assert old.query()
            assert torch.equal(old.values[0], a) and torch.equal(old.values[1], b)
    assert len(teller.rooms) >= 1


def test_the_runners_queues_hand_them_out():
    teller, g, stream = Teller(160), torch.Generator().manual_seed(9), torch.cuda.Stream()
    status, drafts = SpecStatusQueue(20, stream), D2HQueue(100, stream)
    for step in range(12):
        n = 1 + step % 5
        counts, ids = _step(g, n)
        want = counts.cpu().numpy(), ids[:, 1:].contiguous().cpu().numpy()
        if step % 3:
            status.expect(teller.tell(counts, ids))
            drafts.expect(teller.tell(ids[:, 1:].contiguous()))
        else:
            status.send(counts)
            drafts.send(ids[:, 1:].contiguous())
        if step % 2:
            assert (status.peek()[0] == want[0][1]).all()
        rejected, bonus = status.receive()
        assert (rejected == want[0][1]).all() and (bonus == want[0][0]).all()
        assert (drafts.receive() == want[1]).all()
    assert status.receive() is None


def test_what_no_word_holds_is_refused():
    teller = Teller(8)
    with pytest.raises(ValueError, match="told"):
        teller.tell(torch.zeros(4, dtype=torch.int64, device="cuda"))
    with pytest.raises(ValueError, match="room for 8"):
        teller.tell(torch.zeros(9, dtype=torch.int32, device="cuda"))
