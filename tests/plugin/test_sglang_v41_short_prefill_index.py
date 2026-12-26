# SPDX-License-Identifier: MIT
from types import SimpleNamespace

import pytest
import torch

from atom.plugin.sglang.attention_backend.deepseek_v41_short_index import (
    bind_short_prefill_indexer,
)


def _step(end):
    return SimpleNamespace(
        requests=[SimpleNamespace(end=end)],
        indexer=None,
        decoder=SimpleNamespace(tail=SimpleNamespace(indexer=None)),
    )


def _geometry(fp4=False):
    return SimpleNamespace(index_topk=512, index_fp4=fp4, layer_ratios=(0, 1, 2))


def test_short_prefill_dispatch(monkeypatch):
    step = _step(1024)
    bind_short_prefill_indexer(step, _geometry())
    assert step.indexer is step.decoder.tail.indexer
    assert step.indexer is not None
    indexer = SimpleNamespace(topk=512, spec=SimpleNamespace(ratio=1))
    assert not step.indexer.run(indexer, None, None, None, None, step, None)
    indexer.spec.ratio = 2
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not step.indexer.run(indexer, None, None, None, None, step, None)

    for end, geometry in [(1025, _geometry()), (1, _geometry(fp4=True))]:
        excluded = _step(end)
        bind_short_prefill_indexer(excluded, geometry)
        assert excluded.indexer is excluded.decoder.tail.indexer is None

    head_hook, tail_hook = object(), object()
    step.indexer = head_hook
    step.decoder.tail.indexer = tail_hook
    bind_short_prefill_indexer(step, _geometry())
    assert step.indexer is head_hook and step.decoder.tail.indexer is tail_hook


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a Triton GPU")
@pytest.mark.parametrize("produce_candidates", [False, True])
def test_short_prefill_visible_rows(produce_candidates):
    step = _step(1024)
    visible = torch.tensor([0, 1, 7, 8, 9, 511, 512], device="cuda", dtype=torch.int32)
    step.visible = {2: visible}
    bind_short_prefill_indexer(step, _geometry())
    selected = []

    def publish(ids, blocks, current):
        assert current is step
        selected.append((ids, blocks))

    indexer = SimpleNamespace(
        topk=512,
        block_size=8,
        topk_blocks=2048,
        spec=SimpleNamespace(ratio=2, produces_candidates=produce_candidates),
        _publish=publish,
    )
    assert step.indexer.run(indexer, None, None, None, None, step, None)
    ((ids, blocks),) = selected
    columns = torch.arange(512, dtype=torch.int32, device=visible.device)
    assert torch.equal(ids, torch.where(columns < visible[:, None], columns, -1))
    if produce_candidates:
        columns = torch.arange(2048, dtype=torch.int32, device=visible.device)
        assert torch.equal(
            blocks, torch.where(columns < (visible[:, None] + 7) // 8, columns, -1)
        )
    else:
        assert blocks is None
