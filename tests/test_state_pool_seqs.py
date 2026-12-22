# --max-num-state-seqs: the per-request STATE pools are sized apart from the admission seat cap.
from types import SimpleNamespace

import pytest

from atom.model_ops.attentions.pool_layout.sub_pool_spec import (
    page_pool,
    plan_pools,
    state_pool,
    state_pool_seqs,
)

RING = "ring"  # a STATE class with one entry a request, like the draft window ring


def _cfg(seqs, state_seqs=None):
    return SimpleNamespace(max_num_seqs=seqs, max_num_state_seqs=state_seqs)


def test_unset_follows_the_seat_cap():
    assert state_pool_seqs(_cfg(512)) == 512
    assert state_pool_seqs(_cfg(24)) == 24


def test_set_overrides_the_seat_cap_both_ways():
    assert state_pool_seqs(_cfg(24, 512)) == 512


def test_a_config_without_the_field_keeps_the_seat_cap():
    assert state_pool_seqs(SimpleNamespace(max_num_seqs=64)) == 64


@pytest.mark.parametrize("bad", [0, -1, 23])
def test_rejects_fewer_state_seqs_than_seats(bad):
    with pytest.raises(ValueError):
        state_pool_seqs(_cfg(24, bad))


def test_equal_to_the_seat_cap_is_allowed():
    assert state_pool_seqs(_cfg(24, 24)) == 24


def test_plan_sizes_the_ring_from_state_seqs_and_pages_the_rest():
    specs = [page_pool(1000), state_pool(RING, 500, entries_per_req=1, extra_entries=3)]
    budget = 1_000_000
    seat24 = plan_pools(specs, budget, state_pool_seqs(_cfg(24)))
    apart = plan_pools(specs, budget, state_pool_seqs(_cfg(24, 512)))
    assert seat24.entries[RING] == 24 + 3
    assert apart.entries[RING] == 512 + 3
    # The ring's bytes come out of the paged pool, as with max_num_seqs alone.
    paged = apart.paged_class
    assert seat24.entries[paged] - apart.entries[paged] == (512 - 24) * 500 // 1000


def test_cli_reaches_engine_kwargs():
    from atom.model_engine.arg_utils import EngineArgs
    from atom.utils.arg_parser import FlexibleArgumentParser

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    unset = EngineArgs.from_cli_args(parser.parse_args([]))
    assert unset._get_engine_kwargs()["max_num_state_seqs"] is None
    both = EngineArgs.from_cli_args(
        parser.parse_args(["--max-num-seqs", "24", "--max-num-state-seqs", "512"])
    )
    kw = both._get_engine_kwargs()
    assert (kw["max_num_seqs"], kw["max_num_state_seqs"]) == (24, 512)
