# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU contract of DeepSeek-V4.1 PD (one prefill and one decode server) on the
SGLang plugin path.

The proxy pool's arena is declared to SGLang's KV manager as page-granular KV
buffers plus one ``REQUEST_ROW`` state component (STATE slot ==
``req_pool_idx``). Everything runs here on CPU against a real
``V41PoolGeometry``, the bridge's real proxy pool and SGLang 0.5.23's own
``setup_state_kv_args``; nothing is launched.
"""

import ctypes
import inspect
import itertools
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("sglang", reason="the bridge runs against SGLang 0.5.23")

import sglang.srt.mem_cache.deepseek_v4_memory_pool as dsv4_pool
from sglang.srt.disaggregation import decode as sgl_decode
from sglang.srt.disaggregation import prefill as sgl_prefill
from sglang.srt.disaggregation import utils as sgl_utils
from sglang.srt.disaggregation.base.conn import KVArgs, StateType

from atom.plugin.sglang import deepseek_v41_bridge as bridge
from atom.plugin.sglang import deepseek_v41_pd as pd
from atom.plugin.sglang import deepseek_v41_pd_verify as verify
from atom.plugin.sglang.deepseek_v41_bridge import (
    refuse_unsupported_sglang_features,
)
from tests.plugin.test_sglang_deepseek_v41_bridge import (
    _SGLANG_MODULES,
    _install_builder,
    _proxy,
    _small_geometry,
    _supported_bags,
)


@pytest.fixture
def real_modules(monkeypatch):
    # The real SGLang modules, captured at collection by the bridge's tests (a
    # sibling test module that stubs ``sglang`` cannot swap them out).
    for name, module in _SGLANG_MODULES.items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture(autouse=True)
def _fresh_builder(monkeypatch):
    # The bridge keeps one builder per process; no test may leak one.
    monkeypatch.setattr(bridge, "_V41_BUILDER", None)
    monkeypatch.setattr(bridge, "_decoder_rows_from", lambda: np.zeros(64, np.int64))


@pytest.fixture(autouse=True)
def serving(monkeypatch):
    """The serving bag of a launch with ``--skip-server-warmup``."""
    from sglang.srt import runtime_context

    bag = SimpleNamespace(skip_server_warmup=True)
    monkeypatch.setattr(runtime_context, "get_serving", lambda: bag)
    return bag


@pytest.fixture
def launch(real_modules, monkeypatch):
    """SGLang's config-bag getters pointed at fake bags of a launch the bridge serves."""
    from sglang.srt import runtime_context

    state = SimpleNamespace(bags=_supported_bags())
    for name in ("memory", "exec", "spec", "disagg", "parallel", "schedule", "model"):
        monkeypatch.setattr(
            runtime_context, f"get_{name}", lambda name=name: state.bags[name]
        )
    for name in (
        "SGLANG_ENABLE_METADATA_GLUE_GRAPH",
        "ATOM_ENGRAM_UVA",
        "ATOM_ENGRAM_OVERLAP",
    ):
        monkeypatch.delenv(name, raising=False)
    return state


# ---------------------------------------------------------------------------
# Launch contract
# ---------------------------------------------------------------------------


def _pd_bags(mode, **extra):
    return SimpleNamespace(
        disagg=SimpleNamespace(
            disaggregation_mode=mode,
            disaggregation_transfer_backend="mooncake",
            disaggregation_decode_enable_radix_cache=False,
            enable_pd_role_switch=False,
            disaggregation_enable_kv_checksum=False,
            disaggregation_decode_enable_offload_kvcache=False,
            optimistic_prefill_attempts=0,
            disaggregation_decode_retraction_backup=(
                "none" if mode == "decode" else None
            ),
            **extra,
        ),
        memory=SimpleNamespace(disable_radix_cache=True, enable_hisparse=False),
        parallel=SimpleNamespace(pp_size=1),
        spec=SimpleNamespace(speculative_algorithm=None),
    )


def _refusals(bags):
    return pd.pd_launch_refusals(bags.disagg, bags.memory, bags.parallel, bags.spec)


class TestLaunchGuard:
    def test_a_launch_without_pd_has_no_pd_refusals(self):
        bags = _pd_bags("null")
        bags.memory.disable_radix_cache = False  # not PD's business
        assert _refusals(bags) == []

    @pytest.mark.parametrize("mode", ["prefill", "decode"])
    def test_the_supported_pd_launch_is_accepted(self, mode):
        assert _refusals(_pd_bags(mode)) == []

    @pytest.mark.parametrize(
        ("bag", "field", "value", "match"),
        [
            ("memory", "disable_radix_cache", False, "radix cache"),
            ("disagg", "disaggregation_transfer_backend", "nixl", "mooncake only"),
            ("disagg", "disaggregation_decode_enable_radix_cache", True, "radix"),
            ("spec", "speculative_algorithm", "DSPARK", "speculative decoding"),
            ("parallel", "pp_size", 2, "pipeline parallelism"),
            ("disagg", "enable_pd_role_switch", True, "role-switch"),
            ("disagg", "disaggregation_enable_kv_checksum", True, "kv-checksum"),
            ("memory", "enable_hisparse", True, "HiSparse"),
            ("disagg", "disaggregation_decode_enable_offload_kvcache", True, "offload"),
            ("disagg", "optimistic_prefill_attempts", 1, "optimistic-prefill"),
        ],
    )
    def test_what_pd_cannot_run_beside_is_refused(self, bag, field, value, match):
        bags = _pd_bags("prefill")
        setattr(getattr(bags, bag), field, value)
        refused = _refusals(bags)
        assert len(refused) == 1
        assert refused[0].startswith("PD disaggregation with ") and match in refused[0]

    def test_a_decode_server_must_not_re_enter_a_retracted_request(self):
        bags = _pd_bags("decode")
        bags.disagg.disaggregation_decode_retraction_backup = None
        assert "retraction-backup none" in _refusals(bags)[0]
        bags.disagg.disaggregation_decode_retraction_backup = "cpu_tensor"
        assert len(_refusals(bags)) == 1

    def test_a_decode_server_must_skip_the_warmup(self, serving):
        serving.skip_server_warmup = False
        assert _refusals(_pd_bags("prefill")) == []
        assert _refusals(_pd_bags("decode")) == [
            "PD disaggregation with a decode server without --skip-server-warmup"
        ]

    def test_the_guard_reads_fields_sglang_has(self):
        # The guard reads them with a default: a renamed one would pass unseen.
        from sglang.srt.arg_groups.fields.disagg import Disagg
        from sglang.srt.arg_groups.fields.memory import Memory
        from sglang.srt.arg_groups.fields.serving import Serving

        bags = _pd_bags("decode")
        read = {*vars(bags.disagg), "disaggregation_decode_extra_slots"}
        assert read <= set(Disagg.__struct_fields__)
        assert set(vars(bags.memory)) <= set(Memory.__struct_fields__)
        assert "skip_server_warmup" in Serving.__struct_fields__

    def test_the_staging_buffer_env_is_refused(self):
        bags = _pd_bags("prefill")
        envs = SimpleNamespace(
            SGLANG_DISAGG_STAGING_BUFFER=SimpleNamespace(get=lambda: True)
        )
        refused = pd.pd_launch_refusals(
            bags.disagg, bags.memory, bags.parallel, bags.spec, envs
        )
        assert refused == ["PD disaggregation with SGLANG_DISAGG_STAGING_BUFFER"]

    @pytest.mark.parametrize("mode", ["prefill", "decode"])
    def test_the_bridge_accepts_a_pd_launch(self, launch, mode):
        pd_bags = _pd_bags(mode)
        for name in ("disagg", "memory", "parallel"):
            for key, value in vars(getattr(pd_bags, name)).items():
                setattr(launch.bags[name], key, value)
        refuse_unsupported_sglang_features()

    @pytest.mark.parametrize(
        ("bag", "field", "value", "match"),
        [
            ("parallel", "enable_dp_attention", True, "DP attention"),
            ("parallel", "dcp_size", 2, "decode context parallelism"),
            ("memory", "disable_radix_cache", False, "PD disaggregation with radix"),
        ],
    )
    def test_the_bridge_still_refuses_the_rest_under_pd(
        self, launch, bag, field, value, match
    ):
        pd_bags = _pd_bags("prefill")
        for name in ("disagg", "memory", "parallel"):
            for key, val in vars(getattr(pd_bags, name)).items():
                setattr(launch.bags[name], key, val)
        setattr(launch.bags[bag], field, value)
        with pytest.raises(ValueError, match=match):
            refuse_unsupported_sglang_features()


# ---------------------------------------------------------------------------
# Regions the proxy pool declares
# ---------------------------------------------------------------------------


@pytest.fixture
def pool_pair(real_modules, monkeypatch):
    """A source and a destination pool of one real geometry, with different page
    counts (and so different physical page numbers)."""

    def build(kv_dtype, src_pages=5, dst_pages=7):
        geometry = _small_geometry(kv_dtype)
        _install_builder(monkeypatch, geometry)
        src = _proxy(full_size=(src_pages - 1) * 256)
        dst = _proxy(full_size=(dst_pages - 1) * 256)
        return geometry, src, dst

    return build


@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8"])
class TestDeclaredRegions:
    def test_kv_buffers_are_page_granular(self, pool_pair, kv_dtype):
        geometry, pool, _ = pool_pair(kv_dtype)
        ptrs, lens, items = pool.get_contiguous_buf_infos()
        assert all(n == pool.num_pages * item for n, item in zip(lens, items))
        # Every byte of a PAGE's main rows and index rows but the alignment filler.
        assert 0 <= int(geometry.paged_bytes) - sum(items) < geometry.alignment
        # one region per owner main source part, one per index plane
        kv, _state = pd.pd_regions(pool.atom_cache)
        assert len(ptrs) == len(kv)
        assert ptrs == [t.data_ptr() for _, t in kv]

    def test_request_state_is_one_item_per_slot(self, pool_pair, kv_dtype):
        geometry, pool, _ = pool_pair(kv_dtype)
        _, lens, items = pd.state_buf_infos(pool)
        assert all(n == pool.num_slots * item for n, item in zip(lens, items))
        assert 0 <= int(geometry.state_bytes) - sum(items) < geometry.alignment
        # the proxy pool's own SWA state stays empty (no SWA pool here)
        assert pool.get_state_buf_infos() == ([], [], [])

    def test_regions_are_disjoint_and_inside_the_arena(self, pool_pair, kv_dtype):
        _, pool, _ = pool_pair(kv_dtype)
        spans = []
        for ptrs, lens, _items in (
            pool.get_contiguous_buf_infos(),
            pd.state_buf_infos(pool),
        ):
            spans += [(p, p + n) for p, n in zip(ptrs, lens)]
        spans.sort()
        base = pool.raw_arena.data_ptr()
        assert spans[0][0] >= base and spans[-1][1] <= base + pool.raw_arena.nbytes
        assert all(a[1] <= b[0] for a, b in itertools.pairwise(spans))

    def test_the_wire_descriptors_move_pages_and_slots_between_distinct_pools(
        self, pool_pair, kv_dtype
    ):
        _, src, dst = pool_pair(kv_dtype)
        assert src.num_pages != dst.num_pages
        # the peers' handshake compares the byte layout, not the pool size
        assert src.pd_kv_layout() == dst.pd_kv_layout()
        generator = torch.Generator().manual_seed(7)
        for pool in (src, dst):
            pool.raw_arena.zero_()
        src.raw_arena.copy_(
            torch.randint(
                0, 256, src.raw_arena.shape, dtype=torch.uint8, generator=generator
            )
        )
        before = {name: t.clone() for name, t in pd.pd_regions(dst.atom_cache)[0]} | {
            name: t.clone() for name, t in pd.pd_regions(dst.atom_cache)[1]
        }
        # SGLang's sender copies `ptr + index * item_len` for each (src, dst) index.
        moves = ((1, 4), (3, 2))
        s_ptrs, _, s_items = src.get_contiguous_buf_infos()
        d_ptrs, _, d_items = dst.get_contiguous_buf_infos()
        assert s_items == d_items
        for sp, dp, item in zip(s_ptrs, d_ptrs, s_items):
            for si, di in moves:
                ctypes.memmove(dp + di * item, sp + si * item, item)
        s_ptrs, _, s_items = pd.state_buf_infos(src)
        d_ptrs, _, d_items = pd.state_buf_infos(dst)
        assert s_items == d_items
        for sp, dp, item in zip(s_ptrs, d_ptrs, s_items):
            ctypes.memmove(dp + 5 * item, sp + 2 * item, item)
        s_kv, s_state = pd.pd_regions(src.atom_cache)
        d_kv, d_state = pd.pd_regions(dst.atom_cache)
        for (name, s), (_, d) in zip(s_kv, d_kv):
            for si, di in moves:
                assert torch.equal(d[di], s[si]), name
            # a page that was not addressed is untouched
            assert torch.equal(d[0], before[name][0]), name
        for (name, s), (_, d) in zip(s_state, d_state):
            assert torch.equal(d[5], s[2]), name
            assert torch.equal(d[1], before[name][1]), name


# ---------------------------------------------------------------------------
# SGLang's own state setup, the decode capacity and the pool sizing
# ---------------------------------------------------------------------------


@pytest.fixture
def pd_patch(real_modules, monkeypatch):
    """Install the PD patch for a prefill launch and undo it afterwards."""
    from sglang.srt import runtime_context

    monkeypatch.setattr(
        runtime_context,
        "get_disagg",
        lambda: SimpleNamespace(disaggregation_mode="prefill"),
    )
    monkeypatch.setattr(sgl_utils, "setup_state_kv_args", sgl_utils.setup_state_kv_args)
    monkeypatch.setattr(
        sgl_prefill, "setup_state_kv_args", sgl_prefill.setup_state_kv_args
    )
    monkeypatch.setattr(
        sgl_decode, "setup_state_kv_args", sgl_decode.setup_state_kv_args
    )
    monkeypatch.setattr(
        sgl_decode.DecodePreallocQueue,
        "__init__",
        sgl_decode.DecodePreallocQueue.__init__,
    )
    monkeypatch.setattr(
        sgl_decode.DecodeReqToTokenPool, "alloc", sgl_decode.DecodeReqToTokenPool.alloc
    )
    monkeypatch.delenv(verify.PD_VERIFY_ENV, raising=False)
    pd.install_v41_pd_patch()


def test_sglang_setup_declares_the_request_rows_and_drops_the_empty_swa(
    pd_patch, pool_pair, monkeypatch
):
    _, pool, _ = pool_pair("fp8")
    # what the bridge's install does: SGLang's DSV4 checks see the proxy
    monkeypatch.setattr(dsv4_pool, "DeepSeekV4TokenToKVPool", type(pool))
    args = KVArgs()
    args.kv_data_ptrs = pool.get_contiguous_buf_infos()[0]
    sgl_utils.setup_state_kv_args(args, pool, None, 4, None)
    assert args.state_types == [StateType.REQUEST_ROW]
    assert args.state_data_ptrs == [pd.state_buf_infos(pool)[0]]
    assert args.state_item_lens == [pd.state_buf_infos(pool)[2]]
    # the handshake compares the byte layout
    assert sgl_utils.get_pd_kv_layout(pool) == pool.atom_cache.geometry.layout_id
    assert all(
        len(getattr(args, name)) == 1
        for name in (
            "state_data_lens",
            "state_dim_per_tensor",
            "state_conv_shard_groups",
            "state_slice_outer_counts",
            "state_layer_ids",
        )
    )
    assert not args.mla_compression_ratios  # no PP slicing by ratio groups
    assert sgl_utils.is_mla_backend(pool)


def test_the_patch_is_idempotent_and_reaches_every_importer(pd_patch):
    patched = sgl_utils.setup_state_kv_args
    assert sgl_prefill.setup_state_kv_args is patched
    assert sgl_decode.setup_state_kv_args is patched
    init = sgl_decode.DecodePreallocQueue.__init__
    alloc = sgl_decode.DecodeReqToTokenPool.alloc
    assert init._atom_v41_pd and alloc._atom_v41_pd
    assert "max_total_num_tokens" in inspect.signature(init).parameters
    pd.install_v41_pd_patch()
    assert sgl_utils.setup_state_kv_args is patched
    assert sgl_decode.DecodePreallocQueue.__init__ is init
    assert sgl_decode.DecodeReqToTokenPool.alloc is alloc


def test_a_reused_request_id_on_a_reused_slot_reads_its_own_pages(
    pd_patch, monkeypatch
):
    monkeypatch.setattr(bridge, "_HOST_ROWS", bridge.HostPageRows())
    rows = sgl_decode.DecodeReqToTokenPool(
        size=1,
        max_context_len=1024,
        device="cpu",
        enable_memory_saver=False,
        pre_alloc_size=0,
    )

    class KV:
        req_pool_idx = None
        kv_allocated_len = 256
        holds_kv = property(lambda self: self.req_pool_idx is not None)

    def first_decode(req, page):
        """A transferred request's first graph replay: its page off the host rows."""
        (slot,) = rows.alloc([req])
        rows.write((slot, slice(0, 256)), torch.arange(256, dtype=torch.int32) + page)
        view = SimpleNamespace(
            batch_size=1,
            num_padding=0,
            seq_lens_cpu=torch.tensor([200]),
            req_pool_indices=torch.tensor([slot]),
            atom_v41_req_pool_indices_cpu=[slot],
            atom_v41_rids=["same-id"],
        )
        bridge.build_v41_graph_replay_batch(view, rows.req_to_token, 256)
        return slot, bridge._HOST_ROWS.lookup([slot], ["same-id"], [1])[0].tolist()

    old, new = SimpleNamespace(kv=KV()), SimpleNamespace(kv=KV())
    assert first_decode(old, 3 * 256) == (1, [3])
    # a request that keeps its slot keeps its copy
    rows.alloc([old])
    assert bridge._HOST_ROWS.lookup([1], ["same-id"], [1]) is not None
    rows.free(old)
    assert first_decode(new, 5 * 256) == (1, [5])


def test_a_non_pd_launch_installs_nothing(real_modules, monkeypatch):
    from sglang.srt import runtime_context

    monkeypatch.setattr(
        runtime_context,
        "get_disagg",
        lambda: SimpleNamespace(disaggregation_mode="null"),
    )
    before = sgl_utils.setup_state_kv_args
    pd.install_v41_pd_patch()
    assert sgl_utils.setup_state_kv_args is before


def test_the_decode_queue_keeps_the_full_token_capacity_for_the_proxy_pool(
    real_modules, pool_pair
):
    class Queue:
        def __init__(self, token_to_kv_pool, max_total_num_tokens):
            self.token_to_kv_pool = token_to_kv_pool
            # the hybrid-SWA clamp with the 0 SWA tokens the proxy sizing reports
            self.max_total_num_tokens = min(max_total_num_tokens, 0)

    _, pool, _ = pool_pair("bf16")
    pd.restore_decode_capacity(Queue)
    assert Queue(pool, 1234).max_total_num_tokens == 1234
    assert Queue(SimpleNamespace(), 1234).max_total_num_tokens == 0
    patched = Queue.__init__
    pd.restore_decode_capacity(Queue)
    assert Queue.__init__ is patched


def test_the_pool_sizing_counts_a_decode_servers_extra_slots(real_modules, monkeypatch):
    from sglang.srt import runtime_context

    geometry = _small_geometry("bf16")
    _install_builder(monkeypatch, geometry)
    monkeypatch.setattr(
        runtime_context, "get_schedule", lambda: SimpleNamespace(max_running_requests=4)
    )

    def sized(mode, extra):
        monkeypatch.setattr(
            runtime_context,
            "get_disagg",
            lambda: SimpleNamespace(
                disaggregation_mode=mode, disaggregation_decode_extra_slots=extra
            ),
        )
        kvc = SimpleNamespace(
            page_size=256, model_config=SimpleNamespace(context_len=4096)
        )
        configurator = bridge._make_pool_configurator_cls()(kvc)
        budget = 64 * int(geometry.paged_bytes)
        return (
            configurator.extra_slots,
            configurator.calculate_pool_sizes(budget, 256).max_total_num_tokens,
        )

    plain_extra, plain_tokens = sized("null", 8)
    decode_extra, decode_tokens = sized("decode", 8)
    prefill_extra, prefill_tokens = sized("prefill", 8)
    assert (plain_extra, decode_extra, prefill_extra) == (0, 8, 0)
    assert decode_tokens < plain_tokens == prefill_tokens
    assert pd.decode_extra_slots(SimpleNamespace(disaggregation_mode="decode")) == 0
    assert (
        pd.decode_extra_slots(
            SimpleNamespace(
                disaggregation_mode="decode", disaggregation_decode_extra_slots=None
            )
        )
        == 0
    )


# ---------------------------------------------------------------------------
# The byte check
# ---------------------------------------------------------------------------


class _Scheduler:
    """What the hooks read of an SGLang scheduler: one request row, three pages."""

    def __init__(self, pool):
        table = torch.zeros(4, 1024, dtype=torch.int64)
        table[2, :600] = torch.arange(600) % 256 + (torch.arange(600) // 256 + 1) * 256
        self.req_to_token_pool = SimpleNamespace(req_to_token=table)
        self.token_to_kv_pool_allocator = SimpleNamespace(
            page_size=256, get_kvcache=lambda: pool
        )


def _request(rid, room):
    return SimpleNamespace(
        rid=rid,
        bootstrap_room=room,
        bootstrap_host="prefill.example",
        origin_input_ids=list(range(600)),
        kv=SimpleNamespace(req_pool_idx=2),
    )


@pytest.fixture
def check_dir(tmp_path, monkeypatch, real_modules):
    from sglang.srt import runtime_context

    monkeypatch.setenv(verify.PD_VERIFY_ENV, str(tmp_path))
    monkeypatch.setenv(verify.PD_VERIFY_MODE_ENV, "late")
    (tmp_path / "ENABLE").touch()
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        runtime_context, "get_parallel", lambda: SimpleNamespace(tp_rank=0)
    )
    monkeypatch.setattr(
        runtime_context,
        "get_disagg",
        lambda: SimpleNamespace(disaggregation_transfer_backend="mooncake"),
    )
    monkeypatch.setattr(verify, "_LATE", {})
    return tmp_path


def test_hashes_catch_a_changed_byte_and_ignore_the_physical_row():
    source = torch.arange(64, dtype=torch.float32).reshape(4, 16)
    destination = torch.zeros(6, 16)
    destination[5] = source[2]
    expected = verify._hash_rows(source, torch.tensor([2]))
    assert verify._hash_rows(destination, torch.tensor([5])) == expected
    destination[5, 15] += 1
    assert verify._hash_rows(destination, torch.tensor([5])) != expected


def test_the_mode_is_sync_unless_late_and_an_unknown_mode_is_refused(monkeypatch):
    monkeypatch.delenv(verify.PD_VERIFY_MODE_ENV, raising=False)
    assert verify.verify_mode() == "sync"
    monkeypatch.setenv(verify.PD_VERIFY_MODE_ENV, "late")
    assert verify.verify_mode() == "late"
    monkeypatch.setenv(verify.PD_VERIFY_MODE_ENV, "later")
    with pytest.raises(ValueError, match="sync or late"):
        verify.verify_mode()


def test_the_check_runs_only_while_the_enable_file_exists(check_dir):
    assert verify.verify_enabled()
    (check_dir / "ENABLE").unlink()
    assert not verify.verify_enabled()


def test_late_mode_pairs_a_request_across_the_two_sides(check_dir, pool_pair):
    _, pool, _ = pool_pair("fp8")
    scheduler = _Scheduler(pool)
    prefill_request, decode_request = _request("p", 777), _request("d", 777)
    verify.note_send(scheduler, prefill_request)
    # recorded at the send, nothing hashed yet, the send is not delayed
    assert verify._LATE["p"][2].tolist() == [1, 2, 3] and verify._LATE["p"][3] == 2
    assert not list(check_dir.glob("*.prefill.json"))
    verify.flush_done(scheduler, [prefill_request])
    assert "p" not in verify._LATE
    verify.verify_request(scheduler, decode_request, "decode")
    paired = verify.compare_records(check_dir)
    assert paired["pairs"] == 1 and not paired["mismatching"]
    assert not paired["unpaired_prefill"] and not paired["unpaired_decode"]
    record = json.loads((check_dir / "777.tp0.decode.json").read_text())
    kv, state = pd.pd_regions(pool.atom_cache)
    assert len(record["records"]) == len(kv) + len(state)
    assert record["mode"] == "late" and "matched" not in record


def test_late_mode_flags_the_region_that_changed_after_the_send(check_dir, pool_pair):
    _, pool, _ = pool_pair("fp8")
    scheduler = _Scheduler(pool)
    prefill_request, decode_request = _request("p", 778), _request("d", 778)
    kv, _state = pd.pd_regions(pool.atom_cache)
    name, tensor = kv[1]
    verify.note_send(scheduler, prefill_request)
    verify.verify_request(scheduler, decode_request, "decode")  # as received
    tensor[2].view(torch.uint8)[3] ^= 0xFF  # the source page changes after the send
    verify.flush_done(scheduler, [prefill_request])
    (bad,) = verify.compare_records(check_dir)["mismatching"]
    assert bad["regions"] == [name] and bad["room"] == 778


def test_nothing_is_recorded_while_the_check_is_off(check_dir, pool_pair):
    _, pool, _ = pool_pair("bf16")
    (check_dir / "ENABLE").unlink()
    scheduler = _Scheduler(pool)
    verify.note_send(scheduler, _request("p", 779))
    assert "p" not in verify._LATE


def test_sync_mode_compares_on_the_decode_side(check_dir, pool_pair, monkeypatch):
    monkeypatch.setenv(verify.PD_VERIFY_MODE_ENV, "sync")
    _, pool, _ = pool_pair("bf16")
    scheduler = _Scheduler(pool)
    verify.verify_request(scheduler, _request("p", 780), "prefill")
    verify.verify_request(scheduler, _request("d", 780), "decode")
    record = json.loads((check_dir / "780.tp0.decode.json").read_text())
    assert record["matched"] is True and record["mismatches"] == []
    # a request the prefill side did not check writes nothing on the decode side
    verify.verify_request(scheduler, _request("d", 781), "decode")
    assert not (check_dir / "781.tp0.decode.json").exists()


def test_the_hooks_install_once_and_only_when_asked(
    real_modules, monkeypatch, tmp_path
):
    from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin
    from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin

    original_send = SchedulerDisaggregationPrefillMixin.send_kv_chunk
    original_poll = (
        SchedulerDisaggregationPrefillMixin.process_disagg_prefill_inflight_queue
    )
    monkeypatch.delenv(verify.PD_VERIFY_ENV, raising=False)
    verify.install_verify_hooks()
    assert SchedulerDisaggregationPrefillMixin.send_kv_chunk is original_send
    monkeypatch.setenv(verify.PD_VERIFY_ENV, str(tmp_path))
    monkeypatch.setattr(
        SchedulerDisaggregationDecodeMixin,
        "_verify_kv_checksums",
        SchedulerDisaggregationDecodeMixin._verify_kv_checksums,
    )
    monkeypatch.setattr(
        SchedulerDisaggregationPrefillMixin, "send_kv_chunk", original_send
    )
    monkeypatch.setattr(
        SchedulerDisaggregationPrefillMixin,
        "process_disagg_prefill_inflight_queue",
        original_poll,
    )
    verify.install_verify_hooks()
    hooked = SchedulerDisaggregationPrefillMixin.send_kv_chunk
    assert getattr(hooked, "_atom_v41_hooks", False)
    verify.install_verify_hooks()
    assert SchedulerDisaggregationPrefillMixin.send_kv_chunk is hooked
