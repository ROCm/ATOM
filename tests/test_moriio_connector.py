# SPDX-License-Identifier: MIT
# Copyright (C) 2026-2027, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026-2027 ATOM Project Contributors

"""Unit tests for the MoRIIO KV connector's transfer bookkeeping.

The connector module pulls in aiter, which resolves the gfx arch while
importing, so it only loads where aiter does; its behavioural tests are in
``tests/compile_only/test_moriio_connector.py``. So that the CPU lane still catches these
regressions, the pure-Python functions are also lifted out of the source and
executed on their own here, and the rest is asserted against the source.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONNECTOR = ROOT / "atom/kv_transfer/disaggregation/moriio/moriio_connector.py"
COMMON = ROOT / "atom/kv_transfer/disaggregation/moriio/moriio_common.py"


def load_function(
    path: Path, name: str, namespace: dict | None = None, *, cls: str | None = None
):
    """Execute one top-level function, or one method of class `cls`, from a
    module we cannot import, as a plain function."""
    body = ast.parse(path.read_text()).body
    if cls is not None:
        classes = [n for n in body if isinstance(n, ast.ClassDef) and n.name == cls]
        body = classes[0].body if classes else []
    for node in body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            scope: dict = dict(namespace or {})
            # Our own source, lifted so the CPU lane can run it.
            code = compile(ast.Module([node], []), str(path), "exec")
            exec(code, scope)  # noqa: S102
            return scope[name]
    raise AssertionError(f"{cls + '.' if cls else ''}{name} not found in {path}")


class RemotePrefillLookupTest(unittest.TestCase):
    """The consumer's lookup keeps answering until its receive is queued."""

    @classmethod
    def setUpClass(cls):
        import logging

        namespace = {"logger": logging.getLogger("atom")}
        scheduler = "MoRIIOConnectorScheduler"
        cls.lookup = staticmethod(
            load_function(CONNECTOR, "get_num_new_matched_tokens", cls=scheduler)
        )
        cls.after_alloc = staticmethod(
            load_function(
                CONNECTOR, "update_state_after_alloc", namespace, cls=scheduler
            )
        )

    def test_a_held_back_request_is_still_a_remote_load(self):
        import types

        # The consumer's mode and paging too, which a kept-prefix receive reads.
        sched = types.SimpleNamespace(
            is_producer=False,
            transfer_id_to_request_id={},
            request_id_to_transfer_id={},
            _reqs_need_recv={},
            transfer_mode="write",
            block_size=4,
            dcp_size=1,
            hash_block_size=4,
            _same_page_geometry=lambda params: True,
        )
        seq = types.SimpleNamespace(
            id=7,
            prompt_token_ids=[1, 2, 3],
            block_table=[4],
            state_slot=-1,
            num_cached_tokens=0,
            kv_transfer_params={"do_remote_prefill": True, "transfer_id": 7},
        )
        # Held back after the first yes (a full running set), asked again.
        self.assertEqual(self.lookup(sched, seq), (3, True))
        self.assertEqual(self.lookup(sched, seq), (3, True))
        self.after_alloc(sched, seq)
        self.assertEqual(self.lookup(sched, seq), (0, False))
        self.assertIn(7, sched._reqs_need_recv)


class PortOffsetTest(unittest.TestCase):
    """Side-channel ports must not collide across DP ranks."""

    @classmethod
    def setUpClass(cls):
        cls.get_port_offset = staticmethod(load_function(COMMON, "get_port_offset"))

    def test_tp_size_strides_the_dp_ranks_apart(self):
        offset = self.get_port_offset
        self.assertEqual(offset(0, 0, 8), 0)
        self.assertEqual(offset(0, 7, 8), 7)
        # Without the stride, dp1/tp0 would land on dp0/tp1's port.
        self.assertEqual(offset(1, 0, 8), 8)
        self.assertEqual(offset(2, 3, 4), 11)

    def test_every_rank_of_a_two_dp_group_is_unique(self):
        offset = self.get_port_offset
        ports = [offset(dp, tp, 8) for dp in range(2) for tp in range(8)]
        self.assertEqual(len(set(ports)), 16)

    def test_default_tp_size_still_collides(self):
        # Pinned so a caller that omits tp_size is a visible choice, not a
        # silent one.
        offset = self.get_port_offset
        self.assertEqual(offset(1, 0), offset(0, 1))


class ConnectorSourceTest(unittest.TestCase):
    """Guards that need torch or numpy to execute, pinned at the source."""

    @classmethod
    def setUpClass(cls):
        cls.source = CONNECTOR.read_text()

    def segment(self, name: str) -> str:
        tree = ast.parse(self.source)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return ast.get_source_segment(self.source, node) or ""
        raise AssertionError(f"{name} not found")

    def test_every_port_offset_call_passes_a_size(self):
        tree = ast.parse(self.source)
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "get_port_offset"
        ]
        # Side channel, read notify, early-failure notify, handshake, write
        # request, write report.
        self.assertEqual(len(calls), 6)
        for call in calls:
            self.assertEqual(len(call.args), 3, ast.unparse(call))

    def test_a_short_remote_list_is_caught_before_the_pairing(self):
        body = self.segment("_read_blocks")
        guard = body.index("self._source_covers(")
        pairing = body.index("self._group_offsets(")
        # The pairing silently drops the tail, which costs the end of the
        # prompt's KV and surfaces only as degenerate decode output.
        self.assertLess(guard, pairing)
        self.assertIn("raise ValueError", self.segment("_source_covers"))
        self.assertIn(
            "zip(local_block_ids, remote_block_ids)", self.segment("_group_offsets")
        )

    def test_a_short_source_is_caught_on_both_ends_of_a_push(self):
        # The consumer refuses before asking, the producer before writing.
        self.assertIn("self._source_covers(", self.segment("_request_write"))
        body = self.segment("_write_blocks")
        self.assertLess(
            body.index("self._source_covers("), body.index("self._group_offsets(")
        )

    def test_layer_shapes_are_checked_against_the_offset_source(self):
        self.assertIn("other.shape != cache_tensor.shape", self.segment("_kv_layout"))
        # Both directions take their offsets from the same checked layout.
        self.assertIn("self._kv_layout()", self.segment("_read_blocks"))
        self.assertIn("self._kv_layout()", self.segment("_write_blocks"))

    def test_the_listener_routes_both_write_messages(self):
        body = self.segment("_handshake_listener")
        self.assertIn("MoRIIOConstants.WRITE_REQ", body)
        self.assertIn("MoRIIOConstants.WRITE_DONE", body)
        # The listener thread must not touch the RDMA engine.
        self.assertIn("self._write_requests.put(", body)
        self.assertNotIn("_write_blocks", body)

    def test_a_bad_write_frame_cannot_kill_the_listener(self):
        body = self.segment("_handshake_listener")
        writes = body[body.index("MoRIIOConstants.WRITE_REQ") :]
        # The same thread serves every peer's handshake, so a bad frame is
        # logged and dropped instead of raised.
        self.assertIn("Dropping undecodable WRITE_REQ", writes)
        self.assertIn("Dropping undecodable WRITE_DONE", writes)

    def test_get_finished_serves_pushes_before_reporting_sends(self):
        body = self.segment("get_finished")
        # A push that completes this step should free its blocks this step.
        self.assertLess(
            body.index("self._service_write_requests()"),
            body.index("done_sending, self.done_sending = self.done_sending, set()"),
        )
        # Consumer reports feed the same verify pass as finished reads.
        self.assertLess(
            body.index("self._collect_write_reports("),
            body.index("self._verify_landed(req_id)"),
        )

    def test_start_load_kv_never_waits_for_a_handshake(self):
        body = self.segment("start_load_kv")
        # It runs on the worker's busy loop; get_finished issues the read.
        self.assertNotIn("_ready_requests.get", body)
        self.assertIn("self._awaiting_handshake[req_id] =", body)
        self.assertIn("self._issue_ready_reads()", self.segment("get_finished"))

    def test_handshake_guard_uses_the_dp_suffixed_id(self):
        body = self.segment("start_load_kv")
        # _remote_agents is keyed by the dp-suffixed id, so testing the bare
        # engine id would re-run the handshake for every request.
        self.assertIn("known = peer in self._remote_agents", body)
        self.assertNotIn("remote_engine_id in self._remote_agents", body)

    def test_handshake_wait_is_bounded(self):
        body = self.segment("_issue_ready_reads")
        self.assertIn("now >= deadline", body)
        self.assertIn("self._fail_before_transfer(req_id, meta)", body)
        self.assertIn("zmq.RCVTIMEO", self.segment("_execute_handshake"))

    def test_write_mode_refuses_a_zero_hold(self):
        body = self.segment("__init__")
        self.assertIn("ATOM_PD_FAILED_WRITE_HOLD_S <= 0", body)
        self.assertIn("raise ValueError", body)

    def test_registration_uses_the_transfer_layout(self):
        self.assertIn("self._kv_layout()", self.segment("register_kv_caches"))

    def test_done_sending_is_swapped_under_its_lock(self):
        for name in ("get_finished", "_handshake_listener", "_finish_write"):
            self.assertIn("with self._done_sending_lock:", self.segment(name), name)

    def test_unimplemented_transfer_subsets_are_not_ignored(self):
        body = self.segment("_rejects_transfer_subset")
        self.assertIn("num_computed_blocks", body)
        self.assertIn("src_block_skip_factor", body)
        for path in ("_issue_read_for_req", "_request_write"):
            caller = self.segment(path)
            self.assertIn("self._rejects_transfer_subset(", caller, path)
            self.assertIn("_fail_before_transfer", caller, path)

    def test_a_rejected_request_does_not_take_down_the_rank(self):
        body = self.segment("_issue_read_for_req")
        # start_load_kv runs on the worker's busy_loop, so an escaping exception
        # takes down the async proc of the rank, not just the request.
        self.assertIn("except Exception:", body)
        self.assertNotIn("raise ValueError", body)
        # And the failure has to reach the scheduler, or the request hangs.
        self.assertIn("_failed_before_read", self.segment("get_finished"))

    def test_remote_descriptors_are_compared_against_our_own(self):
        body = self.segment("_get_or_build_sessions")
        # Echoed-back descriptors make every read a local copy that reports
        # SUCCESS while the destination never changes.
        self.assertIn("local_metas == remote_metas", body)
        check = body[body.index("local_metas == remote_metas") :]
        self.assertIn("raise ValueError", check[:200])

    def test_env_vars_are_defined_and_documented(self):
        self.assertNotIn("os.environ", self.source)
        defined = (ROOT / "atom/utils/envs.py").read_text()
        documented = (ROOT / "docs/environment_variables.md").read_text()
        for suffix in ("MODE", "HANDSHAKE_TIMEOUT_S", "WRITE_TIMEOUT_S", "VERIFY"):
            name = f"ATOM_MORIIO_{suffix}"
            self.assertIn(f"envs.{name}", self.source)
            self.assertIn(f'"{name}"', defined)
            self.assertIn(f"**{name}**", documented)

    def test_engine_key_is_unique_per_process(self):
        # MoRI reuses the queue pairs of a key it knows, so a restarted peer
        # has to come back under a new one.
        self.assertIn("uuid.uuid4()", self.segment("__init__"))

    def test_verify_mode_is_opt_in(self):
        self.assertIn("envs.ATOM_MORIIO_VERIFY", self.source)
        body = self.segment("get_finished")
        # Digesting under the wrapper lock would serialise the step loop
        # against every in-flight transfer.
        self.assertIn("if self._verify_kv:", body)
        self.assertIn("_verify_landed", body)

    def test_verify_failure_is_reported_as_an_error(self):
        body = self.segment("_verify_landed")
        self.assertIn("logger.error", body)
        self.assertIn("unchanged", body)

    def test_per_request_state_never_joins_the_block_layout(self):
        body = self.segment("register_kv_caches")
        # Chunked as blocks, a slot-addressed tensor would be pushed to block
        # offsets, and `_kv_layout` refuses the mixed model outright.
        self.assertLess(
            body.index('getattr(kv_cache, "per_request_state", False)'),
            body.index("chunk_tensor_for_rdma("),
        )
        self.assertIn("self._register_state(layer_name, kv_cache)", body)

    def test_pools_with_extra_page_regions_register_as_regions(self):
        body = self.segment("register_kv_caches")
        # Layer by layer, MiniMax-M3's fp8 scales and indexer keys stay behind.
        route = body.index("if _moves_as_regions(kv_caches, transfer_tensors):")
        self.assertLess(route, body.index("self._register_regions(transfer_tensors)"))
        self.assertLess(route, body.index("chunk_tensor_for_rdma("))

    def test_a_read_mode_consumer_refuses_regions_before_registering(self):
        body = self.segment("_register_regions")
        # A MiniMax-M3 decode left at the default read mode stops at startup.
        refusal = body.index('self.transfer_mode != "write"')
        self.assertIn("moriio_mode=write", body[refusal:])
        self.assertLess(refusal, body.index("register_local_buffer("))

    def test_state_is_checked_before_any_block_is_written(self):
        body = self.segment("_write_blocks")
        self.assertLess(
            body.index("self._state_writes(request, engine_id)"),
            body.index("write_remote_data_status("),
        )


class MergeContiguousBlocksTest(unittest.TestCase):
    """The offset merger is pure numpy, so it can run wherever numpy exists."""

    @classmethod
    def setUpClass(cls):
        np = __import__("importlib").util.find_spec("numpy")
        if np is None:
            raise unittest.SkipTest("numpy is not installed in this lane")
        import numpy

        tree = ast.parse(CONNECTOR.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == (
                "merge_contiguous_blocks"
            ):
                node.decorator_list = []
                node.args.args = [a for a in node.args.args if a.arg != "self"]
                scope = {"np": numpy}
                code = compile(ast.Module([node], []), "<merge>", "exec")
                exec(code, scope)  # noqa: S102
                cls.merge = staticmethod(scope["merge_contiguous_blocks"])
                return
        raise AssertionError("merge_contiguous_blocks not found")

    def test_adjacent_blocks_collapse_into_one(self):
        local, remote, sizes = self.merge([0, 100, 200], [0, 100, 200], [100, 100, 100])
        self.assertEqual((local, remote, sizes), ([0], [0], [300]))

    def test_a_gap_keeps_the_segments_apart(self):
        local, _remote, sizes = self.merge(
            [0, 100, 300], [0, 100, 300], [100, 100, 100]
        )
        self.assertEqual(local, [0, 300])
        self.assertEqual(sizes, [200, 100])

    def test_remote_discontinuity_prevents_a_merge(self):
        _local, _remote, sizes = self.merge([0, 100], [0, 500], [100, 100])
        self.assertEqual(sizes, [100, 100])

    def test_length_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            self.merge([0, 100], [0], [100, 100])

    def test_empty_input(self):
        self.assertEqual(self.merge([], [], []), ([], [], []))


class MovesAsRegionsTest(unittest.TestCase):
    """Which pools register as regions, and which are refused, on the CPU lane."""

    @classmethod
    def setUpClass(cls):
        def constant(name):
            (node,) = [
                n
                for n in ast.parse(CONNECTOR.read_text()).body
                if ast.unparse(n).startswith(f"{name} = ")
            ]
            return frozenset(ast.literal_eval(node.value.args[0]))

        namespace = {
            "Any": object,
            "_REGION_MHA_FIELDS": constant("_REGION_MHA_FIELDS"),
            "_REGION_INDEX_DTYPES": constant("_REGION_INDEX_DTYPES"),
            "_unit_field": load_function(CONNECTOR, "_unit_field", {"Any": object}),
        }
        cls.regions = staticmethod(
            load_function(CONNECTOR, "_moves_as_regions", namespace)
        )

    @staticmethod
    def cache(k, v, **extra):
        import types

        def tensor(addr):
            return (
                None if addr is None else types.SimpleNamespace(data_ptr=lambda: addr)
            )

        return types.SimpleNamespace(k_cache=tensor(k), v_cache=tensor(v), **extra)

    @staticmethod
    def tensors(*addrs, index_dtype="torch.float8_e4m3fn", **fields):
        """PAGE units at `addrs`, with no unit spec, then at each of `fields`'
        addresses with that `PageUnitSpec.field` in the `mha` namespace, e.g.
        `index=[500]`, or in another one, e.g. `**{"draft.k_scale": [700]}`.
        Index units are stored as `index_dtype`, the others as fp32."""
        import types

        def page(addr, field=None):
            namespace, _, name = field.rpartition(".") if field else ("", "", field)
            return types.SimpleNamespace(
                region=types.SimpleNamespace(
                    base_addr=addr, semantic_role=f"plane_{addr}"
                ),
                unit_spec=(
                    None
                    if field is None
                    else types.SimpleNamespace(
                        namespace=namespace or "mha",
                        field=name,
                        dtype=index_dtype if name == "index" else "torch.float32",
                    )
                ),
            )

        return types.SimpleNamespace(
            pages=tuple(page(a) for a in addrs)
            + tuple(page(a, f) for f, at in fields.items() for a in at)
        )

    def test_minimax_m3_layout_moves_as_regions(self):
        # Two layers' K and V, their fp8 scales, one sparse layer's indexer keys.
        caches = {"l0": self.cache(100, 200), "l1": self.cache(300, 400)}
        tensors = self.tensors(
            100, 200, 300, 400, k_scale=[501, 503], v_scale=[502, 504], index=[600]
        )
        self.assertTrue(self.regions(caches, tensors))

    def test_plain_fp8_mha_scale_planes_are_refused_with_the_remedy(self):
        # Any other fp8 SHUFFLE pool: region mode was never run on it.
        caches = {"l0": self.cache(100, 200), "l1": self.cache(300, 400)}
        tensors = self.tensors(
            100, 200, 300, 400, k_scale=[501, 503], v_scale=[502, 504]
        )
        with self.assertRaisesRegex(
            NotImplementedError, r"plane_501.*--kv_cache_dtype bf16.*moriio_mode=write"
        ):
            self.regions(caches, tensors)

    def test_mha_indexer_keys_without_scale_planes_are_refused(self):
        # MiniMax-M3 at bf16: its indexer cache stays, so bf16 is no remedy.
        caches = {"l0": self.cache(100, 200)}
        with self.assertRaisesRegex(
            NotImplementedError, r"plane_600.*--kv_cache_dtype fp8"
        ):
            self.regions(caches, self.tensors(100, 200, index=[600]))

    def test_m3_layout_with_other_index_dtypes_is_refused(self):
        # --index-cache-dtype bf16 / fp4 / nvfp4 keep the field names.
        caches = {"l0": self.cache(100, 200)}
        for dtype in ("torch.bfloat16", "torch.uint8"):
            tensors = self.tensors(
                100, 200, k_scale=[501], v_scale=[502], index=[600], index_dtype=dtype
            )
            with self.assertRaisesRegex(
                NotImplementedError, rf"'{dtype}'.*--index-cache-dtype fp8"
            ):
                self.regions(caches, tensors)
        tensors = self.tensors(
            100,
            200,
            k_scale=[501],
            v_scale=[502],
            index=[600],
            index_dtype="torch.float8_e4m3fnuz",
        )
        self.assertTrue(self.regions(caches, tensors))

    def test_a_draft_models_scale_planes_beside_m3_fields_are_refused(self):
        # M3 with an fp8 Eagle3 draft: the draft's planes share the field names.
        caches = {"l0": self.cache(100, 200), "d0": self.cache(300, 400)}
        tensors = self.tensors(
            100,
            200,
            300,
            400,
            k_scale=[501],
            v_scale=[502],
            index=[600],
            **{"draft.k_scale": [701], "draft.v_scale": [702]},
        )
        with self.assertRaisesRegex(NotImplementedError, r"'draft\.k_scale'") as e:
            self.regions(caches, tensors)
        self.assertIn("without a speculative draft", str(e.exception))
        self.assertNotIn("--kv_cache_dtype", str(e.exception))

    def test_mha_with_an_unknown_plane_beside_m3_fields_is_refused(self):
        caches = {"l0": self.cache(100, 200)}
        tensors = self.tensors(100, 200, 700, k_scale=[501], v_scale=[502], index=[600])
        with self.assertRaisesRegex(NotImplementedError, "plane_700"):
            self.regions(caches, tensors)

    def test_second_mha_geometry_with_scale_planes_is_refused(self):
        # MiMo-V2-Flash: two head counts in one block space, each with scales.
        caches = {"full": self.cache(100, 200), "swa": self.cache(300, 400)}
        tensors = self.tensors(
            100, 200, 300, 400, k_scale=[501, 503], v_scale=[502, 504]
        )
        with self.assertRaises(NotImplementedError):
            self.regions(caches, tensors)

    def test_the_indexer_field_is_the_name_the_backend_declares(self):
        source = (ROOT / "atom/model_ops/attentions/aiter_attention.py").read_text()
        self.assertIn('EntryField("index", spec.rows', source)

    def test_real_pools_route_by_the_fields_they_publish(self):
        # The scale planes are named by MhaKvPool.transfer_pages, not by this
        # file, so renaming one fails here instead of refusing M3 at startup.
        import types

        import torch

        from atom.kv_transfer.disaggregation.types import KVTransferTensors
        from atom.model_ops.attentions.mha_kv_pool import MhaKvPool
        from atom.model_ops.attentions.pool_layout.entry_arena import EntryField

        fp8 = torch.float8_e4m3fnuz

        geometry = {"layers": 4, "num_kv_heads": 1, "head_dim": 128, "block_size": 128}
        index_rows = 3

        def pool_pages(namespace, kv_dtype, index_dtype, caches):
            extra = (
                (EntryField("index", index_rows, (128 * 128,), torch.uint8),)
                if index_dtype
                else ()
            )
            pool = MhaKvPool(**geometry, kv_dtype=kv_dtype, extra_fields=extra)
            pool.allocate(2, "cpu")
            for layer in range(geometry["layers"]):
                k, v = pool.kv_views(layer)
                caches[f"{namespace}{layer}"] = types.SimpleNamespace(
                    k_cache=k, v_cache=v
                )
            return pool.transfer_pages(
                namespace,
                namespace,
                layers=list(range(geometry["layers"])),
                extra=(
                    {"index": (list(range(1, 1 + index_rows)), 128, index_dtype)}
                    if index_dtype
                    else None
                ),
            )

        def route(kv_dtype, index_dtype, draft_dtype=None):
            caches = {}
            pages = pool_pages("mha", kv_dtype, index_dtype, caches)
            if draft_dtype is not None:
                pages += pool_pages("draft", draft_dtype, None, caches)
            return self.regions(caches, KVTransferTensors(pages=pages))

        self.assertTrue(route(fp8, index_dtype=fp8))
        with self.assertRaisesRegex(NotImplementedError, "k_scale"):
            route(fp8, index_dtype=None)
        with self.assertRaisesRegex(
            NotImplementedError, r"\['index'\].*--kv_cache_dtype fp8"
        ):
            route(torch.bfloat16, index_dtype=torch.bfloat16)
        self.assertFalse(route(torch.bfloat16, index_dtype=None))
        self.assertTrue(route(fp8, index_dtype=fp8, draft_dtype=torch.bfloat16))
        with self.assertRaisesRegex(NotImplementedError, "--index-cache-dtype fp8"):
            route(fp8, index_dtype=torch.uint8)
        with self.assertRaisesRegex(NotImplementedError, r"'draft\.k_scale'"):
            route(fp8, index_dtype=fp8, draft_dtype=fp8)

    def test_mha_whose_pages_are_its_k_and_v_keeps_the_block_path(self):
        caches = {"l0": self.cache(100, 200), "l1": self.cache(300, 400)}
        self.assertFalse(self.regions(caches, self.tensors(100, 200, 300, 400)))

    def test_mla_whose_pages_are_its_kv_keeps_the_block_path(self):
        caches = {"l0": self.cache(100, None), "l1": self.cache(300, None)}
        self.assertFalse(self.regions(caches, self.tensors(100, 300)))

    def test_mla_with_an_indexer_plane_is_refused(self):
        caches = {"l0": self.cache(100, None)}
        with self.assertRaisesRegex(NotImplementedError, "plane_500"):
            self.regions(caches, self.tensors(100, 500))
        with self.assertRaisesRegex(NotImplementedError, "MLA layers"):
            self.regions(caches, self.tensors(100, 500, index=[500]))

    def test_per_request_state_beside_kv_pages_keeps_the_block_path(self):
        caches = {
            "l0": self.cache(100, 200),
            "s0": self.cache(600, 700, per_request_state=True),
        }
        self.assertFalse(self.regions(caches, self.tensors(100, 200)))

    def test_per_request_state_beside_a_scale_plane_is_refused(self):
        caches = {
            "l0": self.cache(100, 200),
            "s0": self.cache(600, 700, per_request_state=True),
        }
        with self.assertRaisesRegex(NotImplementedError, "plane_500"):
            self.regions(caches, self.tensors(100, 200, 500))

    def test_a_state_tensor_does_not_cover_a_page(self):
        caches = {
            "l0": self.cache(100, 200),
            "s0": self.cache(600, 700, per_request_state=True),
        }
        with self.assertRaisesRegex(NotImplementedError, "plane_600"):
            self.regions(caches, self.tensors(100, 200, 600))

    def test_a_pool_without_paged_layers_moves_as_regions(self):
        self.assertTrue(self.regions({}, self.tensors(100)))
        state = {"s0": self.cache(600, 700, per_request_state=True)}
        self.assertTrue(self.regions(state, None))

    def test_no_published_pages_keeps_the_block_path(self):
        caches = {"l0": self.cache(100, 200)}
        self.assertFalse(self.regions(caches, None))
        self.assertFalse(self.regions(caches, self.tensors()))


class RegionPlanTest(unittest.TestCase):
    """Pair local and remote regions on the CPU lane."""

    @classmethod
    def setUpClass(cls):
        import dataclasses
        import json

        import numpy

        from atom.kv_transfer.disaggregation.types import KVTransferRegion

        tree = ast.parse(CONNECTOR.read_text())
        classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
        wanted = {"_remote_regions", "_region_plan", "merge_contiguous_blocks"}
        methods = [
            n
            for n in classes["MoRIIOConnector"].body
            if isinstance(n, ast.FunctionDef) and n.name in wanted
        ]
        scope = {
            "Any": object,
            "EngineId": str,
            "KVTransferRegion": KVTransferRegion,
            "MAX_RDMA_CHUNK_BYTES": 40,
            "dataclass": dataclasses.dataclass,
            "json": json,
            "np": numpy,
        }
        module = ast.Module([classes["_Region"], *methods], [])
        exec(compile(module, "<regions>", "exec"), scope)  # noqa: S102
        cls.json = json
        cls.Region = scope["_Region"]
        cls.Planner = type("Planner", (), {name: scope[name] for name in wanted})
        cls.local = [
            cls.Region("page.0.kv", "page", 0, 80, 10, False, 40),
            cls.Region("slot.0.swa", "slot", 0, 80, 10, True, 40),
        ]

    def make(self, remote_regions):
        import types

        conn = self.Planner()
        conn._regions = self.local
        layout = self.json.dumps([r.layout() for r in remote_regions])
        conn.remote_moriio_metadata = {
            "decode": types.SimpleNamespace(region_layout=layout)
        }
        conn._region_session = lambda _engine, ri, lc, rc: (ri, lc, rc)
        return conn

    def test_pairs_page_and_reverse_slot_regions(self):
        request = {
            "src_block_ids": [3, 4],
            "dst_block_ids": [0, 5],
            "src_slot_index": 0,
            "dst_slot_index": 5,
        }
        fewer_slots = self.Region("slot.0.swa", "slot", 0, 60, 10, True, 40)
        self.assertEqual(
            self.make([self.local[0], fewer_slots])._region_plan(request, "decode"),
            [
                ((0, 0, 0), [30], [0], [10]),
                ((0, 1, 1), [0], [10], [10]),
                ((1, 1, 0), [30], [0], [10]),
            ],
        )

    def test_rejects_a_different_region_unit(self):
        other = self.Region("page.0.kv", "page", 0, 80, 20, False, 40)
        with self.assertRaises(ValueError):
            self.make([other, self.local[1]])._remote_regions("decode")

    def test_of_keeps_each_unit_inside_one_chunk(self):
        import types

        region = types.SimpleNamespace(
            unit_bytes=10, total_bytes=80, base_addr=1000, reverse_indexed=False
        )
        built = self.Region.of("page.0.kv", "page", region)
        chunks = built.chunks()
        self.assertEqual(sum(size for _, size in chunks), built.total)
        for ptr, size in chunks:
            self.assertEqual((ptr - built.base) % built.unit, 0)
            self.assertEqual(size % built.unit, 0)

    def test_of_rejects_a_unit_over_the_rdma_limit(self):
        import types

        region = types.SimpleNamespace(
            unit_bytes=41, total_bytes=41, base_addr=0, reverse_indexed=False
        )
        with self.assertRaises(ValueError):
            self.Region.of("page.0.kv", "page", region)

    def test_of_rejects_a_partial_unit(self):
        import types

        region = types.SimpleNamespace(
            unit_bytes=10, total_bytes=85, base_addr=0, reverse_indexed=True
        )
        with self.assertRaises(ValueError):
            self.Region.of("slot.0.swa", "slot", region)


if __name__ == "__main__":
    unittest.main()
