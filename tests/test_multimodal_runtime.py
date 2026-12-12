# SPDX-License-Identifier: MIT
"""Independent scatter oracle plus scheduler/worker lease lifecycle tests."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter, stubbed_aiter
from conftest import MockConfig

# `engine_core` reaches `async_proc`, which needs a real AITER build at import
# time; a CPU runner has none.
with stubbed_aiter():
    from atom.model_engine.engine_core import EngineCore
    from atom.model_engine.multimodal_runtime import (
        VisionEmbeddingCache,
        embed_multimodal_batch,
    )
    from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
    from atom.model_engine.sequence import Sequence, SequenceStatus
    from atom.sampling_params import SamplingParams


def payload(seed=9):
    return {
        "cache_seed": seed,
        "embedding_spans": ((3, 5), (12, 4)),
        "pixel_values": torch.arange(18).view(9, 2).float(),
        "image_grid_thw": torch.tensor([[1, 2, 2], [1, 1, 2]]),
    }


class VisionModel:
    def embed_input_ids(self, ids):
        return ids[:, None].expand(-1, 2).float().clone()

    def get_vision_embeddings(self, values, grids):
        return values + 100


@pytest.mark.parametrize("width", [1, 2, 3, 4, 7, 13])
def test_every_image_boundary_scatter_and_reorder(width):
    cache = VisionEmbeddingCache()
    model = VisionModel()
    data = payload()
    full_ids = torch.full((19,), 77)
    expected = model.embed_input_ids(full_ids)
    expected[3:8] = data["pixel_values"][:5] + 100
    expected[12:16] = data["pixel_values"][5:] + 100
    # Both requests share one encoding while their rows are reordered every
    # step. Real and stray placeholder IDs are deliberately identical.
    for start in range(0, len(full_ids), width):
        length = min(width, len(full_ids) - start)
        order = [10, 11] if start % 2 else [11, 10]
        descriptor = (
            data
            if start == 0
            else {
                k: v
                for k, v in data.items()
                if k not in ("pixel_values", "image_grid_thw")
            }
        )
        batch = SimpleNamespace(
            req_ids=order,
            num_scheduled_tokens=[length] * 2,
            context_lens=[start + length] * 2,
            multimodal_data={i: descriptor for i in order},
        )
        actual = embed_multimodal_batch(
            model,
            cache,
            full_ids[start : start + length].repeat(2),
            batch,
            "cpu",
            torch.float32,
        )
        torch.testing.assert_close(
            actual, expected[start : start + length].repeat(2, 1), rtol=0, atol=0
        )
    assert cache.encodes == 2 and len(cache.entries) == 1
    cache.release([10])
    assert len(cache.entries) == 1
    cache.release([11])
    assert not cache.entries and not cache.leases


def test_missing_lease_or_changed_live_identity_fails():
    cache = VisionEmbeddingCache()
    data = payload()
    descriptor = {k: v for k, v in data.items() if k != "pixel_values"}
    with pytest.raises(RuntimeError, match="lease missing"):
        cache.acquire(3, descriptor, lambda _: None)
    cache.acquire(3, data, lambda d: d["pixel_values"])
    with pytest.raises(ValueError, match="change its image identity"):
        cache.acquire(3, payload(10), lambda d: d["pixel_values"])
    cache.release([3, 3, 99])
    assert not cache.entries


def test_scheduler_ack_retry_preempt_abort_and_no_decode_payload():
    config = MockConfig(
        max_num_batched_tokens=6,
        max_model_len=128,
        num_kvcache_blocks=100,
        enable_chunked_prefill=True,
    )
    scheduler = Scheduler(config)
    seq = Sequence(
        [77] * 19,
        4,
        SamplingParams(temperature=0, max_tokens=2),
        multimodal_data=payload(),
    )
    scheduler.add(seq)
    batch, _ = scheduler.schedule()
    assert batch.total_tokens_num == 6
    assert "pixel_values" in batch.multimodal_data[seq.id]
    assert seq.multimodal_data is not None and not seq.multimodal_cache_ready
    # An output-free middle chunk still acknowledges successful encoding.
    scheduler.postprocess(
        list(scheduler.running),
        ScheduledBatchOutput([], [], None, None, None),
        batch=batch,
    )
    assert seq.multimodal_cache_ready
    scheduler.running.remove(seq)
    assert scheduler.preempt(seq)
    retry, _ = scheduler.schedule()
    assert retry.num_cached_tokens[0] == 0
    assert "pixel_values" not in retry.multimodal_data[seq.id]
    assert seq.multimodal_data["pixel_values"] is not None
    scheduler.postprocess(
        list(scheduler.running),
        ScheduledBatchOutput([], [], None, None, None),
        batch=retry,
    )
    seq.status = SequenceStatus.ABORTED
    finished = scheduler.postprocess(
        list(scheduler.running), ScheduledBatchOutput([], [], None, None, None)
    )
    assert finished == [seq]
    assert seq.multimodal_data is None
    calls = []
    core = EngineCore.__new__(EngineCore)
    core._release_attention_requests = False
    core.runner_mgr = SimpleNamespace(call_func=lambda *args: calls.append(args))
    core._release_request_resources(finished)
    assert calls == [("release_requests", [], [seq.id], [])]


def test_different_images_do_not_share_published_prefix():
    from atom.model_engine.block_manager import BlockManager

    manager = BlockManager(
        MockConfig(enable_prefix_caching=True, num_kvcache_blocks=100)
    )
    first = Sequence([77] * 20, 4, multimodal_data=payload(10))
    assert manager.allocate(first, 0)
    manager.hash_blocks(first, 20)
    same = Sequence([77] * 20, 4, multimodal_data=payload(10))
    other = Sequence([77] * 20, 4, multimodal_data=payload(11))
    assert manager.can_allocate(same) > 0
    assert manager.can_allocate(other) == 0


def test_prefill_ack_omits_media_and_decode_has_no_payload():
    config = MockConfig(
        max_num_batched_tokens=6,
        max_model_len=128,
        num_kvcache_blocks=100,
        enable_chunked_prefill=True,
    )
    scheduler = Scheduler(config)
    data = payload()
    data["token_types"] = torch.zeros(19, dtype=torch.int32)
    seq = Sequence(
        [77] * 19,
        4,
        SamplingParams(temperature=0, max_tokens=2, ignore_eos=True),
        multimodal_data=data,
    )
    scheduler.add(seq)
    prefills = 0
    decoded = False
    for _ in range(10):
        if scheduler.is_finished():
            break
        batch, active = scheduler.schedule()
        if batch.total_seqs_num_prefill:
            transmitted = batch.multimodal_data[seq.id]
            assert "token_types" not in transmitted
            assert ("pixel_values" in transmitted) == (prefills == 0)
            assert ("image_grid_thw" in transmitted) == (prefills == 0)
            # The retry source survives all worker acknowledgements.
            assert seq.multimodal_data is data
            prefills += 1
        else:
            assert batch.total_seqs_num_decode == 1
            assert not batch.multimodal_data
            decoded = True
        scheduler.postprocess(
            list(active.values()),
            ScheduledBatchOutput([seq.id], [(90,)], None, None, None),
            batch=batch,
        )
    assert scheduler.is_finished() and decoded and prefills == 4
    assert seq.multimodal_data is None


def test_kimi_k3_image_prompt_longer_than_the_token_budget_is_chunked():
    # Kimi-K3 used to hand the scheduler span-less media, so an image prompt
    # longer than `max_num_batched_tokens` was rejected outright and the client
    # got an empty response (OCRBench document images at the 8192 default).
    from atom.models.kimi_k3.image_processing import build_kimi_k3_inputs

    def processor(**kwargs):
        return {
            "input_ids": torch.tensor([[9, 42, 7]]),
            "pixel_values": torch.ones(64, 3, 14, 14),
            "grid_thws": torch.tensor([[1, 4, 16]]),
        }

    atom_config = SimpleNamespace(
        multimodal_config=SimpleNamespace(
            media_placeholder_token_id=42,
            vision_config=SimpleNamespace(merge_kernel_size=[2, 2]),
        )
    )
    token_ids, data = build_kimi_k3_inputs(
        atom_config, processor, [{"role": "user", "content": []}], [object()], {}
    )
    assert token_ids == [9] + [42] * 16 + [7]
    assert data["embedding_spans"] == ((1, 16),)

    scheduler = Scheduler(
        MockConfig(
            max_num_batched_tokens=6,
            max_model_len=128,
            num_kvcache_blocks=100,
            enable_chunked_prefill=True,
        )
    )
    seq = Sequence(
        token_ids, 4, SamplingParams(temperature=0, max_tokens=2), multimodal_data=data
    )
    assert scheduler._unschedulable_reason(seq) is None
    scheduler.add(seq)
    chunks = []
    while seq.num_cached_tokens < len(token_ids):
        batch, _ = scheduler.schedule()
        assert batch.multimodal_data[seq.id]["embedding_spans"] == ((1, 16),)
        chunks.append(batch.total_tokens_num_prefill)
        scheduler.postprocess(
            list(scheduler.running),
            ScheduledBatchOutput([], [], None, None, None),
            batch=batch,
        )
    assert chunks == [6, 6, 6]


class CountingTower(VisionModel):
    def __init__(self):
        self.calls = 0

    def get_vision_embeddings(self, values, grids):
        self.calls += 1
        return super().get_vision_embeddings(values, grids)


EC_PARAMS = {
    "transport": "mooncake",
    "key": 9,
    "rows": 9,
    "dtype": "float32",
    "mooncake": {"session": "192.0.2.7:17000", "address": 64, "length": 36},
}


def run_chunks(model, cache, data, read, width=4):
    """Prefill one 19-token request in chunks; the scattered rows."""
    ids = torch.full((19,), 77)
    rows = []
    for start in range(0, len(ids), width):
        length = min(width, len(ids) - start)
        descriptor = (
            data
            if start == 0
            else {k: v for k, v in data.items() if k != "pixel_values"}
        )
        batch = SimpleNamespace(
            req_ids=[5],
            num_scheduled_tokens=[length],
            context_lens=[start + length],
            multimodal_data={5: descriptor},
        )
        rows.append(
            embed_multimodal_batch(
                model,
                cache,
                ids[start : start + length],
                batch,
                "cpu",
                torch.float32,
                read,
            )
        )
    return torch.cat(rows)


def test_encoder_rows_replace_the_tower():
    stored = -torch.arange(18).view(9, 2).float()
    reads = []

    def read(params, cache_seed, dtype):
        reads.append((params, cache_seed, dtype))
        return stored.clone()

    model = CountingTower()
    data = {**payload(), "ec_transfer_params": EC_PARAMS}
    actual = run_chunks(model, VisionEmbeddingCache(), data, read)

    assert model.calls == 0
    assert reads == [(EC_PARAMS, 9, torch.float32)]
    torch.testing.assert_close(actual[3:8], stored[:5], rtol=0, atol=0)
    torch.testing.assert_close(actual[12:16], stored[5:], rtol=0, atol=0)
    assert torch.equal(actual[:3, 0], torch.full((3,), 77.0))


def test_failed_read_runs_the_tower_once():
    reads = []
    model = CountingTower()
    data = {**payload(), "ec_transfer_params": EC_PARAMS}
    actual = run_chunks(
        model, VisionEmbeddingCache(), data, lambda *args: reads.append(args)
    )

    assert model.calls == 1 and len(reads) == 1
    torch.testing.assert_close(actual[3:8], data["pixel_values"][:5] + 100)
    torch.testing.assert_close(actual[12:16], data["pixel_values"][5:] + 100)


def test_request_without_ec_params_never_reads():
    def read(*_args):
        raise AssertionError("read without ec_transfer_params")

    model = CountingTower()
    data = payload()
    actual = run_chunks(model, VisionEmbeddingCache(), data, read)

    assert model.calls == 1
    torch.testing.assert_close(actual[3:8], data["pixel_values"][:5] + 100)


def test_read_rows_get_the_span_row_check():
    model = CountingTower()
    data = {**payload(), "ec_transfer_params": EC_PARAMS}
    with pytest.raises(ValueError, match="disagree with explicit image spans"):
        run_chunks(
            model, VisionEmbeddingCache(), data, lambda *_args: torch.zeros(8, 2)
        )
    assert model.calls == 0


def _runner(max_model_len=1000, hidden_size=6, kv_transfer_config=None):
    return SimpleNamespace(
        ec_readers={},
        device="cuda:3",
        config=SimpleNamespace(
            max_model_len=max_model_len,
            hf_config=SimpleNamespace(hidden_size=hidden_size),
            kv_transfer_config=kv_transfer_config,
        ),
    )


def _read_with(monkeypatch, create_reader, runner, *handles):
    with atom_without_aiter() as load:
        ec_transfer = load("atom.ec_transfer")
        monkeypatch.setattr(ec_transfer, "create_reader", create_reader)
        model_runner = load("atom.model_engine.model_runner")
        model_runner_cls = model_runner.ModelRunner
        runner._ec_reader = model_runner_cls._ec_reader.__get__(runner)
        return [
            model_runner_cls.read_image_embeddings(runner, h, 9, torch.bfloat16)
            for h in handles
        ]


def test_runner_builds_one_reader_per_transport_for_its_first_rows(monkeypatch):
    built = []

    class FakeReader:
        def __init__(self):
            self.answers = [torch.ones(2, 3), None]

        def get(self, handle, key, dtype):
            assert key == 9 and dtype == torch.bfloat16
            return self.answers.pop(0)

    def create_reader(transport, size_bytes, device, **options):
        built.append((transport, size_bytes, device, options))
        return FakeReader()

    kv = {"ib_device": "rocep139s0"}
    first, second = _read_with(
        monkeypatch,
        create_reader,
        _runner(kv_transfer_config=kv),
        {**EC_PARAMS, "rows": 3},
        {**EC_PARAMS, "rows": 900},
    )

    assert torch.equal(first, torch.ones(2, 3)) and second is None
    # The first request's rows of `hidden_size` bf16 values, growing to every
    # token of the longest prompt; the KV connector's HCA options go along.
    assert built == [
        (
            "mooncake",
            3 * 6 * 2,
            "cuda:3",
            {"max_bytes": 1000 * 6 * 2, "kv_transfer_config": kv},
        )
    ]


def test_runner_reader_never_starts_past_the_longest_prompt(monkeypatch):
    built = []

    class FakeReader:
        def get(self, *_args):
            return None

    def create_reader(transport, size_bytes, device, **options):
        built.append((size_bytes, options["max_bytes"]))
        return FakeReader()

    _read_with(
        monkeypatch,
        create_reader,
        _runner(max_model_len=10),
        {**EC_PARAMS, "rows": 1 << 30},
    )
    assert built == [(120, 120)]


def test_reader_that_cannot_start_falls_back_to_the_tower_once(monkeypatch, caplog):
    attempts = []

    def create_reader(transport, *_args, **_kwargs):
        attempts.append(transport)
        raise RuntimeError("Mooncake is not installed")

    runner = _runner()
    with caplog.at_level("WARNING", logger="atom"):
        got = _read_with(monkeypatch, create_reader, runner, EC_PARAMS, EC_PARAMS)

    assert got == [None, None]
    # Built once: a transport that cannot start is not retried per request.
    assert attempts == ["mooncake"] and runner.ec_readers == {"mooncake": None}
    assert "Mooncake is not installed" in caplog.text


@pytest.mark.parametrize("handle", [None, "x", {}, {"transport": 3}])
def test_handle_without_a_transport_runs_the_tower(monkeypatch, handle):
    def create_reader(*_args, **_kwargs):
        raise AssertionError("no reader for a handle without a transport")

    assert _read_with(monkeypatch, create_reader, _runner(), handle) == [None]


@pytest.mark.parametrize(
    "local, others, expect_rows",
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_ranks_take_e_rows_only_when_every_read_succeeded(
    monkeypatch, local, others, expect_rows
):
    rows = torch.ones(2, 3)
    agreed = []

    class FakeReader:
        def get(self, *_args):
            return rows if local else None

    runner = SimpleNamespace(ec_readers={"mooncake": FakeReader()})
    runner._ec_reader = lambda handle, _dtype: runner.ec_readers["mooncake"]
    with atom_without_aiter() as load:
        model_runner = load("atom.model_engine.model_runner")
        monkeypatch.setattr(model_runner, "_forward_cpu_groups", lambda: ("tp", "pcp"))

        def group_agree(ok, group):
            agreed.append((ok, group))
            return ok and others

        monkeypatch.setattr(model_runner, "group_agree", group_agree)
        got = model_runner.ModelRunner.read_image_embeddings(
            runner, EC_PARAMS, 9, torch.bfloat16
        )

    assert (got is rows) == expect_rows and (got is None) != expect_rows
    # One verdict per group, the rank's own read first.
    assert [group for _, group in agreed] == ["tp", "pcp"]
    assert agreed[0][0] == local


@pytest.mark.parametrize(
    "ec_params, accept, reaches_engine",
    [
        (None, True, False),
        (EC_PARAMS, True, True),
        # A client may reach P directly: its handle is dropped unless the
        # server was started to take them.
        (EC_PARAMS, False, False),
    ],
)
def test_chat_request_puts_ec_params_into_multimodal_data(
    monkeypatch, ec_params, accept, reaches_engine
):
    import asyncio

    import httpx

    from atom.entrypoints.openai import api_server

    seen = []

    async def generate(ids, data, _sampling, _request_id, **_kwargs):
        seen.append(data)
        yield {
            "text": "red",
            "finish_reason": "stop",
            "num_tokens_input": 3,
            "num_tokens_output": 1,
        }

    for name, value in {
        "model_name": "m",
        "_request_logger": None,
        "default_chat_template_kwargs": {},
        "reasoning_toggle": None,
        "custom_message_encoder": None,
        "tool_call_parser_cls": None,
        "tokenizer": SimpleNamespace(decode=lambda _ids, **_kw: ""),
        "_get_multimodal_processor": lambda: object(),
        "_prepare_multimodal_inputs": lambda *_args: ([1, 2, 3], payload()),
        "generate_async_multimodal": generate,
        "accept_ec_transfer_params": accept,
    }.items():
        monkeypatch.setattr(api_server, name, value)
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": [image]}],
        "ec_transfer_params": ec_params,
    }

    async def post():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api_server.app), base_url="http://test"
        ) as client:
            return await client.post("/v1/chat/completions", json=body)

    assert asyncio.run(post()).status_code == 200
    assert seen[0].get("ec_transfer_params") == (ec_params if reaches_engine else None)


def qwen3_5_payload(token_ids, image_grid_thw, seed=21):
    from atom.models.qwen3_5_vl import qwen3_5_image_spans

    spans = qwen3_5_image_spans(token_ids, torch.tensor(image_grid_thw), 42, 2)
    rows = sum(count for _, count in spans)
    return {
        "cache_seed": seed,
        "embedding_spans": spans,
        "pixel_values": torch.arange(2 * rows).view(rows, 2).float(),
        "image_grid_thw": torch.tensor(image_grid_thw),
    }


# 3 text tokens, one 1x4x8 image (8 tokens after the 2x2 merge), 5 text tokens.
QWEN3_5_IDS = [7, 8, 9] + [42] * 8 + [5, 6, 7, 8, 9]


@pytest.mark.parametrize("cached", [0, 3, 5, 10, 11, 13])
def test_qwen3_5_prefix_hit_scatters_only_the_image_rows_left_in_the_forward(cached):
    # ROCm/ATOM#2865: the whole-image merge scattered all 8 image rows into the
    # forward even when a prefix hit had already covered some (cached=5, 10) or
    # all (cached=11, 13) of them, and crashed on the shape mismatch.
    model = VisionModel()
    data = qwen3_5_payload(QWEN3_5_IDS, [[1, 4, 8]])
    full_ids = torch.tensor(QWEN3_5_IDS)
    expected = model.embed_input_ids(full_ids)
    expected[3:11] = data["pixel_values"] + 100

    length = len(QWEN3_5_IDS) - cached
    batch = SimpleNamespace(
        req_ids=[4],
        num_scheduled_tokens=[length],
        context_lens=[len(QWEN3_5_IDS)],
        multimodal_data={4: data},
    )
    actual = embed_multimodal_batch(
        model, VisionEmbeddingCache(), full_ids[cached:], batch, "cpu", torch.float32
    )
    torch.testing.assert_close(actual, expected[cached:], rtol=0, atol=0)


def qwen3_5_built_inputs():
    from atom.models.qwen3_5_vl import build_qwen_vl_inputs

    def processor(**kwargs):
        return {
            "input_ids": torch.tensor([QWEN3_5_IDS]),
            "pixel_values": torch.ones(32, 3),
            "image_grid_thw": torch.tensor([[1, 4, 8]]),
        }

    atom_config = SimpleNamespace(
        multimodal_config=SimpleNamespace(
            model_type="qwen3_5",
            image_token_id=42,
            vision_config=SimpleNamespace(spatial_merge_size=2),
        )
    )
    token_ids, data = build_qwen_vl_inputs(
        atom_config, processor, "<|image_pad|> prompt", [object()], {}
    )
    assert data["embedding_spans"] == ((3, 8),)
    assert data["atomic_prefill"] is True
    return token_ids, data


def qwen3_5_scheduler(max_num_batched_tokens):
    return Scheduler(
        MockConfig(
            max_num_batched_tokens=max_num_batched_tokens,
            max_model_len=128,
            num_kvcache_blocks=100,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
        )
    )


def run_prefills(scheduler, *seqs):
    """Schedule until every seq has prefilled its prompt; return each step's
    prefill token count per seq id."""
    for seq in seqs:
        assert scheduler._unschedulable_reason(seq) is None
        scheduler.add(seq)
    steps = []
    while any(seq.num_cached_tokens < seq.num_prompt_tokens for seq in seqs):
        batch, _ = scheduler.schedule()
        steps.append(dict(zip(batch.req_ids, batch.num_scheduled_tokens)))
        for seq in seqs:
            if seq.id in batch.multimodal_data:
                assert batch.multimodal_data[seq.id]["embedding_spans"] == ((3, 8),)
        scheduler.postprocess(
            list(scheduler.running),
            ScheduledBatchOutput([], [], None, None, None),
            batch=batch,
        )
    return steps


def test_qwen3_5_image_prompt_is_prefilled_whole_and_resumes_after_a_prefix_hit():
    # Spans fix the ROCm/ATOM#2865 prefix-hit crash, but chunking a Qwen3.5
    # image prompt waits for that repro on MI355X: no GPU test yet covers the
    # GDN state or MRoPE across a chunk boundary inside an image.
    token_ids, data = qwen3_5_built_inputs()
    params = SamplingParams(temperature=0, max_tokens=2)
    scheduler = qwen3_5_scheduler(16)
    first = Sequence(token_ids, 4, params, multimodal_data=data)
    assert scheduler._requires_atomic_prefill(first)
    assert run_prefills(scheduler, first) == [{first.id: 16}]
    # The same image again hits the published prefix, past the image's end at
    # 11: the forward holds only text and none of the image (the `[0, 2048]`
    # crash in ROCm/ATOM#2865).
    again = Sequence(token_ids, 4, params, multimodal_data=dict(data))
    assert run_prefills(scheduler, again) == [{again.id: 4}]


def test_qwen3_5_image_prompt_longer_than_the_token_budget_is_rejected():
    token_ids, data = qwen3_5_built_inputs()
    scheduler = qwen3_5_scheduler(6)
    seq = Sequence(
        token_ids, 4, SamplingParams(temperature=0, max_tokens=2), multimodal_data=data
    )
    assert "never chunked" in scheduler._unschedulable_reason(seq)


def _cached_qwen3_5_processor():
    """The real Qwen3.5 processor, when its files are in the local HF cache."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("PIL")
    pytest.importorskip("torchvision")  # the Qwen3-VL processor needs it
    try:
        return transformers.AutoProcessor.from_pretrained(
            "Qwen/Qwen3.5-0.8B", local_files_only=True
        )
    except OSError:
        pytest.skip("Qwen/Qwen3.5-0.8B is not in the local Hugging Face cache")


class MergingVisionModel(VisionModel):
    """One row per merged 2x2 patch group, as the real vision tower returns."""

    def get_vision_embeddings(self, values, grids):
        rows = int(grids.prod(-1).sum()) // 4
        return values.reshape(rows, -1)[:, :2] + 100


def test_qwen3_5_real_processor_spans_survive_every_prefix_hit():
    # ROCm/ATOM#2865 with the real HF processor instead of a stub: two images
    # of different sizes back to back, then text. For a prefix hit ending
    # before, inside, between, at the end of and past the images, the forward
    # must get exactly the image rows it still holds.
    processor = _cached_qwen3_5_processor()  # skips without its dependencies
    from PIL import Image

    from atom.models.qwen3_5_vl import build_qwen_vl_inputs

    atom_config = SimpleNamespace(
        multimodal_config=SimpleNamespace(
            model_type="qwen3_5",
            image_token_id=248056,
            vision_config=SimpleNamespace(spatial_merge_size=2),
        )
    )
    images = [Image.new("RGB", (256, 256), "red"), Image.new("RGB", (320, 256))]
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": "What differs between these?"},
            ],
        }
    ]
    token_ids, data = build_qwen_vl_inputs(
        atom_config, processor, conversation, images, {}
    )
    spans = data["embedding_spans"]
    image_positions = [i for i, t in enumerate(token_ids) if t == 248056]
    assert [p for start, count in spans for p in range(start, start + count)] == (
        image_positions
    )
    merged = [int(n) // 4 for n in data["image_grid_thw"].prod(-1).tolist()]
    assert [count for _, count in spans] == merged

    model = MergingVisionModel()
    full_ids = torch.tensor(token_ids)
    rows = model.get_vision_embeddings(
        data["pixel_values"].float(), data["image_grid_thw"]
    )
    expected = model.embed_input_ids(full_ids)
    expected[image_positions] = rows
    (first, first_count), (second, second_count) = spans
    for cached in sorted(
        {
            first - 1,
            first + first_count // 2,
            second,
            second + second_count - 1,
            second + second_count,
            len(token_ids) - 1,
        }
    ):
        batch = SimpleNamespace(
            req_ids=[4],
            num_scheduled_tokens=[len(token_ids) - cached],
            context_lens=[len(token_ids)],
            multimodal_data={4: data},
        )
        actual = embed_multimodal_batch(
            model,
            VisionEmbeddingCache(),
            full_ids[cached:],
            batch,
            "cpu",
            torch.float32,
        )
        torch.testing.assert_close(actual, expected[cached:], rtol=0, atol=0)


class LeasedRunners:
    """One stage's runners: `release_multimodal_requests` reaches a real cache."""

    def __init__(self, *seqs):
        self.cache = VisionEmbeddingCache()
        for seq in seqs:
            data = {**payload(seq.cache_seed), "cache_seed": seq.cache_seed}
            self.cache.acquire(seq.id, data, lambda d: d["pixel_values"] + 100)
        assert len(self.cache.leases) == len(seqs)

    def call_func(self, name, *args, **kwargs):
        if name == "release_multimodal_requests":
            self.cache.release(args[0])
        elif name == "prefill_forward":
            return [0] * len(args[0].req_ids)


def leased_seq(seed):
    seq = Sequence([1] * 20, 4, multimodal_data=payload(seed))
    assert seq.cache_seed == seed
    return seq


def pp_head(scheduler, runners):
    with stubbed_aiter():
        from atom.model_engine.pp_engine_core import PPEngineCoreProc
    from collections import deque
    from queue import Queue
    from unittest.mock import MagicMock

    head = PPEngineCoreProc.__new__(PPEngineCoreProc)
    head.scheduler = scheduler
    head.runner_mgr = runners
    head.output_queue = Queue()
    head.stream_output_queue = Queue()
    head._in_flight = deque()
    head.pp_max_inflight = 2
    head._defer_prefix_hash = False
    head._pending_prefix_hash = deque()
    head.pp_transport = MagicMock()
    head._advance_idle_kv_transfer = lambda dispatch_new=True: None
    head._poll_kv_transfer_progress = lambda: None
    head._poll_dynamic_chunking_calibration = lambda: None
    return head


def test_pp_head_releases_the_vision_lease_of_a_rejected_seq():
    # The first PP stage holds the vision rows. A seq the scheduler rejects
    # finishes there without a forward, so its lease must be dropped too.
    seq = leased_seq(11)
    runners = LeasedRunners(seq)
    scheduler = SimpleNamespace(schedule=lambda: None, take_rejected=lambda: [seq])
    head = pp_head(scheduler, runners)
    head.pp_transport.recv_completion.return_value = None
    head._pp_head_step()
    assert head.output_queue.get_nowait() == [seq]
    assert not runners.cache.leases and not runners.cache.entries


def test_pp_head_releases_the_vision_lease_when_the_last_stage_finishes_a_seq():
    seq, other = leased_seq(12), leased_seq(13)
    runners = LeasedRunners(seq, other)
    batch = SimpleNamespace(req_ids=[seq.id, other.id])
    out = SimpleNamespace(req_ids=[seq.id, other.id])
    scheduler = SimpleNamespace(
        release_pp_inflight=lambda batch: None,
        postprocess=lambda seqs, fwd_out, **kwargs: [seq],
    )
    head = pp_head(scheduler, runners)
    head._in_flight.append((batch, {seq.id: seq, other.id: other}, True))
    head.pp_transport.recv_completion.side_effect = [(batch.req_ids, out), None]
    head._collect_pp_completions(0)
    assert head.output_queue.get_nowait() == [seq]
    # Only the finished seq lets go; the one still decoding keeps its rows.
    assert runners.cache.leases == {other.id: 13}


def test_pd_prefill_instance_releases_the_vision_lease_after_its_prefill():
    with stubbed_aiter():
        from atom.model_engine.engine_core import PrefillEngineCore
    from unittest.mock import MagicMock

    seq = leased_seq(14)
    runners = LeasedRunners(seq)
    batch = SimpleNamespace(
        req_ids=[seq.id],
        num_scheduled_tokens=[20],
        total_seqs_num=1,
        total_tokens_num=20,
    )
    scheduler = SimpleNamespace(
        has_requests=lambda: True,
        schedule=lambda: (batch, {seq.id: seq}),
        running=[seq],
        metrics=MagicMock(),
    )
    core = PrefillEngineCore.__new__(PrefillEngineCore)
    core.scheduler = scheduler
    core.runner_mgr = runners
    core._p2d_sock = MagicMock()
    core._apply_pending_assignments = lambda: None
    assert core._process_engine_step()
    assert seq.status == SequenceStatus.FINISHED and not scheduler.running
    assert not runners.cache.leases and not runners.cache.entries
