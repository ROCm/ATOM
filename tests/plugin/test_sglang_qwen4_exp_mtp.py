"""SGLang-ATOM Flash MTP wiring: draft rewrite, HC flatten, QSA pool mapping."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from atom.plugin.config import _build_atom_speculative_config_from_sglang
from atom.plugin.sglang.models.qwen4_exp import (
    flatten_qwen4_exp_hc,
    hide_fused_shared_expert_suffix,
    reshape_qwen4_exp_hc,
)
from atom.plugin.sglang.patches import qwen4_exp_rocm_patch as rocm_patch
from atom.plugin.sglang.patches.qwen4_exp_recognition_patch import (
    QWEN4_EXP_NEXTN_ARCH,
    apply_qwen4_exp_hc_hidden_size,
    is_qwen4_exp_nextn_arch,
    promote_flash_draft_text_config,
    rewrite_qwen4_exp_draft_hf_config,
)
from atom.plugin.sglang.patches.qwen4_exp_rocm_patch import (
    _hip_topk1_tree_builder,
    _hip_verify_tree_greedy,
    bf16_config_avoiding_gfx950_hipblaslt,
    note_qwen4_exp_from_identity,
)
from atom.plugin.sglang.qwen4_exp_bridge import (
    _query_start_loc,
    advance_draft_decode_mrope,
    bind_qsa_caches,
    prepare_qwen4_exp_decode_graph_metadata,
    stage_draft_graph_mrope,
)


class _ExtendMode:
    @staticmethod
    def is_decode_or_idle():
        return False

    @staticmethod
    def is_extend():
        return True

    @staticmethod
    def is_target_verify():
        return True


def test_rewrite_qwen4_exp_draft_hf_config_shrinks_to_one_qsa_layer():
    text = SimpleNamespace(
        model_type="qwen4_exp_text",
        num_hidden_layers=48,
        mtp={"layer_types": ["full_attention"], "mtp_num_hidden_layers": 1},
        mtp_num_hidden_layers=1,
        layer_types=["full_attention"] + ["linear_attention"] * 47,
        ple_layer_ids=[1, 2, 3],
        architectures=["Qwen4ExpForConditionalGeneration"],
    )
    hf = SimpleNamespace(
        model_type="qwen4_exp",
        architectures=["Qwen4ExpForConditionalGeneration"],
        text_config=text,
        num_hidden_layers=48,
    )
    assert rewrite_qwen4_exp_draft_hf_config(hf, text)
    assert hf.architectures == [QWEN4_EXP_NEXTN_ARCH]
    assert hf.num_hidden_layers == 1
    assert text.num_hidden_layers == 1
    assert text.layer_types == ["full_attention"]
    assert text.ple_layer_ids == []
    assert is_qwen4_exp_nextn_arch(hf)


def test_rewrite_accepts_upstream_mtp_entryclass():
    """0.5.20 rewrites the draft to Qwen4ExpForCausalLMMTP before ATOM."""
    text = SimpleNamespace(
        model_type="qwen4_exp_text",
        num_hidden_layers=1,
        mtp={"layer_types": ["full_attention"], "num_hidden_layers": 1},
        mtp_num_hidden_layers=1,
        layer_types=["full_attention"],
        ple_layer_ids=[],
        architectures=["Qwen4ExpForCausalLMMTP"],
        full_attention_interval=1,
    )
    hf = SimpleNamespace(
        model_type="qwen4_exp",
        architectures=["Qwen4ExpForCausalLMMTP"],
        text_config=text,
        num_hidden_layers=1,
    )
    assert rewrite_qwen4_exp_draft_hf_config(hf, text)
    assert hf.architectures == [QWEN4_EXP_NEXTN_ARCH]
    assert hf.num_hidden_layers == 1
    assert text.layer_types == ["full_attention"]


def test_promote_draft_uses_text_config_when_vl_has_no_vocab():
    text = SimpleNamespace(
        model_type="qwen4_exp_text",
        architectures=[QWEN4_EXP_NEXTN_ARCH],
        vocab_size=248320,
        hidden_size=2560,
        num_hidden_layers=1,
    )
    hf = SimpleNamespace(
        model_type="qwen4_exp",
        architectures=[QWEN4_EXP_NEXTN_ARCH],
        text_config=text,
    )
    model_config = SimpleNamespace(hf_config=hf, hf_text_config=text)
    assert promote_flash_draft_text_config(model_config)
    assert model_config.hf_config is text
    assert model_config.hf_text_config is text


def test_rewrite_ignores_non_flash_arch():
    hf = SimpleNamespace(
        architectures=["DeepseekV3ForCausalLM"],
        model_type="deepseek_v3",
        num_hidden_layers=61,
    )
    assert not rewrite_qwen4_exp_draft_hf_config(hf)
    assert hf.architectures == ["DeepseekV3ForCausalLM"]
    assert hf.num_hidden_layers == 61


def test_hc_hidden_size_matches_flattened_bundle():
    cfg = SimpleNamespace(
        hidden_size=2560,
        spec_hidden_size=2560,
        hc_hidden_size=None,
        hf_text_config=SimpleNamespace(model_type="qwen4_exp_text", hc_count=4),
    )
    assert apply_qwen4_exp_hc_hidden_size(cfg)
    assert cfg.spec_hidden_size == 10240
    assert cfg.hc_hidden_size == 10240


def test_flatten_and_reshape_hc_roundtrip():
    hidden = torch.arange(2 * 4 * 8, dtype=torch.float32).reshape(2, 4, 8)
    flat = flatten_qwen4_exp_hc(hidden)
    assert tuple(flat.shape) == (2, 32)
    restored = reshape_qwen4_exp_hc(flat, hidden_size=8, hc_count=4)
    torch.testing.assert_close(restored, hidden)


def test_draft_hidden_requires_one_state_per_token():
    from atom.plugin.sglang.models.qwen4_exp_nextn_wrapper import (
        Qwen4ExpForCausalLMNextN,
    )

    # Exercise layout validation without loading model weights.
    draft = Qwen4ExpForCausalLMNextN.__new__(Qwen4ExpForCausalLMNextN)
    hidden = torch.zeros(2, 32)
    assert draft._align_spec_hidden(hidden, length=2) is hidden
    with pytest.raises(RuntimeError, match="draft hidden layout mismatch"):
        draft._align_spec_hidden(hidden, length=6)


def test_sglang_speculative_config_uses_mtp_for_eagle(monkeypatch):
    captured = {}

    class _DummySpec:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("atom.config.SpeculativeConfig", _DummySpec)
    args = SimpleNamespace(
        speculative_algorithm="EAGLE",
        model_path="/models/Qwen3.8-Flash-Next-FP8",
        speculative_num_steps=2,
    )
    spec = _build_atom_speculative_config_from_sglang(
        args, SimpleNamespace(model_type="qwen4_exp_text")
    )
    assert spec is not None
    assert captured["method"] == "mtp"
    assert captured["num_speculative_tokens"] == 2
    assert captured["model"] == "/models/Qwen3.8-Flash-Next-FP8"

    assert (
        _build_atom_speculative_config_from_sglang(
            SimpleNamespace(speculative_algorithm=None, model_path=args.model_path),
            SimpleNamespace(model_type="qwen4_exp_text"),
        )
        is None
    )


def test_query_start_loc_verify_fallback_without_extend_fields():
    device = torch.device("cpu")
    fb = SimpleNamespace(
        forward_mode=_ExtendMode(),
        batch_size=2,
        num_padding=0,
        spec_info=SimpleNamespace(draft_token_num=3),
    )
    loc = _query_start_loc(fb, num_tokens=6, device=device)
    assert torch.equal(loc, torch.tensor([0, 3, 6], dtype=torch.int32))


class _QsaLayer:
    def __init__(self, layer_num):
        self.layer_num = layer_num
        self.is_qsa_attention = True
        self.num_kv_heads = 2
        self.head_dim = 4
        self.bound = None

    def bind_caches(self, k, v, raw, compressed, rope):
        self.bound = (k, v, raw, compressed)


class _Pool:
    def __init__(self, layers=1, tokens=64, heads=2, dim=4):
        self.size = tokens
        self._bufs = {
            i: (
                torch.zeros(tokens, heads, dim),
                torch.zeros(tokens, heads, dim),
            )
            for i in range(layers)
        }

    def get_kv_buffer(self, layer_id):
        return self._bufs[int(layer_id)]


@pytest.mark.parametrize(
    "model_type,pool_layer", [("qwen4_exp_mtp", 0), ("qwen4_exp_text", 48)]
)
def test_bind_qsa_caches_uses_explicit_layer_mapping(model_type, pool_layer):
    layer = _QsaLayer(layer_num=48)
    model = SimpleNamespace(
        modules=lambda: [layer],
        parameters=lambda: iter([torch.zeros(1)]),
    )
    pool = _Pool(layers=49)
    fb = SimpleNamespace(token_to_kv_pool=pool, page_size=64)
    atom_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type=model_type,
            indexer_compress_ratio=4,
            indexer_head_dim=8,
        )
    )
    bind_qsa_caches(model, fb, atom_config)
    assert layer.bound is not None
    k, v, raw, compressed = layer.bound
    assert tuple(k.shape) == (1, 64, 2, 4)
    assert k.data_ptr() == pool._bufs[pool_layer][0].data_ptr()
    assert v.data_ptr() == pool._bufs[pool_layer][1].data_ptr()
    assert raw.shape[0] == 1
    assert compressed.shape == (1, 16, 1, 8)
    assert model._atom_qwen4_exp_qsa_bound is True


def test_qsa_side_caches_include_kv_padding_page():
    layer = _QsaLayer(layer_num=48)
    model = SimpleNamespace(
        modules=lambda: [layer], parameters=lambda: iter([torch.zeros(1)])
    )
    pool = _Pool(layers=1)
    pool._bufs[0] = (torch.zeros(128, 2, 4), torch.zeros(128, 2, 4))
    fb = SimpleNamespace(token_to_kv_pool=pool, page_size=64)
    config = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type="qwen4_exp_mtp", indexer_compress_ratio=4, indexer_head_dim=8
        )
    )
    bind_qsa_caches(model, fb, config)
    k, v, raw, compressed = layer.bound
    assert k.shape[0] == v.shape[0] == raw.shape[0] == compressed.shape[0] == 2
    # The last physical page remains addressable despite pool.size == 64.
    raw[1].fill_(7)
    assert raw[1].min() == 7


def test_target_qsa_missing_layer_does_not_fall_back_to_zero():
    layer = _QsaLayer(layer_num=48)
    model = SimpleNamespace(
        modules=lambda: [layer], parameters=lambda: iter([torch.zeros(1)])
    )
    fb = SimpleNamespace(token_to_kv_pool=_Pool(layers=1), page_size=64)
    config = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type="qwen4_exp_text",
            indexer_compress_ratio=4,
            indexer_head_dim=8,
        )
    )
    with pytest.raises(RuntimeError, match="KV mapping missing for layer 48"):
        bind_qsa_caches(model, fb, config)
    assert layer.bound is None
    assert not getattr(model, "_atom_qwen4_exp_qsa_bound", False)


@pytest.mark.parametrize("shape", [(2, 8), (2, 16), (2, 2, 8), (2, 4, 7), (32,)])
def test_draft_rejects_wrong_hc_bundle(shape):
    with pytest.raises(ValueError, match="hidden_states must have shape"):
        reshape_qwen4_exp_hc(torch.zeros(shape), hidden_size=8, hc_count=4)


def test_non_flash_speculative_and_hc_config_unchanged():
    hf = SimpleNamespace(model_type="deepseek_v3", hc_count=4)
    assert (
        _build_atom_speculative_config_from_sglang(
            SimpleNamespace(speculative_algorithm="EAGLE3"), hf
        )
        is None
    )
    cfg = SimpleNamespace(hf_text_config=hf, hidden_size=8, spec_hidden_size=8)
    assert not apply_qwen4_exp_hc_hidden_size(cfg)
    assert cfg.spec_hidden_size == 8
    assert not is_qwen4_exp_nextn_arch(
        SimpleNamespace(architectures=["DeepseekV3ForCausalLMNextN"])
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"speculative_algorithm": "EAGLE3"},
        {"speculative_eagle_topk": 2},
        {"speculative_draft_model_path": "/other"},
    ],
)
def test_flash_rejects_unsupported_speculation(overrides):
    args = {
        "speculative_algorithm": "EAGLE",
        "model_path": "/model",
        "speculative_eagle_topk": 1,
    }
    args.update(overrides)
    with pytest.raises(ValueError, match="Flash MTP requires"):
        _build_atom_speculative_config_from_sglang(
            SimpleNamespace(**args), SimpleNamespace(model_type="qwen4_exp_text")
        )


def test_draft_default_layer_does_not_inherit_target_gdn():
    hf = SimpleNamespace(model_type="qwen4_exp_text", layer_types=["linear_attention"])
    assert rewrite_qwen4_exp_draft_hf_config(hf)
    assert hf.layer_types == ["full_attention"]


@pytest.mark.parametrize(
    "layers,types",
    [(2, ["full_attention", "full_attention"]), (1, ["linear_attention"]), (1, [])],
)
def test_draft_rewrite_rejects_unsupported_native_layout(layers, types):
    hf = SimpleNamespace(
        model_type="qwen4_exp_text",
        mtp_num_hidden_layers=layers,
        mtp={"layer_types": types},
        num_hidden_layers=48,
    )
    with pytest.raises(ValueError, match="exactly one QSA"):
        rewrite_qwen4_exp_draft_hf_config(hf)
    assert hf.num_hidden_layers == 48


def test_qwen4_exp_identity_arms_hip_divert_without_is_qwen_qsa():
    """#2427 returns before the is_qwen_qsa hook, so prepare_model arms this."""
    rocm_patch._qwen4_exp_hip = False
    note_qwen4_exp_from_identity("DeepseekV4ForCausalLM", "deepseek_v4")
    assert rocm_patch._qwen4_exp_hip is False
    note_qwen4_exp_from_identity("Qwen4ExpForConditionalGeneration")
    assert rocm_patch._qwen4_exp_hip is True
    rocm_patch._qwen4_exp_hip = False
    note_qwen4_exp_from_identity("", "qwen4_exp")
    assert rocm_patch._qwen4_exp_hip is True
    rocm_patch._qwen4_exp_hip = False


def test_qwen4_gfx950_bf16_hipblaslt_falls_back_to_torch():
    tuned = {"libtype": "hipblaslt", "solidx": 21738, "kernelName": ""}
    replaced = bf16_config_avoiding_gfx950_hipblaslt(tuned, qwen4=True, gfx="gfx950")
    assert replaced == {"libtype": "torch", "solidx": 0, "kernelName": ""}
    assert tuned["libtype"] == "hipblaslt"
    assert (
        bf16_config_avoiding_gfx950_hipblaslt(tuned, qwen4=False, gfx="gfx950") is tuned
    )
    assert (
        bf16_config_avoiding_gfx950_hipblaslt(tuned, qwen4=True, gfx="gfx942") is tuned
    )
    flydsl = {"libtype": "flydsl", "solidx": 0}
    assert (
        bf16_config_avoiding_gfx950_hipblaslt(flydsl, qwen4=True, gfx="gfx950")
        is flydsl
    )


def test_qwen4_gfx950_bf16_bypass_reads_the_gpu_arch_once(monkeypatch):
    """The installed config hook runs on every BF16 GEMM. It queries the device
    properties once per process and still rewrites each hipBLASLt row."""
    arch = {"name": "gfx950:sramecc+:xnack-"}
    queries = []

    def device_properties(index):
        queries.append(index)
        return SimpleNamespace(gcnArchName=arch["name"])

    tuned = {"libtype": "hipblaslt", "solidx": 21738, "kernelName": ""}
    tuned_gemm = SimpleNamespace(get_GEMM_A16W16_config=lambda **kwargs: tuned)
    fake_aiter = ModuleType("aiter")
    fake_aiter.tuned_gemm = tuned_gemm
    monkeypatch.setitem(sys.modules, "aiter", fake_aiter)
    monkeypatch.setattr(torch.version, "hip", "7.2", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", device_properties)
    monkeypatch.setattr(rocm_patch, "_qwen4_exp_hip", True)
    rocm_patch._live_gfx.cache_clear()
    try:
        rocm_patch._install_gfx950_bf16_hipblaslt_bypass()
        lookup = tuned_gemm.get_GEMM_A16W16_config
        for _ in range(5):
            assert lookup(M=1056, N=324, K=10240) == {
                "libtype": "torch",
                "solidx": 0,
                "kernelName": "",
            }
        assert queries == [0]
        assert tuned["libtype"] == "hipblaslt"

        # Other models keep their hipBLASLt rows; no further device query.
        monkeypatch.setattr(rocm_patch, "_qwen4_exp_hip", False)
        assert lookup(M=1056, N=324, K=10240) is tuned
        assert queries == [0]

        # A gfx942 process (fresh cache) keeps the row.
        monkeypatch.setattr(rocm_patch, "_qwen4_exp_hip", True)
        arch["name"] = "gfx942:sramecc+:xnack-"
        rocm_patch._live_gfx.cache_clear()
        assert lookup(M=1056, N=324, K=10240) is tuned
        assert lookup(M=2112, N=513, K=2560) is tuned
        assert queries == [0, 0]
    finally:
        rocm_patch._live_gfx.cache_clear()


def test_hip_topk1_tree_build_uses_triton_only_for_qwen4_exp():
    calls = []

    def original(*args, **kwargs):
        calls.append(("kernel", args[8], int(args[11])))

    def triton_impl(*args, **kwargs):
        topk = kwargs["topk"] if "topk" in kwargs else args[8]
        calls.append(("triton", topk))

    wrapped = _hip_topk1_tree_builder(original, triton_impl, bitpack_mode=2)
    args = (None,) * 8
    previous = rocm_patch._qwen4_exp_hip
    try:
        rocm_patch._qwen4_exp_hip = False
        wrapped(*args, 1, 2, 3, 0)
        rocm_patch._qwen4_exp_hip = True
        wrapped(*args, 1, 2, 3, 0)
        wrapped(*args, topk=1, tree_mask_mode=1)
        wrapped(*args, 4, 3, 8, 0)
        wrapped(*args, 1, 2, 3, 2)
    finally:
        rocm_patch._qwen4_exp_hip = previous
    assert calls == [
        ("kernel", 1, 0),
        ("triton", 1),
        ("triton", 1),
        ("kernel", 4, 0),
        ("kernel", 1, 2),
    ]


def test_hip_verify_tree_greedy_uses_triton_only_for_qwen4_exp():
    seen = {}
    original_calls = []

    def original(*args, **kwargs):
        original_calls.append(kwargs.get("topk", args[8] if len(args) > 8 else None))
        return args[0], args[1], args[2]

    def triton_impl(**kwargs):
        seen.update(kwargs)
        kwargs["predicts"][:] = 7

    wrapped = _hip_verify_tree_greedy(original, triton_impl)
    predicts = torch.zeros(3, dtype=torch.int32)
    accept_index = torch.full((1, 3), -1, dtype=torch.int32)
    accept_num = torch.empty(1, dtype=torch.int32)
    tensors = (
        predicts,
        accept_index,
        accept_num,
        torch.zeros(1, 3, dtype=torch.long),
        torch.zeros(1, 3, dtype=torch.long),
        torch.zeros(1, 3, dtype=torch.long),
        torch.zeros(1, 3, dtype=torch.long),
        torch.zeros(1, 3, dtype=torch.long),
    )
    previous = rocm_patch._qwen4_exp_hip
    try:
        rocm_patch._qwen4_exp_hip = False
        stayed = wrapped(*tensors, topk=1)
        rocm_patch._qwen4_exp_hip = True
        out = wrapped(*tensors, topk=1)
    finally:
        rocm_patch._qwen4_exp_hip = previous
    assert original_calls == [1]
    assert stayed[0] is predicts
    assert seen["predicts"] is predicts
    assert seen["retrieve_index"].shape == (1, 3)
    assert out[0][0].item() == 7
    assert out[1] is accept_index
    assert out[2] is accept_num


def test_stacked_loader_sees_only_the_routed_ep_range():
    """EP rank 0 is the map #2418 makes non-contiguous; hide only that prefix."""

    from atom.model_ops.fused_moe.expert_layout import determine_expert_map

    num_routed = 512
    local_num, expert_map = determine_expert_map(2, 0, num_routed)
    fused_map = torch.cat(
        (
            expert_map,
            torch.tensor([local_num], dtype=torch.int32),
            torch.tensor([-1], dtype=torch.int32),
        )
    )
    positives = torch.nonzero(fused_map >= 0).flatten()
    first, last = int(positives[0]), int(positives[-1])
    assert last - first + 1 != int(positives.numel())

    experts = SimpleNamespace(
        expert_map=fused_map,
        expert_layout=SimpleNamespace(num_routed=num_routed),
    )
    seen = {}

    def install(obj):
        local = torch.nonzero(obj.expert_map >= 0).flatten()
        first_i, last_i = int(local[0]), int(local[-1])
        seen["slice"] = slice(first_i, last_i + 1)
        seen["length"] = int(obj.expert_map.shape[0])

    hide_fused_shared_expert_suffix(experts, install)
    assert seen["length"] == num_routed
    assert seen["slice"] == slice(0, local_num)
    assert experts.expert_map is fused_map
    assert experts.expert_map.shape[0] == num_routed + 2
    assert int(experts.expert_map[-2]) == local_num


def test_draft_graph_mrope_broadcasts_text_positions_and_zeroes_padding():
    """SGLang computed no mRoPE: stage the 1-D positions on all three rows."""
    buf = torch.full((3, 6), 99, dtype=torch.int64)
    batch = SimpleNamespace(
        mrope_positions=None, positions=torch.tensor([64, 7, 300], dtype=torch.int64)
    )
    stage_draft_graph_mrope(buf, batch)
    assert buf[:, :3].tolist() == [[64, 7, 300]] * 3
    assert buf[:, 3:].eq(0).all()


def test_draft_graph_mrope_keeps_multimodal_offsets():
    """Live rows carry the image delta; staging must not rebuild them from positions."""
    buf = torch.full((3, 4), 99, dtype=torch.int64)
    live = torch.tensor([[10, 11], [12, 13], [14, 15]], dtype=torch.int64)
    batch = SimpleNamespace(
        mrope_positions=live, positions=torch.tensor([500, 501], dtype=torch.int64)
    )
    stage_draft_graph_mrope(buf, batch)
    assert torch.equal(buf[:, :2], live)
    assert buf[:, 2:].eq(0).all()


def test_draft_decode_mrope_tracks_positions_across_steps():
    """EAGLE draft_forward: forward, then positions.add_(1); mRoPE must follow."""
    positions = torch.tensor([64, 7], dtype=torch.int64)
    delta = torch.tensor([-1000, 0], dtype=torch.int64)
    batch = SimpleNamespace(
        positions=positions,
        mrope_positions=(positions + delta).unsqueeze(0).repeat(3, 1),
    )
    for _ in range(3):
        assert torch.equal(batch.mrope_positions - batch.positions, delta.expand(3, -1))
        advance_draft_decode_mrope(batch)
        batch.positions.add_(1)
    advance_draft_decode_mrope(SimpleNamespace(mrope_positions=None))


class EagleDraftInput:
    pass


class _DecodeMode:
    @staticmethod
    def is_decode_or_idle():
        return True

    @staticmethod
    def is_target_verify():
        return False


def test_draft_decode_hook_never_builds_target_graph_metadata():
    """Flash draft decode batches stop before the target's _DECODE_GRAPH fill."""
    flash = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen4_exp_text"))
    draft = SimpleNamespace(forward_mode=_DecodeMode(), spec_info=EagleDraftInput())
    assert prepare_qwen4_exp_decode_graph_metadata(draft, atom_config=flash) is not None


def test_draft_decode_hook_ignores_other_models():
    """Another EAGLE drafter on the ATOM backend keeps its normal metadata path."""
    other = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen3_5_moe", architectures=["X"])
    )
    draft = SimpleNamespace(forward_mode=_DecodeMode(), spec_info=EagleDraftInput())
    assert prepare_qwen4_exp_decode_graph_metadata(draft, atom_config=other) is None


def test_draft_qsa_covers_the_graph_bucket_without_a_request_limit(monkeypatch):
    """No --max-running-requests: the 32-row default must grow to the capture bucket."""
    from atom.plugin.sglang import qwen4_exp_bridge as bridge

    args = SimpleNamespace(
        max_running_requests=None,
        cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(bs=[1, 8, 64])),
    )
    seen = {}
    monkeypatch.setattr(bridge, "_server_args", lambda: args)
    monkeypatch.setattr(bridge, "_get_qsa_graph_max_tokens_per_req", lambda: 5)
    monkeypatch.setattr(
        bridge,
        "_DRAFT_QSA",
        SimpleNamespace(allocate_once=lambda **kw: seen.update(kw)),
    )
    bridge._ensure_draft_qsa(torch.device("cpu"), block_size=64, ctx_len=8192)
    assert seen["max_bs"] == 64
    assert seen["max_tokens"] == 64 * 5


@pytest.mark.parametrize(
    "mode, native_qsa, built",
    [
        # Target prefill and, on the draft runner, the draft prefill.
        ("EXTEND", True, []),
        ("MIXED", True, []),
        ("TARGET_VERIFY", True, []),
        ("DRAFT_EXTEND_V2", True, []),
        ("DECODE", True, ["decode", "fixup"]),
        ("EXTEND", False, ["extend", "fixup"]),
    ],
    ids=["extend", "mixed", "verify", "draft-extend-v2", "decode", "not-qsa"],
)
def test_native_qsa_extend_builds_no_flashinfer_tables(
    monkeypatch, mode, native_qsa, built
):
    """QSA reads none of the MHA tables; building them costs a host sync."""
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    from atom.plugin.sglang.attention_backend.full_attention.full_attention_backend import (
        ATOMAttnBackendForSgl,
    )

    calls = []
    for name, tag in (
        ("_init_forward_metadata_decode", "decode"),
        ("_init_forward_metadata_extend", "extend"),
        ("_fixup_page_table", "fixup"),
    ):
        monkeypatch.setattr(
            ATOMAttnBackendForSgl,
            name,
            lambda self, forward_batch, tag=tag: calls.append(tag),
        )
    backend = ATOMAttnBackendForSgl.__new__(ATOMAttnBackendForSgl)
    backend._atom_native_qsa = native_qsa
    backend.use_mla = False
    backend.forward_metadata = None

    backend.init_forward_metadata(
        SimpleNamespace(forward_mode=ForwardMode[mode], batch_size=2, spec_info=None)
    )

    assert calls == built
    if not built:
        assert backend.forward_metadata.kv_indices is None
        assert backend.forward_metadata.kv_indptr is None


def test_ensure_ple_states_includes_spec_width(monkeypatch):
    from atom.plugin.sglang import qwen4_exp_bridge as bridge

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

    cfg = SimpleNamespace(
        hf_config=SimpleNamespace(
            hidden_size=8,
            hc_count=4,
            ngram_size=3,
            ple_conv_kernel_size=4,
            eos_token_id=248044,
        ),
        torch_dtype=torch.bfloat16,
    )

    monkeypatch.setattr(bridge, "_get_qsa_graph_max_tokens_per_req", lambda: 3)
    spec_model = _DummyModel()
    conv_spec, ngram_spec = bridge._ensure_ple_states(spec_model, cfg, num_slots=5)
    assert tuple(conv_spec.shape) == (5, 32, 9 + 2)
    assert tuple(ngram_spec.shape) == (5, 2 + 2)
    assert spec_model._atom_ple_conv_history == 9
    assert spec_model._atom_ple_ngram_width == 2

    monkeypatch.setattr(bridge, "_get_qsa_graph_max_tokens_per_req", lambda: 1)
    plain_model = _DummyModel()
    conv_plain, ngram_plain = bridge._ensure_ple_states(plain_model, cfg, num_slots=5)
    assert tuple(conv_plain.shape) == (5, 32, 9)
    assert tuple(ngram_plain.shape) == (5, 2)


def test_commit_ple_state_after_mtp_verify_snapshots_track_before_live_shift(
    monkeypatch,
):
    from atom.model_ops.qwen4_exp.ops import ple as ple_ops
    from atom.plugin.sglang import qwen4_exp_bridge as bridge

    calls = []
    monkeypatch.setattr(
        ple_ops,
        "commit_ple_spec_state",
        lambda ngram, conv, src, dst, steps, *, history_width, conv_state_len: (
            calls.append(
                (
                    src.tolist(),
                    dst.tolist(),
                    steps.tolist(),
                    history_width,
                    conv_state_len,
                )
            )
        ),
    )
    native = SimpleNamespace(
        _atom_ple_conv_state=torch.zeros(8, 32, 11, dtype=torch.bfloat16),
        _atom_ple_ngram_state=torch.zeros(8, 4, dtype=torch.int64),
        _atom_ple_conv_history=9,
        _atom_ple_ngram_width=2,
    )
    wrapper = SimpleNamespace(_atom_lm=native)
    bridge.commit_ple_state_after_mtp_verify(
        wrapper,
        torch.tensor([3, 5, -1], dtype=torch.int32),
        torch.tensor([2, 1], dtype=torch.int64),
        track_idx=torch.tensor([6, 7], dtype=torch.int32),
        steps_to_track=torch.tensor([1, -1], dtype=torch.int64),
    )
    # Track snapshot must happen before shifting the live slots in place.
    assert calls == [
        ([3, 5], [6, 7], [1, -1], 2, 9),
        ([3, 5], [3, 5], [2, 1], 2, 9),
    ]


def test_replayssm_fallback_path_still_commits_ple(monkeypatch):
    from atom.plugin.sglang import qwen4_exp_bridge as bridge
    from atom.plugin.sglang.attention_backend import gdn_replayssm

    seen = []
    orig_called = []

    class _FakeHybrid:
        def update_mamba_state_after_mtp_verify(
            self,
            last_correct_step_indices,
            mamba_track_indices,
            mamba_steps_to_track,
            model,
            req_pool_indices=None,
        ):
            orig_called.append(last_correct_step_indices.tolist())

    fake_mod = ModuleType("sglang.srt.layers.attention.hybrid_linear_attn_backend")
    fake_mod.HybridLinearAttnBackend = _FakeHybrid
    fake_mod.pp_spec_stable_rows_enabled = lambda: False
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.attention.hybrid_linear_attn_backend",
        fake_mod,
    )
    monkeypatch.setattr(
        bridge,
        "commit_ple_state_after_mtp_verify",
        lambda model, slot_idx, steps, *, track_idx=None, steps_to_track=None: (
            seen.append(
                (
                    slot_idx.tolist(),
                    steps.tolist(),
                    None if track_idx is None else track_idx.tolist(),
                    None if steps_to_track is None else steps_to_track.tolist(),
                )
            )
        ),
    )
    gdn_replayssm.reset_replay_runtime_for_tests()
    gdn_replayssm.install_sglang_replayssm_commit()

    backend = _FakeHybrid()
    backend.linear_attn_backend = SimpleNamespace(
        forward_metadata=SimpleNamespace(
            mamba_cache_indices=torch.tensor([4, 2, -1], dtype=torch.int32)
        ),
        _translate_mamba_indices=lambda x: x + 10,
    )
    backend.update_mamba_state_after_mtp_verify(
        torch.tensor([2, 0], dtype=torch.int64),
        torch.tensor([1, 3], dtype=torch.int64),
        torch.tensor([1, -1], dtype=torch.int64),
        model=SimpleNamespace(),
    )
    assert orig_called == [[2, 0]]
    assert seen == [([4, 2], [2, 0], [11, 13], [1, -1])]
