# SPDX-License-Identifier: MIT
"""Where a drafter's load reads its weights and what it shares with its target;
context-only producers load draft weights and KV state without token heads."""

from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def spec_decode():
    """The drafter modules, importable on the CPU lane (AITER stand-ins where
    AITER cannot run, as `test_dspark.py`'s `cpu_draft`)."""
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            drafter=load("atom.spec_decode.drafter"),
            DSparkProposer=load("atom.spec_decode.dspark_proposer").DSparkProposer,
            EagleProposer=load("atom.spec_decode.eagle_proposer").EagleProposer,
            SpeculativeConfig=load("atom.config").SpeculativeConfig,
        )


def _spec(spec_decode, method: str, with_draft: bool):
    """A drafter's SpeculativeConfig as far as its load reads it; which
    checkpoint the draft comes from is the real rule (`standalone_checkpoint`)."""
    spec = object.__new__(spec_decode.SpeculativeConfig)
    spec.method, spec.model = method, "draft-checkpoint"
    spec.draft_model_hf_config = SimpleNamespace(dspark_with_draft=with_draft)
    return spec


@pytest.mark.parametrize("pp_size", [1, 4])
@pytest.mark.parametrize("producer", [False, True])
@pytest.mark.parametrize(
    "proposer, method, with_draft, checkpoint",
    [
        # A DSpark draft given with --draft-model: a checkpoint of its own.
        ("DSparkProposer", "dspark", True, "draft-checkpoint"),
        # One inside the model's checkpoint, as MTP weights are.
        ("DSparkProposer", "dspark", False, "target-checkpoint"),
        ("EagleProposer", "mtp", False, "target-checkpoint"),
        ("EagleProposer", "eagle3", False, "draft-checkpoint"),
    ],
)
def test_weight_sharing_follows_propose_but_keeps_kv_initialization(
    spec_decode,
    monkeypatch,
    pp_size,
    producer,
    proposer,
    method,
    with_draft,
    checkpoint,
):
    """PP alone must not skip sharing: Kimi-K3 can propose under PP, and a
    serial producer still uses its first draft step to write context K/V. The
    weights come from the draft's checkpoint or the model's; Eagle3 shares none."""
    drafter_module = spec_decode.drafter
    drafter = object.__new__(getattr(spec_decode, proposer))
    drafter.runner = SimpleNamespace(
        tokenID_processor=SimpleNamespace(is_pd_producer=producer)
    )
    drafter.config = SimpleNamespace(
        model="target-checkpoint",
        load_dummy=False,
        max_num_seqs=3,
        pipeline_parallel_size=pp_size,
    )
    block = proposer == "DSparkProposer"
    drafter.speculative_config = _spec(spec_decode, method, with_draft)
    drafter.device, drafter.dtype = "cpu", "bf16"
    monkeypatch.setattr(
        drafter_module,
        "get_pp_group",
        lambda: SimpleNamespace(world_size=pp_size, is_last_rank=True),
    )
    events = []
    loaded = {"context_projection.weight"}
    target = object()

    def load_weights(model, read_from, hf_config, dummy, is_mtp):
        assert model is drafter.model
        assert read_from == checkpoint
        assert hf_config is drafter.speculative_config.draft_model_hf_config
        assert dummy is False
        assert is_mtp is (checkpoint == "target-checkpoint")
        events.append("load")
        return loaded

    def share(target_base, loaded_weights):
        assert target_base is target
        assert loaded_weights is loaded
        events.append("share")

    def reset_kv(max_num_seqs, device, dtype):
        assert (max_num_seqs, device, dtype) == (3, "cpu", "bf16")
        events.append("reset_kv")

    drafter.model = SimpleNamespace(share_with_target=share, reset_kv_cache=reset_kv)
    monkeypatch.setattr(drafter_module, "load_model", load_weights)

    # The multimodal wrapper is unwrapped before sharing.
    drafter.load_model(SimpleNamespace(language_model=target))

    context_only = producer and block
    assert drafter.context_kv_only is context_only
    expected = ["load"]
    if method != "eagle3":
        if not context_only:
            expected.append("share")
        if block:
            expected.append("reset_kv")
    assert events == expected


@pytest.mark.parametrize("producer", [False, True])
def test_minimax_sharing_only_requires_embedding_when_proposing(
    spec_decode, monkeypatch, producer
):
    from torch import nn

    from atom.models.minimax_m3.dspark import MiniMaxM3DSpark
    from atom.models.utils import PPMissingLayer

    draft_model = MiniMaxM3DSpark.__new__(MiniMaxM3DSpark)
    nn.Module.__init__(draft_model)
    draft_model.vocab_size = 8
    draft_model.embed_tokens = draft_model.lm_head = None
    embed = PPMissingLayer() if producer else nn.Embedding(8, 4)
    head = nn.Linear(4, 8, bias=False)
    head.num_embeddings = 8  # ParallelLMHead's logical vocabulary size.
    target = SimpleNamespace(model=SimpleNamespace(embed_tokens=embed), lm_head=head)

    drafter = object.__new__(spec_decode.DSparkProposer)

    drafter._fused_meta = False  # the generic block metadata path
    drafter.runner = SimpleNamespace(
        tokenID_processor=SimpleNamespace(is_pd_producer=producer)
    )
    drafter.config = SimpleNamespace(model="target-checkpoint", load_dummy=False)
    drafter.speculative_config = _spec(spec_decode, "dspark", True)
    drafter.model = draft_model
    monkeypatch.setattr(spec_decode.drafter, "load_model", lambda *args: set())

    drafter.load_model(target)

    assert draft_model.embed_tokens is (None if producer else embed)
    assert draft_model.lm_head is (None if producer else head)


def test_dflash2_shares_qwen38_embedding_and_head_but_refuses_missing_pp_owner(
    spec_decode,
):
    from torch import nn

    from atom.models.dflash2.model import DFlash2Model
    from atom.models.utils import PPMissingLayer

    draft = DFlash2Model.__new__(DFlash2Model)
    nn.Module.__init__(draft)
    draft.vocab_size = 17
    embed = nn.Embedding(17, 4)
    head = nn.Linear(4, 17, bias=False)
    head.num_embeddings = 17
    target = SimpleNamespace(model=SimpleNamespace(embed_tokens=embed), lm_head=head)

    draft.share_with_target(target, set())
    assert draft.embed_tokens is embed
    assert draft.lm_head is head

    draft.embed_tokens = PPMissingLayer()
    with pytest.raises(TypeError, match="pipeline|PP|embedding"):
        spec_decode.drafter.check_shared_embedding(draft)
