import sys
from types import SimpleNamespace

try:
    import resource  # noqa: F401
except ModuleNotFoundError:
    sys.modules["resource"] = SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda _: SimpleNamespace(ru_maxrss=0),
    )

from atomrl.engine.training.fsdp_backend import _hf_load_overrides
from atomrl.workers import actor_worker


def test_qwen38_conditional_checkpoint_loads_text_only_policy(monkeypatch):
    text_config = SimpleNamespace(
        model_type="qwen3_5_text",
        hidden_size=5120,
        vocab_size=248320,
        num_hidden_layers=64,
    )
    checkpoint_config = SimpleNamespace(
        model_type="qwen3_5",
        text_config=text_config,
        quantization_config=None,
    )
    monkeypatch.setattr(
        "transformers.AutoConfig.from_pretrained",
        lambda *_args, **_kwargs: checkpoint_config,
    )

    overrides = _hf_load_overrides("Qwen/Qwen3.8-27B")

    assert overrides["config"] is text_config


def test_qwen38_atom_refit_maps_text_policy_names_to_rollout():
    mapper = getattr(actor_worker, "_atom_policy_weight_name", None)

    assert mapper is not None
    assert (
        mapper("model.layers.7.linear_attn.out_proj.weight", "qwen3_5_text")
        == "language_model.model.layers.7.linear_attn.out_proj.weight"
    )
    assert (
        mapper("model.embed_tokens.weight", "qwen3_5_text")
        == "language_model.model.embed_tokens.weight"
    )
    assert mapper("lm_head.weight", "qwen3_5_text") == "language_model.lm_head.weight"
    assert mapper("model.layers.0.weight", "qwen3") == "model.layers.0.weight"
