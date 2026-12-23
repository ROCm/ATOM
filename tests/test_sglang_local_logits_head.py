# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Who projects the Qwen4Exp hidden states to logits under SGLang, on CPU.

SGLang multiplies a plain ``lm_head`` itself. ``sglang_logits_head`` makes it call
ATOM's ``ParallelLMHead.local_logits`` instead, for the target and for the MTP draft, while
a decode, verify or draft graph is captured and on 80-CU gfx942 only.
"""

import importlib
import importlib.abc
import importlib.util
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from aiter_stub import atom_without_aiter
from torch import nn

TOKENS, HC, HIDDEN, VOCAB = 3, 2, 4, 6


class _SGLangStandIns(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Serves any ``sglang`` module; each name imported from one is a MagicMock."""

    def find_spec(self, fullname, path, target=None):
        if fullname.partition(".")[0] != "sglang":
            return None
        return importlib.util.spec_from_loader(fullname, self, is_package=True)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__file__ = f"<test stub for {module.__name__}>"
        module.__getattr__ = lambda name: MagicMock(name=name)


@pytest.fixture(scope="module")
def plugin():
    before = set(sys.modules)
    finder = _SGLangStandIns()
    sys.meta_path.insert(0, finder)
    try:
        with atom_without_aiter() as load:
            models = "atom.plugin.sglang.models."
            yield SimpleNamespace(
                base=load(models + "base_model_wrapper"),
                target=load(models + "qwen4_exp"),
                draft=load(models + "qwen4_exp_nextn_wrapper"),
                forward_context=load("atom.utils.forward_context"),
            )
    finally:
        sys.meta_path.remove(finder)
        for name in set(sys.modules) - before:
            if name.partition(".")[0] == "sglang":
                del sys.modules[name]


@pytest.fixture(autouse=True)
def capturing_on_mi308x(plugin, monkeypatch):
    monkeypatch.setattr(plugin.base, "_aiter_projects_lm_head", lambda: True)
    monkeypatch.setattr(plugin.base, "get_is_capture_mode", lambda: True)


def _batch(prefill=False, **attributes):
    mode = SimpleNamespace(is_extend_or_draft_extend_or_mixed=lambda: prefill)
    return SimpleNamespace(forward_mode=mode, **attributes)


class _Head(nn.Module):
    """What the plugin and SGLang read of ATOM's ``ParallelLMHead``."""

    tp_size = 2

    def __init__(self, bias=False):
        super().__init__()
        weight = torch.randn(VOCAB, HIDDEN, dtype=torch.bfloat16)
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.register_parameter(
            "bias", nn.Parameter(torch.ones(VOCAB)) if bias else None
        )
        self.projected = []

    def local_logits(self, x):
        self.projected.append(x)
        return x @ self.weight.T


class _LogitsProcessor:
    """The order in which SGLang's ``_compute_lm_head`` picks who projects."""

    def __init__(self, fp32=False, fp32_output=False, rl_target=None):
        self.use_fp32_lm_head = fp32
        self.use_fp32_lm_head_output = fp32_output
        self.rl_on_policy_target = rl_target

    def __call__(self, input_ids, hidden, lm_head, forward_batch, **kwargs):
        if hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"):
            return lm_head(hidden)
        return hidden @ lm_head.weight.T


def test_sglang_calls_the_head_for_the_projection(plugin):
    head, processor = _Head(), _LogitsProcessor()
    hidden = torch.randn(TOKENS, HIDDEN, dtype=torch.bfloat16)
    wrapped = plugin.base.sglang_logits_head(head, processor, _batch())
    logits = processor(None, hidden, wrapped, None)
    assert len(head.projected) == 1 and head.projected[0] is hidden
    assert torch.equal(logits, processor(None, hidden, head, None))
    # SGLang's own projection casts to the weight's dtype.
    assert wrapped(hidden.float()).dtype == torch.bfloat16


def test_every_other_attribute_is_the_heads(plugin):
    head = _Head()
    wrapped = plugin.base.sglang_logits_head(head, _LogitsProcessor(), _batch())
    # The draft takes the target's weight after it is built.
    head.weight = _Head().weight
    assert wrapped.weight is head.weight
    assert wrapped.tp_size == head.tp_size
    # Optional attributes SGLang probes for, absent from an ATOM head.
    for name in ("base_layer", "quant_method", "set_lm_head_pass"):
        assert not hasattr(wrapped, name), name


@pytest.mark.parametrize(
    "bias, options",
    [
        (False, {"fp32": True}),
        (False, {"fp32_output": True}),
        (False, {"rl_target": "trainer"}),
        (True, {}),
    ],
    ids=["fp32_logits", "fp32_output", "rl_on_policy", "bias"],
)
def test_sglang_keeps_its_own_projection(plugin, bias, options):
    head, processor = _Head(bias=bias), _LogitsProcessor(**options)
    assert plugin.base.sglang_logits_head(head, processor, _batch()) is head


def test_a_prefill_keeps_sglangs_projection(plugin):
    head, prefill = _Head(), _batch(prefill=True)
    assert plugin.base.sglang_logits_head(head, _LogitsProcessor(), prefill) is head


def test_an_eager_decode_keeps_sglangs_projection(plugin, monkeypatch):
    monkeypatch.setattr(plugin.base, "get_is_capture_mode", lambda: False)
    head = _Head()
    assert plugin.base.sglang_logits_head(head, _LogitsProcessor(), _batch()) is head


@pytest.mark.parametrize(
    "gfx, cus", [("gfx942", 80), ("gfx942", 304), ("gfx950", 80), ("gfx1250", 80)]
)
def test_only_mi308x_leaves_sglangs_projection(plugin, monkeypatch, gfx, cus):
    monkeypatch.undo()  # the real check, against AITER's answers below
    monkeypatch.setattr(plugin.base, "get_is_capture_mode", lambda: True)
    chip_info = importlib.import_module("aiter.jit.utils.chip_info")
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: gfx, raising=False)
    monkeypatch.setattr(chip_info, "get_cu_num", lambda: cus, raising=False)
    plugin.base._aiter_projects_lm_head.cache_clear()
    try:
        head = _Head()
        picked = plugin.base.sglang_logits_head(head, _LogitsProcessor(), _batch())
        assert (picked is not head) == ((gfx, cus) == ("gfx942", 80))
    finally:
        plugin.base._aiter_projects_lm_head.cache_clear()


def _wrapper(cls, **attributes):
    wrapper = cls.__new__(cls)
    nn.Module.__init__(wrapper)
    wrapper.atom_config = None
    wrapper.pp_group = SimpleNamespace(is_last_rank=True)
    wrapper.lm_head = _Head()
    wrapper.logits_processor = _LogitsProcessor()
    # Not submodules: plain callables stand in for the models.
    wrapper.__dict__.update(attributes)
    return wrapper


@pytest.fixture
def forward_inputs(plugin, monkeypatch):
    """One SGLang forward's inputs, with the runtime scopes around the model stubbed."""
    batch = _batch(
        spec_info=SimpleNamespace(hidden_states=torch.randn(TOKENS, HC * HIDDEN))
    )
    runtime = SimpleNamespace(
        forward_batch=batch,
        input_ids=torch.arange(TOKENS),
        positions=torch.arange(TOKENS),
        input_embeds=None,
        trim_output=lambda hidden: hidden,
    )
    for module in (plugin.target, plugin.draft):
        monkeypatch.setattr(module, "plugin_runtime_scope", lambda **_: nullcontext())
        monkeypatch.setattr(
            module, "SGLangPluginRuntime", lambda **_: nullcontext(runtime)
        )
        monkeypatch.setattr(
            module, "qwen4_exp_metadata_from_forward_batch", MagicMock()
        )
    monkeypatch.setattr(plugin.target, "SGLangForwardBatchMetadata", MagicMock())
    monkeypatch.setattr(plugin.target, "SGLangGDNForwardContext", MagicMock())
    monkeypatch.setattr(plugin.draft, "resolve_sglang_runtime", MagicMock())
    monkeypatch.setattr(
        plugin.forward_context,
        "get_forward_context",
        lambda: SimpleNamespace(context=None, attn_metadata=None),
    )
    return runtime.input_ids, runtime.positions, batch


@pytest.mark.parametrize("streams", [None, HC], ids=["mixed", "hc_streams"])
def test_target_logits_are_local_logits(plugin, forward_inputs, streams):
    shape = (TOKENS, HIDDEN) if streams is None else (TOKENS, streams, HIDDEN)
    hidden = torch.randn(shape, dtype=torch.bfloat16)
    mixer = SimpleNamespace(mix=lambda flat: (flat[:, :HIDDEN], None))
    wrapper = _wrapper(
        plugin.target.Qwen4ExpForConditionalGeneration,
        _atom_lm=lambda *args: hidden,
        model=SimpleNamespace(hyper_connection_mixer=mixer),
    )
    logits = wrapper.forward(*forward_inputs)
    (projected,) = wrapper.lm_head.projected
    assert torch.equal(projected, hidden.flatten(1)[:, :HIDDEN])
    assert logits.shape == (TOKENS, VOCAB)


def test_draft_logits_are_local_logits(plugin, forward_inputs):
    hidden = torch.randn(TOKENS, HC, HIDDEN, dtype=torch.bfloat16)
    model = MagicMock(return_value=hidden, _head_input=lambda h: h[:, 0])
    wrapper = _wrapper(
        plugin.draft.Qwen4ExpForCausalLMNextN,
        model=model,
        hidden_size=HIDDEN,
        hc_count=HC,
    )
    logits = wrapper.forward(*forward_inputs)
    (projected,) = wrapper.lm_head.projected
    assert torch.equal(projected, hidden[:, 0])
    assert logits.shape == (TOKENS, VOCAB)
