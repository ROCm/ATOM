# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Pinned vLLM DFlash2 model surface using ATOM's fused convolution."""

import hashlib
import importlib.metadata
import importlib.util
import inspect
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import torch
from vllm.config import CacheConfig, VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.models.qwen3_dflash2 import (
    DFlash2Qwen3DecoderLayer as VllmDFlash2Qwen3DecoderLayer,
)
from vllm.model_executor.models.qwen3_dflash2 import (
    DFlash2Qwen3ForCausalLM as VllmDFlash2Qwen3ForCausalLM,
)
from vllm.model_executor.models.qwen3_dflash2 import (
    DFlash2Qwen3Model as VllmDFlash2Qwen3Model,
)
from vllm.model_executor.models.qwen3_dflash2 import (
    DFlashGroupedConv as VllmDFlashGroupedConv,
)
from vllm.model_executor.models.utils import maybe_prefix

from atom.model_ops.dflash2_conv import dflash2_grouped_conv
from atom.models.qwen38.dflash2_contract import (
    validate_bound_dflash2_kv,
    validate_dflash2_admission,
)

logger = logging.getLogger("atom")

PINNED_VLLM_VERSION = "0.31.0"
PINNED_VLLM_COMMIT = "db9527a46873454610df6dbedf79a36d6bf1a7f6"
_PINNED_COMMIT_VERSION_FRAGMENT = f"g{PINNED_VLLM_COMMIT[:9]}"
_WRAPPER_MODULE = "atom.plugin.vllm.models.dflash2"
_WRAPPER_CLASS = "DFlash2Qwen3ForCausalLM"
_UPSTREAM_MODULE = "vllm.model_executor.models.qwen3_dflash2"
_SPECULATOR_MODULE = "vllm.v1.worker.gpu.spec_decode.dflash2.speculator"
_PINNED_SOURCE_FINGERPRINTS = {
    "vllm.model_executor.models.qwen3_dflash2": (
        "11ac6ba8c6db702375970e68cd042b98783a5c43b87f9bfa27e88463316bf499"
    ),
    "vllm.v1.worker.gpu.spec_decode.dflash2.speculator": (
        "f9f5b5d2623e09fb9f16d4a2e1353c7014d6a01939563e511d9f3eeec7c8163d"
    ),
    "vllm.v1.worker.gpu.spec_decode": (
        "61b3acba401c1079039496f72445c28bbc6119d0b508f9a75d231f305aa1b7e8"
    ),
    "vllm.model_executor.models.registry": (
        "7f1d56e2f4c24ff7a949b0d4e796d6af70fa85a2b97c224652949f8d993dcc22"
    ),
    "vllm.config.vllm": (
        "057b0a7f80db28522ee46b41f9ae5bd7a0c1998a08e111c5a6ddcb8c08f07f8d"
    ),
}

_REQUIRED_METHOD_PARAMETERS = {
    "DFlash2Speculator.__init__": ("self", "vllm_config", "device"),
    "DFlash2Speculator.draft_logits_spec": ("self", "vllm_config"),
    "DFlash2Speculator._generate_draft": (
        "self",
        "num_reqs",
        "num_tokens_padded",
        "attn_metadata",
        "slot_mappings",
        "num_tokens_across_dp",
        "cudagraph_runtime_mode",
    ),
    "DFlash2Speculator._score_candidates": (
        "self",
        "candidate_ids",
        "unary_logits",
        "hidden_states",
    ),
    "CandidateSampler.sample": (
        "self",
        "candidate_ids",
        "scores",
        "num_reqs",
        "sample_pos",
        "idx_mapping",
        "temperature",
        "seeds",
        "draft_tokens",
        "draft_logits",
        "use_fp64",
    ),
    "CandidateSampler._cache_draft_logits": (
        "self",
        "candidate_ids",
        "num_sample",
        "idx_mapping",
        "draft_logits",
    ),
    "CandidateSampler.__init__": (
        "self",
        "max_num_reqs",
        "num_steps",
        "top_k",
        "device",
    ),
    "DFlash2Qwen3ForCausalLM.__init__": (
        "self",
        "vllm_config",
        "prefix",
    ),
    "DFlash2Qwen3ForCausalLM.compute_candidates": (
        "self",
        "hidden_states",
    ),
}
_P = inspect.Parameter.POSITIONAL_OR_KEYWORD
_K = inspect.Parameter.KEYWORD_ONLY
_VA = inspect.Parameter.VAR_POSITIONAL
_VK = inspect.Parameter.VAR_KEYWORD
_E = inspect.Parameter.empty
_REQUIRED_WRAPPER_API_SIGNATURES = {
    "DFlashGroupedConv.__init__": (
        ("self", _P, _E),
        ("hidden_size", _P, _E),
        ("taps", _P, _E),
        ("group_size", _P, _E),
        ("block_size", _P, _E),
        ("params_dtype", _P, _E),
        ("prefix", _P, _E),
        ("quant_config", _P, None),
    ),
    "DFlashGroupedConv.prepare": (
        ("self", _P, _E),
        ("hidden_states", _P, _E),
    ),
    "DFlashGroupedConv.finish": (
        ("self", _P, _E),
        ("hidden_states", _P, _E),
        ("coefficients", _P, _E),
    ),
    "DFlash2Qwen3DecoderLayer.__init__": (
        ("self", _P, _E),
        ("vllm_config", _P, _E),
        ("config", _K, _E),
        ("layer_idx", _K, _E),
        ("cache_config", _K, None),
        ("quant_config", _K, None),
        ("prefix", _K, ""),
    ),
    "DFlash2Qwen3DecoderLayer.forward": (
        ("self", _P, _E),
        ("positions", _P, _E),
        ("hidden_states", _P, _E),
        ("residual", _P, _E),
    ),
    "CandidateSelector.__init__": (
        ("self", _P, _E),
        ("args", _VA, _E),
        ("vllm_config", _K, None),
        ("prefix", _K, ""),
        ("kwargs", _VK, _E),
    ),
    "CandidateSelector.forward": (
        ("self", _P, _E),
        ("candidate_ids", _P, _E),
        ("unary_logits", _P, _E),
        ("hidden_states", _P, _E),
        ("anchor_token_ids", _P, _E),
    ),
    "DFlash2Qwen3Model.__init__": (
        ("self", _P, _E),
        ("vllm_config", _K, _E),
        ("start_layer_id", _K, 0),
        ("prefix", _K, ""),
    ),
    "DFlash2Qwen3Model.forward": (
        ("self", _P, _E),
        ("input_ids", _P, _E),
        ("positions", _P, _E),
        ("input_embeds", _P, None),
    ),
    "DFlash2Qwen3Model.load_weights": (
        ("self", _P, _E),
        ("weights", _P, _E),
    ),
    "DFlash2Qwen3ForCausalLM.forward": (
        ("self", _P, _E),
        ("input_ids", _P, _E),
        ("positions", _P, _E),
        ("inputs_embeds", _P, None),
    ),
    "DFlash2Qwen3ForCausalLM.load_weights": (
        ("self", _P, _E),
        ("weights", _P, _E),
    ),
    "DFlash2Qwen3ForCausalLM.precompute_and_store_context_kv": (
        ("self", _P, _E),
        ("context_states", _P, _E),
        ("context_positions", _P, _E),
        ("context_slot_mapping", _P, None),
    ),
    "DFlash2Qwen3ForCausalLM.get_draft_kv_cache_layer_names": (("self", _P, _E),),
}


def _contract_error(installed_version: str, detail: str) -> RuntimeError:
    return RuntimeError(
        "ATOM DFlash2 requires pinned vLLM "
        f"{PINNED_VLLM_VERSION} at commit {PINNED_VLLM_COMMIT}; installed "
        f"version is {installed_version}. Missing or incompatible contract: "
        f"{detail}. Install atom/plugin/vllm/vllm-version.env exactly."
    )


def _read_vllm_commit_id() -> str | None:
    try:
        from vllm._version import __commit_id__
    except (ImportError, ModuleNotFoundError):
        return None
    return str(__commit_id__) if __commit_id__ else None


def _vllm_source_fingerprints() -> dict[str, str]:
    fingerprints = {}
    for module_name in _PINNED_SOURCE_FINGERPRINTS:
        spec = importlib.util.find_spec(module_name)
        path = getattr(spec, "origin", None)
        if path is None:
            continue
        fingerprints[module_name] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return fingerprints


def _validate_vllm_build_identity(installed_version: str) -> None:
    commit_id = _read_vllm_commit_id()
    exact_commit = commit_id in {
        PINNED_VLLM_COMMIT,
        f"g{PINNED_VLLM_COMMIT}",
        _PINNED_COMMIT_VERSION_FRAGMENT,
    }
    exact_wheel = bool(
        re.fullmatch(
            rf"0\.31\.1\.dev0\+{_PINNED_COMMIT_VERSION_FRAGMENT}"
            r"\.d\d{8}(?:\.rocm\d+)?",
            installed_version,
        )
    )
    exact_source = (
        installed_version == PINNED_VLLM_VERSION
        and _vllm_source_fingerprints() == _PINNED_SOURCE_FINGERPRINTS
    )
    if (
        exact_commit and (exact_wheel or installed_version == PINNED_VLLM_VERSION)
    ) or exact_source:
        return
    detail = (
        "source fingerprint/commit identity: "
        f"commit_id={commit_id!r}, source_fingerprints="
        f"{_vllm_source_fingerprints()!r}"
    )
    raise _contract_error(installed_version, detail)


def validate_vllm_dflash2_contract() -> None:
    """Fail before model construction when pinned DFlash2 V2 drifts."""
    installed_version = importlib.metadata.version("vllm")
    _validate_vllm_build_identity(installed_version)

    try:
        from vllm.config import VllmConfig
        from vllm.model_executor.models import qwen3_dflash as dflash1
        from vllm.model_executor.models import registry
        from vllm.model_executor.models.qwen3_dflash2 import (
            CandidateSelector,
            DFlash2Qwen3DecoderLayer,
            DFlash2Qwen3ForCausalLM,
            DFlash2Qwen3Model,
            DFlashGroupedConv,
        )
        from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
            DFlashSpeculator,
        )
        from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import (
            CandidateSampler,
            DFlash2Speculator,
        )
    except (ImportError, ModuleNotFoundError) as exc:
        raise _contract_error(installed_version, str(exc)) from exc

    hierarchy = (
        (
            "DFlash2Qwen3ForCausalLM hierarchy",
            DFlash2Qwen3ForCausalLM.__bases__,
            (dflash1.DFlashQwen3ForCausalLM,),
        ),
        (
            "DFlash2Qwen3Model hierarchy",
            DFlash2Qwen3Model.__bases__,
            (dflash1.DFlashQwen3Model,),
        ),
        (
            "DFlash2Qwen3DecoderLayer hierarchy",
            DFlash2Qwen3DecoderLayer.__bases__,
            (dflash1.DFlashQwen3DecoderLayer,),
        ),
        (
            "DFlashGroupedConv hierarchy",
            DFlashGroupedConv.__bases__,
            (torch.nn.Module,),
        ),
        (
            "DFlash2Speculator hierarchy",
            DFlash2Speculator.__bases__,
            (DFlashSpeculator,),
        ),
    )
    for label, actual, expected in hierarchy:
        if actual != expected:
            raise _contract_error(
                installed_version,
                f"{label}: got {actual!r}, expected {expected!r}",
            )

    ownership = (
        ("CandidateSelector", CandidateSelector, _UPSTREAM_MODULE),
        ("CandidateSampler", CandidateSampler, _SPECULATOR_MODULE),
        ("DFlash2Speculator", DFlash2Speculator, _SPECULATOR_MODULE),
    )
    for label, owner, expected_module in ownership:
        if owner.__module__ != expected_module:
            raise _contract_error(
                installed_version,
                f"{label} ownership is {owner.__module__!r}, expected "
                f"{expected_module!r}",
            )

    if "_ignore_compile_vllm" not in CandidateSelector.__dict__:
        raise _contract_error(
            installed_version,
            "CandidateSelector compile tag _ignore_compile_vllm is absent",
        )
    model_init_source = inspect.getsource(DFlash2Qwen3Model.__init__)
    if 'set_model_tag("dflash2_candidate_selector")' not in model_init_source:
        raise _contract_error(
            installed_version,
            "DFlash2Qwen3Model candidate-selector compile tag is absent",
        )
    compute_source = inspect.getsource(DFlash2Qwen3ForCausalLM.compute_candidates)
    for required in ("get_top_k_tokens", "candidate_selector.top_k"):
        if required not in compute_source:
            raise _contract_error(
                installed_version,
                f"compute_candidates top-k semantic {required!r} is absent",
            )

    owners = {
        "DFlash2Speculator": DFlash2Speculator,
        "CandidateSampler": CandidateSampler,
        "DFlash2Qwen3ForCausalLM": DFlash2Qwen3ForCausalLM,
    }
    for qualified_name, expected_parameters in _REQUIRED_METHOD_PARAMETERS.items():
        owner_name, method_name = qualified_name.split(".", 1)
        owner = owners[owner_name]
        method = getattr(owner, method_name, None)
        if method is None:
            raise _contract_error(installed_version, qualified_name)
        actual_parameters = tuple(inspect.signature(method).parameters)
        if actual_parameters != expected_parameters:
            raise _contract_error(
                installed_version,
                f"{qualified_name} signature {actual_parameters!r}, expected "
                f"{expected_parameters!r}",
            )

    wrapper_api_owners = {
        "DFlashGroupedConv": DFlashGroupedConv,
        "DFlash2Qwen3DecoderLayer": DFlash2Qwen3DecoderLayer,
        "CandidateSelector": CandidateSelector,
        "DFlash2Qwen3Model": DFlash2Qwen3Model,
        "DFlash2Qwen3ForCausalLM": DFlash2Qwen3ForCausalLM,
    }
    for qualified_name, expected_signature in _REQUIRED_WRAPPER_API_SIGNATURES.items():
        owner_name, method_name = qualified_name.split(".", 1)
        method = getattr(wrapper_api_owners[owner_name], method_name, None)
        if method is None:
            raise _contract_error(installed_version, qualified_name)
        actual_signature = tuple(
            (parameter.name, parameter.kind, parameter.default)
            for parameter in inspect.signature(method).parameters.values()
        )
        if actual_signature != expected_signature:
            raise _contract_error(
                installed_version,
                f"{qualified_name} signature {actual_signature!r}, expected "
                f"{expected_signature!r}",
            )

    generate_default = (
        inspect.signature(DFlash2Speculator._generate_draft)
        .parameters["cudagraph_runtime_mode"]
        .default
    )
    if generate_default is not CUDAGraphMode.NONE:
        raise _contract_error(
            installed_version,
            "DFlash2Speculator._generate_draft cudagraph_runtime_mode default "
            f"is {generate_default!r}, expected CUDAGraphMode.NONE",
        )

    v2_probe = SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="dflash",
            draft_model_config=SimpleNamespace(
                architectures=["DFlash2DraftModel"],
            ),
        )
    )
    is_candidate = getattr(VllmConfig, "_is_dflash_candidate_draft", None)
    if is_candidate is None or not is_candidate(v2_probe):
        raise _contract_error(
            installed_version,
            "V2 DFlash2 candidate-head forcing is absent",
        )
    v1_probe_source = inspect.getsource(
        VllmConfig._get_v1_model_runner_unsupported_features
    )
    if (
        "_is_dflash_candidate_draft" not in v1_probe_source
        or "DFlash candidate-head drafts" not in v1_probe_source
    ):
        raise _contract_error(
            installed_version,
            "V2 DFlash2 candidate-head forcing is not wired into the V1 refusal",
        )

    registration = registry.ModelRegistry.models.get("DFlash2DraftModel")
    registered_pair = (
        getattr(registration, "module_name", None),
        getattr(registration, "class_name", None),
    )
    allowed_registrations = {
        (_UPSTREAM_MODULE, "DFlash2Qwen3ForCausalLM"),
        (_WRAPPER_MODULE, _WRAPPER_CLASS),
    }
    if registered_pair not in allowed_registrations:
        raise _contract_error(
            installed_version,
            f"DFlash2DraftModel registry mapping is {registered_pair!r}",
        )

    dtype, fill = DFlash2Speculator.draft_logits_spec(
        object.__new__(DFlash2Speculator), None
    )
    if dtype is not torch.float32 or fill != -float("inf"):
        raise _contract_error(
            installed_version,
            "DFlash2Speculator.draft_logits_spec must return " "(torch.float32, -inf)",
        )


def assert_dflash2_registry_override() -> None:
    """Prove the upstream draft registration is no longer active."""
    from vllm.model_executor.models import registry

    registration = registry.ModelRegistry.models.get("DFlash2DraftModel")
    actual = (
        getattr(registration, "module_name", None),
        getattr(registration, "class_name", None),
    )
    expected = (_WRAPPER_MODULE, _WRAPPER_CLASS)
    if actual != expected:
        raise RuntimeError(
            "ATOM DFlash2 registry override is not active: expected "
            f"{expected[0]}:{expected[1]}, got {actual[0]}:{actual[1]}. "
            "The upstream qwen3_dflash2 registration must not remain active."
        )


class ATOMDFlashGroupedConv(VllmDFlashGroupedConv):
    """Upstream parameter/layout contract with ATOM's one-launch fused op."""

    def _convolve(
        self,
        hidden_states: torch.Tensor,
        delta: torch.Tensor,
        side: int,
    ) -> torch.Tensor:
        return dflash2_grouped_conv(
            hidden_states,
            delta,
            self.base_kernel[side],
            self.block_size,
            self.group_size,
        )


class ATOMDFlash2Qwen3DecoderLayer(VllmDFlash2Qwen3DecoderLayer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        config,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config,
            config=config,
            layer_idx=layer_idx,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
        )
        draft_config = config.dflash_config
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        conv_args = {
            "hidden_size": config.hidden_size,
            "taps": int(draft_config["conv_kernel_size"]),
            "group_size": int(draft_config["conv_group_size"]),
            "block_size": 1 + speculative_config.num_speculative_tokens,
            "params_dtype": vllm_config.model_config.dtype,
            "quant_config": quant_config,
        }
        self.attention_conv = ATOMDFlashGroupedConv(
            **conv_args,
            prefix=maybe_prefix(prefix, "attention_conv"),
        )
        self.mlp_conv = ATOMDFlashGroupedConv(
            **conv_args,
            prefix=maybe_prefix(prefix, "mlp_conv"),
        )


class ATOMDFlash2Qwen3Model(VllmDFlash2Qwen3Model):
    decoder_layer_cls = ATOMDFlash2Qwen3DecoderLayer


def _require_text_positions(positions: torch.Tensor) -> None:
    if positions.ndim != 1:
        raise ValueError(
            "ATOM vLLM DFlash2 is text-only and requires one-dimensional "
            f"positions; MRoPE/multimodal positions with shape "
            f"{tuple(positions.shape)} are not supported. Run the target "
            "without DFlash2 for multimodal requests."
        )


class DFlash2Qwen3ForCausalLM(VllmDFlash2Qwen3ForCausalLM):
    """Pinned V2 draft model; vLLM still owns speculator and sampling state."""

    model_cls = ATOMDFlash2Qwen3Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        speculative_config = vllm_config.speculative_config
        if speculative_config is None:
            raise ValueError("DFlash2DraftModel requires speculative_config")
        draft_model_config = speculative_config.draft_model_config
        if draft_model_config is None:
            raise ValueError("DFlash2DraftModel requires draft_model_config")
        draft_config = draft_model_config.hf_config
        rope = (
            getattr(draft_config, "rope_parameters", None)
            or getattr(draft_config, "rope_scaling", None)
            or {}
        )
        draft_uses_mrope = bool(
            getattr(draft_config, "mrope_section", None)
            or (isinstance(rope, dict) and rope.get("mrope_section"))
        )
        parallel_config = vllm_config.parallel_config
        geometry = validate_dflash2_admission(
            draft_config,
            vllm_config.model_config.hf_config,
            speculative_config.num_speculative_tokens,
            pipeline_parallel_size=parallel_config.pipeline_parallel_size,
            prefill_context_parallel_size=(
                parallel_config.prefill_context_parallel_size
            ),
            tensor_parallel_size=getattr(parallel_config, "tensor_parallel_size", None),
            enable_expert_parallel=getattr(
                parallel_config, "enable_expert_parallel", None
            ),
            decode_context_parallel_size=getattr(
                parallel_config, "decode_context_parallel_size", 1
            ),
            enable_mixed_prefill_decode=getattr(
                getattr(vllm_config, "scheduler_config", None),
                "enable_mixed_prefill_decode",
                False,
            ),
            enable_tbo=getattr(parallel_config, "enable_dbo", False),
            kv_transfer_config=getattr(vllm_config, "kv_transfer_config", None),
            draft_uses_mrope=draft_uses_mrope,
            draft_is_multimodal=(
                getattr(draft_model_config, "multimodal_config", None) is not None
            ),
            mono_enabled=bool(getattr(vllm_config, "atom_qwen38_mono_enabled", False)),
        )
        if geometry.profile.tap_adapter_id not in {
            "qwen38_post_layer",
            "minimax_m31_post_layer",
            "glm53_flash_post_layer",
            "glm53_post_layer",
        }:
            raise NotImplementedError(
                f"DFlash2 profile {geometry.profile.profile_id!r} passed exact "
                "admission, but its target tap adapter "
                f"{geometry.profile.tap_adapter_id!r} is not registered in the "
                "vLLM plugin yet"
            )
        self._dflash2_profile = geometry.profile
        self._draft_kv_requested = getattr(speculative_config, "kv_cache_dtype", None)
        self._draft_kv_contract_logged = False
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _require_text_positions(positions)
        return super().forward(input_ids, positions, inputs_embeds)

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping=None,
    ) -> None:
        _require_text_positions(context_positions)
        if (
            context_slot_mapping is not None
            and self._draft_kv_requested is not None
            and not self._draft_kv_contract_logged
        ):
            caches = [layer.self_attn.attn.kv_cache for layer in self.model.layers]
            dtype = validate_bound_dflash2_kv(
                caches,
                self._draft_kv_requested,
                expected_layers=self._dflash2_profile.num_hidden_layers,
            )
            logger.info(
                "DFlash2 private KV bound: profile=%s layers=%d "
                "requested=%s dtype=%s",
                self._dflash2_profile.profile_id,
                len(caches),
                self._draft_kv_requested,
                dtype,
            )
            self._draft_kv_contract_logged = True
        return super().precompute_and_store_context_kv(
            context_states,
            context_positions,
            context_slot_mapping,
        )


validate_vllm_dflash2_contract()

EntryClass = DFlash2Qwen3ForCausalLM
