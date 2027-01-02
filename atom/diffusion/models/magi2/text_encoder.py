# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""MAGI-2 text conditioning: features of Qwen3.5-27B.

Text-to-video only; reference images and videos would join the same message.
"""

import torch

from atom.diffusion.host_staging import HostStagedModel

FEATURE_LAYER = 61
MAX_PROMPT_TOKENS = 16384

# The DiT was trained on features computed behind this exact text, also when a
# request has no references.
_PREAMBLE = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
    "User Prompt:"
)


def prompt_tokens(tokenizer, prompt: str) -> tuple[list[int], int]:
    """Token ids of the user turn, and where the prompt starts in them.

    The line break before the prompt is its own token: encoding it together
    with the prompt could merge the two.
    """
    if not prompt.strip():
        raise ValueError("prompt must be non-empty")

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    body = encode(prompt)
    if len(body) > MAX_PROMPT_TOKENS:
        raise ValueError(
            f"prompt has {len(body)} tokens; the limit is {MAX_PROMPT_TOKENS}"
        )
    head = encode("<|im_start|>user\n" + _PREAMBLE) + encode("\n")
    return head + body + encode("<|im_end|>\n"), len(head)


class Magi2TextEncoder(HostStagedModel):
    def __init__(self, model, tokenizer, *, device: torch.device | str) -> None:
        super().__init__(model, device=device)
        self.tokenizer = tokenizer

    @classmethod
    def from_pretrained(
        cls, path: str, *, device: torch.device | str = "cpu"
    ) -> "Magi2TextEncoder":
        from transformers import AutoConfig, AutoTokenizer, Qwen3_5Model

        config = AutoConfig.from_pretrained(path)
        # Nothing above the feature layer is read, so it is not loaded.
        text = config.text_config
        text.num_hidden_layers = FEATURE_LAYER + 1
        text.layer_types = text.layer_types[: FEATURE_LAYER + 1]
        model = Qwen3_5Model.from_pretrained(path, config=config, dtype=torch.bfloat16)
        tokenizer = AutoTokenizer.from_pretrained(path)
        return cls(model.to(device).eval(), tokenizer, device=device)

    @torch.no_grad()
    def encode(self, prompt: str) -> torch.Tensor:
        """``[tokens, 5120]`` BF16 rows, from the first prompt token to the end."""
        ids, start = prompt_tokens(self.tokenizer, prompt)
        captured = []
        # A hook, because the last entry of ``hidden_states`` has the model's
        # final norm applied and this layer is the last one kept.
        layer = self.model.language_model.layers[FEATURE_LAYER]
        handle = layer.register_forward_hook(
            lambda _module, _args, out: captured.append(
                out[0] if isinstance(out, tuple) else out
            )
        )
        try:
            self.model(
                input_ids=torch.tensor([ids], device=self.device), use_cache=False
            )
        finally:
            handle.remove()
        return captured[0][0, start:]
