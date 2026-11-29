"""RTP-only Qwen3.8 PLE snapshots at cacheable prefix boundaries."""

import torch

from atom.model_ops.qwen4_exp.ops.ple import write_ple_checkpoint_windows
from atom.model_ops.qwen4_exp.ple_layer import Qwen4ExpPLELayer


def bind_ple_checkpoint_hooks(model: torch.nn.Module) -> None:
    """Bind checkpoint writes only on RTP model instances."""
    for module in model.modules():
        if isinstance(module, Qwen4ExpPLELayer):
            module._state_checkpoint_writer = write_ple_checkpoints


def write_ple_checkpoints(
    input_ids: torch.Tensor,
    normalized: torch.Tensor,
    metadata,
    history_width: int,
    conv_state_len: int,
) -> None:
    """Persist PLE n-gram and convolution windows for every GDN checkpoint."""
    targets = getattr(metadata, "rtp_checkpoint_targets", None)
    if targets is None:
        return
    # MTP capacity has extra candidate slots; prefix cache is prefill-only.
    if metadata.num_accepted_tokens is not None:
        raise ValueError("PLE prefix checkpoints require non-speculative prefill")
    write_ple_checkpoint_windows(
        input_ids,
        normalized,
        metadata.ngram_state,
        metadata.conv_state,
        metadata.query_start_loc,
        targets["rows"],
        targets["slots"],
        targets["offs"],
        history_width=history_width,
        conv_state_len=conv_state_len,
    )
