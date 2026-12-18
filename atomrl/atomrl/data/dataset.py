# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Dataset preprocessing through the model's official HF chat template."""

import hashlib
import json
import logging
import multiprocessing as mp
import os
import pickle

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from atomrl.data.kimi_k3_parser import KimiK3Parser
from atomrl.data.sft_dataset import normalize_messages, tokenize_chat_messages

logger = logging.getLogger(__name__)

_PREPROCESSING_VERSION = "hf-chat-template-v2"
_KIMI_K3_TEMPLATE = "kimi-k3"
# Part of the Kimi K3 cache key. Bump it whenever KimiK3Parser renders or masks
# the same conversation differently, so a cache built before the change is not
# reused.
_KIMI_K3_PARSER_VERSION = 1
# Far past any real window, so the tokenizer's truncation never applies and the
# true length of a conversation is observable.
_PROBE_MAX_LENGTH = 1 << 20
_DROP_OVERLONG = "overlong"
_worker_state = {}


def _dataset_fingerprint(dataset_path: str) -> str:
    """Fingerprint directory datasets so modified shards cannot reuse a cache."""
    if not os.path.isdir(dataset_path):
        return ""
    digest = hashlib.sha256()
    for root, _, filenames in os.walk(dataset_path):
        for filename in sorted(filenames):
            path = os.path.join(root, filename)
            relative = os.path.relpath(path, dataset_path).replace(os.sep, "/")
            digest.update(relative.encode("utf-8"))
            with open(path, "rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
    return digest.hexdigest()


def _tokenizer_fingerprint(tokenizer, tokenizer_path: str) -> str:
    """Identify the effective template and tokenizer revision for cache safety."""
    template = tokenizer.chat_template or ""
    commit = tokenizer.init_kwargs.get("_commit_hash", "")
    local_files = []
    if os.path.isdir(tokenizer_path):
        for name in (
            "chat_template.jinja",
            "tokenizer_config.json",
            "tokenizer.json",
            "tiktoken.model",
            "tokenizer.model",
            "vocab.json",
            "merges.txt",
        ):
            path = os.path.join(tokenizer_path, name)
            if os.path.isfile(path):
                stat = os.stat(path)
                local_files.append((name, stat.st_size, stat.st_mtime_ns))
    payload = {
        "version": _PREPROCESSING_VERSION,
        "path": tokenizer_path,
        "commit": commit,
        "template": template,
        "vocab_size": getattr(tokenizer, "vocab_size", None),
        "assistant_id": tokenizer.convert_tokens_to_ids("<|im_assistant|>"),
        "middle_id": tokenizer.convert_tokens_to_ids("<|im_middle|>"),
        "end_id": tokenizer.convert_tokens_to_ids("<|im_end|>"),
        "local_files": local_files,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _init_worker(
    tokenizer_path: str,
    max_length: int,
    last_turn_loss_only: str,
    min_loss_tokens: int,
    chat_template: str = "hf",
    drop_overlong: bool = False,
    thinking: bool = True,
) -> None:
    _worker_state["tokenizer"] = AutoTokenizer.from_pretrained(
        tokenizer_path, trust_remote_code=True
    )
    _worker_state["max_length"] = max_length
    _worker_state["last_turn_loss_only"] = last_turn_loss_only
    _worker_state["min_loss_tokens"] = min_loss_tokens
    _worker_state["kimi_k3_parser"] = (
        KimiK3Parser(_worker_state["tokenizer"])
        if chat_template == _KIMI_K3_TEMPLATE
        else None
    )
    _worker_state["drop_overlong"] = drop_overlong
    _worker_state["thinking"] = thinking


def _last_turn_only(messages: list[dict]) -> bool:
    configured = _worker_state["last_turn_loss_only"]
    if configured != "auto":
        return configured == "true"
    normalized = normalize_messages(messages)
    for message in normalized:
        if message.get("role") != "assistant":
            continue
        if message.get("reasoning_content"):
            return True
        content = message.get("content")
        if isinstance(content, str):
            start = content.find("<think>")
            end = content.find("</think>", start + len("<think>"))
            if (
                start >= 0
                and end >= 0
                and content[start + len("<think>") : end].strip()
            ):
                return True
    return False


def _tokenize_single_kimi_k3(messages: list[dict]) -> dict | str | None:
    """Tokenize one Kimi K3 sample: a row, None for no loss, or a drop reason."""
    max_length = _worker_state["max_length"]
    drop_overlong = _worker_state["drop_overlong"]
    last_turn_only = _last_turn_only(messages)
    # Parse without truncation when dropping overlong samples. Truncating first
    # makes a long conversation lose its assistant span and then fail the
    # empty-loss-mask check, which reads as a malformed sample when it is
    # really just a long one.
    input_ids, loss_mask = _worker_state["kimi_k3_parser"].parse(
        normalize_messages(messages),
        _PROBE_MAX_LENGTH if drop_overlong else max_length,
        last_turn_only=last_turn_only,
        thinking=_worker_state["thinking"],
    )
    # The trainer slices every sequence to max_length - 1, so a sample of
    # exactly max_length still loses its last token. That is the bar.
    if drop_overlong and len(input_ids) > max(1, max_length - 1):
        return _DROP_OVERLONG
    if int(loss_mask.sum()) < max(1, _worker_state["min_loss_tokens"]):
        return None
    # ndarrays, not list[int]. Every rank keeps the whole preprocessed set
    # resident, and a Python int costs 28 B plus an 8 B slot against 4 B here.
    # At 5M rows x ~2k tokens that is 365 GB per rank for the ids alone. The
    # vocabulary is 163840, so int32 is lossless.
    return {
        "input_ids": input_ids.to(torch.int32).numpy(),
        "loss_mask": loss_mask.to(torch.uint8).numpy(),
    }


def _tokenize_single(messages: list[dict]) -> dict | str | None:
    if _worker_state.get("kimi_k3_parser") is not None:
        return _tokenize_single_kimi_k3(messages)
    input_ids, loss_mask, _ = tokenize_chat_messages(
        _worker_state["tokenizer"],
        messages,
        _worker_state["max_length"],
        last_turn_only=_last_turn_only(messages),
    )
    if int(loss_mask.sum()) < max(1, _worker_state["min_loss_tokens"]):
        return None
    return {
        "input_ids": input_ids.tolist(),
        "loss_mask": loss_mask.tolist(),
    }


def _drop_out_of_vocab_samples(data: list, tokenizer) -> list:
    """Drop samples holding token ids the model has no embedding row for.

    K3's tokenizer registers ChatML markers (<|im_end|>, <|im_user|>, ...) as
    added tokens at ids 163840-163846, past the last row of an embedding table
    that stops at 163839. A conversation quoting one of those markers as
    literal text therefore tokenizes into an id the gather cannot resolve, and
    on ROCm that surfaces as a queue abort with no Python frame -- so it has to
    be caught here rather than diagnosed later.
    """
    # The added markers sit above len(), which tracks the embedding table.
    limit = len(tokenizer)

    kept = []
    offenders: dict[int, int] = {}
    for item in data:
        # Vectorised because this walks every token of every row.
        ids = np.asarray(item["input_ids"])
        bad = np.unique(ids[(ids < 0) | (ids >= limit)])
        if bad.size:
            for token_id in bad.tolist():
                offenders[token_id] = offenders.get(token_id, 0) + 1
            continue
        kept.append(item)

    if offenders:
        logger.warning(
            "Dropped %d/%d samples containing token ids >= %d, which the model "
            "has no embedding row for: %s",
            len(data) - len(kept),
            len(data),
            limit,
            {
                token_id: tokenizer.convert_ids_to_tokens(token_id)
                for token_id in sorted(offenders)
            },
        )

    return kept


def _numpy_row_globals() -> list:
    """What a pickled Kimi K3 row names beyond lists, ints and strings."""
    return [
        np.empty(0).__reduce__()[0],  # NumPy's array reconstructor
        np.ndarray,
        np.dtype,
        type(np.dtype(np.int32)),
        type(np.dtype(np.uint8)),
    ]


def _load_token_cache(cache_path: str, *, numpy_rows: bool) -> list:
    """Read a token cache without running anything the file pickles.

    The cache directory is usually shared storage, and a plain unpickle calls
    whatever a file there names. Rows are lists of ints, or under Kimi K3 the
    two array types ``_tokenize_single_kimi_k3`` returns, so only those are
    let through.
    """
    try:
        if not numpy_rows:
            return torch.load(cache_path, weights_only=True)
        with torch.serialization.safe_globals(_numpy_row_globals()):
            return torch.load(cache_path, weights_only=True)
    except pickle.UnpicklingError as exc:
        raise ValueError(
            f"{cache_path}: the token cache holds something other than token "
            "rows, or rows written under another NumPy major version. Delete "
            "it and preprocess again."
        ) from exc


def load_and_preprocess_dataset(
    dataset_path: str,
    tokenizer_path: str,
    max_length: int,
    chat_template: str = "hf",
    seed: int = 42,
    last_turn_loss_only: str = "false",
    min_loss_tokens: int = 0,
    num_workers: int = 16,
    cache_dir: str = "/dev/shm/atomrl_cache",
    drop_overlong: bool = False,
    thinking: bool = True,
) -> list:
    """Load conversations, render the official template, and cache token masks.

    Rows hold ``input_ids`` and ``loss_mask``: Python lists, except under
    ``chat_template="kimi-k3"``, where both are NumPy arrays (int32 and uint8).

    Args:
        drop_overlong: Drop samples that do not fit ``max_length`` instead of
            truncating them. Kimi K3 only.
        thinking: Passed to the Kimi K3 chat template. Kimi K3 only.
    """
    if isinstance(last_turn_loss_only, bool):
        last_turn_loss_only = str(last_turn_loss_only).lower()
    if last_turn_loss_only not in {"true", "false", "auto"}:
        raise ValueError("last_turn_loss_only must be true, false, or auto")
    is_kimi_k3 = chat_template == _KIMI_K3_TEMPLATE
    if not is_kimi_k3:
        if not thinking:
            raise ValueError(
                f"thinking=False needs chat_template={_KIMI_K3_TEMPLATE!r}; "
                f"chat_template={chat_template!r} has no thinking switch."
            )
        if drop_overlong:
            raise ValueError(
                f"drop_overlong=True needs chat_template={_KIMI_K3_TEMPLATE!r}; "
                f"chat_template={chat_template!r} truncates overlong samples."
            )

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    tokenizer_fingerprint = _tokenizer_fingerprint(tokenizer, tokenizer_path)
    file_stat = ""
    if os.path.isfile(dataset_path):
        stat = os.stat(dataset_path)
        file_stat = f"-{stat.st_size}-{stat.st_mtime_ns}"
    cache_payload = (
        f"{dataset_path}{file_stat}-{max_length}-{chat_template}"
        f"-ltlo={last_turn_loss_only}-mlt={min_loss_tokens}"
        f"-seed={seed}-dataset={_dataset_fingerprint(dataset_path)}"
        f"-tokenizer={tokenizer_fingerprint}"
    )
    if is_kimi_k3:
        cache_payload += (
            f"-pv={_KIMI_K3_PARSER_VERSION}-drop={drop_overlong}-think={thinking}"
        )
    cache_key = hashlib.sha256(cache_payload.encode("utf-8")).hexdigest()
    cache_subdir = os.path.join(cache_dir, "tokenized_dataset")
    cache_path = os.path.join(cache_subdir, f"{cache_key}.pt")
    if os.path.exists(cache_path):
        data = _load_token_cache(cache_path, numpy_rows=is_kimi_k3)
        logger.info("Loaded %d cached samples from %s", len(data), cache_path)
        if is_kimi_k3 and not data:
            raise ValueError(
                f"{dataset_path}: the token cache {cache_path} holds no training "
                "sample. Delete it and preprocess again to see why."
            )
        return data

    from datasets import load_dataset

    if os.path.isfile(dataset_path) and dataset_path.endswith((".jsonl", ".json")):
        source = load_dataset("json", data_files=dataset_path, split="train")
    elif os.path.isfile(dataset_path) and dataset_path.endswith(".parquet"):
        source = load_dataset("parquet", data_files=dataset_path, split="train")
    else:
        source = load_dataset(dataset_path, split="train")
    source = source.shuffle(seed=seed)
    conversations = [
        sample["conversations"]
        for sample in tqdm(source, desc="Loading samples")
        if isinstance(sample.get("conversations"), list)
    ]
    # Kimi K3 only, so the other templates load exactly as they did: a dataset
    # in another layout (a ``messages`` column, say) matches no row, and the run
    # would otherwise go on to cache and train on nothing.
    if is_kimi_k3 and not conversations:
        raise ValueError(
            f"{dataset_path}: none of its {len(source)} rows has a "
            f"`conversations` list (columns: {sorted(source.column_names)}). "
            "Each row needs `conversations`: a list of role/content turns."
        )

    worker_args = (
        tokenizer_path,
        max_length,
        last_turn_loss_only,
        min_loss_tokens,
        chat_template,
        drop_overlong,
        thinking,
    )
    if num_workers <= 1:
        _init_worker(*worker_args)
        results = [
            _tokenize_single(conversation)
            for conversation in tqdm(conversations, desc="Tokenizing")
        ]
    else:
        with mp.Pool(
            num_workers,
            initializer=_init_worker,
            initargs=worker_args,
        ) as pool:
            results = list(
                tqdm(
                    pool.imap(_tokenize_single, conversations, chunksize=64),
                    total=len(conversations),
                    desc="Tokenizing",
                )
            )

    data = [result for result in results if isinstance(result, dict)]
    overlong = sum(1 for result in results if result == _DROP_OVERLONG)
    skipped = len(results) - len(data) - overlong
    if skipped:
        logger.warning("Skipped %d samples with empty loss masks", skipped)
    if overlong:
        logger.warning(
            "Dropped %d samples longer than %d tokens",
            overlong,
            max(1, max_length - 1),
        )
    if is_kimi_k3:
        data = _drop_out_of_vocab_samples(data, tokenizer)
        if not data:
            raise ValueError(
                f"{dataset_path}: no training sample is left of "
                f"{len(conversations)} conversations after preprocessing "
                f"(max_length={max_length}, min_loss_tokens={min_loss_tokens}, "
                f"drop_overlong={drop_overlong}); the warnings above say why."
            )
    os.makedirs(cache_subdir, exist_ok=True)
    torch.save(data, cache_path)
    logger.info("Saved %d preprocessed samples to %s", len(data), cache_path)
    return data
