# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Score local interleaved media examples. References stay on the client."""

import base64
import json
import re
import unicodedata
from pathlib import Path

from .client import digest


def _part(root, item):
    if isinstance(item, str):
        return {"type": "text", "text": item}
    (kind,) = item
    path = (root / item[kind]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("media outside the manifest directory")
    ext = path.suffix.lower()[1:]
    if kind == "image" and ext in {"png", "jpeg", "jpg", "webp"}:
        mime = "jpeg" if ext == "jpg" else ext
        data = base64.b64encode(path.read_bytes()).decode()
        return {
            "type": "image_url",
            "image_url": {"url": f"data:image/{mime};base64,{data}"},
        }
    if kind == "audio" and ext in {"wav", "mp3"}:
        data = base64.b64encode(path.read_bytes()).decode()
        return {"type": "input_audio", "input_audio": {"data": data, "format": ext}}
    raise ValueError("unsupported media")


def messages(root, case):
    parts = [_part(root, part) for part in case["content"]]
    result = []
    if "system" in case:
        result.append({"role": "system", "content": case["system"]})
    result.append({"role": "user", "content": parts})
    return result


def cases(path: Path):
    path = path.resolve()
    with path.open(encoding="utf-8") as rows:
        for line in rows:
            case = json.loads(line)
            metric = case["metric"]
            refs = case["answers"]
            if (
                metric not in ("choice", "exact", "wer")
                or not isinstance(refs, list)
                or not refs
                or not all(isinstance(x, str) and x.strip() for x in refs)
                or not isinstance(case["content"], list)
                or not case["content"]
            ):
                raise ValueError("invalid multimodal example")
            if metric == "choice" and (
                not re.fullmatch("[A-Z]{2,}", case["labels"])
                or not all(len(r) == 1 and r in case["labels"] for r in refs)
            ):
                raise ValueError("invalid choice labels")
            if metric == "wer" and (len(refs) != 1 or not words(refs[0])):
                raise ValueError("WER requires one non-empty transcript")
            # Hash the bytes, not just paths. Do not hold a dataset of base64 in memory.
            media = digest(messages(path.parent, case))
            yield case["id"], digest([case, media]), (path.parent, case, media)


def words(text):
    return re.findall(
        r"[^\W_]+(?:'[^\W_]+)*", unicodedata.normalize("NFKC", text).casefold()
    )


def edits(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, a in enumerate(reference, 1):
        row = [i]
        for j, b in enumerate(hypothesis, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (a != b)))
        previous = row
    return previous[-1]


def _choice_answer(line):
    candidate, marked = re.subn(
        r"^(?:(?:final answer|answer)(?:\s+is\b\s*[:：]?|\s*[:：])|(?:答案(?:是)?|选)\s*[:：]?)\s*",
        "",
        line.replace("**", "").strip(),
        flags=re.IGNORECASE,
    )
    box = re.fullmatch(r"\\boxed\{([^{}]*)\}[.。]?", candidate)
    if box:
        return box.group(1).strip(), True
    return candidate, bool(marked) or candidate.startswith(r"\boxed{")


_LABEL = re.compile(r"(?:[a-zA-Z]|\([a-zA-Z]\))[.。]?")
_OPTION = re.compile(r"^(?:\([a-zA-Z]\)|[A-Z](?:[.、:：]|\s*-|\s+is correct\b))")
_ALTERNATIVE = re.compile(
    r"\([a-zA-Z]\)|(?<!\w)[A-Z](?:[.、:：)]|$)"
    r"|(?:(?i:\bor\b|\band\b)|或|和|[,，、/;&+])\s*(?:[A-Z](?![a-zA-Z])|[a-z][.。]?$)"
)


def _ambiguous_option(tail):
    # A leading label is useful only when the rest is one option's text.
    depth = 0
    for char in tail:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                return True
    return depth != 0 or bool(_ALTERNATIVE.search(tail))


def choice_label(text, labels):
    lines = text.strip().splitlines()
    if not lines:
        return ""
    for index in (-1, 0):
        line, explicit = _choice_answer(lines[index])
        standalone = _LABEL.fullmatch(line)
        option = _OPTION.match(line)
        if standalone or option:
            if not standalone and _ambiguous_option(line[option.end() :]):
                return ""
            # A final standalone label can follow the listed options. Several
            # standalone labels, or several options alone, are not a selection.
            competing = _LABEL.fullmatch if standalone else _OPTION.match
            if not explicit and any(
                competing(_choice_answer(other)[0])
                for other in (lines[:-1] if index == -1 else lines[1:])
            ):
                return ""
            label = line.lstrip("(")[0].upper()
            return label if label in labels else ""
        if (
            explicit
            or re.match(r"^\([a-zA-Z]\b|^[a-zA-Z]\)", line)
            or (re.match(r"^[a-zA-Z]\b", line) and _ALTERNATIVE.search(line[1:]))
        ):
            # Never substitute a listed option for an unparseable final answer.
            return ""
    return ""


async def evaluate(chat, payload, *, inline_thinking=False):
    root, case, expected = payload
    request = messages(root, case)
    if digest(request) != expected:
        raise ValueError("media changed after planning")
    reply = await chat(request)
    if reply.finish == "tool_calls" or reply.message.get("tool_calls"):
        raise ValueError("unexpected tool calls")
    text = (reply.message.get("content") or "").strip()
    metric, refs = case["metric"], case["answers"]
    if metric == "choice":
        text = text.rsplit("</think>", 1)[-1].split("<think>", 1)[0].strip()
    elif inline_thinking and text.startswith("<think>"):
        # An unfinished reasoning block contains no visible answer.
        text = text.partition("</think>")[2].strip()
    capped = reply.finish == "length"
    if metric == "wer":
        ref = words(refs[0])
        scores = {"wer": [edits(ref, words(text)), len(ref)]}
        parsed = bool(words(text))
    else:
        if metric == "choice":
            value = choice_label(text, case["labels"])
        else:
            # Choice formatting can be literal answer text, e.g. 2**3 or 选择.
            value = text.splitlines()[-1].strip() if text else ""
        correct = value.casefold() in {r.strip().casefold() for r in refs}
        scores = {"accuracy": [int(correct and not capped), 1]}
        parsed = bool(value)
    return {
        "first": reply.identity,
        "scores": scores,
        "stop": reply.finish,
        "group": digest(
            ["group", case["group"]] if "group" in case else ["task", case["id"]]
        ),
        "stratum": digest(case.get("stratum", "")),
        "counts": {
            "output_tokens": reply.completion,
            "unparsed": int(not parsed),
            "empty": int(not text),
            "length": int(capped),
        },
        "smoke_ok": parsed and not capped,
    }
