# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Lark grammar of one Kimi-K3 assistant message, tool calls held to their schemas.

A K3 message is ``think? response? tools? <|close|>message<|sep|>`` in XTML
(`encoding_k3.py` in the checkpoint). Reasoning text stays free, and so does
the response unless a response format holds it to a JSON Schema; inside the
tools section every call must name a declared tool and carry each
of its required arguments, so ``<|close|>call`` cannot be sampled before them.
Typed values are held to their schema (each type of a union, or each type an
``enum`` / ``const`` implies, as its own alternative), string ``enum`` /
``const`` values to their literals, and declared keys to their own rules;
other keys are refused when the schema closes ``additionalProperties``.

The grammar may admit a value the schema forbids -- a value whose schema
states no type, ``enum`` or ``const`` (a bare ``anyOf``), or a string past
``enum`` / ``const`` (``pattern``, ``maxLength``) is free -- but it never
refuses an argument the schema allows, with one exception: past
``MAX_PERMUTED_REQUIRED`` required arguments they must come in declaration
order, because enumerating every order grows factorially.

Without it the model can copy an empty call it sees in its own history: on the
Kimi Vendor Verifier ToolCall bench, prompts whose history repeats
``write {}`` get ``write {}`` back. SGLang constrains the same section for
K3 even with ``tool_choice="auto"`` (`kimik3_structural_tag.py`).

The control tokens ``<|open|>``, ``<|close|>`` and ``<|sep|>`` are written as
special tokens, and free text may not spell them from ordinary tokens either,
so the structure cannot be bypassed through a text rule.
"""

import itertools
import json
import math
import re

from atom.structured_output.dsml_grammar import (
    _LITERALS,
    _MIN_GRAMMAR_CHARS,
    _NAME_MAPS,
    ref_segments,
)
from atom.structured_output.schema import UnsupportedSchema

# The XTML `type` attribute values (`_xtml_type` in encoding_k3.py).
XTML_TYPES = ("string", "number", "boolean", "null", "array", "object")
# The JSON Schema types; an integer is written as an XTML number.
KINDS = ("string", "integer", "number", "boolean", "null", "array", "object")
# The XTML delimiters. Free text may not spell them from ordinary tokens
# either, as the text-based parser would read them as structure.
DELIMITERS = ("<|open|>", "<|close|>", "<|sep|>")
# What may stand beside a `$ref` that is the whole parameters schema.
ROOT_REF_KEYS = frozenset(
    ("$ref", "$defs", "definitions", "$schema", "$id", "type", "title", "description")
)
# Required arguments may come in any order. Up to this many, every order is
# enumerated; beyond it they are taken in declaration order.
MAX_PERMUTED_REQUIRED = 4
Q = '"'


def _lit(text: str) -> str:
    return json.dumps(text)


def _open(text: str) -> str:
    return f"<|open|> {_lit(text)} <|sep|>"


def _close(tag: str) -> str:
    return f"<|close|> {_lit(tag)} <|sep|>"


def _attr(value) -> str:
    # `_escape_attr_value` in encoding_k3.py.
    return str(value).replace("&", "&amp;").replace('"', "&quot;")


def _pointer(ref, root: dict):
    """The target of a local ``$ref`` (``#`` or ``#/a/b``) in ``root``, or None."""
    if ref == "#":
        return root
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return None
    node = root
    for part in ref_segments(ref):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _node_at(path: list[str], root):
    """The node ``path`` names from ``root``, across arrays too, or None."""
    node = root
    for part in path:
        if isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        elif isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return None
    return node


def _check_refs_resolve_from_root(root) -> None:
    """Refs are followed here from the parameters' root; under a nested
    ``$id`` they resolve against it instead (as the safety check reads them),
    reaching another node: refused. In a literal only where a ref points into
    it: other literals are data, never read as a schema."""
    pointed: dict = {}  # the local refs' paths, as a trie of segments
    stack = [root]
    while stack:  # not recursive: keywords no check reads may nest deep
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
        elif isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/"):
                at = pointed
                for part in ref_segments(ref):
                    at = at.setdefault(part, {})
            stack.extend(node.values())
    # Each node with the trie under its path: None where no ref reaches below.
    stack = [(root, pointed, False)]
    while stack:
        node, at, rebased = stack.pop()
        if isinstance(node, list):
            stack.extend(
                (item, at.get(str(i)) if at else None, rebased)
                for i, item in enumerate(node)
            )
        elif isinstance(node, dict):
            rebased = rebased or (node is not root and "$id" in node)
            ref = node.get("$ref")
            if rebased and isinstance(ref, str) and ref.startswith("#"):
                raise UnsupportedSchema(
                    "Unsupported tool parameters schema: a `$ref` under a nested `$id`"
                )
            for key, value in node.items():
                below = at.get(key) if at else None
                if key in _NAME_MAPS and isinstance(value, dict):
                    # Its keys are names, not keywords.
                    stack.extend(
                        (v, below.get(name) if below else None, rebased)
                        for name, v in value.items()
                    )
                elif key not in _LITERALS or below is not None:
                    stack.append((value, below, rebased))


def _resolve(schema, root: dict, budget: list[int]):
    """Follow local ``$ref``s against the parameters schema ``root``, each hop
    counted on ``budget`` (arguments may share a long chain)."""
    seen = set()
    while isinstance(schema, dict) and isinstance(schema.get("$ref"), str):
        ref = schema["$ref"]
        _spend(budget, len(ref), kind=1)
        if ref in seen or not isinstance(_pointer(ref, root), dict):
            return {}
        seen.add(ref)
        schema = _pointer(ref, root)
    return schema


def _json_chars(value) -> int:
    """About ``len(json.dumps(value))``, without recursing: a keyword no
    check reads may nest deeper than json.dumps can follow."""
    total, stack = 0, [value]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            total += 2 + 2 * len(node) + sum(len(json.dumps(k)) for k in node)
            stack.extend(node.values())
        elif isinstance(node, list):
            total += 2 + len(node)
            stack.extend(node)
        else:
            total += len(json.dumps(node))
    return total


def _spend(budget: list[int], chars: int, kind: int = 0) -> None:
    """Take ``chars`` from the tools' grammar budget, refusing past it: kind 0
    the grammar's text, kind 1 the work on the way, targets copied and refs
    followed (bounded alike, so a body cannot make the builder work past what
    its grammar may hold)."""
    budget[kind] -= chars
    if budget[kind] < 0:
        raise UnsupportedSchema(
            "Unsupported tool parameters schema: it expands to too large a grammar"
        )


def _localize(schema: dict, root: dict, budget: list[int]) -> dict:
    """Make ``schema``'s refs into the parameters' own structure resolve where
    it is compiled on its own, where ``#`` would name the value instead.

    Each such target is copied under ``$defs`` (its refs rewritten the same
    way) and the ref pointed at the copy; refs into ``$defs`` /
    ``definitions`` already resolve, as those are carried. Unresolvable refs
    are left for the compiler to report. As SGLang's ``_localize_root_refs``.
    One copy a target, however many refs spell it; each counts on ``budget``.
    """
    names: dict = {}  # id(target) -> its name under $defs
    pending = []
    taken = set(schema.get("$defs") or ())

    def rewrite(node):
        if isinstance(node, list):
            return [rewrite(item) for item in node]
        if not isinstance(node, dict):
            return node
        out = {}
        for key, value in node.items():
            if key in _LITERALS:  # data: a "$ref" key inside is not a reference
                out[key] = value
            elif key in _NAME_MAPS and isinstance(value, dict):
                out[key] = {name: rewrite(v) for name, v in value.items()}
            else:
                out[key] = rewrite(value)
        ref = node.get("$ref")
        if (
            isinstance(ref, str)
            and not ref.startswith(("#/$defs/", "#/definitions/"))
            and (target := _pointer(ref, root)) is not None
        ):
            if id(target) not in names:
                _spend(budget, len(json.dumps(target)), kind=1)
                i = len(names)
                while f"root_ref_{i}" in taken:
                    i += 1
                names[id(target)] = f"root_ref_{i}"
                taken.add(names[id(target)])
                pending.append(target)
            out["$ref"] = f"#/$defs/{names[id(target)]}"
        return out

    out = rewrite(schema)
    hoisted = {}
    while pending:
        target = pending.pop()
        hoisted[names[id(target)]] = rewrite(target)
    if hoisted:
        out["$defs"] = {**(out.get("$defs") or {}), **hoisted}
    return out


def _is_kind(value, kind: str) -> bool:
    """Whether a literal is an instance of the JSON Schema type ``kind``."""
    if isinstance(value, bool) or value is None:
        return kind == ("boolean" if isinstance(value, bool) else "null")
    if isinstance(value, (int, float)):
        # Not float(value): a JSON integer past float's range overflows it.
        whole = isinstance(value, int) or value.is_integer()
        return kind == "number" or (kind == "integer" and whole)
    return kind == {str: "string", list: "array", dict: "object"}.get(type(value))


def _kinds(schema: dict) -> list[str] | None:
    """The JSON Schema types a value may take, or None when not stated."""
    kind = schema.get("type")
    if isinstance(kind, str):
        return [kind]
    if isinstance(kind, list):
        return list(dict.fromkeys(k for k in kind if isinstance(k, str)))
    literals = [schema["const"]] if "const" in schema else schema.get("enum")
    if isinstance(literals, list):
        # A number literal covers the integers.
        kinds = [k for k in KINDS if any(_is_kind(v, k) for v in literals)]
        return [k for k in kinds if k != "integer"]
    return None


def _reached(schema, root: dict, carried: dict, budget: list[int]) -> dict:
    """``carried`` (the root's ``$defs`` / ``definitions``) cut to the
    definitions ``schema``'s refs reach, directly or through other refs (``#``
    included): a lexeme carries those, not every one. Each node is read once,
    and counts on the work ``budget`` (arguments may share a large target)."""
    reached = {container: {} for container in carried}
    stack, seen = [schema], set()
    while stack:
        node = stack.pop()
        if not isinstance(node, (dict, list)) or id(node) in seen:
            continue
        seen.add(id(node))  # a list too: many refs may reach one
        _spend(budget, len(node) if isinstance(node, list) else 1, kind=1)
        if isinstance(node, list):
            stack.extend(node)
            continue
        ref = node.get("$ref")
        anchor = (
            isinstance(ref, str) and ref.startswith("#") and ref[1:2] not in ("", "/")
        )
        if anchor or "$dynamicRef" in node:
            # It names a definition by its anchor, not its path: carry them all.
            return dict(carried)
        if isinstance(ref, str) and ref.startswith("#"):
            path = ref_segments(ref) if ref.startswith("#/") else []
            defs = carried.get(path[0]) if path else None
            if len(path) > 1 and isinstance(defs, dict) and path[1] in defs:
                reached[path[0]][path[1]] = defs[path[1]]
                stack.append(defs[path[1]])  # all of it, as DSML reads one
            # And the target itself, read as the schema the ref makes it, even
            # inside a literal (`#/$defs/X/default`) or across an array.
            stack.append(_node_at(path, root))
        for key, value in node.items():
            if key in _NAME_MAPS and isinstance(value, dict):
                stack.extend(value.values())
            elif key not in _LITERALS:
                stack.append(value)
    return reached


def _variant(
    target: dict, kind: str, root: dict, reached, budget: list[int]
) -> str | None:
    """``type="T"<|sep|>VALUE`` for the values of type ``kind``, or None if
    the schema admits none of them. ``reached()`` gives the definitions a
    JSON value's lexeme carries, read only when one is written."""
    xtml = "number" if kind == "integer" else kind
    if xtml not in XTML_TYPES:
        return None
    literals = [target["const"]] if "const" in target else target.get("enum")
    if isinstance(literals, list):
        _spend(budget, len(literals), kind=1)  # a shared enum is read again
        literals = [v for v in literals if _is_kind(v, kind)]
        if not literals:
            return None
    head = f"{_lit(xtml + Q)} <|sep|>"
    if kind == "string":  # written raw, not as JSON
        if literals is None:
            return f"{head} TEXT?"
        words = [_lit(v) for v in literals if v]
        if not words:  # only the empty string
            return head
        return f"{head} ({' | '.join(words)}){'?' if '' in literals else ''}"
    json_schema = {**target, "type": kind, **reached()}
    if literals is not None:
        json_schema.pop("const", None)
        json_schema["enum"] = literals
    return f"{head} %json {json.dumps(_localize(json_schema, root, budget))}"


def _value(schema, root: dict, carried: dict, budget: list[int]) -> str:
    """The rule for ``type="T"<|sep|>VALUE`` of one argument: one alternative
    per type the schema allows. ``root`` is the parameters schema and
    ``carried`` its own ``$defs`` / ``definitions``, so a ``$ref`` inside a
    typed value still resolves where it is compiled on its own."""
    target = _resolve(schema, root, budget)
    if isinstance(target, dict) and not isinstance(target.get("enum", []), list):
        raise UnsupportedSchema(
            "Unsupported tool parameters schema: `enum` must be an array"
        )
    for listed in ("enum", "type"):  # _kinds reads them, again each argument
        if isinstance(target, dict) and isinstance(target.get(listed), list):
            _spend(budget, len(target[listed]), kind=1)
    kinds = _kinds(target) if isinstance(target, dict) else None
    if kinds is None:
        types = " | ".join(_lit(t) for t in XTML_TYPES)
        return f"({types}) {_lit(Q)} <|sep|> TEXT?"
    # The definitions a JSON value's lexeme carries: read once, and only if
    # one is written.
    cache: list[dict] = []

    def reached() -> dict:
        if not cache:
            cache.append(_reached(target, root, carried, budget))
        return cache[0]

    variants = [v for k in kinds if (v := _variant(target, k, root, reached, budget))]
    if not variants:
        raise ValueError("A tool argument schema admits no value")
    return variants[0] if len(variants) == 1 else f"({' | '.join(variants)})"


def _key_except(words: list[str]) -> str:
    """A regex for an attribute value (no ``"<>&``) that is none of ``words``.

    Walks the words' trie: at each node a character no word continues with
    leaves the set, a character some word continues with descends, and the
    string may stop at a node no word ends at.
    """
    trie: dict = {}
    for word in words:
        node = trie
        for ch in word:
            node = node.setdefault(ch, {})
        node[None] = True

    def esc(text: str) -> str:
        return re.escape(text).replace("/", "\\/")

    def walk(node: dict, root: bool) -> str:
        nexts = [ch for ch in node if ch is not None]
        branches = [f'[^"<>&{"".join(esc(c) for c in nexts)}][^"<>&]*']
        branches += [esc(ch) + walk(node[ch], False) for ch in nexts]
        body = "(" + "|".join(branches) + ")"
        return body if root or None in node else body + "?"

    return walk(trie, True)


def _call_rules(index: int, function: dict, budget: list[int]) -> tuple[str, list[str]]:
    root = function.get("parameters") or {}
    _check_refs_resolve_from_root(root)
    params = _resolve(root, root, budget)  # parameters may be a `$ref` themselves
    if params is not root and set(root) - ROOT_REF_KEYS:
        raise ValueError("Tool parameters combine a $ref with other keywords")
    props = params.get("properties") or {}
    carried = {k: root[k] for k in ("$defs", "definitions") if k in root}
    extra = params.get("additionalProperties", True)
    if not isinstance(params.get("required") or [], list):
        raise UnsupportedSchema(
            "Unsupported tool parameters schema: `required` must be an array"
        )
    required = list(
        dict.fromkeys(k for k in params.get("required") or () if isinstance(k, str))
    )
    rule = f"call_{index}"
    rules = []

    def spend(text: str) -> None:  # each argument carries the definitions it reaches
        _spend(budget, len(text))
        rules.append(text)

    # <|open|>argument key="K" type="T"<|sep|>VALUE<|close|>argument<|sep|>
    names = {}
    for i, key in enumerate([*props, *(k for k in required if k not in props)]):
        names[key] = f"{rule}_arg_{i}"
        schema = props.get(key, extra if isinstance(extra, dict) else {})
        head = f'argument key="{_attr(key)}" type="'
        spend(
            f"{names[key]}: <|open|> {_lit(head)} {_value(schema, root, carried, budget)} "
            f"{_close('argument')}"
        )
    optional = [names[k] for k in props if k not in required]
    if extra is not False:  # undeclared keys, never a declared one
        undeclared = _value(
            extra if isinstance(extra, dict) else {}, root, carried, budget
        )
        spend(
            f"{rule}_arg_extra: <|open|> {_lit('argument key=' + Q)} "
            f"/{_key_except([_attr(k) for k in names])}/ {_lit(Q + ' type=' + Q)} "
            f"{undeclared} {_close('argument')}"
        )
        optional.append(f"{rule}_arg_extra")
    any_optional = f"({' | '.join(optional)})*" if optional else ""

    def ordered(keys) -> str:
        parts = [any_optional]
        for key in keys:
            parts += [names[key], any_optional]
        return " ".join(p for p in parts if p)

    # The optional arguments repeat between every two required ones, in every
    # order: counted before they are written, as they can dwarf the rest.
    n_orders = (
        math.factorial(len(required)) if len(required) <= MAX_PERMUTED_REQUIRED else 1
    )
    repeated = n_orders * (len(required) + 1) * len(any_optional)
    _spend(budget, repeated)
    if not required:
        arguments = any_optional
    elif len(required) <= MAX_PERMUTED_REQUIRED:
        orders = itertools.permutations(required)
        arguments = "(" + " | ".join(ordered(o) for o in orders) + ")"
    else:
        arguments = ordered(required)
    # <|open|>call tool="NAME" index="N"<|sep|>ARGUMENTS<|close|>call<|sep|>
    head = f'call tool="{_attr(function["name"])}" index="'
    call = (
        f"{rule}: <|open|> {_lit(head)} /[0-9]+/ {_lit(Q)} <|sep|> {arguments} "
        f"{_close('call')}"
    )
    _spend(budget, len(call) - repeated)
    rules.append(call)
    return rule, rules


def build_tool_call_grammar(
    functions: list[dict],
    *,
    required: bool,
    starts_in_reasoning: bool,
    answer: str | None = None,
) -> str:
    """Lark (llguidance) grammar for the rest of a K3 assistant message.

    ``functions``: the callable function objects (``name``/``parameters``).
    ``required``: a tools section must be written (``tool_choice`` required or
    a named function). ``starts_in_reasoning``: the prompt opened the think
    channel; otherwise K3's generation prompt opened the response channel.
    ``answer``: what the response text must be (a response format's ``%json``
    lexeme), None for free text. Reasoning stays free either way. A message
    without a call must then answer; the response before a call may be empty,
    as a reply with calls and no text has no answer to check.
    """
    calls, rules = [], []
    # As the DSML grammar's: past this, the tools' grammar is refused.
    budget = [max(_MIN_GRAMMAR_CHARS, 2 * _json_chars(functions))] * 2
    for i, function in enumerate(functions):
        rule, call_rules = _call_rules(i, function, budget)
        calls.append(rule)
        rules += call_rules
    tools = "tools" if required else "tools?"
    opened = f"{_open('response')} " if starts_in_reasoning else ""
    if answer is None:
        reply, text = f"response? {tools}", "TEXT?"
    elif not calls:
        reply, text = "answered", "answer?"
    else:
        reply = "response? tools" if required else "(answered | response? tools)"
        text = "answer?"
    head = [f"start: {'reasoning? ' if starts_in_reasoning else ''}{reply} end?"]
    if starts_in_reasoning:
        head.append(f"reasoning: TEXT? {_close('think')}")
    head.append(f"response: {opened}{text} {_close('response')}")
    if answer is not None:
        head += [
            f"answered: {opened}answer {_close('response')}",
            f"answer: {answer}",
        ]
    if calls:
        head.append(f"tools: {_open('tools')} ({' | '.join(calls)})+ {_close('tools')}")
    head += [
        f"end: {_close('message')}",
        "TEXT: /(.|\\n)+/ & ~/(.|\\n)*("
        + "|".join(re.escape(d) for d in DELIMITERS)
        + ")(.|\\n)*/",
    ]
    return "\n".join(["%llguidance {}", *head, *rules]) + "\n"
