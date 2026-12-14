# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3 tool-call format.

Every tag is prefixed by the ns_token ``]<]minimax[>[``::

    ]<]minimax[>[<tool_call>
    ]<]minimax[>[<invoke name="NAME">
    ]<]minimax[>[<pname>value]<]minimax[>[</pname>
    ...
    ]<]minimax[>[</invoke>
    ]<]minimax[>[</tool_call>

Unlike DSML, parameters are named by the TAG itself (``<city>Paris</city>``),
not a ``name="..."`` attribute. Values: schema type wins, else JSON, else raw
string.

The ns_token is *not* stripped first, though this said so long after the code
stopped doing it: parsing a copy with it deleted made every offset meaningless
against the bytes that arrived.
"""

import json
import re
from typing import Any, ClassVar

from .schema import build_param_types, coerce_json_or_raw
from .tool_parser import (
    RegionParse,
    ToolCall,
    ToolCallParser,
    continues_a_call,
    declared_tools_allow,
    unique_tool_call_id,
    usable_tool_name,
)

MINIMAX_NS = "]<]minimax[>["

# The ns_token is matched optionally wherever a tag can appear, as DSML does
# with its own marker, rather than deleted from a copy of the text first.
# Deleting it made every offset in the parsed copy meaningless against the
# bytes that actually arrived, which is why `parse` could only ever report
# "content precedes the call" and never "and this follows it".
_NS = r"(?:" + re.escape(MINIMAX_NS) + r")?"

# A call's body may not contain another opener -- that literal is what opens
# one. Without the guard the non-greedy body ran from a *quoted* opener in
# prose all the way to the real call's closer, so an answer explaining
# "you write <invoke name="NAME">" before making a real call produced one call named after the
# placeholder, carrying the real call's arguments, with the sentence deleted.
# `finditer` then resumed past the real call, so the call the model actually
# made never went out. GLM was given this guard first; this is the sweep.
_NOT_NESTED = r"(?:(?!" + _NS + r"<invoke\s).)"
# No leading ns_token: `CALL_FILLERS` declares it and `markup_begin` walks
# back over it, so matching it here too is a second reader of one token -- and
# the expensive kind. A pattern opening with an optional group has no fixed
# first byte, so the scan tries every position rather than skipping to the
# next `<`: on 18 KB, 524 us against 3.8, and 262 -> 3.8 for `_PARAM_RE`. The
# other five formats open on a literal and never paid it.
_INVOKE_RE = re.compile(
    r'<invoke\s+name="([^"]*)"\s*>('
    + _NOT_NESTED
    + r"*?)"
    + _NS
    + r"</invoke>|"
    + r'<invoke\s+name="([^"]*)"\s*>('
    + _NOT_NESTED
    + r"*)",
    re.DOTALL,
)
# Ends at the matching close tag, at the next parameter, at the close of the
# invoke, or at end of input. That last alternative is what keeps a value the
# model was cut off inside; without it a `max_tokens` truncation arrived as a
# call with `{}` arguments while Qwen and GLM returned the partial value.
_PARAM_RE = re.compile(
    r"<([\w-]+)>(.*?)"
    r"(?:(" + _NS + r"</\1>)"
    r"|(?=" + _NS + r"<[\w-]+>)"
    r"|(?=" + _NS + r"</invoke>)"
    r"|\Z)",
    re.DOTALL,
)
_FIRST_TAG_RE = re.compile(r"^" + _NS + r"<([\w-]+)>")

# Nested values: the template's `to_xml` renders a dict as one element per key
# and a list as `<item>` elements, each tag behind the ns_token. As in vLLM's
# MiniMax-M3 parser (`rust/src/parser/src/tool/minimax_m3.rs`) and atomesh's
# (`atom/mesh/src/tool_parser/parsers/minimax.rs`), only a namespaced `<` opens
# a tag, so a value's own `<` is text and every byte is read once.
_MAX_DEPTH = 128  # a deeper parameter is dropped, as vLLM drops it
_MIXED_TEXT = "$text"  # an element's own text beside its children
_TOO_DEEP = object()
_OPEN, _CLOSE = MINIMAX_NS + "<", MINIMAX_NS + "</"


def _parse_element(text: str, name: str, pos: int, *, truncated: bool):
    """The element `name` whose content starts at `pos`, and the index past it.

    A value is a string, or a list of `(name, value)` children. None, and
    where reading stopped, when the element is malformed or unclosed -- except
    in a `truncated` call, whose open elements close where the text ends so a
    cut value keeps what arrived. `_TOO_DEEP` when it nests deeper than
    `_MAX_DEPTH`. A stack, not recursion: the depth is the model's to choose.
    """
    stack: list = [(name, [], [])]  # (name, own text parts, children)
    deep = False
    while True:
        marker = text.find(MINIMAX_NS, pos)
        tag_at = marker + len(MINIMAX_NS)
        tag_end = text.find(">", tag_at) if marker >= 0 else -1
        if tag_end < 0:
            if not truncated:
                return None, len(text)
            # A half-written tag is dropped; the value before it is kept.
            stack[-1][1].append(text[pos:marker] if marker >= 0 else text[pos:])
            tag, pos = None, len(text)
        else:
            stack[-1][1].append(text[pos:marker])
            if not text.startswith("<", tag_at):
                return None, marker
            tag, pos = text[tag_at + 1 : tag_end], tag_end + 1
            if not tag.startswith("/"):
                if not tag.strip():
                    return None, marker
                stack.append((tag, [], []))
                deep = deep or len(stack) > _MAX_DEPTH
                continue
            if tag[1:] != stack[-1][0]:
                return None, marker
        # Close the innermost element, or at a truncation every open one.
        while stack:
            el_name, parts, children = stack.pop()
            own = "".join(parts)
            if children and own.strip():
                field = _MIXED_TEXT
                while any(c == field for c, _ in children):
                    field = "$" + field
                children.append((field, own))
            value = children or own
            if not stack:
                return (_TOO_DEEP if deep else value), pos
            stack[-1][2].append((el_name, value))
            if tag is not None:
                break


def _container(schema: Any):
    """`("array" | "object", schema)` for the first container alternative."""
    if not isinstance(schema, dict):
        return None
    t = schema.get("type")
    for kind in ("array", "object"):
        if t == kind or (isinstance(t, list) and kind in t):
            return kind, schema
    if t is None:
        if "items" in schema:
            return "array", schema
        if "properties" in schema or "additionalProperties" in schema:
            return "object", schema
    for alt in (*schema.get("anyOf", ()), *schema.get("oneOf", ())):
        if found := _container(alt):
            return found
    return None


def _convert(value: Any, schema: Any, top_level: bool) -> Any:
    """`value` by `schema`. A leaf without one is inferred at the top level and
    kept as written below it, as vLLM keeps it."""
    schema = schema if isinstance(schema, dict) else None
    container = _container(schema)
    if isinstance(value, str):
        if schema is None:
            return coerce_json_or_raw(value, None) if top_level else value
        t = schema.get("type")
        types = t if isinstance(t, list) else [t]
        # `to_xml` renders an empty list or dict as an empty element.
        if container and "string" not in types and not value.strip():
            return [] if container[0] == "array" else {}
        return coerce_json_or_raw(value, t if isinstance(t, str) else None)
    if container and container[0] == "array":
        items = container[1].get("items")
        return [_convert(v, items, False) for _, v in value]
    return _convert_object(value, container and container[1])


def _convert_object(elements: list, schema: Any) -> dict:
    """Named elements as an object; a repeated name collects into a list."""
    schema = schema if isinstance(schema, dict) else {}
    props = schema.get("properties") or {}
    extra = schema.get("additionalProperties")
    out: dict[str, Any] = {}
    repeated: set[str] = set()
    for k, v in elements:
        got = _convert(v, props.get(k, extra), False)
        if k not in out:
            out[k] = got
        elif k in repeated:
            out[k].append(got)
        else:
            out[k] = [out[k], got]
            repeated.add(k)
    return out


def _is_truncated_call(
    name: str, body: str, param_types: dict, *, at_end: bool
) -> bool:
    """Is this unclosed `<invoke name=...>` a cut-off call, or prose?

    See :func:`QwenXmlParser._is_truncated_call`. The sweep that added that
    test to Qwen and GLM missed this format and DSML both, and "you emit
    `<invoke name="get_weather">` and then a `<city>Paris</city>` line" was
    still dispatched as a real call with the arguments filled in.

    The follower is a tag, because this format names parameters by the tag
    itself and so has no keyword to look for. Which tag is checked too when
    the request declared a schema for this tool -- otherwise `<br>` reads as
    the start of a call body -- but a tool declared without one still has to
    be callable, so an empty schema falls back to "any tag".
    """
    if not declared_tools_allow(name, param_types):
        return False
    # An undeclared schema falls back to "any tag", the same way an
    # empty one does below.
    types = param_types.get(name) or {}
    rest = body.lstrip()
    if not rest:
        return at_end
    tag = _FIRST_TAG_RE.match(rest)
    if tag is not None:
        return not types or tag.group(1) in types
    # A tag that has not finished arriving. At end of region that is all
    # there will ever be, so a prefix counts -- the rule `continues_a_call`
    # states and the other three formats have applied since it was written.
    # The followers are the declared tags, built from the request, because
    # this format names a parameter by the tag itself.
    #
    # An empty schema falls back to "any tag" here exactly as it does for a
    # complete tag four lines up. Gating on `bool(openers)` instead made a
    # zero-parameter tool the one tool whose truncated call could not be
    # recovered -- the same tool declared with one property recovered it --
    # and a truncation is precisely what this function exists to catch.
    followers = tuple(f"{MINIMAX_NS}<{t}>" for t in types) + tuple(
        f"<{t}>" for t in types
    ) or (f"{MINIMAX_NS}<", "<")
    return continues_a_call(rest, followers, arrived=not at_end)


class MiniMaxParser(ToolCallParser):
    NAME: ClassVar[str] = "minimax"
    # `<invoke name="` too: `_INVOKE_RE` matches it anywhere, so an invoke the
    # model wrote without the ns_token was a call when parsed whole and plain
    # text when streamed -- the read-ahead never opened a region for it. DSML
    # lists the same marker-less malform for the same reason.
    START_MARKERS: ClassVar[tuple[str, ...]] = (
        MINIMAX_NS,
        "<tool_call>",
        '<invoke name="',
    )
    CALL_OPENERS: ClassVar[tuple[str, ...]] = ("<tool_call>",)
    CALL_CLOSERS: ClassVar[tuple[str, ...]] = ("</tool_call>",)
    CALL_FILLERS: ClassVar[tuple[str, ...]] = (MINIMAX_NS,)
    CALL_SELF_CLOSERS: ClassVar[tuple[str, ...]] = ("</invoke>",)

    # The ns_token opens a region like the other two, rather than being
    # framing the reader drops. It prefixes every tag including ones inside a
    # call, so calling it framing would delete it from an answer that merely
    # *mentions* it while an answer that mentions the tag it prefixes keeps
    # both -- the same token surviving or not depending on what followed it.
    # `parse` had exactly that split (every occurrence deleted from a copy of
    # the text when a call was found, all of them left when one was not); a
    # region that parses to nothing is released whole, so this way both
    # answers keep their bytes.

    @classmethod
    def render_call(cls, name: str, args: dict[str, str]) -> str:
        body = "".join(
            f"{MINIMAX_NS}<{k}>{v}{MINIMAX_NS}</{k}>" for k, v in args.items()
        )
        return (
            f'{MINIMAX_NS}<tool_call>{MINIMAX_NS}<invoke name="{name}">'
            f"{body}{MINIMAX_NS}</invoke>{MINIMAX_NS}</tool_call>"
        )

    @classmethod
    def detect(cls, text: str) -> bool:
        """Detect the MiniMax-M3 ns_token tool-call format."""
        return MINIMAX_NS in text

    @classmethod
    def parse_region(
        cls, region: str, tools: list | None, *, at_end: bool
    ) -> RegionParse:
        param_types = build_param_types(tools)
        tool_calls: list[ToolCall] = []
        spans: list[tuple[int, int]] = []
        for m in _INVOKE_RE.finditer(region):
            closed = m.group(1) is not None
            name = m.group(1) if closed else m.group(3)
            body = m.group(2) if closed else (m.group(4) or "")
            # Strip first, then judge. The other order -- `if not name` before
            # `name.strip()` -- let `name="   "` through the guard and out as
            # the empty string.
            name = (name or "").strip()
            if not usable_tool_name(name):
                continue
            if not closed and not _is_truncated_call(
                name, body, param_types, at_end=at_end
            ):
                continue
            types = param_types.get(name, {})
            props = (getattr(param_types, "schemas", {}).get(name) or {}).get(
                "properties"
            ) or {}
            args: dict[str, Any] = {}
            pos = malformed_until = 0
            while (pm := _PARAM_RE.search(body, pos)) is not None:
                pos = pm.end()
                k = pm.group(1).strip()
                if not k:
                    continue
                # A value holding a namespaced opener -- the flat read cut
                # at it, or (a name `[\w-]+` does not match) ran past it --
                # has child elements: read it as a tree. Anything that does
                # not parse as one stays the flat value it was.
                value = pm.group(2)
                # Not again inside bytes a failed read already crossed: those
                # fail the same way, and retrying made a run of unclosed tags
                # quadratic (4 ms -> 770 ms on 30 KB).
                if pm.start() >= malformed_until and (
                    body.startswith(_OPEN, pos) and not body.startswith(_CLOSE, pos)
                    if pm.group(3) is None
                    else _OPEN in value
                ):
                    tree, end = _parse_element(
                        body, k, pm.start(2), truncated=not closed
                    )
                    if tree is None:
                        malformed_until = end
                    else:
                        pos = end
                        if tree is not _TOO_DEEP:
                            args[k] = _convert(tree, props.get(k), True)
                        continue
                if not value.strip():  # `[]` / `{}` for a container schema
                    args[k] = _convert(value, props.get(k), True)
                    continue
                args[k] = coerce_json_or_raw(value, types.get(k))
            spans.append(
                (cls.markup_begin(region, m.start()), cls.markup_end(region, m.end()))
            )
            tool_calls.append(
                ToolCall(
                    id=unique_tool_call_id(),
                    type="function",
                    function={
                        "name": name,
                        "arguments": json.dumps(args, ensure_ascii=False),
                    },
                )
            )
        return RegionParse(tuple(tool_calls), tuple(spans))
