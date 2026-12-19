# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Request-schema lookup and value coercion shared by every wire format.

The XML-ish tool-call formats (Qwen, DSML, GLM, MiniMax) carry no value types on
the wire, so parameter values arrive as strings. When the request supplies a
``tools`` schema each value is coerced to its declared JSON-Schema type;
otherwise it is left alone.
"""

import ast
import json
from typing import Any

from .tool_parser import qualified_tool_name


class ParamTypes(dict):
    """A mapping :func:`build_param_types` has already produced.

    Every ``parse_region`` begins by asking for this mapping, and the streaming
    reader asks once per chunk while it is still deciding whether the region
    reveals a call. Rebuilding it each time walks the whole request catalogue:
    measured at 90 us per call with 200 declared tools, which was the entire
    difference between a 0.12 ms and a 1.28 ms streamed call. Carrying the
    built mapping in place of the list it came from makes the rebuild a type
    check. The subclass is the tag -- a plain dict could be a caller's tools.

    ``schemas`` keeps each tool's whole ``parameters`` schema, for a format
    whose values nest (MiniMax-M3) and so needs more than the top-level types.
    """

    schemas: dict[str, dict]


def build_param_types(tools: list | None) -> dict[str, dict[str, Any]]:
    """Map ``function_name -> {param_name: json_schema_type}`` from request tools.

    Accepts OpenAI (``{"type": "function", "function": {...}}``) and bare
    (``{"name": ..., "parameters"/"input_schema": {...}}``) tool entries, and
    its own output, which it returns unchanged (see :class:`ParamTypes`).
    """
    if isinstance(tools, ParamTypes):
        return tools
    out: dict[str, dict[str, Any]] = {}
    schemas: dict[str, dict] = {}
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function", tool)
        if not isinstance(fn, dict):
            continue
        try:
            name = qualified_tool_name(tool)
        except ValueError:
            continue
        schema = fn.get("parameters") or fn.get("input_schema") or {}
        props = schema.get("properties") if isinstance(schema, dict) else None
        if isinstance(schema, dict):
            schemas[name] = schema
        out[name] = {
            k: (v.get("type") if isinstance(v, dict) else None)
            for k, v in (props or {}).items()
        }
    built = ParamTypes(out)
    built.schemas = schemas
    return built


def coerce_param_value(value: str, ptype: Any) -> Any:
    """Coerce a string parameter value to its declared JSON-Schema type.

    No schema type (string/unknown) -> returned unchanged. Conversion failures
    fall back to the original string rather than raising.
    """
    v = value.strip("\n")
    if ptype is None:
        return v
    t = str(ptype).lower()
    try:
        if t in ("string", "str", "text", "varchar", "char", "enum"):
            return v
        if t in ("null", "none"):
            return None
        if t.startswith(("int", "uint", "long", "short", "unsigned")):
            return int(v)
        if t.startswith(("num", "float", "double", "decimal")):
            f = float(v)
            return int(f) if f.is_integer() else f
        if t.startswith(("bool", "binary")):
            return v.strip().lower() == "true"
        if t.startswith(("object", "dict", "map", "array", "list", "tuple")):
            try:
                return json.loads(v)
            except (ValueError, TypeError):
                return ast.literal_eval(v)  # safer for single-quoted Python literals
    except Exception:  # noqa: BLE001
        return v
    return v


def coerce_json_or_raw(value: str, ptype: Any) -> Any:
    """Decode one untyped value: schema type wins, else JSON, else raw string.

    Shared by GLM (``<arg_value>``) and MiniMax (``<tag>``), whose templates both
    render non-string values with ``tojson`` and string values raw.
    """
    v = value.strip("\n")
    if ptype is not None:
        return coerce_param_value(v, ptype)
    s = v.strip()
    try:
        return json.loads(s)
    except (ValueError, TypeError):
        return v


_JSON_TYPES = {type(None): "null", bool: "boolean", int: "integer", float: "number"}
_JSON_TYPES.update({str: "string", list: "array", dict: "object"})
# vLLM's order for a value whose schema admits several types.
_TYPE_ORDER = {"integer": int, "number": (int, float), "boolean": bool}
_TYPE_ORDER.update({"object": dict, "array": list})


def schema_types(schema: Any) -> list[str]:
    """The JSON types `schema` admits, as vLLM's `extract_types_from_schema`
    reads them: its `type` (a name or a list), its `enum` values' and its
    `anyOf`/`oneOf`/`allOf` alternatives'; ``["string"]`` when none."""
    types: list[str] = []

    def collect(s: Any) -> None:
        if not isinstance(s, dict):
            return
        t = s.get("type")
        types.extend([t] if isinstance(t, str) else t if isinstance(t, list) else ())
        for v in s.get("enum") or ():
            types.append(_JSON_TYPES.get(type(v), "string"))
        for field in ("anyOf", "oneOf", "allOf"):
            for alt in s.get(field) or ():
                collect(alt)

    collect(schema)
    return list(dict.fromkeys(t for t in types if isinstance(t, str))) or ["string"]


def coerce_by_types(value: str, types: list[str]) -> Any:
    """`value` as the first of `types` it reads as, in vLLM's order (null,
    integer, number, boolean, object, array, string); inferred when none fits.
    One type is :func:`coerce_json_or_raw` with that type, unchanged."""
    if len(types) == 1:
        return coerce_json_or_raw(value, types[0])
    v = value.strip("\n")
    if "null" in types and v.strip().lower() == "null":
        return None
    for t, py in _TYPE_ORDER.items():
        if t in types:
            got = coerce_param_value(v, t)
            # coerce_param_value reads any text as a boolean; only true/false is one.
            if isinstance(got, py) and (
                t != "boolean" or v.strip().lower() in ("true", "false")
            ):
                return got
    return v if "string" in types else coerce_json_or_raw(v, None)
