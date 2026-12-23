# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Offline schema safety checks and exact, bounded constraint normalization."""

import itertools
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import unquote

from jsonschema import Draft202012Validator, ValidationError, validators
from referencing import Registry
from referencing.exceptions import NoSuchResource
from referencing.jsonschema import DRAFT202012

_MAPS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")


_SINGLES = (
    "items",
    "additionalProperties",
    "contains",
    "propertyNames",
    "unevaluatedProperties",
    "unevaluatedItems",
    "not",
    "if",
    "then",
    "else",
)


_ARRAYS = ("allOf", "anyOf", "oneOf", "prefixItems")
# Read as text: by this walk, and by resolving a reference ($id and anchors).
_STRINGS = ("$schema", "$id", "$anchor", "$dynamicAnchor", "pattern")
# The same groups as sets: a walk reads each node's own keys against them.
_MAP_KEYS, _SINGLE_KEYS, _ARRAY_KEYS = map(frozenset, (_MAPS, _SINGLES, _ARRAYS))


def _no_retrieval(uri):
    raise NoSuchResource(ref=uri)


OFFLINE_REGISTRY = Registry(retrieve=_no_retrieval)


@lru_cache(maxsize=32)
def _regex(pattern):
    import re2

    if len(pattern) > 262144:
        raise ValueError("JSON Schema regex exceeds 262144 characters")
    options = re2.Options()
    options.max_mem = 2 * 1024 * 1024
    options.log_errors = False
    try:
        return re2.compile(pattern, options=options)
    except re2.error as exc:
        raise ValueError(
            "JSON Schema regex is unsupported by the safe RE2 evaluator"
        ) from exc


def _check_shapes(value):
    """The keywords this walk, and resolving a reference, read by name, in the
    shape they are read in: another is the client's error (a 400), not a crash.
    Wherever the walk goes: a literal a reference points at is checked too."""
    if not isinstance(value, dict):
        return
    for keys, kind, name in (
        (_MAPS, dict, "an object"),
        (_ARRAYS, list, "an array"),
        (_STRINGS, str, "a string"),
    ):
        for key in keys:
            if key in value and not isinstance(value[key], kind):
                # ValueError, not TypeError: the client's schema, a 400.
                raise ValueError(f"Unsupported JSON Schema: `{key}` must be {name}")


def check_schema_safety(schema):
    """Visit schema positions AND local reference destinations, including literals."""
    _check_shapes(schema)
    resolver = OFFLINE_REGISTRY.resolver_with_root(DRAFT202012.create_resource(schema))
    seen = set()

    def visit(value, current):
        if not isinstance(value, dict) or id(value) in seen:
            return
        seen.add(id(value))
        _check_shapes(value)
        dialect = value.get("$schema")
        if (
            dialect
            and dialect.rstrip("#") != "https://json-schema.org/draft/2020-12/schema"
        ):
            raise ValueError("Structured output requires JSON Schema draft 2020-12")
        for keyword in ("$ref", "$dynamicRef"):
            if keyword not in value:
                continue
            ref = value[keyword]
            if not isinstance(ref, str) or not ref.startswith("#"):
                raise ValueError("Only local JSON Schema references are supported")
            try:
                resolved = current.lookup(ref)
            except Exception as exc:
                raise ValueError("Cannot resolve local JSON Schema reference") from exc
            visit(resolved.contents, resolved.resolver)
        if "pattern" in value:
            _regex(value["pattern"])
        for pattern in value.get("patternProperties", {}):
            _regex(pattern)
        children = []
        for key in _MAPS:
            children.extend(value.get(key, {}).values())
        for key in _SINGLES:
            if key in value:
                children.append(value[key])
        for key in _ARRAYS:
            children.extend(value.get(key, []))
        for child in children:
            if isinstance(child, (dict, bool)):
                _check_shapes(child)  # its $id is read on making it a resource
                visit(child, current.in_subresource(DRAFT202012.create_resource(child)))

    visit(schema, resolver)


# What the recursion check may do for one request, over all of its tools: a unit
# for each schema the fixpoint evaluates, each list entry it reads there, and
# each child the last walk takes. The walk collecting $refs is not charged: it
# reads each schema once, linear in the tools' size.
_RECURSION_BUDGET = 1 << 14
# The lists the check reads entry by entry.
_READ_LISTS = ("type", "required", "anyOf")


class _BudgetSpent(Exception):
    pass


def recursion_budget():
    """A fresh budget for ``check_schema_terminates``, one per request."""
    return [_RECURSION_BUDGET]


def ref_segments(ref) -> list[str] | None:
    """The segments a local ``$ref`` (``#`` or ``#/a/b``) names from the root,
    or None for any other ref (an ``$anchor``, another document). RFC 6901
    section 6: the fragment is percent-decoded before it is read as a
    pointer, so `#%2F$defs%2FN` is `#/$defs/N`. The one ref parse: the
    recursion check, the canonical copy and both tool grammars read refs by
    it."""
    if not isinstance(ref, str) or not ref.startswith("#"):
        return None
    pointer = unquote(ref[1:])
    if not pointer:
        return []
    if not pointer.startswith("/"):
        return None
    return [
        part.replace("~1", "/").replace("~0", "~") for part in pointer[1:].split("/")
    ]


def index_key(part: str) -> str:
    """A ref segment as an array index is read: one spelled `01` or `+1` is
    index 1, as llguidance reads it (`node_at` and the canonical copy's trie
    both key by this; a name so spelled shares the trie entry, which only
    keeps a collapse from happening). Any other segment is itself."""
    if re.fullmatch(r"\+?[0-9]+", part):  # no int(): it refuses 4,301 digits
        return part.lstrip("+").lstrip("0") or "0"
    return part


def node_at(path: list[str], root, lists: bool = True):
    """The node ``path`` (`ref_segments`) names from ``root``, or None. Across
    arrays too where ``lists``, an index read by `index_key`: what both
    llguidance and `referencing` read, read alike; `-1` or `1_0`, which only
    `referencing` reads, names nothing here."""
    node = root
    for part in path:
        if isinstance(node, list):
            key = index_key(part)
            index = lists and key.isascii() and key.isdigit()
            if not index or len(key) > len(str(len(node))) or int(key) >= len(node):
                return None
            node = node[int(key)]
        elif isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return None
    return node


def check_schema_terminates(schema, budget=None):
    """Refuse a schema that recursion leaves without a finite instance.

    The rule of walle, the tool-schema validator the Kimi Vendor Verifier
    holds servers to (``TraverseAndCheckRefs`` and ``checkRefTermination`` in
    MoonshotAI/walle ``validator.go`` at 1c465b9), never stricter: every
    ``$ref`` reached from the root through ``properties`` (unless ``required``
    is an empty list; not a property named ``$defs`` or
    ``additionalProperties``), ``items`` and ``anyOf`` branches (those that can end, or all when
    none can) must name a schema with a finite instance. Only a ``$ref`` cycle can fail this: a ``type``
    besides object and array ends a schema first, a ``const`` or ``enum``
    ends one whose ``$ref`` and ``anyOf`` end, an object needs its
    required, declared properties, an array with a positive ``minItems`` its
    ``items``, and of ``anyOf`` branches one must end; any other value is
    finite. Other contradictions (``minLength`` above
    ``maxLength``) are not refused, and a ``$ref`` to an ``$anchor``, through
    an array index or past 4 KiB reads as ending.
    ``budget`` (`recursion_budget`) is shared by the request's schemas.
    """
    budget = recursion_budget() if budget is None else budget
    try:
        where = (
            _unending_recursion(schema, budget) if isinstance(schema, dict) else None
        )
    except (RecursionError, _BudgetSpent):
        where = None  # shortcut: too deep or large to decide; accepted, as before
    if where is not None:
        raise ValueError(
            f"JSON Schema at {where!r} has no finite value: its recursion never ends"
        )


def _list(node, key):
    value = node.get(key)
    return value if isinstance(value, list) else []


def _dict(node, key):
    value = node.get(key)
    return value if isinstance(value, dict) else {}


def _unending_recursion(schema, budget):
    """Where ``check_schema_terminates`` refuses ``schema``, or None."""
    if budget[0] < 0:
        return None  # the request's budget is spent: not even read; admitted
    targets, pending, seen = {}, [schema], set()
    while pending:  # every local $ref at a schema position, and its target
        node = pending.pop()
        if not isinstance(node, dict) or id(node) in seen:
            continue
        seen.add(id(node))
        if "$id" in node and node is not schema:
            return None  # shortcut: refs below it are not read from the root; admitted
        for key, value in node.items():  # its own keys, not every keyword
            if key in _MAP_KEYS:
                if isinstance(value, dict):
                    pending += value.values()
            elif key in _SINGLE_KEYS:
                pending.append(value)
            elif key in _ARRAY_KEYS:
                if isinstance(value, list):
                    pending += value
            elif key == "$ref" and isinstance(value, str) and value not in targets:
                # shortcut: a ref past 4 KiB, to an $anchor or through an array
                # index reads as ending (unresolved), as before.
                path = ref_segments(value) if len(value) <= 4096 else None
                targets[value] = None if path is None else node_at(path, schema, False)
                pending.append(targets[value])
    if not targets:
        return None

    def finite(node, done, memo):
        if not isinstance(node, dict):
            return True
        if id(node) not in memo:
            budget[0] -= 1 + sum(len(_list(node, key)) for key in _READ_LISTS)
            if budget[0] < 0:
                raise _BudgetSpent
            memo[id(node)] = _finite_instance(node, done, memo, targets, finite)
        return memo[id(node)]

    nodes = {id(t): t for t in targets.values() if isinstance(t, dict)}
    done = set()  # the ids of the targets shown to end
    while True:  # least fixpoint: a $ref ends once its target is shown to
        memo = {}
        new = {k for k, t in nodes.items() if k not in done and finite(t, done, memo)}
        if not new:
            break
        done |= new
    # A path is its parent's path and the segments below it, joined only for
    # the refusal, so a push costs the same at any depth.
    memo, pending = {}, [(schema, "#")]
    while pending:
        node, path = pending.pop()
        budget[0] -= 1
        if budget[0] < 0:
            raise _BudgetSpent
        if not isinstance(node, dict):
            continue
        # As walle, a schema is checked where a `$ref` names it.
        ref = node.get("$ref")
        target = targets.get(ref) if isinstance(ref, str) else None
        if isinstance(target, dict) and id(target) not in done:
            return _path_text(path)
        if node.get("required") != []:  # walle leaves these properties unchecked
            for name, child in _dict(node, "properties").items():
                # walle's walk skips these names wherever they stand
                if name not in ("$defs", "additionalProperties"):
                    pending.append((child, (path, "properties", name)))
        if "items" in node:
            pending.append((node["items"], (path, "items")))
        branches = _list(node, "anyOf")
        ends = [finite(child, done, memo) for child in branches]
        for i, child in enumerate(branches):
            # walle walks every branch; here those that end, or all if none does
            if ends[i] or not any(ends):
                pending.append((child, (path, "anyOf", i)))
    return None


def _path_text(path):
    """``#/a/b`` for a path `_unending_recursion` built as linked segments."""
    links = []
    while isinstance(path, tuple):
        links.append(path[1:])
        path = path[0]
    text = "/".join([path, *(str(s) for link in reversed(links) for s in link)])
    return text if len(text) <= 1024 else text[:1021] + "..."


def _finite_instance(node, done, memo, targets, finite):
    """Whether ``node`` has a finite instance, its ``$ref``s ending where in
    ``done``."""
    kinds = node.get("type")
    kinds = [kinds] if isinstance(kinds, str) else kinds
    if isinstance(kinds, list) and any(
        isinstance(k, str) and k not in ("object", "array") for k in kinds
    ):
        return True  # as walle: a type besides object and array ends it first
    ref = node.get("$ref")
    target = targets.get(ref) if isinstance(ref, str) else None
    if isinstance(target, dict) and id(target) not in done:
        return False
    branches = _list(node, "anyOf")
    if branches and not any(finite(s, done, memo) for s in branches):
        return False
    if "const" in node or "enum" in node:
        return True
    if not isinstance(kinds, list):
        # walle reads a typeless shape as its type (object first); here each
        # shape is an alternative, so one that ends is enough.
        shapes = (
            ("object", ("properties", "required", "additionalProperties")),
            ("array", ("items", "prefixItems", "minItems", "maxItems")),
        )
        kinds = [kind for kind, keys in shapes if any(k in node for k in keys)]
    properties = _dict(node, "properties")
    least = node.get("minItems")
    least = isinstance(least, (int, float)) and least > 0
    for kind in dict.fromkeys(k for k in kinds if isinstance(k, str)) or ["any"]:
        if kind == "object":
            if all(
                finite(properties[n], done, memo)
                for n in _list(node, "required")
                if isinstance(n, str) and n in properties
            ):
                return True
        elif kind == "array":  # walle reads `items`, not `prefixItems`
            if not least or finite(node.get("items"), done, memo):
                return True
        else:
            return True  # typeless without a container shape
    return False


def canonical_tool_parameters(schema):
    """``schema`` with what contradicts itself read as walle reads it.

    A ``required`` name the object forbids (undeclared, with
    ``additionalProperties: false`` and no ``patternProperties``) is dropped; ``enum`` values the
    ``type`` forbids are dropped, and the ``enum`` too if none is left. A
    lone ``anyOf`` branch beside annotations only stands for the schema, so
    a grammar holds a value to it. Neither cut is made where a ``$ref``
    points into that ``enum`` or ``anyOf`` (it would then name another entry,
    or nothing), or below a nested ``$id``, which rebases the refs under it
    (their paths are not the root's). Everything else is kept.
    """
    pointed: dict = {}  # the local refs' paths, as a trie of segments
    stack = [schema]
    while stack:  # not recursive: keywords no check reads may nest deep
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
        elif isinstance(node, dict):
            # Every local ref, of any length or spelling, as the grammar follows it.
            at = pointed
            for part in ref_segments(node.get("$ref")) or ():
                at = at.setdefault(index_key(part), {})
            stack.extend(node.values())
    return _canonical(schema, pointed, collapse=True, root=True)


def _canonical(schema, at: dict | None, collapse: bool, root: bool = False):
    """``canonical_tool_parameters`` for a node; ``at``, the refs' trie under
    its path, or None where no ref reaches below it; ``collapse``, whether a
    lone ``anyOf`` may stand for its branch and an ``enum`` be cut: not at or
    below a nested ``$id``, which rebases the refs under it."""
    if not isinstance(schema, dict):
        return schema
    collapse = collapse and (root or "$id" not in schema)
    out = dict(schema)
    for key in _MAPS:
        if isinstance(out.get(key), dict):
            out[key] = {
                n: _canonical(v, _trie_at(at, key, n), collapse)
                for n, v in out[key].items()
            }
    for key in _SINGLES:
        if key in out:
            out[key] = _canonical(out[key], _trie_at(at, key), collapse)
    for key in _ARRAYS:
        if isinstance(out.get(key), list):
            out[key] = [
                _canonical(v, _trie_at(at, key, str(i)), collapse)
                for i, v in enumerate(out[key])
            ]
    if (
        "required" in out
        and out.get("additionalProperties") is False
        and "patternProperties" not in out
    ):
        declared = _dict(out, "properties")
        kept = [
            n for n in _list(out, "required") if isinstance(n, str) and n in declared
        ]
        if kept:
            out["required"] = kept
        else:
            out.pop("required")
    kinds = out.get("type")
    kinds = [kinds] if isinstance(kinds, str) else kinds
    if (
        isinstance(out.get("enum"), list)
        and isinstance(kinds, list)
        and all(k in (*_TYPES, "integer") for k in kinds)
        and collapse  # below a nested $id the refs' paths are not the root's
        and not (at and "enum" in at)  # a ref into an entry must keep naming it
    ):
        checker = Draft202012Validator.TYPE_CHECKER
        # Each value is checked against each distinct type once (at most 7).
        kinds = dict.fromkeys(kinds)
        kept = [v for v in out["enum"] if any(checker.is_type(v, k) for k in kinds)]
        if kept:
            out["enum"] = kept
        else:
            out.pop("enum")
    branches = out.get("anyOf")
    if (
        isinstance(branches, list)
        and len(branches) == 1
        and isinstance(branches[0], dict)
        and set(out) - _ANNOTATIONS == {"anyOf"}
        and collapse
        and not (at and "anyOf" in at)
    ):
        out = {k: v for k, v in out.items() if k != "anyOf"} | branches[0]
    return out


def _trie_at(at: dict | None, *keys: str) -> dict | None:
    """The refs' trie ``keys`` below ``at``, or None where no ref reaches."""
    for key in keys:
        at = at.get(index_key(key)) if at else None
    return at or None


def _pattern(validator, pattern, instance, schema):
    if validator.is_type(instance, "string") and not _regex(pattern).search(instance):
        yield ValidationError("String does not match the required pattern")


def _pattern_properties(validator, patterns, instance, schema):
    if validator.is_type(instance, "object"):
        for pattern, child in patterns.items():
            compiled = _regex(pattern)
            for key, value in instance.items():
                if compiled.search(key):
                    yield from validator.descend(
                        value, child, path=key, schema_path=pattern
                    )


def _additional_properties(validator, additional, instance, schema):
    if not validator.is_type(instance, "object"):
        return
    patterns = [_regex(p) for p in schema.get("patternProperties", {})]
    for key, value in instance.items():
        if key not in schema.get("properties", {}) and not any(
            p.search(key) for p in patterns
        ):
            yield from validator.descend(value, additional, path=key)


def _evaluated_keys(validator, instance, schema):
    if isinstance(schema, bool):
        return set()
    keys = set(schema.get("properties", {})) & instance.keys()
    for keyword in ("$ref", "$dynamicRef"):
        if keyword in schema:
            resolved = validator._resolver.lookup(schema[keyword])
            keys.update(
                _evaluated_keys(
                    validator.evolve(
                        schema=resolved.contents, _resolver=resolved.resolver
                    ),
                    instance,
                    resolved.contents,
                )
            )
    for keyword in ("additionalProperties", "unevaluatedProperties"):
        if keyword in schema:
            keys.update(
                k
                for k, v in instance.items()
                if not any(validator.descend(v, schema[keyword]))
            )
    for pattern in schema.get("patternProperties", {}):
        keys.update(k for k in instance if _regex(pattern).search(k))
    for key, child in schema.get("dependentSchemas", {}).items():
        if key in instance:
            keys.update(_evaluated_keys(validator, instance, child))
    for keyword in ("allOf", "anyOf", "oneOf"):
        for child in schema.get(keyword, []):
            if not any(validator.descend(instance, child)):
                keys.update(_evaluated_keys(validator, instance, child))
    if "if" in schema:
        matched = validator.evolve(schema=schema["if"]).is_valid(instance)
        if matched:
            keys.update(_evaluated_keys(validator, instance, schema["if"]))
        branch = "then" if matched else "else"
        if branch in schema:
            keys.update(_evaluated_keys(validator, instance, schema[branch]))
    return keys


def _unevaluated_properties(validator, remaining, instance, schema):
    if validator.is_type(instance, "object"):
        evaluated = _evaluated_keys(validator, instance, schema)
        for key in instance.keys() - evaluated:
            yield from validator.descend(instance[key], remaining, path=key)


_SafeValidator = validators.extend(
    Draft202012Validator,
    {
        "pattern": _pattern,
        "patternProperties": _pattern_properties,
        "additionalProperties": _additional_properties,
        "unevaluatedProperties": _unevaluated_properties,
    },
)


_evolve = _SafeValidator.evolve


def _safe_evolve(self, **changes):
    # A nested $schema must not switch back to jsonschema's backtracking regexes.
    schema = changes.get("schema", self.schema)
    if isinstance(schema, dict) and "$schema" in schema:
        schema = {k: v for k, v in schema.items() if k != "$schema"}
    return _evolve(self, **dict(changes, schema=schema))


_SafeValidator.evolve = _safe_evolve


def schema_validator(schema):
    check_schema_safety(schema)
    return _SafeValidator(schema, registry=OFFLINE_REGISTRY)


_TYPES = ["null", "boolean", "number", "string", "array", "object"]


_LIMIT = 256


_ANNOTATIONS = {"title", "description", "default", "examples", "$comment"}


_MISSING = object()


class UnsupportedSchema(ValueError):
    """The client's schema, in a shape a grammar builder cannot read: a 400."""


class SchemaExpansionLimit(ValueError):
    """An exhausted budget is terminal, not an unsupported-predicate fallback."""


@dataclass
class _ExpansionBudget:
    branches: int = _LIMIT
    candidates: int = 4096
    regex_chars: int = 256 * 1024

    def consume(self, *, branches=0, candidates=0, regex_chars=0):
        # Reserve capacity before comprehensions, permutations or regex joins.
        if (
            branches > self.branches
            or candidates > self.candidates
            or regex_chars > self.regex_chars
        ):
            raise SchemaExpansionLimit("JSON Schema shared expansion budget exceeded")
        self.branches -= branches
        self.candidates -= candidates
        self.regex_chars -= regex_chars


def _finite(schema, budget):
    if schema is False:
        return []
    if not isinstance(schema, dict):
        return None
    if "const" in schema:
        values = [schema["const"]]
    elif "enum" in schema:
        values = schema["enum"]
    elif schema.get("type") == "boolean":
        values = [False, True]
    elif schema.get("type") == "null":
        values = [None]
    elif (
        schema.get("type") == "integer" and "minimum" in schema and "maximum" in schema
    ):
        lo, hi = schema["minimum"], schema["maximum"]
        if any(isinstance(x, float) and not math.isfinite(x) for x in (lo, hi)):
            return None  # JSON's 1e400 reads as inf: no finite domain
        lo, hi = math.ceil(lo), math.floor(hi)
        if hi - lo >= _LIMIT:
            return None
        values = range(lo, hi + 1)
    else:
        return None
    budget.consume(candidates=len(values))
    validator = schema_validator(schema)
    return [value for value in values if validator.is_valid(value)]


def _negate(predicate, budget):
    if isinstance(predicate, bool):
        return not predicate
    p = {k: v for k, v in predicate.items() if k not in _ANNOTATIONS}
    if not p:
        return False
    # A schema is the intersection of its sibling predicates. Complement each
    # independently, preserving JSON Schema's non-applicable-type semantics.
    if len(p) > 1:
        budget.consume(branches=len(p))
        return {"anyOf": [_negate({k: v}, budget) for k, v in p.items()]}
    key, value = next(iter(p.items()))
    if key in {"allOf", "anyOf"}:
        budget.consume(branches=len(value))
        return {
            "anyOf" if key == "allOf" else "allOf": [_negate(v, budget) for v in value]
        }
    if key == "not":
        return value
    if key == "type":
        types = [value] if isinstance(value, str) else value
        if "integer" in types and "number" not in types:
            raise ValueError("Negating the integer type is not supported")
        allowed = [t for t in _TYPES if t not in types]
        return {"type": allowed} if allowed else False
    inverse = {
        "minimum": "exclusiveMaximum",
        "maximum": "exclusiveMinimum",
        "exclusiveMinimum": "maximum",
        "exclusiveMaximum": "minimum",
    }
    if key in inverse:
        return {"type": "number", inverse[key]: value}
    size_keys = {
        "minLength": ("string", "maxLength", -1),
        "maxLength": ("string", "minLength", 1),
        "minItems": ("array", "maxItems", -1),
        "maxItems": ("array", "minItems", 1),
        "minProperties": ("object", "maxProperties", -1),
        "maxProperties": ("object", "minProperties", 1),
    }
    if key in size_keys:
        type_name, bound, delta = size_keys[key]
        # JSON Schema integers include integer-valued JSON numbers such as 2.0.
        size = int(value) + delta
        return {"type": type_name, bound: size} if size >= 0 else False
    if key == "required":
        budget.consume(branches=len(value))
        branches = [{"type": "object", "properties": {name: False}} for name in value]
        return {"anyOf": branches} if branches else False
    if key == "properties":
        budget.consume(branches=len(value))
        branches = [
            {
                "type": "object",
                "required": [name],
                "properties": {name: _negate(child, budget)},
            }
            for name, child in value.items()
        ]
        return {"anyOf": branches} if branches else False
    if key == "enum":
        budget.consume(branches=len(value))
        return {"allOf": [_negate({"const": v}, budget) for v in value]}
    if key == "const":
        if isinstance(value, str):
            # The regex below emits one escaped prefix per character. Check
            # before slicing/escaping so a small request cannot allocate a
            # quadratic expansion while worker scheduling is paused.
            if len(value) > _LIMIT:
                raise SchemaExpansionLimit(
                    "Literal-string negation exceeds 256 characters"
                )
            # Count escaped characters in O(n), without constructing any prefix.
            regex_chars = (
                (
                    sum(
                        (len(value) - i) * len(re.escape(c))
                        for i, c in enumerate(value)
                    )
                    + 4 * len(value)
                    + 4
                )
                if value
                else 0
            )
            budget.consume(branches=4 if value else 2, regex_chars=regex_chars)
            # All strings except one literal: shorter/longer strings or the
            # same length with a differing character. No regex lookaround.
            branches = [
                {"type": [t for t in _TYPES if t != "string"]},
                {"type": "string", "minLength": len(value) + 1},
            ]
            if value:
                branches.extend(
                    [
                        {"type": "string", "maxLength": len(value) - 1},
                        {
                            "type": "string",
                            "pattern": "^(?:"
                            + "|".join(
                                re.escape(value[:i]) + "[^" + re.escape(c) + "]"
                                for i, c in enumerate(value)
                            )
                            + ")",
                        },
                    ]
                )
            return {"anyOf": branches}
        if value is None:
            return {"type": [t for t in _TYPES if t != "null"]}
        if isinstance(value, bool):
            budget.consume(branches=2)
            return {
                "anyOf": [
                    {"type": [t for t in _TYPES if t != "boolean"]},
                    {"const": not value},
                ]
            }
        if isinstance(value, (int, float)):
            budget.consume(branches=3)
            return {
                "anyOf": [
                    {"type": [t for t in _TYPES if t != "number"]},
                    {"type": "number", "exclusiveMaximum": value},
                    {"type": "number", "exclusiveMinimum": value},
                ]
            }
    raise ValueError(f"Unsupported negated JSON Schema predicate: {key}")


def _conditional(schema, budget):
    guard = schema["if"]
    if isinstance(guard, bool):
        return schema.get("then" if guard else "else", True)
    # Logical implication does not require a finite discriminator domain.
    # Complements below preserve absent-property and non-object semantics.
    try:
        complement = _negate(guard, budget)
    except SchemaExpansionLimit:
        raise
    except ValueError:
        pass  # Retain exact finite enumeration for more complex predicates.
    else:
        budget.consume(branches=6)
        return {
            "anyOf": [
                {"allOf": [guard, schema.get("then", True)]},
                {"allOf": [complement, schema.get("else", True)]},
            ]
        }
    keys = set(guard) - _ANNOTATIONS
    if schema.get("type") != "object" or not keys <= {"properties", "required", "type"}:
        raise ValueError("Conditional schemas require finite object discriminators")
    if guard.get("type", "object") != "object":
        raise ValueError("Conditional schemas require an object discriminator")
    names = list(
        dict.fromkeys([*guard.get("properties", {}), *guard.get("required", [])])
    )
    domains = []
    for name in names:
        values = _finite(schema.get("properties", {}).get(name), budget)
        if values is None:
            raise ValueError(
                f"Conditional discriminator {name!r} must have a finite domain"
            )
        if name not in schema.get("required", []):
            values = [*values, _MISSING]
        domains.append(values)
    if math.prod(map(len, domains)) > _LIMIT:
        raise ValueError("Conditional schema expansion exceeds 256 branches")
    budget.consume(branches=math.prod(map(len, domains)) * (3 + len(names)))
    branches = []
    validator = schema_validator(guard)
    for values in itertools.product(*domains):
        instance = {n: v for n, v in zip(names, values) if v is not _MISSING}
        properties = {
            n: False if v is _MISSING else {"const": v} for n, v in zip(names, values)
        }
        restriction = {
            "type": "object",
            "properties": properties,
            "required": list(instance),
        }
        selected = schema.get("then" if validator.is_valid(instance) else "else", True)
        branches.append({"allOf": [restriction, selected]})
    return {"anyOf": branches} if branches else False


def _unique(schema, budget):
    prefixes = schema.get("prefixItems", [])
    domains = [_finite(p, budget) for p in prefixes]
    # items is irrelevant when maxItems ends within the prefix positions.
    if schema.get("maxItems", math.inf) > len(prefixes):
        domains.append(_finite(schema.get("items"), budget))
    if any(domain is None for domain in domains):
        raise ValueError("uniqueItems currently requires finite item/prefix domains")
    if sum(map(len, domains)) > _LIMIT:
        raise SchemaExpansionLimit("uniqueItems domain exceeds 256 values")
    values = [v for domain in domains for v in domain]
    # Deduplicate with JSON Schema equality (1 == 1.0, but true != 1).
    distinct = []
    for value in values:
        if not any(
            schema_validator({"const": old}).is_valid(value) for old in distinct
        ):
            distinct.append(value)
    lo = schema.get("minItems", 0)
    hi = min(schema.get("maxItems", len(distinct)), len(distinct))
    count = 0
    for n in range(lo, hi + 1):
        count += math.perm(len(distinct), n)
        if count > _LIMIT:
            raise ValueError("uniqueItems expansion exceeds 256 arrays")
    budget.consume(branches=count + 2)
    validator = schema_validator(schema)
    arrays = [
        list(p) for n in range(lo, hi + 1) for p in itertools.permutations(distinct, n)
    ]
    arrays = [a for a in arrays if validator.is_valid(a)]
    array_schema = {"enum": arrays} if arrays else False
    # Array keywords do not constrain non-array values.
    return {"anyOf": [{"type": [t for t in _TYPES if t != "array"]}, array_schema]}


def expansion_budget():
    """A fresh budget, for a request that normalizes several schemas."""
    return _ExpansionBudget()


def normalize_schema(schema, budget=None):
    # One budget for the entire request, including sibling schemas and fallback
    # paths. Recursive normalization must never allocate a fresh budget, and a
    # request with several schemas (strict tool parameters) passes its own.
    return _normalize_schema(schema, _ExpansionBudget() if budget is None else budget)


def _normalize_schema(schema, budget):
    if not isinstance(schema, dict):
        return schema
    result = dict(schema)
    for key in (
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "minProperties",
        "maxProperties",
    ):
        if key in result:
            result[key] = int(result[key])
    additions = []
    if "not" in result:
        predicate = result.pop("not")
        finite = _finite(result, budget)
        if finite is not None:
            budget.consume(branches=len(finite))
            values = [v for v in finite if not schema_validator(predicate).is_valid(v)]
            additions.append({"enum": values} if values else False)
        else:
            additions.append(_negate(predicate, budget))
    if "if" in result:
        additions.append(_conditional(result, budget))
        for key in ["if", "then", "else"]:
            result.pop(key, None)
    else:
        # Without if these annotations have no assertion semantics.
        result.pop("then", None)
        result.pop("else", None)
    if result.pop("uniqueItems", False):
        original = dict(result, uniqueItems=True)
        additions.append(_unique(original, budget))
    if additions:
        result.setdefault("allOf", [])
        result["allOf"] = [*result["allOf"], *additions]
    # Traverse schema positions only. const/enum/default/examples may contain
    # literal objects whose keys must not be interpreted as schema keywords.
    for key in [
        "properties",
        "patternProperties",
        "$defs",
        "definitions",
        "dependentSchemas",
    ]:
        if key in result:
            result[key] = {
                name: _normalize_schema(v, budget) for name, v in result[key].items()
            }
    for key in [
        "items",
        "additionalProperties",
        "contains",
        "propertyNames",
        "unevaluatedProperties",
        "unevaluatedItems",
    ]:
        if key in result:
            result[key] = _normalize_schema(result[key], budget)
    for key in ["allOf", "anyOf", "oneOf", "prefixItems"]:
        if key in result:
            result[key] = [_normalize_schema(v, budget) for v in result[key]]
    return result


# Schema-position maps: their keys are names, never keywords.
_NAME_MAPS = (
    "properties",
    "patternProperties",
    "$defs",
    "$def",
    "definitions",
    "dependentSchemas",
)
# Literal values: a "$ref" key inside one is data, not a reference.
_LITERALS = ("const", "enum", "default", "examples")


def canonical_defs(schema):
    """``schema`` with DeepSeek's ``$def`` definitions moved into ``$defs``.

    DeepSeek's strict mode spells the definitions container ``$def``. The
    safety check, normalization and the grammar backend all walk ``$defs``,
    so what sat under ``$def`` went unchecked and unnormalized; references
    into it are rewritten to match. A name defined under both is refused.
    """
    if not isinstance(schema, dict) or "$def" not in schema:
        return schema
    defs, existing = schema["$def"], schema.get("$defs", {})
    if not isinstance(defs, dict) or not isinstance(existing, dict):
        raise ValueError("$def and $defs must be objects")  # noqa: TRY004
    clash = sorted(set(defs) & set(existing))
    if clash:
        raise ValueError(f"{clash[0]!r} is defined in both $def and $defs")
    result = _rewrite_def_refs(schema)
    result["$defs"] = {**result.get("$defs", {}), **result.pop("$def")}
    return result


def _rewrite_def_refs(node):
    if isinstance(node, list):
        return [_rewrite_def_refs(child) for child in node]
    if not isinstance(node, dict):
        return node
    result = {}
    for key, value in node.items():
        if key in _LITERALS:
            result[key] = value
        elif key == "$ref" and isinstance(value, str) and value.startswith("#/$def/"):
            result[key] = "#/$defs/" + value[len("#/$def/") :]
        elif key in _NAME_MAPS and isinstance(value, dict):
            result[key] = {name: _rewrite_def_refs(v) for name, v in value.items()}
        else:
            result[key] = _rewrite_def_refs(value)
    return result
