# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3 tool calls held to their schemas by the structured-output grammar."""

import asyncio
import itertools
import json
import re
import time
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("llguidance")
torch = pytest.importorskip("torch")

from atom.entrypoints.openai.reasoning import ReasoningChannel
from atom.entrypoints.openai.reasoning_dialects import resolve_dialect
from atom.entrypoints.openai.tool_parser import parse_tool_calls
from atom.entrypoints.openai.tool_parser.kimi_k3_tool_parser import (
    KimiK3Parser,
)
from atom.entrypoints.openai.tool_parser.stream import ToolCallStreamParser
from atom.entrypoints.openai.tool_parser.tool_parser import (
    ToolCallParser,
)
from atom.structured_output import StructuredRequest, manager, validation
from atom.structured_output import backend_guidance as guidance

# A byte-level tiktoken encoding with K3's control tokens as specials.
SPECIALS = ["<|end_of_msg|>", "<|open|>", "<|close|>", "<|sep|>"]
ENCODING = NS(
    _mergeable_ranks={bytes([b]): b for b in range(256)},
    _special_tokens={name: 256 + i for i, name in enumerate(SPECIALS)},
    _pat_str=r"[\s\S]",
)
EOS = ENCODING._special_tokens["<|end_of_msg|>"]
OPEN = ENCODING._special_tokens["<|open|>"]
CLOSE = ENCODING._special_tokens["<|close|>"]
VOCAB = 256 + len(SPECIALS)
TOKENIZER = NS(model=ENCODING)

WRITE = {
    "type": "function",
    "function": {
        "name": "write",
        "parameters": {
            "type": "object",
            "properties": {"content": {"type": "string"}, "path": {"type": "string"}},
            "required": ["path", "content"],
            "additionalProperties": False,
        },
    },
}
SLEEP = {
    "type": "function",
    "function": {
        "name": "sleep",
        "parameters": {
            "type": "object",
            "properties": {"seconds": {"type": "integer"}},
            "required": ["seconds"],
        },
    },
}
THOUGHT = "plan<|close|>think<|sep|><|open|>response<|sep|>\n<|close|>response<|sep|>"
CALL_HEAD = '<|open|>tools<|sep|><|open|>call tool="write" index="1"<|sep|>'


def arg(key, value, kind="string"):
    return (
        f'<|open|>argument key="{key}" type="{kind}"<|sep|>{value}'
        "<|close|>argument<|sep|>"
    )


def ids(text):
    out = []
    for part in re.split("(" + "|".join(map(re.escape, SPECIALS)) + ")", text):
        out += (
            [ENCODING._special_tokens[part]]
            if part in SPECIALS
            else list(part.encode())
        )
    return out


def matcher(tools, choice="auto", starts_in_reasoning=True):
    return compiled_matcher(
        validation.tool_call_grammar_format(
            KimiK3Parser, tools, choice, starts_in_reasoning
        )
    )


def compiled_matcher(fmt):
    compiler = guidance.GrammarCompiler(
        guidance.grammar_tokenizer(TOKENIZER, VOCAB, [EOS])
    )
    compiled = compiler.compile_json_schema(validation.TOOL_CALL_GRAMMAR_SCHEMA, fmt)
    return guidance.GrammarMatcher(compiled)


def feed(m, text):
    return all(m.accept_token(t) for t in ids(text))


def allowed(m, token):
    mask = torch.zeros((1, (VOCAB + 31) // 32), dtype=torch.int32)
    m.fill_next_token_bitmask(mask)
    return bool((int(mask[0, token // 32]) >> (token % 32)) & 1)


def test_empty_call_cannot_close():
    # The KVV ToolCall-bench failure: the model copies `write {}` from history.
    m = matcher([WRITE])
    assert feed(m, THOUGHT + CALL_HEAD)
    assert not allowed(m, CLOSE)
    assert allowed(m, OPEN)


def test_call_cannot_close_before_every_required_argument():
    m = matcher([WRITE])
    assert feed(m, THOUGHT + CALL_HEAD + arg("path", "a.py"))
    assert not allowed(m, CLOSE)
    assert feed(m, arg("content", "x"))
    assert allowed(m, CLOSE)


@pytest.mark.parametrize("first", ["path", "content"])
def test_complete_call_in_either_argument_order(first):
    second = "content" if first == "path" else "path"
    m = matcher([WRITE])
    message = (
        THOUGHT
        + CALL_HEAD
        + arg(first, "a")
        + arg(second, "b")
        + "<|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>"
    )
    assert feed(m, message)
    assert m.accept_token(EOS) and m.is_terminated()


def test_answer_without_a_call_is_free():
    m = matcher([WRITE])
    assert feed(m, THOUGHT.replace("\n", "any text <tag>") + "<|close|>message<|sep|>")
    assert m.accept_token(EOS)


def test_undeclared_tool_and_key_are_refused():
    m = matcher([WRITE])
    assert not feed(m, THOUGHT + '<|open|>tools<|sep|><|open|>call tool="rm" ')
    m = matcher([WRITE])
    assert not feed(m, THOUGHT + CALL_HEAD + arg("mode", "w"))


def test_non_string_argument_follows_its_schema():
    m = matcher([SLEEP])
    head = THOUGHT + '<|open|>tools<|sep|><|open|>call tool="sleep" index="1"<|sep|>'
    assert not feed(m, head + arg("seconds", "soon", kind="number"))
    m = matcher([SLEEP])
    assert feed(m, head + arg("seconds", "3", kind="number") + "<|close|>call<|sep|>")


HEAD = THOUGHT + '<|open|>tools<|sep|><|open|>call tool="t" index="1"<|sep|>'
END_CALL = "<|close|>call<|sep|>"


def tool(parameters):
    return {"type": "function", "function": {"name": "t", "parameters": parameters}}


def test_required_key_outside_properties_stays_required():
    m = matcher([tool({"type": "object", "required": ["path"]})])
    assert feed(m, HEAD)
    assert not allowed(m, CLOSE)
    assert feed(m, arg("path", "a") + END_CALL)


def test_a_required_key_the_object_forbids_is_not_required():
    # KVV required_undeclared_canonical: walle drops `start_time` from
    # `required`; holding it there made the model write a key the schema forbids.
    when = {"type": "string", "format": "date-time"}
    params = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"startTime": when, "endTime": when},
        "required": ["start_time", "end_time"],
    }
    m = matcher([tool(params)])
    assert feed(m, HEAD) and allowed(m, CLOSE)
    assert not feed(matcher([tool(params)]), HEAD + arg("start_time", "x"))
    assert feed(matcher([tool(params)]), HEAD + arg("startTime", "x") + END_CALL)


@pytest.mark.parametrize("anyof", [False, True])
def test_enum_values_the_type_forbids_are_dropped(anyof):
    # KVV (anyof_)enum_all_type_conflict: walle reads it as {"type": ["null"]}.
    value = {"type": ["null"], "enum": [False]}
    value = {"anyOf": [value]} if anyof else value
    params = {"type": "object", "properties": {"v": value}, "required": ["v"]}
    assert not feed(matcher([tool(params)]), HEAD + arg("v", "false", "boolean"))
    assert feed(matcher([tool(params)]), HEAD + arg("v", "null", "null") + END_CALL)


def test_undeclared_key_rule_cannot_reuse_a_declared_key():
    # SLEEP leaves additionalProperties open; `seconds` must still be a number.
    m = matcher([SLEEP])
    head = THOUGHT + '<|open|>tools<|sep|><|open|>call tool="sleep" index="1"<|sep|>'
    assert not feed(m, head + arg("seconds", "soon"))
    m = matcher([SLEEP])
    assert feed(m, head + arg("seconds", "3", kind="number") + arg("note", "x"))


def test_string_enum_is_held_to_its_literals():
    m = matcher(
        [
            tool(
                {
                    "type": "object",
                    "properties": {"mode": {"enum": ["r", "w"], "type": "string"}},
                }
            )
        ]
    )
    assert not feed(m, HEAD + arg("mode", "x"))
    m = matcher(
        [
            tool(
                {
                    "type": "object",
                    "properties": {"mode": {"enum": ["r", "w"], "type": "string"}},
                }
            )
        ]
    )
    assert feed(m, HEAD + arg("mode", "w") + END_CALL)


@pytest.mark.parametrize("bare", [False, True])
def test_refs_resolve_against_the_parameters_definitions(bare):
    edit = {
        "type": "object",
        "properties": {"line": {"type": "integer"}},
        "required": ["line"],
    }
    ref = {"$ref": "#/$defs/Edit"}
    prop = ref if bare else {"type": "array", "items": ref}
    params = {"type": "object", "properties": {"edits": prop}, "$defs": {"Edit": edit}}
    kind, good, bad = (
        ("object", '{"line": 1}', '{"line": "x"}')
        if bare
        else ("array", '[{"line": 1}]', '[{"line": "x"}]')
    )
    m = matcher([tool(params)])
    assert feed(m, HEAD + arg("edits", good, kind=kind) + END_CALL)
    m = matcher([tool(params)])
    assert not feed(m, HEAD + arg("edits", bad, kind=kind))


NODE = {  # `#` is the parameters, not the argument the value compiles alone
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "node": {
            "type": "object",
            "additionalProperties": False,
            "properties": {"name": {"type": "string"}, "next": {"$ref": "#"}},
        }
    },
}
PAIR = {  # a ref into the parameters' own structure, as in KVV TestReferences
    "type": "object",
    "properties": {
        "node": {
            "type": "object",
            "properties": {
                "a": {"type": "string"},
                "b": {"$ref": "#/properties/node/properties/a"},
            },
        }
    },
}


@pytest.mark.parametrize(
    "params, good, bad",
    [
        (
            NODE,
            '{"name": "a", "next": {"node": {"name": "b"}}}',
            '{"next": {"name": "b"}}',
        ),
        (PAIR, '{"a": "x", "b": "y"}', '{"a": "x", "b": 1}'),
    ],
)
def test_refs_into_the_parameters_resolve_against_the_parameters(params, good, bad):
    m = matcher([tool(params)])
    assert feed(m, HEAD + arg("node", good, kind="object") + END_CALL)
    m = matcher([tool(params)])
    assert not feed(m, HEAD + arg("node", bad, kind="object"))


def test_a_ref_is_percent_decoded_as_the_safety_check_reads_it():
    """A URI fragment: ``n%20m`` names ``n m``, and ``x%25`` names ``x%``,
    never a node the safety check did not read (``x%25``'s ``$defs`` of 5)."""
    params = {
        "type": "object",
        "properties": {
            "v": {"$ref": "#/$defs/n%20m"},
            "w": {"$ref": "#/x%25"},
        },
        "$defs": {"n m": {"type": "integer"}},
        "x%": {},
        "x%25": {"type": "number", "$defs": 5},
    }
    good = HEAD + arg("v", "3", "number") + arg("w", "w") + END_CALL
    assert feed(matcher([tool(params)]), good)
    assert not feed(matcher([tool(params)]), HEAD + arg("v", "x"))


def test_an_argument_carries_only_the_definitions_it_reaches():
    params = {
        "type": "object",
        "properties": {"n": {"type": "number"}, "o": {"$ref": "#/$defs/A"}},
        "$defs": {
            "A": {"type": "object", "properties": {"b": {"$ref": "#/$defs/B"}}},
            "B": {"type": "integer"},
            "Unused": {"type": "string", "description": "UNUSED-DEF"},
        },
    }
    fmt = validation.tool_call_grammar_format(
        KimiK3Parser, [tool(params)], "auto", True
    )
    grammar = json.loads(fmt)["grammar"]
    assert "UNUSED-DEF" not in grammar and '"B": {"type": "integer"}' in grammar
    good = HEAD + arg("o", '{"b": 3}', "object") + END_CALL
    assert feed(matcher([tool(params)]), good)
    assert not feed(matcher([tool(params)]), HEAD + arg("o", '{"b": "x"}', "object"))


def test_a_definition_reached_through_the_root_is_carried():
    """``#`` is a ref too: the root it copies refers to ``#/$defs/Id``."""
    params = {
        "type": "object",
        "properties": {
            "id": {"$ref": "#/$defs/Id"},
            "node": {"type": "object", "properties": {"next": {"$ref": "#"}}},
        },
        "$defs": {"Id": {"type": "integer"}},
    }
    good = HEAD + arg("node", '{"next": {"id": 3}}', "object") + END_CALL
    assert feed(matcher([tool(params)]), good)
    bad = HEAD + arg("node", '{"next": {"id": "x"}}', "object")
    assert not feed(matcher([tool(params)]), bad)


def test_many_refs_to_one_list_read_it_once():
    """20000 refs to one 20000-item list: each node is read once, not once a
    ref (4e8 steps on the event loop)."""
    params = {
        "type": "object",
        "properties": {
            "a": {"type": "object", "x-r": [{"$ref": "#/x"} for _ in range(20000)]}
        },
        "x": [0] * 20000,
    }
    start = time.monotonic()
    assert validation.tool_call_grammar_format(
        KimiK3Parser, [tool(params)], "auto", True
    )
    assert time.monotonic() - start < 10


def test_a_type_list_is_read_once_a_type():
    """100000 repeats of one type in an argument's `type` list: one variant,
    its definitions read once (1e10 steps a repeat at a time)."""
    params = {
        "type": "object",
        "properties": {"a": {"type": ["null"] * 100_000, "x-r": {"$ref": "#/x"}}},
        "x": {"type": "string"},
    }
    start = time.monotonic()
    fmt = validation.tool_call_grammar_format(
        KimiK3Parser, [tool(params)], "auto", True
    )
    assert time.monotonic() - start < 10
    assert feed(matcher([tool(params)]), HEAD + arg("a", "null", "null") + END_CALL)
    assert len(fmt) < 10_000


def test_a_definition_named_by_its_anchor_is_carried():
    """``#Foo`` names a definition by its `$anchor`, not its path: the
    lexeme carries every definition, as it did before they were cut."""
    params = {
        "type": "object",
        "properties": {
            "a": {
                "type": "object",
                "properties": {"v": {"$ref": "#Foo"}},
                "required": ["v"],
            }
        },
        "$defs": {"F": {"$anchor": "Foo", "type": "integer"}},
    }
    good = HEAD + arg("a", '{"v": 3}', "object") + END_CALL
    assert feed(matcher([tool(params)]), good)
    assert not feed(matcher([tool(params)]), HEAD + arg("a", '{"v": "x"}', "object"))


def test_a_ref_into_a_definitions_array_carries_what_it_refers_to():
    """``#/$defs/L/anyOf/0`` names a node inside ``L``'s array; the
    definitions refs under ``L`` reach are carried with it."""
    params = {
        "type": "object",
        "properties": {
            "a": {
                "type": "object",
                "properties": {"v": {"$ref": "#/$defs/L/anyOf/0"}},
                "required": ["v"],
            }
        },
        "$defs": {
            "L": {"anyOf": [{"$ref": "#/$defs/M"}, {"type": "null"}]},
            "M": {"type": "integer"},
        },
    }
    good = HEAD + arg("a", '{"v": 3}', "object") + END_CALL
    assert feed(matcher([tool(params)]), good)
    assert not feed(matcher([tool(params)]), HEAD + arg("a", '{"v": "x"}', "object"))


@pytest.mark.parametrize("name", ["L", "L" * 4100])
def test_a_ref_into_a_lone_any_of_branch_still_resolves(grammar_on, name):
    """A lone ``anyOf`` branch stands for its schema, but not where a ref
    points into it: ``#/$defs/L/anyOf/0`` must still name the branch, however
    long the ref."""
    params = {
        "type": "object",
        "properties": {
            "a": {
                "type": "object",
                "properties": {"v": {"$ref": f"#/$defs/{name}/anyOf/0"}},
                "required": ["v"],
            }
        },
        "$defs": {name: {"anyOf": [{"type": "integer"}]}},
    }
    good = HEAD + arg("a", '{"v": 3}', "object") + END_CALL
    assert feed(matcher([tool(params)]), good)
    assert not feed(matcher([tool(params)]), HEAD + arg("a", '{"v": "x"}', "object"))
    assert _configure(_params(), COMPILING, tools=[tool(params)])


def test_an_index_spelled_01_reads_as_both_libraries_read_it():
    """`01` is index 1 to `referencing` and llguidance alike: an argument
    that is the ref is held to that branch, and a nested one resolves to the
    root's node even beside a decoy of the same path in the argument."""
    params = {
        "type": "object",
        "properties": {
            "b": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
            "c": {"$ref": "#/properties/b/anyOf/01"},
            "a": {
                "type": "object",
                "properties": {
                    "b": {"anyOf": [{"type": "string"}, {"type": "string"}]},
                    "v": {"$ref": "#/properties/b/anyOf/01"},
                },
                "required": ["v"],
            },
        },
    }
    assert feed(matcher([tool(params)]), HEAD + arg("c", "3", "number") + END_CALL)
    assert not feed(matcher([tool(params)]), HEAD + arg("c", "x"))
    good = HEAD + arg("a", '{"v": 3}', "object") + END_CALL
    assert feed(matcher([tool(params)]), good)
    assert not feed(matcher([tool(params)]), HEAD + arg("a", '{"v": "x"}', "object"))


def test_an_index_only_python_reads_is_refused():
    """`-1` resolves in the admission check (`int()`), not in the grammar."""
    params = {
        "type": "object",
        "properties": {
            "b": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
            "c": {"$ref": "#/properties/b/anyOf/-1"},
        },
    }
    with pytest.raises(ValueError, match="index the grammar cannot read"):
        validation.tool_call_grammar_format(KimiK3Parser, [tool(params)], "auto", True)


def test_refs_into_the_parameters_cross_arrays():
    """`#/properties/b/anyOf/0` names a node inside an array of the
    parameters: an argument that is that ref, and one that holds it, are both
    held to the branch."""
    params = {
        "type": "object",
        "properties": {
            "b": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
            "c": {"$ref": "#/properties/b/anyOf/0"},
            "a": {
                "type": "object",
                "properties": {"v": {"$ref": "#/properties/b/anyOf/0"}},
                "required": ["v"],
            },
        },
    }
    assert feed(matcher([tool(params)]), HEAD + arg("c", "3", "number") + END_CALL)
    assert not feed(matcher([tool(params)]), HEAD + arg("c", "x"))
    good = HEAD + arg("a", '{"v": 3}', "object") + END_CALL
    assert feed(matcher([tool(params)]), good)
    assert not feed(matcher([tool(params)]), HEAD + arg("a", '{"v": "x"}', "object"))


@pytest.mark.parametrize(
    "target, x",
    [
        ("#/$defs/X/default", {"default": {"$ref": "#/$defs/Y"}}),
        ("#/$defs/X/enum/0", {"enum": [{"$ref": "#/$defs/Y"}]}),
    ],
)
def test_a_ref_into_a_literal_carries_what_its_target_refers_to(target, x):
    """A ref may name a node inside a definition's literal or array; read as
    a schema, that node's own refs are carried with it."""
    params = {
        "type": "object",
        "properties": {
            "a": {
                "type": "object",
                "properties": {"v": {"$ref": target}},
                "required": ["v"],
            }
        },
        "$defs": {"X": x, "Y": {"type": "integer"}},
    }
    good = HEAD + arg("a", '{"v": 3}', "object") + END_CALL
    assert feed(matcher([tool(params)]), good)
    assert not feed(matcher([tool(params)]), HEAD + arg("a", '{"v": "x"}', "object"))


def test_a_ref_into_a_definition_carries_what_its_other_branches_name():
    """`#/$defs/L/anyOf/0` carries all of `L`, and `M` that only `L`'s
    other branch names."""
    params = {
        "type": "object",
        "properties": {
            "a": {
                "type": "object",
                "properties": {"v": {"$ref": "#/$defs/L/anyOf/0"}},
                "required": ["v"],
            }
        },
        "$defs": {
            "L": {"anyOf": [{"type": "integer"}, {"$ref": "#/$defs/M"}]},
            "M": {"type": "string"},
        },
    }
    good = HEAD + arg("a", '{"v": 3}', "object") + END_CALL
    assert feed(matcher([tool(params)]), good)
    assert not feed(matcher([tool(params)]), HEAD + arg("a", '{"v": "x"}', "object"))


def test_a_dynamic_ref_carries_every_definition():
    """A `$dynamicRef` resolves by its dynamic anchor, not a path."""
    params = {
        "type": "object",
        "properties": {
            "a": {"type": "object", "properties": {"v": {"$dynamicRef": "#node"}}}
        },
        "$defs": {"N": {"$dynamicAnchor": "node", "description": "DYNAMIC-DEF"}},
    }
    fmt = validation.tool_call_grammar_format(
        KimiK3Parser, [tool(params)], "auto", True
    )
    assert "DYNAMIC-DEF" in json.loads(fmt)["grammar"]


def test_arguments_sharing_a_large_target_do_not_each_walk_it():
    """5000 arguments, one shared definition whose object half no literal
    admits: its definitions are never read (5e8 node visits, once an
    argument); read, each walk counts on the work limit."""
    params = {
        "type": "object",
        "properties": {f"p{i}": {"$ref": "#/$defs/t"} for i in range(5000)},
        "$defs": {
            "t": {
                "type": ["string", "object"],
                "enum": ["a"],
                "items": {"$ref": "#/$defs/big"},
            },
            "big": {
                "type": "object",
                "properties": {f"q{j}": {} for j in range(100_000)},
            },
        },
    }
    start = time.monotonic()
    assert validation.tool_call_grammar_format(
        KimiK3Parser, [tool(params)], "auto", True
    )
    assert time.monotonic() - start < 10
    # Written, each argument's lexeme carries `big`: refused past the limit.
    params["$defs"]["t"] = {"type": "object", "items": {"$ref": "#/$defs/big"}}
    with pytest.raises(ValueError, match="too large a grammar"):
        validation.tool_call_grammar_format(KimiK3Parser, [tool(params)], "auto", True)
    assert time.monotonic() - start < 20


def test_one_copy_of_a_target_however_many_refs_spell_it():
    """Percent-encoded spellings of one path are one target: copied once, not
    once a spelling (2187 copies of it would pass the grammar's limit)."""
    spellings = [
        "#/" + "".join(parts) + "kkk"
        for parts in itertools.product(("k", "%6b", "%6B"), repeat=7)
    ]
    params = {
        "type": "object",
        "properties": {
            "a": {"type": "object", "x-a": [{"$ref": r} for r in spellings]}
        },
        "kkkkkkkkkk": {"description": "MARK " + "x" * 2000},
    }
    fmt = validation.tool_call_grammar_format(
        KimiK3Parser, [tool(params)], "auto", True
    )
    assert json.loads(fmt)["grammar"].count("MARK") == 1


@pytest.mark.parametrize(
    "schema, good, bad",
    [
        (
            {"type": ["integer", "null"]},
            [("3", "number"), ("null", "null")],
            [("soon", "number"), ("3", "string")],
        ),
        ({"enum": [1, 2]}, [("1", "number")], [("3", "number"), ("1", "string")]),
        ({"type": "string", "enum": [""]}, [("", "string")], [("x", "string")]),
    ],
)
def test_union_and_literal_values_are_held_to_their_schema(schema, good, bad):
    params = {"type": "object", "properties": {"v": schema}, "required": ["v"]}
    for value, kind in good:
        assert feed(matcher([tool(params)]), HEAD + arg("v", value, kind) + END_CALL)
    for value, kind in bad:
        assert not feed(matcher([tool(params)]), HEAD + arg("v", value, kind))


@pytest.mark.parametrize("referenced", [False, True])
def test_parameters_given_as_a_ref_are_held_like_inline_ones(referenced):
    args = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
        "additionalProperties": False,
    }
    params = {"$ref": "#/$defs/Args", "$defs": {"Args": args}} if referenced else args
    m = matcher([tool(params)])
    assert feed(m, HEAD) and not allowed(m, CLOSE)
    assert not feed(matcher([tool(params)]), HEAD + arg("other", "x"))
    assert feed(matcher([tool(params)]), HEAD + arg("path", "a.py") + END_CALL)


def test_literal_values_are_not_read_as_schemas():
    # A "$ref" key inside a const is data; a property named "const" is a schema.
    params = {
        "type": "object",
        "properties": {
            "c": {"type": "object", "const": {"$ref": "#"}},
            "d": {"type": "object", "properties": {"const": {"$ref": "#/x"}}},
        },
        "x": {"type": "integer"},
    }
    c = arg("c", '{"$ref": "#"}', kind="object")
    assert feed(matcher([tool(params)]), HEAD + c + END_CALL)
    good = arg("d", '{"const": 1}', kind="object")
    assert feed(matcher([tool(params)]), HEAD + good + END_CALL)
    assert not feed(
        matcher([tool(params)]), HEAD + arg("d", '{"const": "a"}', "object")
    )


def test_parameters_ref_beside_other_keywords_raises():
    params = {"$ref": "#/$defs/A", "$defs": {"A": {}}, "required": ["path"]}
    with pytest.raises(ValueError, match=r"\$ref"):
        matcher([tool(params)])


def test_free_text_cannot_spell_a_delimiter_from_ordinary_tokens():
    # Byte IDs only: the text-based parser would read the spelling as structure.
    m = matcher([WRITE])
    assert not all(m.accept_token(b) for b in b"x<|open|>tools<|sep|>")
    m = matcher([WRITE])
    assert all(m.accept_token(b) for b in b"a <|op x | sep")


def test_json_block_argument_form_is_refused():
    # KimiK3Parser reads argument tags only; a JSON block would reach the client as {}.
    m = matcher([WRITE])
    assert not feed(m, THOUGHT + CALL_HEAD + '<|open|>json type="object"<|sep|>')


def test_unsafe_schema_raises_before_any_grammar():
    unsafe = {
        "type": "object",
        "properties": {
            "p": {
                "type": "array",
                "items": {"type": "string", "pattern": "(a{1,1000}){1,1000}"},
            }
        },
    }
    with pytest.raises(ValueError):
        validation.tool_call_grammar_format(KimiK3Parser, [tool(unsafe)], "auto", True)


def test_named_choice_allows_only_that_tool_and_requires_a_call():
    choice = {"type": "function", "function": {"name": "sleep"}}
    m = matcher([WRITE, SLEEP], choice)
    assert feed(m, THOUGHT)
    assert not allowed(m, CLOSE)  # the message cannot close without the call
    assert not feed(m, CALL_HEAD)


def test_generation_that_starts_in_the_response_channel():
    m = matcher([WRITE], starts_in_reasoning=False)
    assert feed(m, "done<|close|>response<|sep|>" + CALL_HEAD)
    assert not allowed(m, CLOSE)


@pytest.mark.parametrize(
    "parser, tools, choice",
    [
        (KimiK3Parser, [WRITE], "none"),
        (KimiK3Parser, [], "auto"),
        (KimiK3Parser, [{"type": "custom", "name": "x"}], "auto"),
        (ToolCallParser, [WRITE], "auto"),
        (None, [WRITE], "auto"),
        # The prompt shows `write`; the request selects it as `files::write`.
        (KimiK3Parser, [{**WRITE, "namespace": "files"}], "auto"),
    ],
)
def test_no_grammar_when_no_function_call_can_be_held(parser, tools, choice):
    assert validation.tool_call_grammar_format(parser, tools, choice, True) is None


def test_tiktoken_fingerprint_tracks_the_mapping_and_stops():
    base = manager.tokenizer_fingerprint(TOKENIZER, [EOS])
    assert base == manager.tokenizer_fingerprint(TOKENIZER, [EOS])
    assert base != manager.tokenizer_fingerprint(TOKENIZER, [EOS, OPEN])
    other = NS(model=NS(**{**vars(ENCODING), "_pat_str": r"\w+"}))
    assert base != manager.tokenizer_fingerprint(other, [EOS])


@pytest.fixture
def grammar_on(monkeypatch):
    monkeypatch.setenv("ATOM_TOOL_CALL_GRAMMAR", "1")
    validation._uncompilable_tool_grammars.clear()
    validation._unconstrained_reasons.clear()


def _params():
    return NS(
        json_schema=None,
        structured_tool_format=None,
        structured_reasoning_end="",
        required_channel="held",
        ignore_eos=False,
        stop_strings=None,
        logprobs=None,
    )


OFFLOAD = NS(
    kv_transfer_config={"kv_connector": "lmcache_offload", "kv_role": "kv_both"}
)


def _configure(
    params, engine, config=OFFLOAD, tools=(WRITE,), tool_choice="auto", **kwargs
):
    return asyncio.run(
        validation.configure_tool_call_grammar(
            engine,
            config,
            params,
            ReasoningChannel(starts_open=True),
            parser_cls=KimiK3Parser,
            tools=list(tools),
            tool_choice=tool_choice,
            **kwargs,
        )
    )


def _recorder(calls):
    return NS(prepare_structured_request=lambda *args: calls.append(args))


def test_configure_keys_the_request_and_admits_kv_offload(grammar_on):
    calls = []
    params = _params()
    assert _configure(params, _recorder(calls))
    assert params.json_schema == validation.TOOL_CALL_GRAMMAR_SCHEMA
    assert json.loads(params.structured_tool_format)["kind"] == "lark"
    assert params.required_channel is None and len(calls) == 1


def test_off_by_default():
    calls = []
    params = _params()
    assert not _configure(params, _recorder(calls))
    assert params.json_schema is None and not calls


PREFILL, DECODE = (
    NS(kv_transfer_config={"kv_connector": "mooncake", "kv_role": role})
    for role in ("kv_producer", "kv_consumer")
)
# A transport on "kv_both" runs as a decode server too.
BOTH = NS(kv_transfer_config={"kv_connector": "mooncake", "kv_role": "kv_both"})
# A P/D prefill and a P/D decode transport in one server: it holds nothing.
MULTI = NS(
    kv_transfer_config={
        "kv_connector": "multi",
        "connectors": [PREFILL.kv_transfer_config, DECODE.kv_transfer_config],
    }
)
# What a router gives the two legs of a pair before the prefill hands off.
PREFILL_LEG = {"do_remote_prefill": False, "do_remote_decode": True}
DECODE_LEG = {"do_remote_prefill": True, "do_remote_decode": False}


@pytest.mark.parametrize("p_d", [PREFILL, DECODE])
def test_offload_admits_response_format_and_p_d_still_refuses(p_d):
    params = _params()
    validation.validate_execution_options(OFFLOAD, params)
    with pytest.raises(ValueError, match="P/D"):
        validation.validate_execution_options(p_d, params)


@pytest.mark.parametrize("server", [DECODE, BOTH])
@pytest.mark.parametrize("leg", [None, DECODE_LEG, {**DECODE_LEG, "first_token_id": 7}])
def test_a_decode_server_holds_tool_calls(server, leg, grammar_on):
    calls, params = [], _params()
    assert _configure(params, _recorder(calls), server, kv_transfer=leg)
    assert params.json_schema == validation.TOOL_CALL_GRAMMAR_SCHEMA
    assert params.required_channel is None and len(calls) == 1


@pytest.mark.parametrize(
    "server, leg",
    [
        (PREFILL, PREFILL_LEG),
        (PREFILL, None),
        (DECODE, PREFILL_LEG),
        (BOTH, PREFILL_LEG),
        (OFFLOAD, DECODE_LEG),
        (MULTI, DECODE_LEG),
    ],
)
def test_a_prefill_server_or_leg_keeps_its_required_channel_and_no_grammar(
    server, leg, grammar_on
):
    calls, params = [], _params()
    assert not _configure(params, _recorder(calls), server, kv_transfer=leg)
    assert params.json_schema is None and params.required_channel == "held"
    assert not calls


@pytest.mark.parametrize("starts_in_reasoning", [True, False])
@pytest.mark.parametrize("choice", ["auto", "required"])
def test_a_message_opens_with_any_token_prefill_may_sample(choice, starts_in_reasoning):
    # Prefill samples the first token without the grammar: text, or a marker
    # that closes the open channel or opens the tools section.
    m = matcher([WRITE], choice, starts_in_reasoning)
    assert all(allowed(m, token) for token in [*range(128), OPEN, CLOSE])


@pytest.mark.parametrize(
    "choice", ["required", {"type": "function", "function": {"name": "write"}}]
)
def test_a_decode_leg_takes_an_end_token_as_its_first(choice, grammar_on):
    # Only a chat's "required" keeps end ids off prefill's first token: a named
    # choice does not, nor does "required" on Responses or Messages.
    def state(leg):
        params = _params()
        assert _configure(
            params, _recorder([]), DECODE, tool_choice=choice, kv_transfer=leg
        )
        return manager.RequestState(compiled_matcher(params.structured_tool_format))

    end = StructuredRequest(schema=None, start=0, tokens=(EOS,))
    ended = state(DECODE_LEG)
    ended.acknowledge(end, replay=True)
    assert ended.matcher.is_terminated()
    # Any other opening still requires the call.
    opened = state(DECODE_LEG).matcher
    assert feed(opened, THOUGHT) and not allowed(opened, CLOSE)
    # What the decode server prefills itself is sampled under the grammar.
    with pytest.raises(ValueError, match="violates"):
        state(None).acknowledge(end, replay=True)


@pytest.mark.parametrize("case", ["multimodal", "stop", "p_d", "missing", "unsafe"])
def test_requests_that_cannot_run_a_grammar_stay_unconstrained(
    case, grammar_on, monkeypatch
):
    calls = []
    params = _params()
    kwargs = {}
    if case == "multimodal":
        kwargs["multimodal"] = True
    elif case == "stop":
        params.stop_strings = ["END"]
    elif case == "p_d":
        kwargs["config"] = NS(kv_transfer_config={"kv_connector": "moriio"})
    elif case == "missing":
        monkeypatch.setattr(validation.structured_output, "available", lambda: False)
    else:
        bad = {"type": "string", "pattern": "(a{1,1000}){1,1000}"}
        kwargs["tools"] = [tool({"type": "object", "properties": {"p": bad}})]
    assert not _configure(params, _recorder(calls), **kwargs)
    assert params.json_schema is None and params.required_channel == "held"
    assert not calls


@pytest.mark.parametrize("case", ["p_d", "missing", "image"])
def test_a_deployment_that_cannot_hold_tool_calls_says_so_once(
    case, grammar_on, monkeypatch, caplog
):
    kwargs = {}
    if case == "p_d":
        kwargs["config"] = NS(kv_transfer_config={"kv_connector": "moriio"})
        reason = "only a decode server holds"
    elif case == "image":
        # Not the P/D wording validate_execution_options gives images.
        kwargs["multimodal"] = True
        reason = "image input"
    else:
        monkeypatch.setattr(validation.structured_output, "available", lambda: False)
        reason = "structured output needs llguidance"
    with caplog.at_level("WARNING", logger="atom"):
        for _ in range(3):
            assert not _configure(_params(), _recorder([]), **kwargs)
    said = [r.getMessage() for r in caplog.records if reason in r.getMessage()]
    assert len(said) == 1 and "ATOM_TOOL_CALL_GRAMMAR" in said[0]
    assert len(caplog.records) == 1


def test_a_request_s_own_schema_or_choice_is_not_a_deployment_warning(
    grammar_on, caplog
):
    # Client schemas carry client names: one warning each would fill the log
    # and the once-per-reason set. They are request errors, logged at debug.
    bad = {"type": "string", "pattern": "(a{1,1000}){1,1000}"}
    with caplog.at_level("WARNING", logger="atom"):
        for name in ("p", "q", "r"):
            tools = [tool({"type": "object", "properties": {name: bad}})]
            assert not _configure(_params(), _recorder([]), tools=tools)
        named = {"type": "function", "function": {"name": "undeclared"}}
        assert not asyncio.run(
            validation.configure_tool_call_grammar(
                _recorder([]),
                OFFLOAD,
                _params(),
                ReasoningChannel(starts_open=True),
                parser_cls=KimiK3Parser,
                tools=[WRITE],
                tool_choice=named,
            )
        )
    assert not caplog.records and not validation._unconstrained_reasons


def test_nothing_is_logged_with_the_grammar_off(monkeypatch, caplog):
    validation._unconstrained_reasons.clear()
    monkeypatch.setattr(validation.structured_output, "available", lambda: False)
    with caplog.at_level("WARNING", logger="atom"):
        assert not _configure(_params(), _recorder([]))
    assert not caplog.records


@pytest.mark.parametrize("error", [ValueError, TimeoutError])
def test_preparation_failure_falls_back_and_only_compile_errors_are_remembered(
    error, grammar_on
):
    calls = []

    def refuse(*args):
        calls.append(args)
        raise error("worker said no")

    for _ in range(2):
        params = _params()
        params.structured_reasoning_end = "kept"
        assert not _configure(params, NS(prepare_structured_request=refuse))
        assert params.json_schema is None and params.structured_tool_format is None
        assert params.required_channel == "held"
        assert params.structured_reasoning_end == "kept"
    assert len(calls) == (1 if error is ValueError else 2)


def test_stream_without_a_response_schema_turns_a_decode_error_into_an_error_event():
    # A tool-call grammar sets no response schema; the stream wrapper still
    # reports its decode error instead of ending as a truncated success.
    frames = [
        f"data: {json.dumps({'choices': [choice]})}\n\n"
        for choice in (
            {"index": 0, "delta": {"content": "a"}},
            {"index": 0, "delta": {}, "finish_reason": "structured_output_error"},
        )
    ]

    async def source():
        for frame in frames:
            yield frame

    async def collect():
        return [f async for f in validation.validate_chat_stream(source(), None)]

    out = asyncio.run(collect())
    assert out[0] == frames[0]
    assert "structured_output_error" in out[-2] and out[-1] == "data: [DONE]\n\n"


# -- a response format on K3's framed reasoning channels ----------------------

K3_DIALECT = resolve_dialect("<|open|>think<|sep|>")[0]
WEATHER = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "temperature": {"type": "number"}},
    "required": ["city", "temperature"],
    "additionalProperties": False,
}
ANSWER = '{"city":"Beijing","temperature":3}'
THINK_END = "<|close|>think<|sep|>"
RESPONSE = "<|open|>response<|sep|>"
RESPONSE_END = "<|close|>response<|sep|>"
MESSAGE_END = "<|close|>message<|sep|>"
CALL = (
    CALL_HEAD
    + arg("path", "a")
    + arg("content", "b")
    + "<|close|>call<|sep|><|close|>tools<|sep|>"
)


def answer_matcher(schema=WEATHER, tools=(), choice="auto", opened=True):
    schema = json.dumps(schema)
    fmt = validation.framed_answer_format(
        KimiK3Parser, schema, list(tools), choice, ReasoningChannel(K3_DIALECT, opened)
    )
    compiler = guidance.GrammarCompiler(
        guidance.grammar_tokenizer(TOKENIZER, VOCAB, [EOS])
    )
    return guidance.GrammarMatcher(compiler.compile_json_schema(schema, fmt))


def test_reasoning_is_free_and_the_response_holds_the_schema():
    m = answer_matcher()
    assert feed(m, 'plan: {not "json" <tag>\n')
    assert feed(m, THINK_END + RESPONSE)
    assert allowed(m, ord("{")) and not allowed(m, ord("p"))
    assert not allowed(m, CLOSE)  # no empty answer
    assert feed(m, '{"city":')
    assert not allowed(m, ord("1")) and allowed(m, ord('"'))
    assert feed(m, ANSWER[len('{"city":') :] + RESPONSE_END + MESSAGE_END)
    assert m.accept_token(EOS) and m.is_terminated()


def test_the_frame_boundary_is_read_token_by_token():
    m = answer_matcher()
    # Brace and quote are reasoning until the whole think closer is written.
    assert feed(m, '{"x"' + "<|close|>th")
    assert allowed(m, ord("i")) and not allowed(m, ord("{"))
    assert feed(m, "ink<|sep|>")
    # Between the frames: only the response opener, not the JSON yet.
    assert allowed(m, OPEN) and not allowed(m, ord("{")) and not allowed(m, EOS)
    assert feed(m, "<|open|>resp")
    assert not allowed(m, ord("{"))
    assert feed(m, "onse<|sep|>" + ANSWER + RESPONSE_END)
    assert m.accept_token(EOS)


def test_reasoning_may_be_skipped_but_the_answer_may_not():
    m = answer_matcher()
    assert feed(m, RESPONSE + ANSWER + RESPONSE_END + MESSAGE_END)
    assert m.accept_token(EOS)
    m = answer_matcher()
    assert feed(m, "plan" + THINK_END)
    assert not allowed(m, CLOSE) and not allowed(m, EOS)


def test_thinking_off_starts_inside_the_response():
    m = answer_matcher(opened=False)
    assert allowed(m, ord("{")) and not allowed(m, OPEN)
    assert feed(m, ANSWER + RESPONSE_END + MESSAGE_END)
    assert m.accept_token(EOS)


@pytest.mark.parametrize("response", ["", ANSWER])
def test_required_call_with_a_response_format(response):
    # KVV prompt_tokens `response_format_tool_choice_required_json_object`.
    m = answer_matcher({"type": "object"}, [WRITE], "required")
    assert feed(m, "plan" + THINK_END + RESPONSE + response + RESPONSE_END)
    assert not allowed(m, CLOSE) and not allowed(m, EOS)  # the call is due
    assert feed(m, CALL + MESSAGE_END)
    assert m.accept_token(EOS)


def test_auto_tools_with_a_response_format_answer_or_call():
    m = answer_matcher(WEATHER, [WRITE])
    assert feed(m, "plan" + THINK_END + RESPONSE + ANSWER + RESPONSE_END)
    assert m.accept_token(EOS)
    m = answer_matcher(WEATHER, [WRITE])
    assert feed(m, "plan" + THINK_END + RESPONSE + RESPONSE_END)
    assert allowed(m, OPEN) and not allowed(m, CLOSE) and not allowed(m, EOS)
    assert feed(m, CALL) and m.accept_token(EOS)


def test_tool_choice_none_with_a_response_format_answers_only():
    """`tool_choice` none drops the tools: the reply is the JSON, no call."""
    m = answer_matcher(WEATHER, [WRITE], "none")
    assert feed(m, "plan" + THINK_END + RESPONSE + ANSWER + RESPONSE_END)
    assert not allowed(m, OPEN)
    m = answer_matcher(WEATHER, [WRITE], "none")
    assert feed(m, "plan" + THINK_END + RESPONSE)
    assert not allowed(m, CLOSE)  # no empty response before a call


def test_a_parser_without_a_message_grammar_is_refused():
    channel = ReasoningChannel(K3_DIALECT, True)
    with pytest.raises(ValueError, match="framed reasoning channels"):
        validation.framed_answer_format(None, '{"type":"object"}', None, None, channel)


def _streamed(channel, text, size):
    """The content a stream of ``size``-character chunks delivers."""
    reasoning = channel.stream()
    tools = ToolCallStreamParser(parser_cls=KimiK3Parser)
    events = []
    for i in range(0, len(text), size):
        events += reasoning.process(text[i : i + size])
    events += reasoning.flush(stopped=True)
    out = [
        e for kind, piece in events if kind == "content" for e in tools.process(piece)
    ]
    out += tools.flush()
    return "".join(data for kind, data in out if kind == "content")


@pytest.mark.parametrize("opened", [True, False])
def test_the_answer_reads_back_as_the_json(opened):
    schema = json.dumps(WEATHER)
    text = ("plan {" + THINK_END + RESPONSE if opened else "") + ANSWER
    text += RESPONSE_END + MESSAGE_END
    channel = validation.structured_response_channel(
        ReasoningChannel(K3_DIALECT, opened), schema
    )
    reasoning, content = channel.split(text, stopped=True)
    content, calls = parse_tool_calls(content, None, parser_cls=KimiK3Parser)
    assert (reasoning, content, calls) == (("plan {" if opened else None), ANSWER, [])
    # Streamed in chunks that split every marker.
    for size in (1, 3, 7):
        assert _streamed(channel, text, size) == ANSWER
    validation.validate_output(schema, content, "stop")


def test_the_k3_grammar_is_built_off_the_event_loop(monkeypatch, grammar_on):
    """The client's schemas are normalized, walked and copied: not on the
    loop that serves every other stream."""
    on_loop = []

    def spying(build):
        def spy(*args, **kwargs):
            try:
                asyncio.get_running_loop()
                on_loop.append(True)
            except RuntimeError:
                on_loop.append(False)
            return build(*args, **kwargs)

        return spy

    for name in ("framed_answer_format", "tool_call_grammar_format"):
        monkeypatch.setattr(validation, name, spying(getattr(validation, name)))
    asyncio.run(
        validation.configure_request(
            _recorder([]),
            None,
            OFFLOAD,
            _params(),
            '{"type":"object"}',
            ReasoningChannel(K3_DIALECT, True),
            parser_cls=KimiK3Parser,
            tools=[WRITE],
            tool_choice="auto",
        )
    )
    assert _configure(_params(), _recorder([]))
    assert on_loop and not any(on_loop)


def test_configure_request_holds_the_k3_answer():
    calls = []
    params = _params()
    asyncio.run(
        validation.configure_request(
            _recorder(calls),
            None,
            OFFLOAD,
            params,
            '{"type":"object"}',
            ReasoningChannel(K3_DIALECT, True),
            parser_cls=KimiK3Parser,
            tools=[WRITE],
            tool_choice="required",
        )
    )
    grammar = json.loads(params.structured_tool_format)["grammar"]
    assert (
        "answer: %json" in grammar
        and "start: reasoning? response? tools end?" in grammar
    )
    assert params.json_schema == '{"type":"object"}'
    assert params.structured_reasoning_end == "" and params.required_channel is None
    assert len(calls) == 1


@pytest.mark.parametrize(
    "choice", ["required", {"type": "function", "function": {"name": "write"}}]
)
def test_a_required_call_may_name_a_tool_its_messages_declare(choice, monkeypatch):
    # A chat's message-declared (dynamic) tools reach the framed grammar.
    from atom.entrypoints.openai import api_server

    seen = {}

    async def configure(*args, **kwargs):
        seen.update(kwargs)
        await validation.configure_request(_recorder([]), *args[1:], **kwargs)

    monkeypatch.setattr(api_server, "configure_request", configure)
    monkeypatch.setattr(api_server, "_get_engine_config", lambda: OFFLOAD)
    monkeypatch.setattr(api_server, "tool_call_parser_cls", KimiK3Parser)
    params = _params()
    asyncio.run(
        api_server.configure_chat_structured_output(
            params,
            '{"type":"object"}',
            ReasoningChannel(K3_DIALECT, True),
            tools=None,
            all_tools=[WRITE],
            tool_choice=choice,
        )
    )
    assert seen["all_tools"] == [WRITE]
    grammar = json.loads(params.structured_tool_format)["grammar"]
    assert "start: reasoning? response? tools end?" in grammar
    assert 'call tool=\\"write\\"' in grammar


def test_strict_tools_on_k3_are_still_refused():
    params = _params()
    with pytest.raises(ValueError, match="^Strict function tools require a DSML"):
        asyncio.run(
            validation.configure_request(
                _recorder([]),
                None,
                OFFLOAD,
                params,
                '{"type":"object"}',
                ReasoningChannel(K3_DIALECT, True),
                parser_cls=KimiK3Parser,
                tools=[WRITE],
                tool_choice="auto",
                strict_schemas={"write": WRITE["function"]["parameters"]},
            )
        )
    assert params.json_schema is None


def nested_list(depth: int) -> list:
    """A list ``depth`` deep, built without recursion: json.loads of it
    overflows on some interpreters before any test runs."""
    node: list = []
    for _ in range(depth):
        node = [node]
    return node


def nested_properties(depth: int) -> dict:
    """``{"properties": {"a": ...}}`` ``depth`` deep, built without recursion."""
    node: dict = {}
    for _ in range(depth):
        node = {"properties": {"a": node}}
    return node


UNREADABLE = [
    True,
    {"type": "object", "properties": []},
    {"required": 5},
    {"properties": {"a": {"properties": []}}},  # at any depth
    {"anyOf": {"type": "object"}},
    {"properties": {"a": {"type": "string", "pattern": 5}}},
    {"$schema": 5},
    {"$id": 5},  # read on making the root a resource
    {"properties": {"a": {"$id": 5}}},
    # A reference into a literal is read as a schema too.
    {"type": "object", "const": {"pattern": 5}, "$ref": "#/const"},
    {
        "type": "object",
        "properties": {
            "a": {"$ref": "#/properties/b/const"},
            "b": {"const": {"type": "string", "enum": 5}},
        },
    },
    # Under a nested $id a ref resolves against it, not the root.
    {
        "type": "object",
        "properties": {"v": {"$id": "http://example.com/v", "$ref": "#/x", "x": {}}},
        "x": {"type": "number", "$defs": 5},
    },
    # The same, in a literal a ref points into.
    {
        "type": "object",
        "properties": {
            "v": {"$ref": "#/default"},
            "w": {"$ref": "#/default/properties/A"},
        },
        "default": {"properties": {"A": {"$id": "http://e/x", "$ref": "#/y"}}},
        "definitions": {"Q": {"$id": "http://e/x", "y": {}}},
        "y": {"type": "number", "$defs": 5},
    },
    # The same, through an array index spelled `01`, stepped as `1` is.
    {
        "type": "object",
        "properties": {"v": {"$ref": "#/examples/01/default"}},
        "examples": [{}, {"default": {"$id": "http://e/x", "$ref": "#/y"}}],
        "definitions": {"Q": {"$id": "http://e/x", "y": {}}},
        "y": {"type": "number"},
    },
    # Nested past Python's recursion limit: in a keyword no check reads, and
    # in the ones the safety walk reads.
    {
        "type": "object",
        "properties": {"a": {"type": "object", "x-meta": nested_list(3000)}},
    },
    nested_properties(1500),
    # Each argument carries the definitions it reaches: a grammar past the
    # DSML grammar's limit is refused, not built on the event loop.
    # 2000 arguments sharing one `type` list of 2000 entries: each argument's
    # read of it counts on the limit, as an `enum`'s does.
    {
        "type": "object",
        "properties": {f"a{i}": {"$ref": "#/$defs/T"} for i in range(2000)},
        "$defs": {"T": {"type": ["string", *[0] * 2000]}},
    },
    # 3000 arguments over one 400-ref chain: each hop counts on the limit.
    {
        "type": "object",
        "properties": {f"a{i}": {"$ref": "#/c/0"} for i in range(3000)},
        "c": {str(j): {"$ref": f"#/c/{j + 1}"} for j in range(400)}
        | {"400": {"type": "integer"}},
    },
    # The optional arguments repeat between the required ones in all 24
    # orders: 4 required and 1000 optional would write some 2 M characters.
    {
        "type": "object",
        "properties": {f"p{i}": {"type": "string"} for i in range(1004)},
        "required": ["p0", "p1", "p2", "p3"],
        "additionalProperties": False,
    },
    {
        "type": "object",
        "properties": {
            f"p{i}": {"type": "object", "properties": {"x": {"$ref": "#/$defs/Big"}}}
            for i in range(1000)
        },
        "$defs": {"Big": {"anyOf": [{"const": f"v{j}"} for j in range(5000)]}},
    },
]


@pytest.mark.parametrize("parameters", UNREADABLE)
def test_tool_parameters_the_grammar_cannot_read_are_a_400(parameters):
    with pytest.raises(
        ValueError, match="^Unsupported (tool parameters schema|JSON Schema)"
    ):
        validation.framed_answer_format(
            KimiK3Parser,
            '{"type":"object"}',
            [tool(parameters)],
            "auto",
            ReasoningChannel(K3_DIALECT, True),
        )


@pytest.mark.parametrize("parameters", UNREADABLE)
def test_tool_parameters_the_grammar_cannot_read_stay_unconstrained(
    parameters, grammar_on
):
    # Without a response format such calls are left free, as an unsafe schema is.
    params = _params()
    assert not _configure(params, _recorder([]), tools=[tool(parameters)])
    assert params.json_schema is None and params.required_channel == "held"


@pytest.mark.parametrize(
    "parameters",
    [
        # Not 2020-12, but nothing the grammar reads: held as on main.
        {"type": "object", "properties": {"a": {"type": "string", "required": True}}},
        {"type": "object", "properties": {"a": {"type": "string", "examples": "a"}}},
        # A nested $id with no ref under it; a property named $id.
        {
            "type": "object",
            "properties": {
                "$id": {"type": "string"},
                "v": {"$id": "http://example.com/v", "type": "string"},
            },
        },
        # A literal no ref points into is data: a MongoDB DBRef, say.
        {
            "type": "object",
            "properties": {
                "user": {
                    "type": "object",
                    "examples": [{"$ref": "users", "$id": "5f"}],
                },
                "doc": {
                    "type": "object",
                    "default": {"$id": "https://e/s", "items": {"$ref": "#/$defs/a"}},
                },
            },
        },
        # The root's own $id, and a property named $id, rebase no ref under them.
        {
            "$id": "urn:t",
            "type": "object",
            "properties": {"a": {"$ref": "#/$defs/A"}},
            "$defs": {"A": {"type": "string"}},
        },
        {
            "type": "object",
            "properties": {
                "$id": {"type": "object", "properties": {"b": {"$ref": "#/$defs/A"}}}
            },
            "$defs": {"A": {"type": "string"}},
        },
        # zod's draft-07 tag: nothing the grammar reads differs.
        {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {"a": {"type": "string"}},
        },
        # About 900 K characters of grammar, under the 1 MiB limit: a copied
        # target counts once, not again in the text that carries it.
        {
            "type": "object",
            "properties": {
                "big": {"type": "object", "description": "x" * 300_000},
                "a": {
                    "type": "object",
                    "properties": {"v": {"$ref": "#/properties/big"}},
                },
                "b": {
                    "type": "object",
                    "properties": {"v": {"$ref": "#/properties/big"}},
                },
            },
        },
        # A ref 200000 segments long: its walk is linear in that, not quadratic.
        {"type": "object", "x-a": {"$ref": "#/" + "/" * 200000}},
        # A keyword no check reads, nested past Python's recursion limit.
        # 10000 deep: past what json.dumps can follow, sizing the budget too.
        {"type": "object", "x-meta": nested_list(10_000)},
    ],
)
def test_loose_tool_parameters_the_grammar_can_read_are_held(parameters, grammar_on):
    params = _params()
    assert _configure(params, _recorder([]), tools=[tool(parameters)])


HUGE = 10**309  # a JSON integer past float's range


def _compile(params, *args):
    compiler = guidance.GrammarCompiler(
        guidance.grammar_tokenizer(TOKENIZER, VOCAB, [EOS])
    )
    compiler.compile_json_schema(params.json_schema, params.structured_tool_format)


COMPILING = NS(prepare_structured_request=_compile)  # an engine that compiles


@pytest.mark.parametrize(
    "value", [{"type": "integer", "enum": [HUGE]}, {"const": HUGE}]
)
def test_an_integer_past_float_range_is_a_400_or_left_free(value, grammar_on):
    """The grammar compiler cannot hold such a literal: preparation refuses
    it, a 400 beside a response format, calls left free without one."""
    tools = [tool({"type": "object", "properties": {"n": value}})]
    with pytest.raises(ValueError, match="number out of range"):
        answer_matcher({"type": "object"}, tools)

    params = _params()
    assert not _configure(params, COMPILING, tools=tools)
    assert params.json_schema is None


@pytest.mark.parametrize(
    "schema",
    [
        '{"type":"boolean","$ref":"#","not":{"const":true}}',
        '{"type":"array","items":{"type":"boolean"},"uniqueItems":true,"$ref":"#"}',
    ],
)
def test_an_answer_that_refers_to_itself_is_a_400(schema):
    """Normalizing checks values against the schema, which follows its `$ref`
    to itself without end: a 400, as the worker's compile gives other models."""
    with pytest.raises(ValueError, match="recurses past"):
        validation.framed_answer_format(
            KimiK3Parser, schema, [WRITE], "auto", ReasoningChannel(K3_DIALECT, True)
        )


def test_an_answer_bound_past_float_range_is_a_400():
    """JSON's -1e400 reads as -inf: normalizing the answer does not overflow
    on it (a 500); the grammar compiler refuses the number, a 400."""
    schema = '{"type":"integer","minimum":-1e400,"maximum":5,"not":{"const":3}}'
    with pytest.raises(ValueError, match="invalid number"):
        asyncio.run(
            validation.configure_request(
                COMPILING,
                None,
                OFFLOAD,
                _params(),
                schema,
                ReasoningChannel(K3_DIALECT, True),
                parser_cls=KimiK3Parser,
                tools=[WRITE],
                tool_choice="auto",
            )
        )


def test_a_route_can_refuse_a_k3_response_format(monkeypatch):
    from atom.entrypoints.openai import api_server

    async def configure(*args, **kwargs):
        raise AssertionError("refused before admission")

    monkeypatch.setattr(api_server, "configure_request", configure)
    with pytest.raises(ValueError, match="framed reasoning channels on a route"):
        asyncio.run(
            api_server._configure_structured_output(
                _params(),
                '{"type":"object"}',
                ReasoningChannel(K3_DIALECT, True),
                framed_refusal="on a route",
            )
        )


STRICT_WRITE = {**WRITE, "function": {**WRITE["function"], "strict": True}}


def test_tools_only_messages_declare_need_no_dsml_parser_unless_strict():
    """Beside a response format, a message's own tools ask nothing of a parser
    that holds no calls (Qwen's), unless one is strict."""
    from atom.entrypoints.openai.tool_parser.qwen3_tool_parser import QwenXmlParser

    params = _params()
    asyncio.run(
        validation.configure_request(
            _recorder([]),
            None,
            OFFLOAD,
            params,
            '{"type":"object"}',
            ReasoningChannel(),
            parser_cls=QwenXmlParser,
            tools=None,
            all_tools=[WRITE],
            tool_choice="auto",
        )
    )
    assert params.json_schema == '{"type":"object"}'


def test_a_framed_reply_reads_no_strict_flag_of_its_own():
    """Which tools are strict is the route's call (/beta only): the framed
    grammar holds a tool marked strict as any other."""
    fmt = validation.framed_answer_format(
        KimiK3Parser,
        '{"type":"object"}',
        [STRICT_WRITE],
        "auto",
        ReasoningChannel(K3_DIALECT, True),
    )
    assert 'call tool=\\"write\\"' in json.loads(fmt)["grammar"]
