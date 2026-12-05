# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The name sets B5 (`_merged_tree.py`) filters calls and signatures with.

SAFE_DECOS: decorators that leave a def's call signature as written; a def under
any other decorator is not checked.
PY_NOT_CALLS: keywords and builtins dropped from the names an added line calls
(`name(` read by regex), so they never become targets.
TENSOR_METHODS: tensor, dict, list and lifecycle method names so common that a
narrowed method of that name would match nearly every call in the tree.
COMMON_METHODS: TENSOR_METHODS plus every method of the builtin containers and
strings; a narrowed method named like one of them is not checked.
"""

SAFE_DECOS = frozenset(
    [
        "staticmethod",
        "classmethod",
        "no_grad",
        "inference_mode",
        "lru_cache",
        "cache",
        "abstractmethod",
        "override",
        "final",
        "disable",
    ]
)
PY_NOT_CALLS = frozenset(
    [
        "if",
        "elif",
        "while",
        "for",
        "return",
        "not",
        "and",
        "or",
        "in",
        "is",
        "print",
        "len",
        "isinstance",
        "super",
        "type",
        "str",
        "int",
        "float",
        "bool",
        "dict",
        "list",
        "set",
        "tuple",
        "range",
        "getattr",
        "setattr",
        "hasattr",
        "enumerate",
        "zip",
        "min",
        "max",
        "sorted",
    ]
)
# A narrowed METHOD is matched by name on any receiver, so a name every tensor, list
# or dict also has would match every `.reshape(` in the tree. Those are not checked.
TENSOR_METHODS = frozenset(
    [
        "reshape",
        "view",
        "permute",
        "transpose",
        "contiguous",
        "to",
        "cuda",
        "cpu",
        "item",
        "tolist",
        "size",
        "numel",
        "sum",
        "mean",
        "max",
        "min",
        "expand",
        "repeat",
        "copy_",
        "fill_",
        "zero_",
        "add",
        "mul",
        "sub",
        "div",
        "clone",
        "detach",
        "float",
        "half",
        "bfloat16",
        "int",
        "long",
        "bool",
        "type",
        "flatten",
        "squeeze",
        "unsqueeze",
        "split",
        "chunk",
        "narrow",
        "index_select",
        "gather",
        "scatter",
        "masked_fill",
        "argmax",
        "topk",
        "sort",
        "stride",
        "dim",
        "forward",
        "update",
        "get",
        "pop",
        "append",
        "extend",
        "insert",
        "keys",
        "values",
        "items",
        "setdefault",
        "format",
        "encode",
        "decode",
        "join",
        "strip",
        "read",
        "write",
        "close",
        "run",
        "start",
        "stop",
        "reset",
        "build",
        "apply",
        "register",
        "load",
        "save",
    ]
)
COMMON_METHODS = TENSOR_METHODS | frozenset(
    n for t in (list, dict, str, set, tuple, bytes) for n in dir(t)
)
