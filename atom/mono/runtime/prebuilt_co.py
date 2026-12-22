# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Prebuilt code objects (FlyDSL ``export_to_c`` ``.o``) and the metadata that describes them.

A package that ships no kernel source runs a mono step from objects built ahead of time. Each object's metadata records what
it was built for; this module checks that against the running process and loads the object (``flyc.load_module``: no trace,
no compile). A mismatch of any kind raises ``MonoUnsupported``: the caller serves the native path, never a stale object.

The layout (schema 4, as aiter's FlyDSL AOT cache has it: loose files, nothing packed, nothing unpacked, no cache directory)::

    prebuilt/index.json                  schema, kind, toolchain, target, abi_constants (by TP), count
    prebuilt/<name>_<digest>.o           one object (a FlyDSL ``export_to_c`` ELF)
    prebuilt/<name>_<digest>.json        its metadata: build key, gate, sha256 / size of the .o, toolchain,
                                         target, abi reference

``<digest>`` is the first 10 hex of the sha256 of the build key (canonical JSON), so a name says which specialization it is.
The objects are found by scanning the directory (the index lists none): a ``.json`` and its ``.o`` always come as a pair, the
count in the index catches a truncated checkout.

- ``load_manifest(directory)``: reads ``index.json`` and every object ``.json`` (schema, kind, name, digest, toolchain and
  target equal to the index's, the abi reference is an int TP), refuses a directory with an unpaired file;
- ``Manifest.abi_block(tp)`` / ``tps()`` / ``has_tp(tp)``: ``abi_constants`` is one block (``{"tp": 4, ...}``) or one block a TP
  (``{"by_tp": {"4": {"tp": 4, ...}, "8": {...}}}``); a TP is served only if its block exists and at least one object
  carries ``build_key.tp`` == that TP;
- ``Manifest.prep_scope(tp)``: the extra lookup field of a prep object (``tp``, when the prep objects carry one);
- ``Manifest.find(**build_key)``: the one entry whose build key equals the arguments (none or several: refused);
- ``Manifest.load(entry)``: the entry's abi block exists in the index, size / sha256 of the file against the entry, then ``flyc.load_module``;
- ``Manifest.gate(entry)``: the build gate's verdict, recorded at export (refused unless it passed or the exporter marked it allowed);
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import re

from atom.mono.runtime.consensus import MonoUnsupported

logger = logging.getLogger("atom")

SCHEMA, KIND, OBJECT_KIND = 4, "atom-gfx1250-co", "atom-gfx1250-co-object"
INDEX = "index.json"
DIGEST_LEN = 10
_STEM = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def source_present(package: str) -> bool:
    """Whether ``package`` (the kernel source package of a model) is importable: a tree with the kernel source builds from it,
    one without runs the prebuilt objects."""
    try:
        return importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        return False


def _digest(path: str, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def spec_digest(build_key: dict) -> str:
    """The specialization digest in an object's file name: sha256 of the build key as canonical JSON (sorted keys, no
    spaces), first ``DIGEST_LEN`` hex."""
    raw = json.dumps(build_key, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:DIGEST_LEN]


class Manifest:
    """The prebuilt directory: ``data`` is ``index.json``, ``objects`` the entries (each an object's ``.json``, with its
    ``file`` the ``.o`` beside it)."""

    def __init__(self, directory: str, data: dict, objects: list) -> None:
        self.dir, self.data = directory, data
        self.abi_constants = data.get("abi_constants") or {}
        self.objects = objects

    def abi_block(self, tp: int) -> dict | None:
        """The ``abi_constants`` block of ``tp`` (one block a TP under ``by_tp``, or the single legacy block), or None."""
        ac = self.abi_constants
        by_tp = ac.get("by_tp")
        block = by_tp.get(str(tp)) if isinstance(by_tp, dict) else ac
        if not isinstance(block, dict) or not block or int(block.get("tp", 0)) != tp:
            return None
        return block

    def tps(self) -> list[int]:
        """The TPs the objects carry (``build_key.tp`` of every object that has one), sorted."""
        return sorted(
            {
                int(o["build_key"]["tp"])
                for o in self.objects
                if "tp" in (o.get("build_key") or {})
            }
        )

    def has_tp(self, tp: int) -> bool:
        """Whether this manifest serves ``tp``: objects built for it and the constants block they were built with."""
        return tp in self.tps() and self.abi_block(tp) is not None

    def prep_scope(self, tp: int) -> dict:
        """The lookup fields a ``part="prep"`` object is found with besides its own key: ``{"tp": tp}`` when the prep
        objects carry ``build_key.tp`` (several TPs: the prep kernel is built with the TP's buffer bounds, so each TP has
        its own), else ``{}`` (a single-TP set, whose prep objects carry no TP)."""
        has = any(
            "tp" in (o.get("build_key") or {})
            for o in self.objects
            if (o.get("build_key") or {}).get("part") == "prep"
        )
        return {"tp": tp} if has else {}

    def object_dir(self) -> str:
        """The directory holding the objects: the prebuilt directory itself."""
        return self.dir

    def find(self, **build_key) -> dict:
        hits = [
            o
            for o in self.objects
            if all((o.get("build_key") or {}).get(k) == v for k, v in build_key.items())
        ]
        if len(hits) != 1:
            raise MonoUnsupported(
                f"prebuilt objects: {len(hits)} entries for {build_key} in {self.dir}"
            )
        return hits[0]

    def gate(self, entry: dict) -> None:
        gate = entry.get("gate") or {}
        verdict = gate.get("build_gate")
        if verdict != "pass" and not gate.get(
            "production_allows"
        ):  # (the source build applies no build gate: the exporter marks what it allows)
            raise MonoUnsupported(
                f"prebuilt object {entry.get('name')}: build gate {verdict!r}"
            )

    def code_object(self, entry: dict) -> bytes:
        """The device code object (an ELF) ``entry``'s host object embeds byte for byte: what the runtime is asked
        about the kernel before it runs. Found by its size and md5 in the ``.json``."""
        name, size = entry.get("name"), entry.get("elf_bytes")
        path = os.path.join(self.object_dir(), entry.get("file") or "")
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError as ex:
            raise MonoUnsupported(f"prebuilt object {name}: {ex}") from ex
        at = data.find(b"\x7fELF") if isinstance(size, int) else -1
        while at >= 0:
            elf = data[at : at + size]
            if hashlib.md5(elf).hexdigest() == entry.get("elf_md5"):
                return elf
            at = data.find(b"\x7fELF", at + 1)
        raise MonoUnsupported(
            f"prebuilt object {name}: no device code object with its .json's elf_bytes / elf_md5"
        )

    def load(self, entry: dict):
        name = entry.get("name")
        tp = (entry.get("abi") or {}).get("tp")
        if (
            self.abi_block(tp) is None
        ):  # (the entry's reference into index.json's abi_constants)
            raise MonoUnsupported(
                f"prebuilt object {name}: abi block for TP {tp} is not in {INDEX}"
            )
        path = os.path.join(self.object_dir(), entry.get("file") or "")
        if not os.path.isfile(path):
            raise MonoUnsupported(f"prebuilt object {name}: {path} is missing")
        if os.path.getsize(path) != entry.get("o_bytes"):
            raise MonoUnsupported(
                f"prebuilt object {name}: size differs from its .json ({os.path.basename(path)})"
            )
        if _digest(path, "sha256") != entry.get("o_sha256"):
            raise MonoUnsupported(
                f"prebuilt object {name}: sha256 differs from its .json ({os.path.basename(path)})"
            )
        try:
            import flydsl.compiler as flyc

            return flyc.load_module(path)
        except Exception as ex:  # schema / host triple / device load
            raise MonoUnsupported(
                f"prebuilt object {name}: load failed: {type(ex).__name__}: {ex}"
            ) from ex


_CACHE: dict = {}


def _check_toolchain(path: str, data: dict) -> None:
    """The FlyDSL version the objects were built with is this process's, and the target is gfx1250."""
    want = (data.get("toolchain") or {}).get("flydsl_version")
    try:
        import flydsl

        have = getattr(flydsl, "__version__", None)
    except ImportError:
        have = None
    if not want or have != want:
        raise MonoUnsupported(
            f"prebuilt objects: {path}: built with flydsl {want}, this process has {have}"
        )
    target = (data.get("target") or {}).get("arch")
    if target != "gfx1250":
        raise MonoUnsupported(f"prebuilt objects: {path}: built for {target}")


def _read_json(path: str):
    try:
        with open(path, "rb") as f:
            return json.loads(f.read())
    except (OSError, ValueError) as ex:
        raise MonoUnsupported(f"prebuilt objects: no usable {path}: {ex}") from ex


def _check_entry(directory: str, stem: str, ent: dict, index: dict) -> None:
    """One object's metadata against its file name and the index."""
    where = f"{stem}.json"
    if (
        not isinstance(ent, dict)
        or ent.get("schema") != SCHEMA
        or ent.get("kind") != OBJECT_KIND
    ):
        raise MonoUnsupported(
            f"prebuilt objects: {where} is not a schema {SCHEMA} {OBJECT_KIND} entry"
        )
    name, bk = ent.get("name"), ent.get("build_key")
    if (
        not isinstance(name, str)
        or not isinstance(bk, dict)
        or stem != f"{name}_{spec_digest(bk)}"
        or ent.get("file") != stem + ".o"
    ):
        raise MonoUnsupported(
            f"prebuilt objects: {where}: name / build key / file do not give the file name "
            f"(<name>_<{DIGEST_LEN} hex of the build key>)"
        )
    if not ent.get("o_sha256") or not isinstance(ent.get("o_bytes"), int):
        raise MonoUnsupported(f"prebuilt objects: {where}: no o_sha256 / o_bytes")
    _check_toolchain(where, ent)
    if (ent["toolchain"]["flydsl_version"], ent["target"]["arch"]) != (
        index["toolchain"]["flydsl_version"],
        index["target"]["arch"],
    ):
        raise MonoUnsupported(
            f"prebuilt objects: {where} and {INDEX} disagree on toolchain / target"
        )
    if not isinstance((ent.get("abi") or {}).get("tp"), int):
        raise MonoUnsupported(f"prebuilt objects: {where}: no abi reference (abi.tp)")
    try:
        size = os.stat(os.path.join(directory, stem + ".o")).st_size
    except OSError as ex:
        raise MonoUnsupported(f"prebuilt objects: {stem}.o: {ex}") from ex
    if size != ent["o_bytes"]:
        raise MonoUnsupported(f"prebuilt objects: {stem}.o: size differs from {where}")


def load_manifest(directory: str) -> Manifest:
    """The prebuilt directory's index and object entries (read once a directory), every inconsistency ``MonoUnsupported``."""
    if directory in _CACHE:
        return _CACHE[directory]
    index_path = os.path.join(directory, INDEX)
    index = _read_json(index_path)
    if index.get("schema") != SCHEMA or index.get("kind") != KIND:
        raise MonoUnsupported(
            f"prebuilt objects: {index_path} is schema {index.get('schema')} kind {index.get('kind')!r} "
            f"(schema {SCHEMA} / {KIND} expected)"
        )
    _check_toolchain(index_path, index)
    jsons, objs = set(), set()
    try:
        names = os.listdir(directory)
    except OSError as ex:
        raise MonoUnsupported(f"prebuilt objects: {directory}: {ex}") from ex
    for fn in names:
        stem, ext = os.path.splitext(fn)
        if ext == ".json" and fn != INDEX:
            jsons.add(stem)
        elif ext == ".o":
            objs.add(stem)
    odd = sorted((jsons ^ objs) | {s for s in jsons | objs if not _STEM.match(s)})
    if odd:
        raise MonoUnsupported(
            f"prebuilt objects: {len(odd)} object(s) without their .o / .json pair or with a bad name, e.g. {odd[0]}"
        )
    if len(jsons) != index.get("count"):
        raise MonoUnsupported(
            f"prebuilt objects: {len(jsons)} objects in {directory}, {INDEX} counts {index.get('count')}"
        )
    objects = []
    for stem in sorted(jsons):
        ent = _read_json(os.path.join(directory, stem + ".json"))
        _check_entry(directory, stem, ent, index)
        objects.append(ent)
    _CACHE[directory] = man = Manifest(directory, index, objects)
    return man
