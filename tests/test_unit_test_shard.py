# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The CI shards of the unit suite: every file in exactly one, balanced."""

import pytest
import unit_test_shard as shard


def test_every_file_goes_to_exactly_one_shard():
    files = [f"tests/test_{i}.py" for i in range(50)]
    seconds = {f: float(i % 7) for i, f in enumerate(files)}
    shard_of = shard.assign(files, seconds, 3)
    assert set(shard_of) == set(files)
    assert set(shard_of.values()) == {1, 2, 3}


def test_the_longest_files_go_first_to_the_least_loaded_shard():
    seconds = {"a.py": 10.0, "b.py": 6.0, "c.py": 5.0, "d.py": 4.0}
    shard_of = shard.assign(sorted(seconds), seconds, 2)
    # 10 | 6, then 5 joins the 6 (11), then 4 joins the 10 (14 | 11).
    assert shard_of == {"a.py": 1, "b.py": 2, "c.py": 2, "d.py": 1}


def test_the_assignment_does_not_depend_on_the_order_files_arrive_in():
    seconds = {f"t{i}.py": float(i % 5) for i in range(30)}
    files = sorted(seconds)
    assert shard.assign(files, seconds, 4) == shard.assign(files[::-1], seconds, 4)


def test_a_file_the_table_lacks_counts_as_its_median():
    seconds = {"a.py": 1.0, "b.py": 3.0, "c.py": 9.0}
    # new.py counts 3 s: 9 | 3, then 3 (new.py, by name after b.py) joins
    # the 3 -> 9 | 6, then 1 joins the 6.
    shard_of = shard.assign(["a.py", "b.py", "c.py", "new.py"], seconds, 2)
    assert shard_of == {"c.py": 1, "b.py": 2, "new.py": 2, "a.py": 2}


def test_the_shard_is_read_from_the_environment(monkeypatch):
    monkeypatch.delenv(shard.SHARD_ENV, raising=False)
    assert shard.requested_shard() is None
    monkeypatch.setenv(shard.SHARD_ENV, "2/3")
    assert shard.requested_shard() == (2, 3)
    for bad in ("0/3", "4/3", "x/3", "3"):
        monkeypatch.setenv(shard.SHARD_ENV, bad)
        with pytest.raises(ValueError):
            shard.requested_shard()


def test_the_table_names_test_files():
    seconds = shard.file_durations()
    assert seconds and all(
        f.startswith("tests/") and f.endswith(".py") for f in seconds
    )
    assert all(s >= 0 for s in seconds.values())


PATTERNS = ("test_*.py", "*_test.py")


def test_the_cpu_suite_is_the_files_pytest_would_collect_outside_the_ignored_paths(
    tmp_path,
):
    for name in (
        "test_a.py",
        "sub/b_test.py",
        "sub/test_c.py",
        "helper.py",
        "conftest.py",
        "gpu/test_kernel.py",
        "gpu/sub/test_kernel.py",
        "compile_only/test_build.py",
        "plugin/test_vllm.py",
        "entrypoints/test_openai_server.py",
        "entrypoints/test_serving.py",
    ):
        (tmp_path / "tests" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "tests" / name).write_text("")
    assert shard.suite_files(tmp_path, PATTERNS) == [
        "tests/entrypoints/test_serving.py",
        "tests/sub/b_test.py",
        "tests/sub/test_c.py",
        "tests/test_a.py",
    ]


def test_the_shards_of_this_repository_split_its_suite():
    root = shard.FILE_DURATIONS.parents[1]
    files = [shard.files_of_shard(root, PATTERNS, i, 3) for i in (1, 2, 3)]
    assert sum(len(f) for f in files) == len(set().union(*files))
    assert set().union(*files) == set(shard.suite_files(root, PATTERNS))
