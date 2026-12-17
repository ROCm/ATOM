# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx942 HIP FP8-KV split-KV sparse attention's dispatch policy, its
fallbacks and its code object cache, against the import stand-ins: no GPU, no
hipcc. The kernel itself on a gfx942 GPU is
tests/gpu/attentions/deepseek_v41/test_fp8_sparse_attention_gfx942.py."""

import logging
import os
import subprocess
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

DIM = 512


@pytest.fixture(scope="module")
def modules():
    # The CPU job has no AITER or Triton: these tests run against the import
    # stand-ins.
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            fp8_sparse_attention=load(
                "atom.model_ops.attentions.deepseek_v41.fp8_sparse_attention"
            ),
            hip=load(
                "atom.model_ops.attentions.deepseek_v41.fp8_sparse_attention_gfx942"
            ),
            hip_gfx942=load("atom.model_ops.hip_gfx942"),
        )


@pytest.fixture
def fp8_sparse_attention(modules):
    return modules.fp8_sparse_attention


@pytest.fixture
def hip(modules):
    return modules.hip


@pytest.fixture
def hip_gfx942(modules):
    return modules.hip_gfx942


def _cpu_call(dtype=torch.int32):
    query = torch.zeros(200, 16, DIM, dtype=torch.bfloat16)
    planes = (
        torch.zeros(8, DIM, dtype=torch.uint8),
        torch.zeros(8, 16, dtype=torch.uint8),
    )
    lists = [torch.zeros(4, dtype=dtype), torch.zeros(201, dtype=dtype)]
    return (query, planes, *lists, planes, *lists)


@pytest.mark.parametrize(
    "tokens, avg_keys, splits",
    [(6, 640, 20), (8, 640, 20), (16, 640, 10), (32, 640, 5), (64, 640, 2)]
    + [(80, 640, 2), (81, 640, 1), (1024, 640, 1), (8, 100, 3), (8, 40, 1)],
)
def test_hip_split_policy(fp8_sparse_attention, tokens, avg_keys, splits):
    """About 160 (token, split) pairs, no split under 32 keys; one split
    means the call stays on Triton."""
    assert fp8_sparse_attention._hip_num_splits(tokens, avg_keys) == splits


@pytest.fixture
def device(fp8_sparse_attention, monkeypatch):
    """Pin the live device's arch and CU count behind `_is_hip_device`."""

    def pin(gfx, cus):
        monkeypatch.setattr(fp8_sparse_attention, "get_gfx_runtime", lambda: gfx)
        monkeypatch.setattr(fp8_sparse_attention, "_cu_count", lambda: cus)
        fp8_sparse_attention._is_hip_device.cache_clear()

    yield pin
    fp8_sparse_attention._is_hip_device.cache_clear()


@pytest.mark.parametrize(
    "gfx, cus, serves",
    [
        ("gfx942", 80, True),
        ("gfx942", 304, False),
        ("gfx950", 80, False),
        ("gfx950", 256, False),
    ],
)
def test_hip_device_is_the_80_cu_gfx942(fp8_sparse_attention, device, gfx, cus, serves):
    device(gfx, cus)
    assert fp8_sparse_attention._is_hip_device() is serves


@pytest.mark.parametrize(
    "switch, gfx, cus, builds",
    [
        ("1", "gfx942", 80, True),
        ("0", "gfx942", 80, False),
        ("1", "gfx950", 80, False),
        ("1", "gfx942", 304, False),
    ],
)
def test_warm_up_only_on_the_80_cu_gfx942_with_the_switch(
    fp8_sparse_attention, hip, monkeypatch, device, switch, gfx, cus, builds
):
    calls = []
    monkeypatch.setenv("ATOM_DSV41_FP8_KV_HIP", switch)
    device(gfx, cus)
    monkeypatch.setattr(hip, "warm_up", calls.append)
    fp8_sparse_attention.warm_up_hip("cuda:0")
    assert calls == (["cuda:0"] if builds else [])


@pytest.mark.parametrize("gfx, cus", [("gfx950", 80), ("gfx942", 304)])
def test_other_device_keeps_triton_without_building(
    fp8_sparse_attention, hip, monkeypatch, device, gfx, cus
):
    def must_not_build(*args, **kwargs):
        raise AssertionError("asked the 80-CU gfx942 kernel off that device")

    monkeypatch.setenv("ATOM_DSV41_FP8_KV_HIP", "1")
    device(gfx, cus)
    monkeypatch.setattr(hip, "applies", must_not_build)
    assert not fp8_sparse_attention.hip_applies(*_cpu_call())


def test_the_80_cu_gfx942_asks_the_kernel(
    fp8_sparse_attention, hip, monkeypatch, device
):
    monkeypatch.setenv("ATOM_DSV41_FP8_KV_HIP", "1")
    device("gfx942", 80)
    monkeypatch.setattr(hip, "applies", lambda *args: True)
    assert fp8_sparse_attention.hip_applies(*_cpu_call())


def test_switch_off_keeps_triton(fp8_sparse_attention, monkeypatch):
    monkeypatch.setenv("ATOM_DSV41_FP8_KV_HIP", "0")
    assert not fp8_sparse_attention.hip_applies(*_cpu_call())


def test_int64_lists_keep_triton(fp8_sparse_attention, monkeypatch):
    monkeypatch.setenv("ATOM_DSV41_FP8_KV_HIP", "1")
    assert not fp8_sparse_attention.hip_applies(*_cpu_call(torch.int64))


def _planes(rows=8, data_offset=0, scale_offset=0, data_stride=DIM, scale_stride=16):
    """A `(data, scale)` byte plane pair; `*_offset` bytes into an aligned
    buffer, `*_stride` the row stride in bytes."""
    data = torch.zeros(rows * data_stride + 16, dtype=torch.uint8)
    scale = torch.zeros(rows * scale_stride + 16, dtype=torch.uint8)
    return (
        data[data_offset:][: rows * data_stride].view(rows, data_stride)[:, :DIM],
        scale[scale_offset:][: rows * scale_stride].view(rows, scale_stride)[:, :16],
    )


def _query(tokens=8, heads=16, dim=DIM, dtype=torch.bfloat16):
    return torch.zeros(tokens, heads, dim, dtype=dtype)


@pytest.fixture
def ready(hip, monkeypatch):
    """The kernel built, so `applies` decides on the call alone."""
    monkeypatch.setattr(hip, "_ready", lambda device: True)


def _misaligned_query():
    # 4 bf16 elements (8 bytes) into an aligned buffer.
    return torch.zeros(8 * 16 * DIM + 8, dtype=torch.bfloat16)[4:][: 8 * 16 * DIM].view(
        8, 16, DIM
    )


def _strided_query(rows):
    # A query whose token stride (rows=0) or head stride (rows=1) is odd.
    width = 16 * DIM + 1 if rows == 0 else DIM + 1
    if rows == 0:
        return torch.zeros(8, width, dtype=torch.bfloat16)[:, : 16 * DIM].unflatten(
            1, (16, DIM)
        )
    return torch.zeros(8, 16, width, dtype=torch.bfloat16)[..., :DIM]


def test_applies_a_well_formed_call(hip, ready):
    assert hip.applies(_query(), _planes(), _planes())


@pytest.mark.parametrize(
    "query",
    [
        _query(dim=576),
        _query(heads=17),
        _query(dtype=torch.float32),
        _strided_query(0),
        _strided_query(1),
        _misaligned_query(),
    ],
    ids=[
        "dim_576",
        "17_heads",
        "float32",
        "token_stride_odd",
        "head_stride_odd",
        "query_offset_8_bytes",
    ],
)
def test_applies_refuses_a_query_the_kernel_cannot_load(hip, ready, query):
    assert not hip.applies(query, _planes(), _planes())


@pytest.mark.parametrize("source", [0, 1], ids=["csa_pool", "swa_kv"])
@pytest.mark.parametrize(
    "plane",
    [
        {"data_stride": 2 * DIM},
        {"scale_stride": 32},
        {"data_offset": 8},
        {"scale_offset": 8},
    ],
    ids=[
        "data_row_stride",
        "scale_row_stride",
        "data_offset_8_bytes",
        "scale_offset_8_bytes",
    ],
)
def test_applies_refuses_a_plane_the_kernel_cannot_load(hip, ready, source, plane):
    pool, kv = _planes(), _planes()
    bad = _planes(**plane)
    assert not hip.applies(_query(), *((bad, kv) if source == 0 else (pool, bad)))


def test_applies_refuses_planes_of_another_width(hip, ready):
    # Row strides of 512 and 16 bytes, so only the width can refuse them.
    data, scale = _planes()
    narrow_data = torch.zeros(8, DIM, dtype=torch.uint8)[:, :256]
    narrow_scale = torch.zeros(8, 16, dtype=torch.uint8)[:, :8]
    assert not hip.applies(_query(), (narrow_data, scale), (data, scale))
    assert not hip.applies(_query(), (data, scale), (data, narrow_scale))


class _Launches:
    """The kernels `sparse_attn_v41_paged_2src_fp8kv` launches, by name."""

    def __init__(self):
        self.names = []

    def kernel(self, name):
        return _Launch(self.names, name)


class _Launch:
    def __init__(self, names, name):
        self.names, self.name = names, name

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.names.append(self.name)


@pytest.fixture
def route(fp8_sparse_attention, hip, monkeypatch, device, ready):
    """`route(tokens, **kwargs)`: "hip" or "triton", whichever kernel
    `sparse_attn_v41_paged_2src_fp8kv` launches for a split-KV call on the
    80-CU gfx942, the kernels themselves replaced by recorders."""
    fsa = fp8_sparse_attention
    launches = _Launches()
    monkeypatch.setenv("ATOM_DSV41_FP8_KV_HIP", "1")
    device("gfx942", 80)
    monkeypatch.setattr(
        hip, "split_partials", lambda *args: launches.names.append("hip")
    )
    monkeypatch.setattr(fsa, "_mxfp8_2src_kernel", launches.kernel("triton"))
    monkeypatch.setattr(
        fsa, "_sparse_attn_v4_split_combine_kernel", launches.kernel("combine")
    )
    monkeypatch.setattr(fsa, "_csa_num_splits", lambda *args: 2)
    monkeypatch.setattr(fsa.triton, "cdiv", lambda a, b: -(-a // b))

    def run(tokens=8, lists=None, **kwargs):
        # 640 keys a token: room for the HIP kernel's 20 splits.
        if lists is None:
            lists = (
                torch.zeros(tokens * 600, dtype=torch.int32),
                torch.zeros(tokens + 1, dtype=torch.int32),
                torch.zeros(tokens * 40, dtype=torch.int32),
                torch.zeros(tokens + 1, dtype=torch.int32),
            )
        prefix, prefix_ptr, extend, extend_ptr = lists
        launches.names.clear()
        fsa.sparse_attn_v41_paged_2src_fp8kv(
            _query(tokens),
            _planes(),
            prefix,
            prefix_ptr,
            _planes(),
            extend,
            extend_ptr,
            torch.zeros(16),
            0.1,
            **kwargs,
        )
        return "hip" if "hip" in launches.names else "triton"

    return run


def test_split_call_takes_the_hip_kernel(route):
    assert route() == "hip"


def test_fewer_than_six_tokens_keep_triton(route):
    assert route(tokens=6) == "hip"
    assert route(tokens=5) == "triton"


def test_a_non_contiguous_csr_list_keeps_triton(route):
    tokens = 8
    wide = torch.zeros(tokens * 1200, dtype=torch.int32)
    lists = (
        wide[::2],
        torch.zeros(tokens + 1, dtype=torch.int32),
        torch.zeros(tokens * 40, dtype=torch.int32),
        torch.zeros(tokens + 1, dtype=torch.int32),
    )
    assert not lists[0].is_contiguous()
    assert route(lists=lists) == "triton"


@pytest.mark.parametrize(
    "override",
    [
        {"block_k": 16},
        {"split_block_k": 16},
        {"num_warps": 4},
        {"num_splits": 1},
    ],
    ids=["block_k", "split_block_k", "num_warps", "one_split"],
)
def test_a_tuning_override_keeps_triton(route, override):
    assert route(**override) == "triton"


@pytest.fixture
def fresh_kernel(hip):
    hip._kernel.cache_clear()
    yield
    hip._kernel.cache_clear()


def test_failed_build_warns_and_keeps_triton(
    hip, hip_gfx942, monkeypatch, caplog, fresh_kernel
):
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, ["hipcc"])

    monkeypatch.setattr(hip_gfx942, "load", fail)
    with caplog.at_level(logging.WARNING):
        assert hip._kernel() is None
    assert "keeping Triton" in caplog.text


def test_failed_build_logs_hipcc_stderr(
    hip, hip_gfx942, monkeypatch, caplog, fresh_kernel
):
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, ["hipcc"], stderr=b"error: bad flag")

    monkeypatch.setattr(hip_gfx942, "load", fail)
    with caplog.at_level(logging.WARNING):
        assert hip._kernel() is None
    assert "error: bad flag" in caplog.text


def test_capture_never_builds(hip, hip_gfx942, monkeypatch, fresh_kernel):
    def built_in_capture(*args, **kwargs):
        raise AssertionError("hipcc ran inside a graph capture")

    monkeypatch.setattr(hip_gfx942, "load", built_in_capture)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not hip._ready("cuda:0")


def test_warm_up_skips_a_cpu_device(hip, hip_gfx942, monkeypatch, fresh_kernel):
    def must_not_build(*args, **kwargs):
        raise AssertionError("built for a CPU device")

    monkeypatch.setattr(hip_gfx942, "load", must_not_build)
    hip.warm_up("cpu")


def test_hip_binds_the_runtime_the_engram_lookup_found(hip_gfx942, monkeypatch):
    names = ("hipModuleLoad", "hipModuleGetFunction", "hipModuleLaunchKernel")
    lib = SimpleNamespace(
        hipGetErrorString=SimpleNamespace(),
        **{n: SimpleNamespace() for n in names},
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(hip_gfx942, "_hip_runtime", lambda: lib)
    assert hip_gfx942.Hip().lib is lib
    assert all(getattr(lib, n).argtypes for n in names)


def test_hip_without_a_runtime_raises(hip_gfx942, monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(hip_gfx942, "_hip_runtime", lambda: None)
    with pytest.raises(RuntimeError, match="no HIP runtime"):
        hip_gfx942.Hip()


@pytest.fixture
def home(hip_gfx942, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


class FakeHipcc:
    """`subprocess.run` for hipcc: `--version` answers `version`; a compile is
    recorded and writes its output file, or fails with `stderr` if it is set."""

    def __init__(self, version="HIP version 7.0"):
        self.version = version
        self.versions = 0
        self.builds = []
        self.stderr = None

    def __call__(self, cmd, **kwargs):
        if cmd[1:] == ["--version"]:
            self.versions += 1
            return SimpleNamespace(stdout=self.version.encode(), stderr=b"")
        self.builds.append(cmd)
        if self.stderr is not None:
            raise subprocess.CalledProcessError(1, cmd, stderr=self.stderr)
        with open(cmd[cmd.index("-o") + 1], "wb") as f:
            f.write(b"co")


@pytest.fixture
def hipcc(hip_gfx942, monkeypatch, home):
    hip_gfx942._hipcc_identity.cache_clear()
    fake = FakeHipcc()
    monkeypatch.setattr(hip_gfx942.subprocess, "run", fake)
    yield fake
    hip_gfx942._hipcc_identity.cache_clear()


@pytest.fixture
def src(tmp_path):
    path = tmp_path / "k.hip"
    path.write_text("// v1")
    return path


def test_code_object_built_once_per_source_and_flags(hip_gfx942, hipcc, src, home):
    first = hip_gfx942._code_object(str(src), ())
    assert first.startswith(str(home / ".cache" / "atom" / "hip"))
    assert hip_gfx942._code_object(str(src), ()) == first
    assert len(hipcc.builds) == 1
    assert hip_gfx942._code_object(str(src), ("-DX",)) != first
    src.write_text("// v2")
    assert hip_gfx942._code_object(str(src), ()) != first
    assert len(hipcc.builds) == 3


def test_code_object_is_built_with_the_fixed_arguments_and_flags(
    hip_gfx942, hipcc, src
):
    hip_gfx942._code_object(str(src), ("-DX",))
    (cmd,) = hipcc.builds
    assert cmd[0] == hip_gfx942.hipcc_path()
    assert cmd[1:5] == ["--genco", "--offload-arch=gfx942", "-O3", "-DX"]
    assert cmd[-1] == str(src)


def test_code_object_changes_with_a_fixed_argument(hip_gfx942, hipcc, src, monkeypatch):
    first = hip_gfx942._code_object(str(src), ())
    monkeypatch.setattr(
        hip_gfx942, "_FIXED_ARGS", ("--genco", "--offload-arch=gfx90a", "-O3")
    )
    assert hip_gfx942._code_object(str(src), ()) != first
    assert len(hipcc.builds) == 2


def test_code_object_changes_with_the_hipcc_version(hip_gfx942, hipcc, src):
    first = hip_gfx942._code_object(str(src), ())
    hip_gfx942._hipcc_identity.cache_clear()
    hipcc.version = "HIP version 7.1"
    assert hip_gfx942._code_object(str(src), ()) != first
    assert len(hipcc.builds) == 2


def test_code_object_changes_with_the_hipcc_path(
    hip_gfx942, hipcc, src, monkeypatch, tmp_path
):
    first = hip_gfx942._code_object(str(src), ())
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "rocm-other"))
    assert hip_gfx942._code_object(str(src), ()) != first
    assert len(hipcc.builds) == 2


def test_hipcc_version_is_asked_once_a_process(hip_gfx942, hipcc, src):
    hip_gfx942._code_object(str(src), ())
    hip_gfx942._code_object(str(src), ("-DX",))
    hip_gfx942._code_object(str(src), ())
    assert hipcc.versions == 1


def test_failed_build_leaves_no_temp_file(hip_gfx942, hipcc, src):
    hipcc.stderr = b"boom"
    with pytest.raises(subprocess.CalledProcessError):
        hip_gfx942._code_object(str(src), ())
    assert len(hipcc.builds) == 1
    assert os.listdir(hip_gfx942._cache_dir()) == []


def test_cache_dir_is_private(hip_gfx942, home):
    path = hip_gfx942._cache_dir()
    assert path == str(home / ".cache" / "atom" / "hip")
    assert os.stat(path).st_mode & 0o077 == 0


def test_cache_dir_writable_by_others_is_refused(hip_gfx942, home):
    os.chmod(hip_gfx942._cache_dir(), 0o777)
    with pytest.raises(PermissionError, match="writable by group or others"):
        hip_gfx942._cache_dir()


def test_cache_dir_of_another_user_is_refused(hip_gfx942, home, monkeypatch):
    hip_gfx942._cache_dir()
    uid = os.geteuid()
    monkeypatch.setattr(hip_gfx942.os, "geteuid", lambda: uid + 1)
    with pytest.raises(PermissionError, match="not a directory owned"):
        hip_gfx942._cache_dir()
