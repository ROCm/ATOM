# SPDX-License-Identifier: MIT
"""CPU contracts for Dense single-upload staging metadata."""

from __future__ import annotations

import importlib.util
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from atom.kv_transfer.offload.dense.kv_byte_codec import DenseKVByteCodec


class _CudaTensor(torch.Tensor):
    """CPU storage reporting CUDA properties for wrapper-only validation."""

    @property
    def device(self):
        return torch.device("cuda:0")

    @property
    def is_cuda(self):
        return True

    def to(self, *args, **kwargs):
        return self


def _tensor(values, *, dtype=torch.int64):
    return torch.tensor(values, dtype=dtype).as_subclass(_CudaTensor)


def _cuda_cat(tensors, *args, **kwargs):
    """Concatenate on the CPU but report CUDA, as the staged metadata does."""
    return torch.cat(tensors, *args, **kwargs).as_subclass(_CudaTensor)


@pytest.fixture
def staging(monkeypatch):
    fake_triton = ModuleType("triton")
    fake_language = ModuleType("triton.language")
    fake_triton.__path__ = []
    fake_triton.language = fake_language
    fake_triton.jit = lambda function: function
    fake_triton.cdiv = lambda value, divisor: (value + divisor - 1) // divisor
    source = (
        Path(__file__).parents[1]
        / "atom/kv_transfer/offload/dense/triton_kv_staging.py"
    )
    name = "_dense_bulk_ids_cpu_contract"
    spec = importlib.util.spec_from_file_location(name, source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    with monkeypatch.context() as imports:
        imports.setitem(sys.modules, "triton", fake_triton)
        imports.setitem(sys.modules, "triton.language", fake_language)
        spec.loader.exec_module(module)

    uploads = []
    launches = []

    def upload(values, *, dtype):
        uploads.append(tuple(values))
        return _tensor(values, dtype=dtype)

    class Kernel:
        def __init__(self, direction):
            self.direction = direction

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append((self.direction, grid, args, kwargs))

            return launch

    # Only ``tensor`` is instrumented: it is the metadata upload under test.
    # The tile table is built with ordinary CPU tensor ops, which are real here
    # so the table's contents can be asserted rather than mocked.
    module.torch = SimpleNamespace(
        Tensor=torch.Tensor,
        arange=torch.arange,
        as_tensor=torch.as_tensor,
        cat=_cuda_cat,
        cumsum=torch.cumsum,
        device=torch.device,
        empty=torch.empty,
        int32=torch.int32,
        int64=torch.int64,
        repeat_interleave=torch.repeat_interleave,
        uint8=torch.uint8,
        tensor=upload,
    )
    module._pack_chunk_major_kernel = Kernel("pack")
    module._unpack_chunk_major_kernel = Kernel("unpack")
    return SimpleNamespace(module=module, uploads=uploads, launches=launches)


def test_dense_metadata_is_uploaded_once_and_sliced_per_pipeline_group(staging):
    module = staging.module
    segments = [
        _tensor(range(32), dtype=torch.uint8),
        _tensor(range(48), dtype=torch.uint8),
    ]
    prepared = module.prepare_chunk_major_groups(
        segments,
        [2, 3],
        [((2, 1), (2, 0, 1)), ((1,), (1,))],
        torch.device("cuda:0"),
    )

    assert prepared.group_count == 2
    assert prepared.upload_count == 1
    assert staging.uploads == [
        (
            segments[0].data_ptr(),
            segments[1].data_ptr(),
            2,
            3,
            0,
            2,
            2,
            1,
            0,
            2,
            0,
            10,
            2,
            0,
            1,
            1,
            0,
            0,
            1,
        )
    ]

    device_buf = _tensor(range(15), dtype=torch.uint8)
    module.fused_pack_chunk_major_prepared(prepared, 0, device_buf)
    module.fused_unpack_chunk_major_prepared(prepared, 1, device_buf)

    # One program per tile with bytes to move, not a rectangle sized by the
    # widest segment. Group 0 stages 2 blocks of segment 0 and 1 of segment 1,
    # so 4 jobs; group 1 stages 1 block of each, so 2. Every job here is under
    # one 1024-byte tile.
    assert [call[:2] for call in staging.launches] == [
        ("pack", (4,)),
        ("unpack", (2,)),
    ]
    pack_args = staging.launches[0][2]
    unpack_args = staging.launches[1][2]
    assert pack_args[4].tolist() == [2, 1]
    assert pack_args[5].tolist() == [0, 2]
    assert pack_args[6].tolist() == [0, 10]
    assert pack_args[7].tolist() == [2, 0, 1]
    assert unpack_args[4].tolist() == [1]
    assert unpack_args[7].tolist() == [1]
    assert pack_args[8].tolist() == [0, 1, 2, 3]
    assert pack_args[9].tolist() == [0, 0, 0, 0]
    assert unpack_args[8].tolist() == [0, 1]
    assert unpack_args[9].tolist() == [0, 0]
    for _direction, _grid, args, kwargs in staging.launches:
        for metadata_view in args[1:8]:
            assert (
                metadata_view.untyped_storage().data_ptr()
                == prepared.metadata.untyped_storage().data_ptr()
            )
        # The tile table is the transfer's second and last upload; each group's
        # job and pos are views into it, not tensors of their own.
        for tile_view in args[8:10]:
            assert (
                tile_view.untyped_storage().data_ptr()
                == prepared.tile_table.untyped_storage().data_ptr()
            )
        assert kwargs == {
            "NUM_SEGMENTS": 2,
            "BLOCK_BYTES": 1024,
            "num_warps": 2,
        }


def test_a_chunks_padding_reaches_the_kernels_and_the_size_check(staging):
    """Two chunks of 5 bytes, 3 apart: the second starts at 8, so the buffer needs 13
    bytes and none behind the last chunk. Without padding the kernels get 0."""
    module = staging.module
    segments = [_tensor(range(n), dtype=torch.uint8) for n in (8, 12)]
    prepared = module.prepare_chunk_major_groups(
        segments, [2, 3], [((1, 1), (0, 1))], torch.device("cuda:0")
    )
    run = _tensor(range(13), dtype=torch.uint8)
    module.fused_pack_chunk_major_prepared(prepared, 0, run, chunk_pad=3)
    module.fused_unpack_chunk_major_prepared(prepared, 0, run, chunk_pad=3)
    module.fused_pack_chunk_major_prepared(prepared, 0, run)
    assert [args[10] for _, _, args, _ in staging.launches] == [3, 3, 0]
    for pad in (4, -1):
        with pytest.raises(ValueError):
            module.fused_pack_chunk_major_prepared(prepared, 0, run, chunk_pad=pad)


def test_a_slot_run_of_unequal_chunks_is_refused_before_any_copy(staging, monkeypatch):
    """The stride gives every chunk one size: a shorter last chunk must not reach
    the kernels, by the fill or by the restore."""
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    k_cache = _tensor(range(8), dtype=torch.uint8).view(4, 2)  # 4 blocks of 2 bytes
    layer = SimpleNamespace(k_cache=k_cache, extra_planes=())
    codec = DenseKVByteCodec({"l0": layer}, num_blocks=4)
    codec._fused_kv_staging = staging.module
    stream = SimpleNamespace(device=codec.device)
    owner = codec.prepare_block_id_groups(
        [[[0, 1], [2]]], device=codec.device, stream=stream
    )
    for copy in (
        codec.gpu_to_chunk_major_strided_buffer_prepared,
        codec.chunk_major_strided_buffer_to_gpu_prepared,
    ):
        with pytest.raises(ValueError, match="strided chunk geometry"):
            copy(
                _tensor(range(8), dtype=torch.uint8),
                owner,
                0,
                stream=stream,
                items_per_chunk=2,
                chunk_stride_bytes=4,
            )
    with pytest.raises(ValueError, match="out of range"):  # no such group
        codec.gpu_to_chunk_major_strided_buffer_prepared(
            _tensor(range(8), dtype=torch.uint8),
            owner,
            1,
            stream=stream,
            items_per_chunk=2,
            chunk_stride_bytes=4,
        )
    assert not staging.launches


@pytest.mark.parametrize(
    ("counts", "block_ids"),
    [((2,), (0,)), ((-1,), ()), ((1,), (0, 1))],
)
def test_dense_metadata_rejects_invalid_group_shapes_before_upload(
    staging, counts, block_ids
):
    with pytest.raises(ValueError):
        staging.module.prepare_chunk_major_groups(
            [_tensor(range(16), dtype=torch.uint8)],
            [4],
            [(counts, block_ids)],
            torch.device("cuda:0"),
        )
    assert not staging.uploads
