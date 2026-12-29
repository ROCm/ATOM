# SPDX-License-Identifier: MIT
# Pipeline-parallel communication and distributed-init helpers.

import logging
import pickle
from dataclasses import dataclass

import torch
from aiter.dist.parallel_state import (
    TensorMetadata,
    _split_tensor_dict,
    ensure_model_parallel_initialized,
    get_pp_group,
    get_tp_group,
    init_distributed_environment,
)
from aiter.ops.communication import set_custom_all_reduce

from atom.config import get_current_atom_config
from atom.models.utils import IntermediateTensors
from atom.utils import envs
from atom.model_ops import ext_kernels

# names an extension's aiter modules provide (ext_kernels.take_aiter)
ext_kernels.take_aiter(
    globals(),
    "dist.parallel_state",
    "ensure_model_parallel_initialized",
    "get_tp_group",
)

logger = logging.getLogger("atom")

# Keys carried between pipeline stages. `sparse_kv_indices` is optional: present
# only when a PP boundary splits a DSA IndexShare group (see model_runner).
# `block_residual` is Kimi-K3's written AttnRes prefix [T, closed_blocks, H].
# `PP_AUX_KEY` relays a drafter's target aux hidden states (`PPAuxRelay`,
# set/popped by model_runner). Keys missing here are silently dropped by the send.
PP_AUX_KEY = "pp_aux"

_PP_PROXY_KEYS = (
    "hidden_states",
    "residual",
    "block_residual",
    "sparse_kv_indices",
    PP_AUX_KEY,
)


def pp_send_allgather_group():
    """TP group for PP send-allgather, or None if disabled/tp=1."""
    if not envs.ATOM_PP_SEND_ALLGATHER:
        return None
    tp = get_tp_group()
    if tp.world_size <= 1:
        return None
    return tp


@dataclass
class P2PWork:
    """Handle for an in-flight isend; prevents payload GC until completion."""

    work: torch.distributed.Work | None
    payload: torch.Tensor | None


def init_pp_aware_dist_env(
    tensor_model_parallel_size: int,
    pipeline_model_parallel_size: int,
    global_rank: int,
    world_size: int,
    distributed_init_method: str,
    backend: str = "nccl",
    local_rank: int = -1,
    data_parallel_size: int = 1,
    prefill_context_model_parallel_size: int = 1,
    decode_context_parallel_size: int = 1,
    disable_custom_all_reduce: bool = False,
    device_communicators: bool = True,
) -> None:
    """PP-aware distributed init (aiter's init_dist_env pins pp=1)."""
    set_custom_all_reduce(not disable_custom_all_reduce)
    init_distributed_environment(
        world_size=world_size,
        rank=global_rank,
        distributed_init_method=distributed_init_method,
        backend=backend,
        local_rank=local_rank,
        data_parallel_size=1,
    )
    ensure_model_parallel_initialized(
        tensor_model_parallel_size,
        pipeline_model_parallel_size,
        decode_context_model_parallel_size=decode_context_parallel_size,
        data_parallel_size=data_parallel_size,
        prefill_context_model_parallel_size=prefill_context_model_parallel_size,
        device_communicators=device_communicators,
    )

    # No per-rank signal/input-buffer registration here (this used to copy
    # aiter init_dist_env's signal/buffer block). All of it was vestigial --
    # ca_comm.signal / ca_comm.buffer are never read, and the registration
    # entry is keyed by the signal tensor's own address, which no allreduce
    # ever uses as input -- and it made raw IPC input pools unusable
    # (ROCm/aiter#4921): under PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
    # the torch.zeros signal is VMM-backed so hipIpcGetMemHandle rejects it,
    # and the raw_cached input pool has no backing tensor so the
    # `_pool["input"].tensor` mirror raised. CustomAllreduce.__init__ builds
    # its own pools and copy-in path; nothing further is needed.

    logger.debug(
        "init_pp_aware_dist_env: global_rank=%d tp=%d pp=%d pcp=%d dp=%d world=%d",
        global_rank,
        tensor_model_parallel_size,
        pipeline_model_parallel_size,
        prefill_context_model_parallel_size,
        data_parallel_size,
        world_size,
    )


def send_intermediate_tensors(it: IntermediateTensors) -> None:
    """Blocking send of hidden_states/residual to the next PP stage."""
    pp = get_pp_group()
    tensors = {k: it.tensors[k] for k in _PP_PROXY_KEYS if k in it.tensors}
    dst = (pp.rank_in_group + 1) % pp.world_size
    pp.send_tensor_dict(tensors, dst=dst, all_gather_group=pp_send_allgather_group())


# Resident PP payload buffers, one per (direction, key, row shape, dtype,
# device), each max_num_batched_tokens rows deep.
_RESIDENT: dict[tuple, torch.Tensor] = {}


def _row_bound() -> int:
    return get_current_atom_config().max_num_batched_tokens


def resident_rows(
    tag: tuple, shape: torch.Size, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """A ``shape`` view of the resident buffer for ``tag``.

    A payload's rows follow the step's chunk, so a fresh tensor per step asks
    the caching allocator for a new size every step, and the ones that live
    across the forward (the received inputs, the send in flight through the
    next step) pin the blocks around them. Its free cache then fragments and
    the reserve grows by GiBs over a run (M3.1 PP4 stage 2: 72 -> 96 GiB in
    5 min at C16). The first use -- the warmup forward -- allocates the row
    bound instead, so the KV budget covers it, and every later step reuses it.
    """
    rows, rest = shape[0], tuple(shape[1:])
    key = (tag, rest, dtype, device)
    buf = _RESIDENT.get(key)
    if buf is None or buf.shape[0] < rows:
        buf = torch.empty((max(rows, _row_bound()), *rest), dtype=dtype, device=device)
        _RESIDENT[key] = buf
    return buf[:rows]


def recv_intermediate_tensors(fresh: tuple[str, ...] = ()) -> IntermediateTensors:
    """Receive hidden_states/residual from the previous PP stage.

    Each tensor lands in this stage's resident buffer for its key, which the
    next step's receive overwrites: a caller that keeps one past the step
    names its key in ``fresh`` to get a tensor of its own.
    """
    pp = get_pp_group()
    src = (pp.rank_in_group - 1) % pp.world_size
    ag_group = pp_send_allgather_group()
    if ag_group is not None:
        tensors = pp.recv_tensor_dict(src=src, all_gather_group=ag_group)
        return IntermediateTensors(tensors)
    tensors = {}
    for key, value in pp.recv_object(src=src):
        if not isinstance(value, TensorMetadata):
            tensors[key] = value
            continue
        cpu = value.device == "cpu"
        device = (
            torch.device("cpu")
            if cpu
            else torch.device(value.device, torch.cuda.current_device())
        )
        if key in fresh or len(value.size) == 0:
            tensor = torch.empty(value.size, dtype=value.dtype, device=device)
        else:
            tensor = resident_rows(("recv", key), value.size, value.dtype, device)
        if tensor.numel():
            group = pp.cpu_group if cpu else pp.device_group
            torch.distributed.recv(tensor, src=pp.ranks[src], group=group)
        tensors[key] = tensor
    return IntermediateTensors(tensors)


def _async_send_object(
    obj: object, dst_global: int, cpu_group: torch.distributed.ProcessGroup
) -> list[P2PWork]:
    """Async version of aiter GroupCoordinator.send_object."""
    raw = pickle.dumps(obj)
    object_tensor = torch.frombuffer(raw, dtype=torch.uint8).clone()
    size_tensor = torch.tensor([object_tensor.numel()], dtype=torch.long, device="cpu")
    works: list[P2PWork] = []
    w = torch.distributed.isend(size_tensor, dst=dst_global, group=cpu_group)
    works.append(P2PWork(w, size_tensor))
    w = torch.distributed.isend(object_tensor, dst=dst_global, group=cpu_group)
    works.append(P2PWork(w, object_tensor))
    return works


def async_send_intermediate_tensors(
    it: IntermediateTensors, owned: tuple[str, ...] = ()
) -> list[P2PWork]:
    """Non-blocking send of hidden_states/residual to the next PP stage.

    ``owned`` keys name tensors the caller hands over and never touches
    again: they are sent as they are. The rest are copied, since the model
    may overwrite them (a graph's output buffer, say) before the send lands:
    into this stage's resident send buffer for the key (see `resident_rows`),
    which is free again once the previous send is committed -- the caller
    commits it before this call.
    """
    pp = get_pp_group()
    dst_local = (pp.rank_in_group + 1) % pp.world_size
    dst_global = pp.ranks[dst_local]

    tensors = {k: it.tensors[k] for k in _PP_PROXY_KEYS if k in it.tensors}
    metadata_list, tensor_list = _split_tensor_dict(tensors)
    owned_ids = {id(tensors[k]) for k in owned if k in tensors}

    works = _async_send_object(metadata_list, dst_global, pp.cpu_group)

    ag_group = pp_send_allgather_group()
    ag_size = 1 if ag_group is None else ag_group.world_size
    ag_rank = 0 if ag_group is None else ag_group.rank_in_group

    keys = [k for k, v in tensors.items() if isinstance(v, torch.Tensor)]
    for key, tensor in zip(keys, tensor_list):
        if tensor.numel() == 0:
            continue
        is_owned = id(tensor) in owned_ids
        if ag_group is not None and tensor.numel() % ag_size == 0:
            tensor = tensor.reshape(ag_size, -1)[ag_rank]
        if is_owned:
            buf = tensor
        elif ag_group is None and tensor.dim() > 0:
            buf = resident_rows(
                ("send", key), tensor.shape, tensor.dtype, tensor.device
            )
            buf.copy_(tensor)
        else:
            buf = tensor.clone()
        if buf.device.type == "cpu":
            w = torch.distributed.isend(buf, dst=dst_global, group=pp.cpu_group)
        else:
            w = torch.distributed.isend(buf, dst=dst_global, group=pp.device_group)
        works.append(P2PWork(w, buf))

    return works


def commit_pp_send_work(works: list[P2PWork]) -> None:
    """Block until all in-flight isend operations complete, then clear."""
    for p2p in works:
        if p2p.work is not None:
            p2p.work.wait()
    works.clear()
