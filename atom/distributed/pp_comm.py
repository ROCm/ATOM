# SPDX-License-Identifier: MIT
# Pipeline-parallel communication and distributed-init helpers.

import logging
import pickle
from dataclasses import dataclass

import torch
from aiter.dist.parallel_state import (
    _split_tensor_dict,
    ensure_model_parallel_initialized,
    get_pp_group,
    get_tp_group,
    init_distributed_environment,
)
from aiter.ops.communication import set_custom_all_reduce

from atom.models.utils import IntermediateTensors
from atom.utils import envs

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


def _gather_without_custom_comm() -> None:
    """[Diag] With the custom all-reduce disabled the groups have no ca_comm,
    but callers still pass ``use_custom=True`` (lm_head's gather,
    dspark_markov_argmax) and AITER's all_gather then asserts on the missing
    ca_comm. Route those gathers to RCCL like every other collective."""
    try:
        from aiter.dist.parallel_state import GroupCoordinator
    except ImportError:  # CPU tests import pp_comm against aiter stand-ins
        return

    if getattr(GroupCoordinator.all_gather, "_diag_no_custom", False):
        return
    orig = GroupCoordinator.all_gather

    def all_gather(self, input_, use_custom=False, dim=-1):
        dc = self.device_communicator
        if use_custom and (dc is None or getattr(dc, "ca_comm", None) is None):
            use_custom = False
        return orig(self, input_, use_custom, dim)

    all_gather._diag_no_custom = True
    GroupCoordinator.all_gather = all_gather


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
    if disable_custom_all_reduce:
        _gather_without_custom_comm()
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


def recv_intermediate_tensors() -> IntermediateTensors:
    """Receive hidden_states/residual from the previous PP stage."""
    pp = get_pp_group()
    src = (pp.rank_in_group - 1) % pp.world_size
    tensors = pp.recv_tensor_dict(src=src, all_gather_group=pp_send_allgather_group())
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
    again: they are sent as they are. The rest are cloned, since the model
    may overwrite them (a graph's output buffer, say) before the send lands.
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

    for tensor in tensor_list:
        if tensor.numel() == 0:
            continue
        is_owned = id(tensor) in owned_ids
        if ag_group is not None and tensor.numel() % ag_size == 0:
            tensor = tensor.reshape(ag_size, -1)[ag_rank]
        buf = tensor if is_owned else tensor.clone()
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
