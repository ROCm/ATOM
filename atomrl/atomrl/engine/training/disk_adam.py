# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Adam whose optimizer state lives off the GPU: per-rank files on node-local NVMe, or host
memory, streamed through the parameters' device a bucket at a time.

For parameters that data parallelism cannot shard small. DeepSeek-V4.1's routed experts at
EP8 x PP2 have an expert-data-parallel size of 1, so each rank holds 34B of them, and their
fp32 master copy and BF16 moments are 272 GB against 288 GB of HBM. Megatron's distributed
optimizer puts that state on the GPU; its CPU offload (``HybridDeviceOptimizer``) puts it in
host memory at 12 bytes a parameter, 3.7 TB a node. Miles streams the same state to NVMe
(``docs/advanced/disk-offload.md``), and so does this.

A step reads each bucket's master and moments, applies AdamW to it on the parameters' device
with the gradients the DDP buffer holds (TE ``FusedAdam``'s ``adam_w_mode`` arithmetic, in
fp32), writes the parameters back in their own dtype and the state back to its store. Reads
run ahead of the update and writes behind it on a thread pool, so a step costs about the
store's read and write time; the device holds one bucket of state at a time.

The first step has no state to read: the master is the parameter in fp32 and the moments are
zero, as Megatron initialises them.
"""

from __future__ import annotations

import concurrent.futures as cf
import functools
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass

import torch

# Elements. Every parameter starts on a multiple of it in the flat state, so each bucket's byte
# offset and size stay O_DIRECT-aligned (4 KiB) for 2-byte states.
ALIGN = 4096
KINDS = ("master", "exp_avg", "exp_avg_sq")


@dataclass(frozen=True)
class Segment:
    index: int  # into the parameter list
    offset: int  # first element in its bucket
    numel: int


@dataclass(frozen=True)
class Bucket:
    start: int  # first element in the flat state
    numel: int  # padded to ALIGN
    segments: tuple[Segment, ...]


def _padded(n: int) -> int:
    return -(-n // ALIGN) * ALIGN


def plan_buckets(numels: Sequence[int], bucket_numel: int) -> list[Bucket]:
    """Lay the parameters end to end, each padded to `ALIGN` elements, and cut the run into
    buckets of whole parameters of at most `bucket_numel` elements (a larger parameter makes a
    bucket of its own)."""
    buckets: list[Bucket] = []
    segments: list[Segment] = []
    start = size = 0
    for i, n in enumerate(numels):
        width = _padded(n)
        if segments and size + width > bucket_numel:
            buckets.append(Bucket(start, size, tuple(segments)))
            start, size, segments = start + size, 0, []
        segments.append(Segment(i, size, n))
        size += width
    if segments:
        buckets.append(Bucket(start, size, tuple(segments)))
    return buckets


class HostStore:
    """A state held in host memory, one tensor a bucket, allocated on first use (pinned when
    the parameters are on a GPU, so that the copies to and from it are DMA)."""

    def __init__(self, dtype: torch.dtype, pin: bool):
        self.dtype, self.pin = dtype, pin
        self._data: dict[int, torch.Tensor] = {}

    def staging(
        self, bucket: Bucket, slot: dict[str, torch.Tensor], kind: str
    ) -> torch.Tensor:
        t = self._data.get(bucket.start)
        if t is None:
            t = self._data[bucket.start] = torch.empty(
                bucket.numel, dtype=self.dtype, pin_memory=self.pin
            )
        return t

    def load(self, bucket: Bucket, buf: torch.Tensor, pool) -> list[cf.Future]:
        return []

    def store(self, bucket: Bucket, buf: torch.Tensor, pool) -> list[cf.Future]:
        return []

    def close(self) -> None:
        self._data.clear()


def _whole(fn, fd: int, view: memoryview, offset: int) -> int:
    done = 0
    while done < len(view):
        n = fn(fd, [view[done:]], offset + done)
        if n <= 0:
            raise OSError(f"{fn.__name__} moved {n} bytes at offset {offset + done}")
        done += n
    return done


class FileStore:
    """A state in one file, staged through pinned buffers. ``direct`` opens it O_DIRECT, so
    the step's traffic does not settle in the page cache (whose lazy reclaim races every pinned
    allocation of a colocated run); without it, what host memory can hold comes back from cache.
    """

    def __init__(
        self,
        path: str,
        total_numel: int,
        dtype: torch.dtype,
        *,
        direct: bool,
        chunk_bytes: int,
    ):
        if chunk_bytes % 4096:
            raise ValueError("chunk_bytes must be a multiple of 4096")
        self.path, self.dtype, self.direct = path, dtype, direct
        self.esize = torch.empty((), dtype=dtype).element_size()
        self.chunk = chunk_bytes
        self.fd = os.open(
            path, os.O_RDWR | os.O_CREAT | (os.O_DIRECT if direct else 0), 0o600
        )
        size = total_numel * self.esize
        try:
            os.posix_fallocate(self.fd, 0, size)
        except OSError:
            os.ftruncate(self.fd, size)

    def staging(
        self, bucket: Bucket, slot: dict[str, torch.Tensor], kind: str
    ) -> torch.Tensor:
        return slot[kind][: bucket.numel]

    def _io(self, fn, bucket: Bucket, buf: torch.Tensor, pool) -> list[cf.Future]:
        if self.direct and buf.data_ptr() % 4096:
            raise ValueError(
                "O_DIRECT needs page-aligned staging (pinned memory is; a CPU tensor need not be)"
            )
        view = memoryview(buf.view(torch.uint8).numpy())
        base, size = bucket.start * self.esize, bucket.numel * self.esize
        return [
            pool.submit(
                _whole, fn, self.fd, view[a : min(a + self.chunk, size)], base + a
            )
            for a in range(0, size, self.chunk)
        ]

    def load(self, bucket: Bucket, buf: torch.Tensor, pool) -> list[cf.Future]:
        return self._io(os.preadv, bucket, buf, pool)

    def store(self, bucket: Bucket, buf: torch.Tensor, pool) -> list[cf.Future]:
        return self._io(os.pwritev, bucket, buf, pool)

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1
            os.unlink(self.path)


def adamw_(p, m, v, g, *, lr, weight_decay, beta1, beta2, eps, step) -> None:
    """One AdamW update of fp32 `p` in place, as TE ``FusedAdam`` with ``adam_w_mode`` computes
    it; moments of a narrower dtype are widened to fp32 for it and rounded back."""
    m32 = m if m.dtype == torch.float32 else m.float()
    v32 = v if v.dtype == torch.float32 else v.float()
    m32.mul_(beta1).add_(g, alpha=1 - beta1)
    v32.mul_(beta2).addcmul_(g, g, value=1 - beta2)
    denom = (v32 / (1 - beta2**step)).sqrt_().add_(eps)
    update = (m32 / (1 - beta1**step)).div_(denom)
    if weight_decay:
        update.add_(p, alpha=weight_decay)
    p.add_(update, alpha=-lr)
    if m32 is not m:
        m.copy_(m32)
        v.copy_(v32)


def _grad(p: torch.Tensor) -> torch.Tensor:
    g = getattr(p, "main_grad", None)
    g = p.grad if g is None else g
    if g is None:
        raise RuntimeError("a streamed parameter has neither a main_grad nor a grad")
    return g.reshape(-1).float()


class StreamedAdam:
    """The optimizer state of `params` and its streamed update (see the module docstring).

    ``master`` / ``moments`` place the fp32 master and the two moments: ``"disk"`` (one file
    each under ``directory``, named by ``tag``) or ``"host"``. ``depth`` buckets of pinned
    staging are in flight at once: the one updating, those reading ahead, those writing back.
    ``check`` keeps a device-resident AdamW of the first parameter beside the streamed one and
    reports each step whether the parameter and the master read back from the store are
    bit-identical to it (a real run's proof that the state round-trips).
    """

    def __init__(
        self,
        params: Sequence[torch.Tensor],
        *,
        directory: str | None = None,
        tag: str = "rank0",
        master: str = "disk",
        moments: str = "disk",
        moment_dtype: torch.dtype = torch.bfloat16,
        bucket_numel: int = 256 * 2**20,
        direct_io: bool = True,
        io_workers: int = 4,
        depth: int = 4,
        chunk_bytes: int = 64 * 2**20,
        check: bool = False,
    ):
        if not params:
            raise ValueError("StreamedAdam needs at least one parameter")
        if depth < 2:
            raise ValueError(
                "depth must be at least 2: one bucket updating while the next reads"
            )
        self.params = list(params)
        self.device = self.params[0].device
        self.on_gpu = self.device.type == "cuda"
        self.buckets = plan_buckets([p.numel() for p in self.params], bucket_numel)
        self.depth = depth
        self.dtypes = {
            "master": torch.float32,
            "exp_avg": moment_dtype,
            "exp_avg_sq": moment_dtype,
        }
        where = {"master": master, "exp_avg": moments, "exp_avg_sq": moments}
        total = self.buckets[-1].start + self.buckets[-1].numel
        self.stores: dict[str, HostStore | FileStore] = {}
        for kind in KINDS:
            if where[kind] == "host":
                self.stores[kind] = HostStore(self.dtypes[kind], pin=self.on_gpu)
            elif where[kind] == "disk":
                if not directory:
                    raise ValueError("a disk-placed optimizer state needs a directory")
                os.makedirs(directory, exist_ok=True)
                self.stores[kind] = FileStore(
                    os.path.join(directory, f"{tag}.{kind}.bin"),
                    total,
                    self.dtypes[kind],
                    direct=direct_io,
                    chunk_bytes=chunk_bytes,
                )
            else:
                raise ValueError(
                    f"optimizer state placement must be disk or host, got {where[kind]!r}"
                )
        on_disk = [k for k in KINDS if isinstance(self.stores[k], FileStore)]
        widest = max(b.numel for b in self.buckets)
        self.slots = [
            {
                k: torch.empty(widest, dtype=self.dtypes[k], pin_memory=self.on_gpu)
                for k in on_disk
            }
            for _ in range(depth)
        ]
        self.work = (
            {
                k: torch.empty(widest, dtype=self.dtypes[k], device=self.device)
                for k in KINDS
            }
            if self.on_gpu
            else None
        )
        self.pool = (
            cf.ThreadPoolExecutor(io_workers, thread_name_prefix="streamed-adam")
            if on_disk
            else None
        )
        self.steps = 0
        self.last: dict[str, float] = {}
        self.check = check
        self._ref: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    @property
    def state_bytes(self) -> int:
        total = self.buckets[-1].start + self.buckets[-1].numel
        return sum(
            total * torch.empty((), dtype=self.dtypes[k]).element_size() for k in KINDS
        )

    def reset(self) -> None:
        """Start over from the parameters, as a new optimizer would (``reload_model_params``)."""
        self.steps = 0

    def _staged(self, i: int) -> dict[str, torch.Tensor]:
        b, slot = self.buckets[i], self.slots[i % self.depth]
        return {k: self.stores[k].staging(b, slot, k) for k in KINDS}

    def _submit(self, op: str, i: int) -> list[cf.Future]:
        b, staged = self.buckets[i], self._staged(i)
        return [
            f
            for k in KINDS
            for f in getattr(self.stores[k], op)(b, staged[k], self.pool)
        ]

    @torch.no_grad()
    def step(
        self,
        *,
        lr: float,
        weight_decay: float,
        beta1: float,
        beta2: float,
        eps: float,
        clip: float = 1.0,
    ) -> dict:
        """One update of every parameter from its gradient times `clip`."""
        t0 = time.perf_counter()
        self.steps += 1
        fresh = self.steps == 1
        n = len(self.buckets)
        reads: list[list[cf.Future]] = [[] for _ in range(n)]
        writes: list[list[cf.Future]] = [[] for _ in range(self.depth)]
        wait_s = 0.0

        def drain(slot: int) -> None:
            """Before anything lands in a slot's staging: its last write-back has read it."""
            nonlocal wait_s
            t = time.perf_counter()
            for f in writes[slot]:
                f.result()
            writes[slot] = []
            wait_s += time.perf_counter() - t

        def read_ahead(i: int) -> None:
            if i >= n or fresh:
                return
            drain(i % self.depth)
            reads[i] = self._submit("load", i)

        for i in range(self.depth - 1):
            read_ahead(i)
        hp = {
            "lr": lr,
            "weight_decay": weight_decay,
            "beta1": beta1,
            "beta2": beta2,
            "eps": eps,
            "step": self.steps,
        }
        if self.check:
            self._check_step(fresh, clip, hp)
        grad_sq = torch.zeros((), dtype=torch.float32, device=self.device)
        for i, bucket in enumerate(self.buckets):
            t = time.perf_counter()
            for f in reads[i]:
                f.result()
            wait_s += time.perf_counter() - t
            drain(
                i % self.depth
            )  # a read already did, but the first step reads nothing
            staged = self._staged(i)
            work = {
                k: (self.work[k][: bucket.numel] if self.on_gpu else staged[k])
                for k in KINDS
            }
            if self.on_gpu and not fresh:
                for k in KINDS:
                    work[k].copy_(staged[k], non_blocking=True)
            for seg in bucket.segments:
                p = self.params[seg.index]
                master, m, v = (
                    work[k][seg.offset : seg.offset + seg.numel] for k in KINDS
                )
                if fresh:
                    master.copy_(p.detach().reshape(-1))
                    m.zero_()
                    v.zero_()
                g = _grad(p)
                grad_sq += g.square().sum()
                adamw_(master, m, v, g if clip == 1.0 else g * clip, **hp)
                p.detach().view(-1).copy_(master)
            if self.on_gpu:
                for k in KINDS:
                    staged[k].copy_(work[k], non_blocking=True)
                torch.cuda.current_stream(self.device).synchronize()
            writes[i % self.depth] = self._submit("store", i)
            read_ahead(i + self.depth - 1)
        t = time.perf_counter()
        for pending in writes:
            for f in pending:
                f.result()
        wait_s += time.perf_counter() - t
        total = time.perf_counter() - t0
        moved = 0 if fresh else self.state_bytes
        self.last = {
            "step_s": total,
            "io_wait_s": wait_s,
            "read_gb": moved / 1e9,
            "written_gb": self.state_bytes / 1e9,
            "buckets": float(n),
            "local_grad_norm": float(grad_sq.sqrt()),
        }
        if self.check:
            self.last.update(self._check_result())
        return self.last

    def _check_step(self, fresh: bool, clip: float, hp: dict) -> None:
        p = self.params[0]
        if fresh or self._ref is None:
            moments = torch.zeros(
                p.numel(), dtype=self.dtypes["exp_avg"], device=self.device
            )
            self._ref = (
                p.detach().reshape(-1).float().clone(),
                moments,
                moments.clone(),
            )
        g = _grad(p)
        adamw_(*self._ref, g if clip == 1.0 else g * clip, **hp)

    def _check_result(self) -> dict[str, float]:
        p, (master, _, _) = self.params[0], self._ref
        bucket, seg = self.buckets[0], self.buckets[0].segments[0]
        store = self.stores["master"]
        if isinstance(store, HostStore):
            stored = store._data[bucket.start][seg.offset : seg.offset + seg.numel]
        else:
            with open(store.path, "rb") as f:
                f.seek((bucket.start + seg.offset) * store.esize)
                stored = torch.frombuffer(
                    bytearray(f.read(seg.numel * store.esize)), dtype=torch.float32
                )
        stored = stored.to(self.device)
        return {
            "check_param_equal": float(
                torch.equal(p.detach().reshape(-1), master.to(p.dtype))
            ),
            "check_master_equal": float(torch.equal(stored, master)),
            "check_master_max_abs": float((stored - master).abs().max()),
        }

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            self.pool = None
        for store in self.stores.values():
            store.close()


def options(cfg: dict, *, rank: int) -> dict:
    """`StreamedAdam` keywords from ``megatron_cfg.expert_optimizer_stream``: ``dir``,
    ``master`` / ``moments`` (``disk`` or ``host``), ``moment_dtype`` (``bf16`` or ``fp32``),
    ``bucket_mib`` (of fp32 master a bucket), ``direct_io``, ``io_workers``, ``depth``, ``check``.
    """
    dtypes = {"bf16": torch.bfloat16, "fp32": torch.float32}
    moment_dtype = str(cfg.get("moment_dtype", "bf16"))
    if moment_dtype not in dtypes:
        raise ValueError(
            f"expert_optimizer_stream.moment_dtype must be bf16 or fp32, got {moment_dtype!r}"
        )
    known = {
        "dir",
        "master",
        "moments",
        "moment_dtype",
        "bucket_mib",
        "direct_io",
        "io_workers",
        "depth",
        "check",
    }
    unknown = set(cfg) - known
    if unknown:
        raise ValueError(f"unknown expert_optimizer_stream keys: {sorted(unknown)}")
    return {
        "directory": cfg.get("dir"),
        "tag": f"rank{rank}",
        "master": str(cfg.get("master", "disk")),
        "moments": str(cfg.get("moments", "disk")),
        "moment_dtype": dtypes[moment_dtype],
        "bucket_numel": int(cfg.get("bucket_mib", 1024)) * 2**20 // 4,
        "direct_io": bool(cfg.get("direct_io", True)),
        "io_workers": int(cfg.get("io_workers", 4)),
        "depth": int(cfg.get("depth", 4)),
        "check": bool(cfg.get("check", False)),
    }


def expert_parameters(module: torch.nn.Module) -> list[torch.Tensor]:
    """The trained parameters Megatron's DDP buckets as expert-parallel (``allreduce`` False)."""
    return [
        p
        for p in module.parameters()
        if p.requires_grad and not getattr(p, "allreduce", True)
    ]


class hidden_from_optimizer:
    """Turn `params`' gradients off while ``get_megatron_optimizer`` groups parameters (it
    skips those without one), so that it builds no optimizer for them; on again after.
    """

    def __init__(self, params: Sequence[torch.Tensor]):
        self.params = list(params)

    def __enter__(self):
        for p in self.params:
            p.requires_grad_(False)
        return self

    def __exit__(self, *exc):
        for p in self.params:
            p.requires_grad_(True)
        return False


@functools.cache
def megatron_classes():
    """``StreamedExpertOptimizer`` (a ``StreamedAdam`` as a Megatron optimizer) and
    ``ChainWithStreamed`` (Megatron's ``ChainedOptimizer`` with one grad norm and one clip over
    the dense optimizers and it), defined on first use so that importing this needs no Megatron.
    """
    from types import SimpleNamespace

    from megatron.core.optimizer.clip_grads import clip_grad_by_total_norm_fp32
    from megatron.core.optimizer.optimizer import ChainedOptimizer, MegatronOptimizer

    class StreamedExpertOptimizer(MegatronOptimizer):
        """Megatron's optimizer interface over a `StreamedAdam`. Its gradients are the DDP
        buffer's ``main_grad``s, reduced and scaled by DDP as for any expert parameter; the
        learning rate and weight decay are the ones the scheduler writes to its param group.
        """

        def __init__(self, streamed: StreamedAdam, config, grad_stats_group):
            group = {
                "params": streamed.params,
                "is_expert_parallel": True,
                "default_config": True,
                "wd_mult": 1.0,
                "lr_mult": 1.0,
                "is_decoupled_lr": False,
                "max_lr": config.lr,
                "min_lr": config.min_lr,
                "lr": config.lr,
                "weight_decay": config.weight_decay,
            }
            super().__init__(SimpleNamespace(param_groups=[group], state={}), config)
            self.streamed = streamed
            self.is_stub_optimizer = False
            self.grad_stats_parallel_group = grad_stats_group
            self.clip_coeff = 1.0

        def get_main_grads_for_grad_norm(self):
            return [_grad(p) for p in self.streamed.params]

        def prepare_grads(self) -> bool:
            return False

        def step_with_ready_grads(self) -> bool:
            group = self.optimizer.param_groups[0]
            c = self.config
            self.streamed.step(
                lr=group["lr"],
                weight_decay=group["weight_decay"],
                beta1=c.adam_beta1,
                beta2=c.adam_beta2,
                eps=c.adam_eps,
                clip=self.clip_coeff,
            )
            self.clip_coeff = 1.0
            return True

        def step(self):
            raise RuntimeError(
                "a StreamedExpertOptimizer steps inside a ChainWithStreamed"
            )

        def zero_grad(self, set_to_none: bool = True):
            for p in self.streamed.params:
                p.grad = None

        def get_loss_scale(self):
            return torch.ones(1, dtype=torch.float32, device=self.streamed.device)

        def reload_model_params(self, state_dict=None):
            self.streamed.reset()

        def state_dict(self):
            return {"streamed_steps": self.streamed.steps}

        def load_state_dict(self, state_dict):
            raise NotImplementedError(
                "the streamed optimizer state is not checkpointed"
            )

        def sharded_state_dict(
            self, model_sharded_state_dict, is_loading: bool = False, **kwargs
        ):
            raise NotImplementedError(
                "the streamed optimizer state is not checkpointed"
            )

        def offload_to_cpu(self):
            return

        def restore_from_cpu(self):
            return

    class ChainWithStreamed(ChainedOptimizer):
        """A ``ChainedOptimizer`` whose step clips the streamed optimizer's gradients by the
        same global norm as the rest, applied as it updates rather than in a pass of its own.
        """

        def step(self):
            if self.prepare_grads():
                return False, None, None
            grad_norm = self.get_grad_norm()
            clip = self.config.clip_grad
            for optimizer in self.chained_optimizers:
                if isinstance(optimizer, StreamedExpertOptimizer):
                    optimizer.clip_coeff = (
                        min(1.0, clip / (grad_norm + 1.0e-6)) if clip > 0.0 else 1.0
                    )
                    continue
                if getattr(optimizer, "is_stub_optimizer", False):
                    continue
                params = optimizer.get_parameters()
                if params and clip > 0.0:
                    clip_grad_by_total_norm_fp32(
                        params,
                        max_norm=clip,
                        total_norm=grad_norm,
                        use_decoupled_grad=optimizer.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8,
                    )
            return self.step_with_ready_grads(), grad_norm, None

    return StreamedExpertOptimizer, ChainWithStreamed


def chain_with_streamed(dense, streamed: StreamedAdam, config):
    """`dense` (what ``get_megatron_optimizer`` built for the other parameters) chained with a
    streamed optimizer for ``streamed.params``, reducing grad stats over the dense group.
    """
    from megatron.core.optimizer.optimizer import ChainedOptimizer

    StreamedExpertOptimizer, ChainWithStreamed = megatron_classes()
    dense = (
        list(dense.chained_optimizers)
        if isinstance(dense, ChainedOptimizer)
        else [dense]
    )
    group = dense[0].get_grad_stats_parallel_group()
    return ChainWithStreamed([*dense, StreamedExpertOptimizer(streamed, config, group)])
