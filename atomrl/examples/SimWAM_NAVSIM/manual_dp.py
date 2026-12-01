# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Manual data parallel for SimWAM GRPO: train on several GPUs without DeepSpeed.

``MasterAdamW`` is the optimizer: one flat bf16 gradient buffer, one all-reduce, an fp32
master and AdamW, bit-identical to DeepSpeed ZeRO-1 for this model by default.
``install_manual_data_parallel`` swaps it into ``SimWAMGRPOTrainer`` at run time. The
training CUDA graphs (``train_graphs.py``) need this mode: they cannot be captured under
DeepSpeed. ``SIMWAM_GRPO_MANUAL_DP=0`` keeps DeepSpeed ZeRO-1 and installs nothing.
"""

from __future__ import annotations

import logging
import os

from examples.SimWAM_NAVSIM.plugin import _GRAD_FLAT, _OFF, _switch

logger = logging.getLogger(__name__)


class MasterAdamW:
    """fp32 master copy of the trainable parameters, averaged gradients and AdamW.

    Mirrors what DeepSpeed ZeRO-1 (0.19.8, bf16, ``overlap_comm`` and ``contiguous_gradients``
    off) does for this model, without partitioning: the bf16 gradients are flattened into one
    fp32 buffer, all-reduced and averaged, the global norm is taken (and clipped only when the
    trainer asked DeepSpeed to clip), AdamW steps the flat fp32 master and the result is
    rounded back into the bf16 parameters in place.

    With ``round_avg`` (the default) the averaged gradient is rounded to the parameter dtype
    before the step and the norm is accumulated the way ZeRO-1 does it (fp64 norm per gradient
    slice of each rank's partition, fp32 sum per partition, summed over partitions), so the
    update and the reported norm match DeepSpeed bit for bit. DeepSpeed's ``allreduce_bucket``
    writes the fp32-reduced gradient back into the bf16 gradient tensors.
    ``SIMWAM_GRPO_MANUAL_DP_GRAD_AVG=fp32`` keeps the averaged gradient in fp32 instead
    (slightly more precise, not bit-identical to DeepSpeed).
    """

    def __init__(self, shell, clip, round_avg=True):
        import torch
        import torch.distributed as dist

        if len(shell.param_groups) != 1:
            raise ValueError("manual data parallel expects one optimizer param group")
        self.shell = shell
        self.clip = clip
        self.round_avg = round_avg
        self.params = list(shell.param_groups[0]["params"])
        self.world = (
            dist.get_world_size()
            if dist.is_available() and dist.is_initialized()
            else 1
        )
        if self.world > 1:
            # DeepSpeed broadcasts the model from rank 0 at init; LoRA A is randomly initialised per rank
            for p in self.params:
                dist.broadcast(p.data, 0)
        flat = torch.cat([p.detach().reshape(-1).float() for p in self.params])
        self.master = torch.nn.Parameter(flat, requires_grad=False)
        self.master.grad = torch.zeros_like(flat)
        self.low = torch.empty_like(flat, dtype=self.params[0].dtype)
        sizes = [p.numel() for p in self.params]
        self.low_views = [
            v.view_as(p) for v, p in zip(self.low.split(sizes), self.params)
        ]
        # (start, stop) of every gradient slice inside each rank's ZeRO-1 partition, in flat order
        total, part = flat.numel(), flat.numel() // self.world
        self.norm_slices = []
        for r in range(self.world):
            lo, hi = r * part, (total if r == self.world - 1 else (r + 1) * part)
            off, slices = 0, []
            for n in sizes:
                a, b = off, off + n
                off = b
                if a < hi and b > lo:
                    slices.append((max(a, lo), min(b, hi)))
            self.norm_slices.append(slices)
        hp = shell.defaults
        self.adam = torch.optim.AdamW(
            [self.master],
            lr=hp["lr"],
            betas=hp["betas"],
            eps=hp["eps"],
            weight_decay=hp["weight_decay"],
            amsgrad=hp.get("amsgrad", False),
        )
        self.loaded = False
        self.flat_grad = None
        if _switch("SIMWAM_GRPO_TRAIN_GRAD_FLAT", "1"):
            # the training graphs write the gradients straight into this buffer, in this order (install_train_graphs)
            self.flat_grad = torch.empty_like(flat, dtype=self.params[0].dtype)
            offsets, off = {}, 0
            for p, n in zip(self.params, sizes):
                offsets[id(p)] = (off, n, tuple(p.shape))
                off += n
            _GRAD_FLAT.update(buf=self.flat_grad, offsets=offsets)

    def reset_from_params(self):
        """Restart the master from the current bf16 parameters (e.g. after a weights-only load)."""
        import torch

        self.master.data.copy_(
            torch.cat([p.detach().reshape(-1).float() for p in self.params])
        )

    def step(self, grads=None, write_back=True):
        import torch
        import torch.distributed as dist

        if grads is None:
            grads = [p.grad for p in self.params]
        buf = self.master.grad
        if self.flat_grad is not None and self._grads_are_flat(grads):
            # every gradient is its own slice of flat_grad, in order: the concatenation is already there
            buf.copy_(self.flat_grad)
        else:
            grads = [
                g if g is not None else torch.zeros_like(p)
                for g, p in zip(grads, self.params)
            ]
            torch.cat([g.reshape(-1) for g in grads], out=self.low)
            buf.copy_(self.low)
        if self.world > 1:
            dist.all_reduce(buf)
            buf.div_(self.world)
        if self.round_avg:
            self.low.copy_(buf)
            buf.copy_(self.low)
            norm = self._zero1_norm(buf)
        else:
            norm = torch.linalg.vector_norm(buf, 2.0)
        if self.clip is not None:
            buf.mul_((self.clip / (norm + 1e-6)).clamp(max=1.0))
        for group in self.adam.param_groups:
            group["lr"] = self.shell.param_groups[0]["lr"]
        self.adam.step()
        self.low.copy_(self.master.detach())
        if write_back:
            torch._foreach_copy_([p.data for p in self.params], self.low_views)
        return norm

    def _grads_are_flat(self, grads):
        base = self.flat_grad.data_ptr()
        size = self.flat_grad.element_size()
        off = 0
        for g, p in zip(grads, self.params):
            n = p.numel()
            if (
                g is None
                or g.data_ptr() != base + off * size
                or g.numel() != n
                or not g.is_contiguous()
            ):
                return False
            off += n
        return True

    def _zero1_norm(self, buf):
        import torch

        flat64 = buf.double()
        total = None
        for slices in self.norm_slices:
            norms = torch._foreach_norm([flat64[a:b] for a, b in slices])
            s = torch.stack(norms).pow(2).sum().float()
            total = s if total is None else total + s
        return torch.linalg.vector_norm(total.pow(0.5).reshape(1), 2.0)

    def state_dict(self):
        return {"master": self.master.detach().clone(), "adam": self.adam.state_dict()}

    def load_state_dict(self, state):
        self.master.data.copy_(state["master"])
        self.adam.load_state_dict(state["adam"])
        self.low.copy_(self.master.detach())
        import torch

        torch._foreach_copy_([p.data for p in self.params], self.low_views)
        self.loaded = True


def install_manual_data_parallel() -> None:
    """Train on several GPUs without DeepSpeed: plain gradient all-reduce and an fp32-master AdamW.

    The action expert has 15.7 M trainable (LoRA) parameters, so ZeRO-1 partitioning saves
    about 94 MB per GPU, while its engine sits in every backward and step. This keeps
    Accelerate (data sharding, scheduler, checkpoint files) but in its non-DeepSpeed mode:
    * ``SimWAMGRPOTrainer.__init__`` refuses multi-GPU without DeepSpeed; it is rebuilt from
      its source with only that check removed (installation is skipped if the check is not
      found exactly once);
    * the model is not wrapped in DDP and Accelerate's autocast is a no-op: the weights are
      already bf16, as under DeepSpeed;
    * ``_optimizer_step`` runs ``MasterAdamW`` (registered for checkpointing) and steps the
      scheduler; gradients are clipped only if ``deepspeed_clip_from_max_grad_norm`` is set,
      as DeepSpeed does.
    On by default: with it the grad-enabled forward and backward replay from CUDA graphs
    (``install_train_graphs``), and a run stays bit-identical to DeepSpeed ZeRO-1.
    ``SIMWAM_GRPO_MANUAL_DP=0`` turns it off (DeepSpeed). Call before the trainer is built.
    """
    if os.environ.get("SIMWAM_GRPO_MANUAL_DP", "1").strip().lower() in _OFF:
        return
    import __future__

    import ast
    import contextlib
    import inspect
    import textwrap

    import accelerate
    import simwam.trainer_grpo as tg

    T = tg.SimWAMGRPOTrainer
    if getattr(T.__init__, "_manual_dp", False):
        return
    original = T.__init__
    if "__class__" in original.__code__.co_freevars:
        logger.warning(
            "SimWAMGRPOTrainer.__init__ uses super(); manual data parallel not installed"
        )
        return
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    fn = tree.body[0]
    body = [
        n
        for n in fn.body
        if not (isinstance(n, ast.If) and "DEEPSPEED" in ast.unparse(n.test))
    ]
    if len(body) != len(fn.body) - 1:
        logger.warning(
            "DeepSpeed check not found in SimWAMGRPOTrainer.__init__; manual data parallel not installed"
        )
        return
    fn.body = body
    ast.increment_lineno(tree, original.__code__.co_firstlineno - 1)
    namespace = {}
    # Rebuilds the trainer's own __init__ in its module namespace, without the DeepSpeed check.
    exec(  # noqa: S102
        compile(
            tree,
            inspect.getsourcefile(original),
            "exec",
            flags=__future__.annotations.compiler_flag,
            dont_inherit=True,
        ),
        tg.__dict__,
        namespace,
    )
    rebuilt = namespace["__init__"]
    os.environ["ACCELERATE_USE_DEEPSPEED"] = "false"

    prepare_model = accelerate.Accelerator.prepare_model

    def _prepare_model(self, model, device_placement=None, evaluation_mode=False):
        native = self.native_amp
        self.native_amp = False
        try:
            return prepare_model(
                self, model, device_placement=device_placement, evaluation_mode=True
            )
        finally:
            self.native_amp = native

    accelerate.Accelerator.prepare_model = _prepare_model
    accelerate.Accelerator.autocast = (
        lambda self, *args, **kwargs: contextlib.nullcontext()
    )

    def _register_master(self):
        clip = (
            self.max_grad_norm
            if self.cfg.get("deepspeed_clip_from_max_grad_norm", False)
            else None
        )
        round_avg = (
            os.environ.get("SIMWAM_GRPO_MANUAL_DP_GRAD_AVG", "bf16").strip().lower()
            != "fp32"
        )
        self._master_adamw = MasterAdamW(
            self.optimizer.optimizer, clip, round_avg=round_avg
        )
        self.accelerator.register_for_checkpointing(self._master_adamw)

    resume = T._resume_or_load_checkpoint

    def _resume_or_load_checkpoint(self):
        # Accelerate's load_state (called from here, inside __init__) restores registered objects
        # by index, so the master must be registered before it runs
        _register_master(self)
        resume(self)
        if not self._master_adamw.loaded:
            self._master_adamw.reset_from_params()

    def __init__(self, *args, **kwargs):
        rebuilt(self, *args, **kwargs)
        if getattr(self, "_master_adamw", None) is None:
            _register_master(self)
        logger.info(
            "Manual data parallel: world=%d, %d trainable tensors, clip=%s, resumed=%s",
            self._master_adamw.world,
            len(self._master_adamw.params),
            self._master_adamw.clip,
            self._master_adamw.loaded,
        )

    def _optimizer_step(self):
        grad_norm = self._master_adamw.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        return grad_norm

    __init__._manual_dp = True
    T.__init__ = __init__
    T._resume_or_load_checkpoint = _resume_or_load_checkpoint
    T._optimizer_step = _optimizer_step
    logger.info(
        "SimWAM GRPO trains without DeepSpeed (manual gradient all-reduce, fp32-master AdamW)"
    )
