# SPDX-License-Identifier: MIT
"""A PD engine's admission hold, spanning multiple HTTP requests."""

import threading
from contextlib import ExitStack


def pd_idle(engine):
    # Never preempt a landed decode leg or discard a producer reservation.
    scheduler = engine.scheduler
    return (
        not scheduler.waiting
        and scheduler.is_finished()
        and not engine.has_pending_kv_work()
        and not getattr(scheduler.kv_connector, "recapture_pending", lambda: False)()
    )


class CachedWeights:
    """Observe mappings without taking ownership of daemon tensors or IPC handles."""

    def __init__(self, runner):
        self.runner = runner
        self.before = self.addresses()

    def addresses(self):
        runner = self.runner
        return {
            (part, name): (tensor.data_ptr(), tuple(tensor.shape), tensor.dtype)
            for part, model in (
                ("target", runner.model),
                ("draft", getattr(getattr(runner, "drafter", None), "model", None)),
            )
            if model is not None
            for name, tensor in model.named_parameters()
        }

    def check(self):
        if self.before != self.addresses():
            self.runner._cache_mapping_lost = True
            raise RuntimeError("weight cache mapping changed; restart required")


class PDHold:
    def __init__(self, kv_role):
        self.role = {"kv_producer": "prefill", "kv_consumer": "decode"}.get(kv_role)
        self.lock = threading.Lock()
        self.owner = None
        self.scope = None
        self.last_release = None
        self.failed = False

    def run(self, engine, transaction, role, action, timeout, capture_timeout):
        if not transaction or not self.role or role != self.role:
            raise RuntimeError("wrong PD role or missing transaction")
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("PD operation in progress")
        try:
            if self.owner and self.owner != transaction:
                raise RuntimeError("another transaction holds this engine")
            if action == "hold":
                if self.owner is None:
                    if (
                        transaction == self.last_release
                        or engine._wedged_scope is not None
                    ):
                        raise RuntimeError("closed transaction or wedged engine")
                    with ExitStack() as scope:
                        scope.enter_context(engine.core_mgr.drained(timeout, pd=True))
                        self.scope = scope.pop_all()
                    self.owner = transaction
            elif action == "commit" and self.owner:
                if self.failed:
                    raise RuntimeError("cannot commit failed capture")
                self.failed = True
                engine.core_mgr.broadcast_utility_command_sync(
                    "recapture",
                    dp_sync=True,
                    timeout=capture_timeout,
                    finalize=transaction,
                )
                self.failed = False
            elif action == "release":
                if self.owner:
                    if self.failed or engine._wedged_scope is not None:
                        raise RuntimeError("recover graphs or restart before release")
                    self.failed = True
                    self.scope.close()
                    self.failed = False
                    self.last_release = self.owner
                    self.scope = self.owner = None
                elif self.last_release != transaction:
                    raise RuntimeError("unknown transaction")
            elif action == "capture" and self.owner:
                previous = self.failed
                self.failed = True
                try:
                    report = engine.recapture(timeout, capture_timeout, _held=True)
                except RuntimeError:
                    # A preflight refusal dropped no graphs on any rank.
                    self.failed = previous
                    raise
                self.failed = not report["recaptured"] or report["restart_required"]
                return report
            else:
                raise RuntimeError("capture needs an active PD hold")
            return {"role": role, "transaction": transaction, "held": bool(self.owner)}
        finally:
            self.lock.release()
