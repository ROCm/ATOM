# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Independent switches for the parts of ``ATOM_STORE_MODE=incremental``, for
bisection. Every part is on by default (the mode as it ships); the diagnostic
log is off.

Each switch starts from its environment variable. With ``ATOM_STORE_INCR_CONTROL``
naming a file, the file is read again every `_POLL_S` and its ``name=0|1``
lines override the switches while the server runs -- one boot, one part off
per segment. A switch the file does not name goes back to its environment
value. Every change is logged.

==============  ==================================  ===========================
name            environment variable                part
==============  ==================================  ===========================
prewrite        ATOM_STORE_INCR_PREWRITE            write-back from the LRU tail
                                                    (tail scan, COLD, records)
cold_release    ATOM_STORE_INCR_COLD_RELEASE        write-back blocks back to
                                                    the cold end
coord_pins      ATOM_STORE_COORD_PINS               pin a cold chunk until
                                                    written
floor_lookup    ATOM_STORE_INCR_FLOOR_LOOKUP        Store hit counted from the
                                                    HBM floor
hold_saves      ATOM_STORE_INCR_HOLD_SAVES          no write-through while a
                                                    request runs
removals        ATOM_STORE_INCREMENTAL_REMOVALS     per-server Store removals
                                                    (HBM reuse, after a load)
coord_deletes   ATOM_STORE_COORD_DELETES            the coordinator's deletes
                                                    (read by the coordinator)
diag            ATOM_STORE_INCR_DIAG                per-request [STORE-DIAG]
                                                    lines (default off)
==============  ==================================  ===========================
"""

from __future__ import annotations

import logging
import os
import time

logger = logging.getLogger("atom")

PARTS = {
    "prewrite": ("ATOM_STORE_INCR_PREWRITE", True),
    "cold_release": ("ATOM_STORE_INCR_COLD_RELEASE", True),
    "coord_pins": ("ATOM_STORE_COORD_PINS", True),
    "floor_lookup": ("ATOM_STORE_INCR_FLOOR_LOOKUP", True),
    "hold_saves": ("ATOM_STORE_INCR_HOLD_SAVES", True),
    "removals": ("ATOM_STORE_INCREMENTAL_REMOVALS", True),
    "coord_deletes": ("ATOM_STORE_COORD_DELETES", True),
    "diag": ("ATOM_STORE_INCR_DIAG", False),
}
CONTROL_ENV = "ATOM_STORE_INCR_CONTROL"
_POLL_S = 2.0


def _flag(text: str | None, default: bool) -> bool:
    if text is None:
        return default
    text = text.strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    return default


class Switches:
    """The parts' current values: ``switches.prewrite`` etc."""

    def __init__(self, control: str | None = None) -> None:
        self._env = {
            name: _flag(os.getenv(variable), default)
            for name, (variable, default) in PARTS.items()
        }
        self._values = dict(self._env)
        self.control = control if control is not None else os.getenv(CONTROL_ENV)
        self._next_poll = 0.0
        self._stamp = None
        self.poll(time.monotonic())

    def __getattr__(self, name: str) -> bool:
        values = self.__dict__.get("_values")
        if values is not None and name in values:
            return values[name]
        raise AttributeError(name)

    def poll(self, now: float) -> bool:
        """Read the control file if due; True when a value changed."""
        if not self.control or now < self._next_poll:
            return False
        self._next_poll = now + _POLL_S
        try:
            stat = os.stat(self.control)
            stamp = (stat.st_mtime_ns, stat.st_size)
            if stamp == self._stamp:
                return False
            with open(self.control) as handle:
                text = handle.read()
            self._stamp = stamp
        except OSError:
            stamp, text = None, ""
            if self._stamp is None:
                return False
            self._stamp = None
        values = dict(self._env)
        for line in text.splitlines():
            line = line.split("#", 1)[0].strip()
            if "=" not in line:
                continue
            name, value = (part.strip() for part in line.split("=", 1))
            if name in values:
                values[name] = _flag(value, values[name])
            else:
                logger.warning("%s: unknown switch %r ignored", self.control, name)
        changed = {k: v for k, v in values.items() if self._values[k] != v}
        self._values = values
        if changed:
            logger.warning(
                "[STORE-SWITCHES] %s",
                " ".join(f"{k}={int(v)}" for k, v in sorted(self._values.items())),
            )
        return bool(changed)

    def describe(self) -> str:
        return " ".join(f"{k}={int(v)}" for k, v in sorted(self._values.items()))


__all__ = ["CONTROL_ENV", "PARTS", "Switches"]
