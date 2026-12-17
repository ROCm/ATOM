# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""gfx942 HIP kernels built with hipcc on first use and launched on torch's stream."""

import ctypes
import hashlib
import os
import stat
import subprocess
import tempfile

import torch

from atom.model_ops.engram.host_memory import _hip_runtime


class Hip:
    def __init__(self):
        torch.cuda.current_device()
        # torch's own libamdhip64: a ROCm wheel carries a second copy, and
        # launches through it on torch's streams fail.
        lib = _hip_runtime()
        if lib is None:
            raise OSError("no HIP runtime loaded in this process")
        lib.hipModuleLoad.restype = ctypes.c_int
        lib.hipModuleLoad.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.hipModuleGetFunction.restype = ctypes.c_int
        lib.hipModuleGetFunction.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        lib.hipModuleLaunchKernel.restype = ctypes.c_int
        lib.hipModuleLaunchKernel.argtypes = (
            [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p] * 3
        )
        lib.hipGetErrorString.restype = ctypes.c_char_p
        self.lib = lib

    def check(self, rc, what):
        if rc != 0:
            raise RuntimeError(
                f"{what} failed: {rc} ({self.lib.hipGetErrorString(rc).decode()})"
            )

    def launch(self, fn, grid, block, args):
        """1-D launch on torch's current stream; `block` must be the kernel's
        __launch_bounds__ and `grid` sized for it. Run it under the device the
        kernel was loaded on (`load`)."""
        size = ctypes.c_size_t(ctypes.sizeof(args))
        extra = (ctypes.c_void_p * 5)(
            1,
            ctypes.cast(ctypes.byref(args), ctypes.c_void_p).value,
            2,
            ctypes.cast(ctypes.byref(size), ctypes.c_void_p).value,
            3,
        )
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(
            self.lib.hipModuleLaunchKernel(
                fn,
                grid,
                1,
                1,
                block,
                1,
                1,
                0,
                stream,
                None,
                ctypes.cast(extra, ctypes.c_void_p),
            ),
            "hipModuleLaunchKernel",
        )


class HipccError(subprocess.CalledProcessError):
    """hipcc failed; its stderr, which `CalledProcessError` does not print, is
    in the message."""

    def __str__(self):
        err = self.stderr
        if isinstance(err, bytes):
            err = err.decode(errors="replace")
        err = (err or "").strip()
        return f"{super().__str__()}\n{err}" if err else super().__str__()


def hipcc_path():
    return os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "bin", "hipcc")


def _cache_dir():
    """The code objects' directory under ATOM's cache root (`~/.cache/atom`,
    as `atom.utils.backends.VLLM_CACHE_ROOT`), created private. A directory
    that is not ours or that group or others can write is refused: its `.co`
    files are loaded into the process."""
    path = os.path.join(os.path.expanduser("~/.cache/atom"), "hip")
    os.makedirs(path, mode=0o700, exist_ok=True)
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid():
        raise PermissionError(f"{path} is not a directory owned by this user")
    if st.st_mode & 0o022:
        raise PermissionError(f"{path} is writable by group or others")
    return path


def _code_object(src, flags):
    """The code object of `src` built with `flags`, from the cache when the
    source and the whole hipcc command are the same."""
    hipcc = hipcc_path()
    args = ["--genco", "--offload-arch=gfx942", "-O3", *flags]
    with open(src, "rb") as f:
        key = f.read() + "\0".join([hipcc, *args]).encode()
    digest = hashlib.sha256(key).hexdigest()[:16]
    cache_dir = _cache_dir()
    name = os.path.splitext(os.path.basename(src))[0]
    co = os.path.join(cache_dir, f"{name}_{digest}.co")
    if not os.path.exists(co):
        fd, tmp = tempfile.mkstemp(suffix=".co", dir=cache_dir)
        os.close(fd)
        try:
            subprocess.run(
                [hipcc, *args, "-o", tmp, src], check=True, capture_output=True
            )
            os.replace(tmp, co)
        except subprocess.CalledProcessError as e:
            raise HipccError(e.returncode, e.cmd, e.output, e.stderr) from None
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    return co


def load(src, names, flags=(), device=None):
    """`(hip, {name: function})` for the kernels `names` in HIP source `src`,
    loaded on CUDA device `device` (default: the current one). Module handles
    belong to that device: launch them only under it. Raises OSError (also an
    unsafe cache directory), CalledProcessError (`HipccError`) or RuntimeError
    when it cannot build or load."""
    with torch.cuda.device(device):
        hip = Hip()
        module = ctypes.c_void_p()
        hip.check(
            hip.lib.hipModuleLoad(
                ctypes.byref(module), _code_object(src, tuple(flags)).encode()
            ),
            "hipModuleLoad",
        )
        return hip, {n: _function(hip, module, n) for n in names}


def _function(hip, module, name):
    fn = ctypes.c_void_p()
    hip.check(
        hip.lib.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name
    )
    return fn
