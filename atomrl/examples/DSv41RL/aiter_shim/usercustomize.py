"""Give an aiter older than ROCm/aiter#7499 the `tensor_model_parallel_all_reduce_add` ATOM's
DeepSeek-V4.1 MoE calls: all-reduce of `x + y`, which is what that function computes and what
ATOM's own TBO branch falls back to. Runs in every interpreter on PYTHONPATH (ATOM spawns its
workers), and only touches aiter.dist.communication_op if it lacks the function."""

import importlib.abc
import importlib.util
import sys

_NAME = "aiter.dist.communication_op"


class _AddAllReduceAdd(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name != _NAME:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            if not hasattr(module, "tensor_model_parallel_all_reduce_add"):

                def tensor_model_parallel_all_reduce_add(x, y):
                    return module.tensor_model_parallel_all_reduce(x + y)

                module.tensor_model_parallel_all_reduce_add = (
                    tensor_model_parallel_all_reduce_add
                )

        spec.loader.exec_module = exec_and_patch
        return spec


sys.meta_path.insert(0, _AddAllReduceAdd())
