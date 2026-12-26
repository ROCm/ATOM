# 2026-12-13 k3ab client patch, applied inside the throwaway k3ab-cli container only (never the image): ATOM's
# benchmark_serving "vllm" backend (async_request_openai_completions) sends "temperature": 0.0; make it read
# BENCH_TEMPERATURE (default 0.0, i.e. unchanged). Idempotent. Prints PATCH_OK and the patched payload line.
import importlib, inspect, os

p = "/app/ATOM/atom/benchmarks/backend_request_func.py"
old = '"temperature": 0.0,'
new = '"temperature": float(os.environ.get("BENCH_TEMPERATURE", "0.0")),'
s = open(p).read()
i = s.index("async def async_request_openai_completions")
j = s.find(old, i)
nxt = s.find("\nasync def ", i + 1)
if new not in s[i:nxt]:
    assert 0 <= j < nxt, "temperature 0.0 not found inside async_request_openai_completions"
    s = s[:j] + new + s[j + len(old):]
    open(p, "w").write(s)
import atom.benchmarks.backend_request_func as m
importlib.reload(m)
src = inspect.getsource(m.async_request_openai_completions)
assert 'os.environ.get("BENCH_TEMPERATURE"' in src
assert m.ASYNC_REQUEST_FUNCS["vllm"] is m.async_request_openai_completions
line = [l.strip() for l in src.splitlines() if "temperature" in l]
print("PATCH_OK", line, "BENCH_TEMPERATURE now", os.environ.get("BENCH_TEMPERATURE"))
