"""CPU-only, single-host DP4 collective timing. Run explicitly, never in serving.

All ranks use the same monotonic clock. The last-entry to last-return span
includes Python/Gloo overhead and wakeup; it is not a network-only latency.
"""

import argparse
import json
import os
import tempfile
from datetime import timedelta
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns


def spans(samples):
    starts, ends = zip(*samples)
    last_in = max(starts)
    return (
        (last_in - min(starts)) / 1000,
        (max(ends) - last_in) / 1000,
        (max(ends) - min(starts)) / 1000,
    )


def worker(rank, directory, rounds, skew_us):
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(directory / "store").as_uri(),
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=60),
    )
    try:
        data = {}
        # 5 state flags; 14 fixed + 4 costs + 5 gate + 6 adaptive + 4 token slots.
        for delay in (0, skew_us):
            for count, op in ((5, dist.ReduceOp.MAX), (33, dist.ReduceOp.SUM)):
                value = torch.zeros(count, dtype=torch.int64, device="cpu")
                series = []
                for i in range(rounds + 50):
                    value.fill_(rank + 1)
                    dist.barrier()  # outside the timed interval
                    if delay and rank == 3:
                        until = perf_counter_ns() + delay * 1000
                        while perf_counter_ns() < until:
                            pass
                    start = perf_counter_ns()
                    dist.all_reduce(value, op=op)
                    end = perf_counter_ns()
                    assert value.tolist() == [4 if count == 5 else 10] * count
                    if i >= 50:
                        series.append((start, end))
                data[f"{count}xint64_skew{delay}"] = series
        (directory / str(rank)).write_text(json.dumps(data))
    finally:
        dist.destroy_process_group()


def main():
    import torch
    import torch.multiprocessing as mp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--skew-us", type=int, default=200)
    args = parser.parse_args()
    if args.rounds < 2 or args.skew_us <= 0:
        parser.error("need at least two rounds and positive skew")
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    print(f"torch={torch.__version__} rounds={args.rounds} units=us")
    with tempfile.TemporaryDirectory() as root:
        directory = Path(root)
        mp.spawn(worker, (directory, args.rounds, args.skew_us), nprocs=4)
        ranks = [json.loads((directory / str(i)).read_text()) for i in range(4)]
        for label in ranks[0]:
            timings = [
                spans(step) for step in zip(*(r[label] for r in ranks), strict=True)
            ]
            print(
                label,
                {
                    metric: {"p50": median(values), "p95": quantiles(values, n=20)[18]}
                    for metric, values in zip(
                        ("arrival", "last_in_to_last_out", "span"), zip(*timings)
                    )
                },
            )


if __name__ == "__main__":
    main()
