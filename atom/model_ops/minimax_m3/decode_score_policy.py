"""Pure-Python launch policy for the MiniMax-M3 decode scorer."""

from collections.abc import Callable, Sequence

# The `ReqGraph` phase of the decode graphs recorded with the TP-local indexer.
INDEX_LOCAL_PHASE = "index_local"


def index_local_step(
    *,
    min_ctx: int,
    local_max_bs: int,
    is_prefill: bool,
    num_prefill: int,
    use_cudagraph: bool,
    running_bs: int,
    context_lens: Sequence[int],
    has_local_graph: Callable[[], bool],
) -> bool:
    """Whether an indexer-CP decode step runs the TP-local indexer instead: a
    graph-replayed decode (no prefill row) of at most ``local_max_bs`` requests
    whose longest context is below ``min_ctx`` tokens, with a local recording
    of its request bucket (``has_local_graph``, asked last). ``min_ctx`` is the
    config's (`DCPConfig.indexer_cp_local_min_ctx`, 0 whenever the gate cannot
    run); 0 answers False on every step.

    Every TP rank must answer alike (a CP rank beside a local peer spins in the
    candidate mailbox), so the inputs are the broadcast batch's
    (``context_lens``: the scheduler's ``seq.num_tokens``; ``num_prefill``),
    the step's settled shape, static config, and the recorded graph set, which
    every rank captures alike -- nothing a rank measures or receives alone.
    """
    if min_ctx <= 0 or is_prefill or num_prefill or not use_cudagraph:
        return False
    if not 0 < running_bs <= local_max_bs or len(context_lens) == 0:
        return False
    return int(max(context_lens)) < min_ctx and has_local_graph()


def index_local_capture_sizes(
    capture_sizes: Sequence[int], min_ctx: int, local_max_bs: int
) -> list[int]:
    """The decode ladder's sizes recorded a second time in local mode, in the
    ladder's order: those of at most ``local_max_bs`` requests while the gate
    is on (``min_ctx`` > 0), none otherwise."""
    if min_ctx <= 0:
        return []
    return [bs for bs in capture_sizes if bs <= local_max_bs]


def decode_score_num_warps(
    arch: str, batch: int, max_block: int, max_query_len: int
) -> int:
    if arch == "gfx1250" and max_query_len in (1, 4) and batch >= 4 and max_block > 512:
        return 2
    return 4


def use_transposed_decode_score(
    arch: str, batch: int, max_block: int, max_query_len: int
) -> bool:
    if arch != "gfx1250" or max_query_len not in (1, 4) or batch <= 0 or max_block <= 0:
        return False
    work = batch * max_block
    if max_query_len == 1:
        return work >= 12_000
    return (max_block >= 1_000 and batch >= 4) or (max_block >= 500 and work >= 8_000)
