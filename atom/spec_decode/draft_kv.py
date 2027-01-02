import logging
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache, partial

import numpy as np
import torch
from torch.profiler import record_function

from atom.config import KVCacheTensor, kv_cache_torch_dtype
from atom.model_ops.attentions.pool_layout.pool_rows import PoolRowsMixin
from atom.model_ops.attentions.pool_layout.sub_pool_spec import SubPoolSpec, page_pool

logger = logging.getLogger("atom")

# This pool's one row space. Named, not a geometry: `make_kv_pool` already
# settled the draft's geometry, and there is only ever the one.
DRAFT_KV_ROWS = "draft_kv"


# The methods whose proposer calls `draft_kv_builder`; the others (MTP, ngram) run
# the target's own layers or have no draft model.
DRAFT_POOL_METHODS = ("eagle3", "dspark")


def draft_owns_kv_pool(config) -> bool:
    """Whether `config`'s speculative draft caches into a KV pool of its own.

    What `draft_kv_builder` will answer for the same draft, from the config alone so
    `Config` and the offload checks can ask before any runner exists: EAGLE3 / DSpark
    on a family in `DRAFT_POOL_FAMILIES` (not by resolving its backend, which would
    import aiter into the API process), native runner only.
    """
    from atom.plugin import is_plugin_mode

    # First: under a plugin the offload adapter hands over vLLM's own speculative
    # config unchanged, which has no `draft_model_hf_config` to read.
    if is_plugin_mode():
        return False
    spec = config.speculative_config
    if (
        spec is None
        or spec.method not in DRAFT_POOL_METHODS
        or spec.draft_model_hf_config is None
    ):
        return False
    from atom.utils.selector import DRAFT_POOL_FAMILIES, attn_family

    return attn_family(spec.draft_model_hf_config) in DRAFT_POOL_FAMILIES


def draft_owns_paged_kv_pool(config) -> bool:
    """Whether the draft's own KV adds PAGE regions to the target's blocks.

    `draft_owns_kv_pool`, less a draft whose KV lives in the window ring
    (`dspark_window_ring`): that one rides the target's state slots and
    checkpoint images, and publishes no PAGE region of its own.
    """
    from atom.spec_decode.dspark_window_ring import dspark_window_ring

    return draft_owns_kv_pool(config) and dspark_window_ring(config) is None


@dataclass(frozen=True)
class DraftKvPoolSpec:
    """The pool a draft declares of its own, as the draft class's
    `kv_pool_spec`; None there is the generic SHUFFLE pool in the target's DCP
    group.

    Declaring one says the draft sits outside the DCP group, so every rank
    stores every position a target block id covers. An entry is then
    `block_size * dcp` tokens, which only the FLASH order reads, and the block
    is the scheduler's, the unit the target's block tables count in. The
    proposer's addressing and the pool's geometry both key on the declaration,
    so they cannot disagree.

    `kv_scale` is the one per-tensor scale K and V are stored at, which
    `DraftKvBuilder` places at bind. Only 1.0 is accepted: the pool has no
    scale planes and nothing loads a scale into it.
    """

    kv_scale: float = 1.0

    def pool_kwargs(self, dcp: int) -> dict:
        """What `make_kv_pool` takes beyond the geometry."""
        return {"blocks_per_entry": dcp, "flash_layout": True}

    def block_size(self, config) -> int:
        """The block the pool is built at, the scheduler's. The target's
        builder may page at a kernel page instead (MLA's ATOM_MLA_PAGE_SIZE),
        which a block id does not count in."""
        return config.kv_cache_block_size

    def entry_tokens(self, config) -> int:
        """The tokens one entry spans: the pool is built at it, and the draft's
        reader is built for it."""
        dcp = config.decode_context_parallel_size
        return self.block_size(config) * self.pool_kwargs(dcp)["blocks_per_entry"]

    def needs_own_ctx_slots(self, config) -> bool:
        """Whether the target's `slot_mapping` can't address this pool, so
        the target's builder stages the draft's context slots of its own.
        At DCP 1 an entry is one target block and no token is filtered, so
        the target's slots are the draft's, element for element."""
        return self.entry_tokens(config) != self.block_size(config)


def draft_kv_dtype(config) -> torch.dtype:
    """The dtype a draft's own pool stores K and V in, the configured KV
    cache dtype: the pool is built in it, and the draft's reader is built for
    it."""
    return kv_cache_torch_dtype(config.kv_cache_dtype)


def draft_kv_builder(model_runner, draft_hf, model):
    """The KV builder a draft needs of its own, or None if it needs none.

    A draft is not an attention flavor; it is a model that has one. So the
    flavor comes from the draft's own config through the same selector the
    target uses, and the family table (`selector.DRAFT_POOL_FAMILIES`) says
    whether a draft of its flavor caches into a pool of its own. Where it does
    not, the runner never sees a draft builder at all.

    Which is why speculative decoding imports no attention anywhere: adding a
    flavor is a table entry and a `make_kv_pool` on that backend.

    `model` is the built draft; its `kv_pool_spec` (None, or undeclared as on
    Eagle3, is the generic pool) adds to the pool's kwargs.
    """
    spec = getattr(model, "kv_pool_spec", None)
    if spec is not None and spec.kv_scale != 1.0:
        raise ValueError(
            f"{type(model).__name__} declares a KV scale of {spec.kv_scale}; a "
            "draft's own pool is stored at a unit scale only, since it has no "
            "scale planes and nothing loads a scale into it"
        )

    from atom.utils.selector import DRAFT_POOL_FAMILIES, attn_family, get_attn_backend

    family = attn_family(draft_hf)
    if family not in DRAFT_POOL_FAMILIES:
        if spec is not None:
            raise ValueError(
                f"{type(model).__name__} declares a KV pool of its own, but its "
                f"attention family {family} cannot own a draft pool"
            )
        return None
    backend = get_attn_backend(family)

    if spec is not None:
        from atom.spec_decode.dspark_window_ring import dspark_window_ring

        ring = dspark_window_ring(model_runner.config)
        if ring is not None:
            return DraftRingKvBuilder(model_runner, ring, kv_scale=spec.kv_scale)

    if spec is None:
        spec_kwargs, block_size, kv_scale = {}, None, None
    else:
        dcp = model_runner.config.decode_context_parallel_size
        spec_kwargs = spec.pool_kwargs(dcp)
        block_size = spec.block_size(model_runner.config)
        kv_scale = spec.kv_scale
    make_pool = partial(
        backend.make_kv_pool,
        draft_hf,
        world_size=model_runner.world_size,
        # settled once, by `Config`
        kv_dtype=kv_cache_torch_dtype(
            model_runner.config.speculative_config.draft_kv_dtype
        ),
        **spec_kwargs,
    )
    # A way to build it, not the pool: how many rows it has is the walk's to
    # say, and this runs from the proposer's `__init__` -- `build_drafter`
    # still running, `runner.drafter` not yet set, nothing to walk.
    from atom.spec_decode.draft_window import draft_window

    window = draft_window(model_runner.config)
    if window is not None:
        # A sliding-window draft keeps only its window, as per-request state.
        from atom.spec_decode.draft_window_state import DraftWindowStateBuilder

        return DraftWindowStateBuilder(
            model_runner, make_pool, window, block_size=block_size, kv_scale=kv_scale
        )
    return DraftKvBuilder(
        model_runner, make_pool, block_size=block_size, kv_scale=kv_scale
    )


def stage_draft_state_builder(model_runner):
    """The builder holding the draft's per-request state on this stage, None
    where the draft keeps none; a PP stage without the draft declares the same
    state with no pool."""
    from atom.spec_decode.draft_window import draft_window

    window = draft_window(model_runner.config)
    if window is None:
        return None
    builder = getattr(model_runner, "draft_kv_builder", None)
    if builder is None:
        from atom.spec_decode.draft_window_state import DraftWindowStateBuilder

        builder = model_runner.draft_kv_builder = DraftWindowStateBuilder(
            model_runner, None, window
        )
    return builder


class DraftKvBuilder(PoolRowsMixin):
    """A draft model's own KV pool, riding the target model's block ids.

    Implements the subset of `AttentionMetadataBuilder` hooks ModelRunner
    consults for sizing and per-module binding, so a draft that cannot share
    the target's pool fits the builder protocol without leaking into the
    target's builder. It does NOT drive prepare_decode/prepare_prefill; it
    piggybacks on the target builder's metadata flow during propose.

    It knows nothing about attention: the caller that resolved the draft's
    flavor hands over a way to build the pool. What is left is the part that is
    genuinely about being a draft -- its blocks are the target's blocks,
    re-paged at its own block size.

    `block_size` is the block the pool is built at; None takes the target
    builder's, which does not exist yet when this is constructed.

    `kv_scale` is the per-tensor scale the draft's `kv_pool_spec` declares;
    None, for a draft that declares no spec, binds the pool's own fp8 scale
    planes instead.
    """

    def __init__(
        self,
        model_runner,
        make_pool,
        block_size: int | None = None,
        kv_scale: float | None = None,
    ):
        self.model_runner = model_runner
        self._make_pool = make_pool
        self._block_size = block_size
        self._kv_scale = kv_scale
        # The declared scale, shared by every layer: a one-element fp32 tensor
        # because both `reshape_and_cache_flash` and `unified_attention` take
        # it as a device pointer. Built at the first bind, never in a forward.
        self._kv_scale_tensor = None
        self._kv_pool = None
        self.num_blocks = 0  # set in allocate_kv_cache_tensors

    @property
    def kv_pool(self):
        """The pool, built at the row count the walk found.

        On demand because the runner cannot reach the draft model
        (`runner.drafter`) at `__init__`; every reader is a sizing or binding
        step, which all run after it can. The count is the walk's and not
        `num_hidden_layers`, or the pool is sized off one number and addressed
        by another.

        Indexed and not `.get(..., 0)`: this builder exists because the flavor
        owns a pool, so no rows is a contradiction, and a pool of none prices
        at zero and binds nothing -- a draft running on no KV at all. The
        `KeyError` is the one `pool_rows` promises.

        On demand is also what makes the block reachable, and it is the target
        builder's: `_propose` hands the draft the target's block tables, and the
        draft's kernels take the block off the cache they were bound to, so a
        block of its own would address one page with an id that counted
        another. There is nowhere in a draft to convert between the two -- it
        has no metadata of its own. The builder is constructed before the
        target builder, which is why this is read here and not bound earlier.
        """
        if self._kv_pool is None:
            layers = self.row_counts()[DRAFT_KV_ROWS]
            block_size = self._block_size
            if block_size is None:
                block_size = self.model_runner.attn_metadata_builder.block_size
            self._kv_pool = self._make_pool(
                layers=layers,
                target_block_size=block_size,
            )
        return self._kv_pool

    def invalidate_pool_rows(self) -> None:
        """Drop the pool with the walk that sized it, so the two cannot part."""
        super().invalidate_pool_rows()
        self._kv_pool = None

    def sub_pool_specs(self) -> list[SubPoolSpec]:
        """`page_pool` puts the draft in the target's entry class, so the two
        contributions sum into one per-block cost instead of a second pool."""
        return [page_pool(self.kv_pool.entry_bytes)]

    def paged_pool_bytes(self, blocks: int) -> int:
        """The draft's share of the runner's one paged allocation.

        The same `entry_bytes` `sub_pool_specs` adds to the target's, so the
        draft's region is exactly what the block budget already charged for
        it -- which is what "riding the target's block ids" costs.
        """
        return self.kv_pool.pool_bytes(blocks)

    def allocate_kv_cache_tensors(self, *, blocks: int, buf) -> dict:
        """Back the draft's pool from its region. Nothing for the runner to
        setattr: the pool is this builder's, and its hooks below are the only
        readers.

        One entry per scheduler block, the count the target was built at --
        that is what riding the target's block ids means.
        """
        runner = self.model_runner
        pool = self.kv_pool
        # `blocks` counts SCHEDULER blocks -- it is the budget `paged_pool_bytes`
        # charged per -- and one entry answers one of them, so the block the
        # pool took has to be that one too. It took the target builder's, which
        # makes this the check that the target's and the scheduler's agree.
        # Raised and not asserted because `python -O` drops what it does not
        # run, and a short pool reads the next request's page rather than fault.
        if pool.block_size != runner.block_size:
            raise ValueError(
                f"the draft's blocks are {pool.block_size} tokens and the "
                f"scheduler's {runner.block_size}; a draft is allocated one "
                "entry per scheduler block and indexed by the target's block "
                "tables, so all three are one number"
            )
        self.num_blocks = blocks
        pool.allocate(blocks, runner.device, buf=buf)
        logger.info(
            "Allocated draft KV pool: %d blocks, %d B per block entry, "
            "%d B of the paged allocation",
            blocks,
            pool.entry_bytes,
            pool.pool_bytes(blocks),
        )
        return {}

    def release_kv_pools(self) -> None:
        # The field, not the property: releasing one nobody built would build it.
        if self._kv_pool is not None:
            self._kv_pool.release()

    def _pooled_models(self) -> list:
        """The draft's, and only the draft's -- this pool exists precisely
        because that model could not share the target's."""
        return [self.model_runner.drafter.model]

    def _module_kinds(self, module) -> tuple:
        """One row space, the draft's own KV rows."""
        is_paged = (
            hasattr(module, "base_attention")
            and hasattr(module, "use_mla")
            and not module.use_mla
        )
        return (DRAFT_KV_ROWS,) if is_paged else ()

    def build_kv_cache_tensor(self, module):
        """Bind one of the draft's attention modules to its own pool.

        Returns None for anything this pool does not hold, so ModelRunner falls
        through to the target builder.
        """
        if DRAFT_KV_ROWS not in self._module_kinds(module):
            return None
        runner = self.model_runner
        pool = self.kv_pool
        idx = self.pool_rows[DRAFT_KV_ROWS][module]
        if pool.flash_layout:
            k_cache, v_cache = pool.fa_views(idx)
        else:
            k_cache, v_cache = pool.kv_views(idx)
        # A layer's reader may be built for one entry width and dtype; a view
        # of any other would be read at the wrong stride, with no error.
        check_cache = getattr(module, "check_cache", None)
        if check_cache is not None:
            check_cache(k_cache, v_cache)
        if self._kv_scale is not None:
            if self._kv_scale_tensor is None:
                self._kv_scale_tensor = torch.full(
                    (1,), self._kv_scale, dtype=torch.float32, device=k_cache.device
                )
            module.k_scale = module.v_scale = self._kv_scale_tensor
        elif pool.scale_fields:  # the layout's, as the target binder asks
            module.k_scale, module.v_scale = pool.scale_views(idx)
        module.max_model_len = runner.config.max_model_len
        module.k_cache = k_cache
        module.v_cache = v_cache
        return KVCacheTensor(
            layer_num=module.layer_num,
            k_cache=k_cache,
            v_cache=v_cache,
            # Per-tensor scales are immutable model constants. The compute
            # module keeps them, while a serialized KV page owns only its
            # per-page data, including scale planes on layouts that have them.
            k_scale=(
                None if self._kv_scale is not None else getattr(module, "k_scale", None)
            ),
            v_scale=(
                None if self._kv_scale is not None else getattr(module, "v_scale", None)
            ),
        )

    def get_kv_transfer_tensors(self):
        from atom.kv_transfer.disaggregation.types import KVTransferTensors

        pool, rows = self.kv_pool, self.pool_rows[DRAFT_KV_ROWS]
        modules = sorted(rows, key=rows.get)
        return KVTransferTensors(
            # Described by its pool like the target's, under a namespace of its
            # own: its rows sit in the same block ids.
            pages=pool.transfer_pages(
                "draft",
                "draft",
                [m.layer_num for m in modules],
                # Each binding declares the page it reads its cache in.
                [
                    pool.block_size if m.page_tokens is None else m.page_tokens
                    for m in modules
                ],
            ),
            # A paged MHA/GQA draft is a per-rank shard. Appending it to an
            # otherwise replicated target must disable whole-object collapse.
            tp_replication_factor=1,
        )


@cache
def _ring_tag_writer():
    """`dspark_fused_prep.write_ring_tags`, imported once: it needs Triton,
    which this module does not."""
    from atom.spec_decode.dspark_fused_prep import write_ring_tags

    return write_ring_tags


def gather_context_rows(
    rows: np.ndarray, taps: Sequence[torch.Tensor], *others: torch.Tensor
) -> tuple:
    """``rows`` of the target's ``taps`` and of each of ``others``, for a context
    write that computes no other row. They come in runs, one a request or checkpoint
    image. A single run is a view of each tap, left for the model to join; several
    are joined here. Either way the rows are copied once."""
    runs = np.split(rows, np.flatnonzero(np.diff(rows) != 1) + 1)
    cuts = [slice(int(run[0]), int(run[-1]) + 1) for run in runs]
    if len(cuts) == 1:
        return [t[cuts[0]] for t in taps], *(x[cuts[0]] for x in others)
    # At least as long as the step, and filled from the front: at the length of `rows`
    # alone the block would leave the allocator a segment more at every new high.
    length, width = max(len(rows), len(taps[0])), sum(t.shape[-1] for t in taps)
    joined = taps[0].new_empty(length, width)[: len(rows)]
    for cut, part in zip(cuts, joined.split([len(run) for run in runs]), strict=True):
        torch.cat([t[cut] for t in taps], dim=-1, out=part)
    return [joined], *(torch.cat([x[cut] for cut in cuts]) for x in others)


class DraftRingKvBuilder(DraftKvBuilder):
    """A sliding-window draft whose KV lives in the window ring
    (`dspark_window_ring`), which the target's builder allocates in its state
    slots (`runner.dspark_ring_kv`).

    It charges the paged pool nothing and publishes no PAGE region: the ring
    is sized by slots, and moves with the KDA checkpoint images. What is left
    is binding each draft layer to its K and V planes, paged at the ring's
    page for the block read, and the draft's two writes into the ring
    (`write_context`, `prepare_block`), which `DSparkProposer` binds once at
    load. The ring's per-step plan is the target builder's
    (`WindowRingPlanner`, ``attn_metadata_builder.ring_planner``).
    """

    def __init__(self, model_runner, ring, kv_scale: float = 1.0):
        super().__init__(model_runner, make_pool=None, kv_scale=kv_scale)
        self.ring = ring

    @property
    def kv_pool(self):
        raise RuntimeError("the DSpark window ring has no paged pool")

    def sub_pool_specs(self) -> list[SubPoolSpec]:
        return []

    def paged_pool_bytes(self, blocks: int) -> int:
        return 0

    def allocate_kv_cache_tensors(self, *, blocks: int, buf) -> dict:
        self.num_blocks = blocks
        return {}

    def release_kv_pools(self) -> None:
        pass

    def build_kv_cache_tensor(self, module):
        if DRAFT_KV_ROWS not in self._module_kinds(module):
            return None
        runner = self.model_runner
        layer = self.pool_rows[DRAFT_KV_ROWS][module]
        if layer >= self.ring.layers:
            raise ValueError(
                f"draft layer row {layer} past the window ring's {self.ring.layers}"
            )
        kv = getattr(runner, "dspark_ring_kv", None)
        if kv is None:
            raise RuntimeError(
                "the DSpark window ring is allocated in the target's state slots "
                "by the Kimi-K3 MLA/GDN builders; "
                f"{type(runner.attn_metadata_builder).__name__} allocated none"
            )
        if layer == 0:
            # Load the context tag write's kernel now: no warmup or capture
            # pass writes context, so the first request would pay it. One row
            # with no slot: only the dump element is written.
            one = torch.full((1,), -1, dtype=torch.int64, device=kv.device)
            _ring_tag_writer()(runner.dspark_ring_tag_store, one, one + 1)
        k_cache, v_cache = self.ring.kv_page_view(kv, layer)
        check_cache = getattr(module, "check_cache", None)
        if check_cache is not None:
            check_cache(k_cache, v_cache)
        if self._kv_scale_tensor is None:
            self._kv_scale_tensor = torch.full(
                (1,), self._kv_scale, dtype=torch.float32, device=k_cache.device
            )
        module.k_scale = module.v_scale = self._kv_scale_tensor
        module.max_model_len = runner.config.max_model_len
        module.k_cache = k_cache
        module.v_cache = v_cache
        return KVCacheTensor(
            layer_num=module.layer_num,
            k_cache=k_cache,
            v_cache=v_cache,
            k_scale=module.k_scale,
            v_scale=module.v_scale,
        )

    def get_kv_transfer_tensors(self):
        from atom.kv_transfer.disaggregation.types import KVTransferTensors

        return KVTransferTensors()

    def write_context(self, model, taps, positions, kw, forward_context, n) -> None:
        """`DSparkProposer.compute_draft_kv` under the ring.

        The target's builder staged the plan with the forward: midstep images'
        rings are copied first, then only each request's last ``R`` rows are
        projected and written into its live ring, plus each midstep image's own
        window into the image's slot, and the written ring slots are tagged
        with their positions. No PCP row split reaches here (PCP is refused).
        """
        del kw, n
        runner = self.model_runner
        planner = runner.attn_metadata_builder.ring_planner
        num_rows = positions.shape[0]
        scheduled_bs = forward_context.context.scheduled_bs
        plan = planner.take()
        planner.copy_slots(
            runner.dspark_ring_kv, runner.dspark_ring_tag, plan["ckpt_pairs"]
        )
        ctx = runner.forward_vars["draft_ctx_slots"]
        rows, extra = plan["rows"], plan["ckpt_toks"]
        if rows is None and (extra is None or not len(extra)):
            slots = ctx.gpu[:num_rows]
        else:
            idx = np.arange(num_rows, dtype=np.int64) if rows is None else rows
            host_slots = ctx.np[idx]
            if extra is not None and len(extra):
                idx = np.concatenate([idx, extra])
                host_slots = np.concatenate([host_slots, plan["ckpt_slots"]])
            if not len(idx):
                return
            dev = positions.device
            slots = torch.from_numpy(host_slots).pin_memory().to(dev, non_blocking=True)
            taps, positions = gather_context_rows(idx, taps, positions)
        with record_function(f"draft_kv_ring[bs={scheduled_bs} tok={num_rows}]"):
            model.write_context_kv(taps, positions, slots)
            _ring_tag_writer()(runner.dspark_ring_tag_store, slots, positions)

    def prepare_block(
        self, model, anchor_positions, block_positions, slots, scheduled_bs: int
    ) -> None:
        """The block's ring slots and per-row tables
        (`KimiK3DSparkGQASWA.prepare_ring_block`), outside any recording."""
        runner = self.model_runner
        running_bs = anchor_positions.shape[0]
        model.prepare_ring_block(
            runner.forward_vars["draft_window_ring_rows"].gpu[:running_bs],
            anchor_positions,
            block_positions,
            slots,
            scheduled_bs,
            runner.dspark_ring_tag[0],
            runner.dspark_ring_tag_store,
        )
