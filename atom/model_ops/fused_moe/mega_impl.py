# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The AITER MegaMoE implementation the Mega method (``MegaMxfp4MoEMethod``) and
``MegaFusedExperts`` run, one object each, picked once by ``mega_impl_for``:
``MegaV2`` (MegaMoEV2) here, ``MegaInternode`` (MegaMoEInternode, gfx950
two-node EP16) in ``megamoe_internode_experts``. The method and the experts ask
it for what differs between them; the code behind each lives with its kernel's
wrapper, imported when called, so loading this module (``atom.model_ops.moe``
does) loads neither.
"""


class MegaV2:
    """AITER MegaMoEV2 as the implementation behind the Mega method and
    ``MegaFusedExperts`` on every Mega EP launch but gfx950 two-node EP16, which
    runs ``MegaInternode``."""

    # Its kernels add the layer's shared expert (`attach_mega_shared_expert`).
    takes_shared_in = True

    def validate(self, moe) -> None:
        """Any sharding the Mega method takes."""

    def init_method(self, method) -> None:
        """Nothing beyond the Mega method's own setup."""

    def on_create_weights(self, layer) -> None:
        from atom.model_ops.fused_moe.flydsl_mega_experts import register_mega_layer

        # The large-input route gives each layer id its own protocol slot.
        register_mega_layer(layer)

    def prepare_weights(self, layer) -> None:
        from atom.model_ops.fused_moe.flydsl_mega_experts import build_mega_weights

        build_mega_weights(layer)

    def routed_expert_copies(self, layer) -> dict:
        """Mega's own copies (``build_mega_weights``): the parameters are
        released. On gfx950 these are the bytes the FlyDSL path's shuffle
        writes too (aiter's ``shuffle_weight`` / ``shuffle_scale``, gate / up
        interleaved, 16x16 tiles); on gfx1250 they are not."""
        return {
            "w13_weight": layer._mega_w1,
            "w13_weight_scale": layer._mega_w1_scale,
            "w2_weight": layer._mega_w2,
            "w2_weight_scale": layer._mega_w2_scale,
        }

    def shared_stream_allowed(self, moe, layer, *, model_dim, inter_dim, quant):
        """MegaMoEV2's fused small- and large-input kernels keep every CTA
        resident and wait on the peer ranks; a shared-expert kernel holding CUs
        on one rank next to them deadlocks the group (EP4 V4.1-Flash hung in
        decode-graph warm-up and serving). Its staged route does not wait so,
        and a layout AITER does not fuse takes only that one. The layout is the
        one ``MegaFusedExperts`` builds its instances for."""
        from atom.model_ops.fused_moe.flydsl_mega_experts import (
            mega_act,
            mega_builds_fused_route,
            mega_swiglu_limit,
        )

        return not mega_builds_fused_route(
            world_size=moe.ep_size,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=moe.num_experts,
            topk=moe.experts_per_token,
            quant=quant,
            swiglu_limit=mega_swiglu_limit(layer),
            act=mega_act(layer),
        )

    def run(
        self,
        fused_experts,
        hidden_states,
        topk_weights,
        topk_ids,
        *,
        num_experts,
        activation,
    ):
        from atom.model_ops.fused_moe.flydsl_mega_experts import run_mega_v2

        return run_mega_v2(
            fused_experts,
            hidden_states,
            topk_weights,
            topk_ids,
            num_experts=num_experts,
            activation=activation,
        )

    def m_tile(self, route, rows_per_rank: int) -> int | None:
        from atom.model_ops.fused_moe.flydsl_mega_experts import mega_v2_m_tile

        return mega_v2_m_tile(route, rows_per_rank)


MEGA_V2 = MegaV2()


def mega_impl_for(config):
    """The MegaMoE implementation the Mega method runs under ``config``:
    MegaMoEInternode on gfx950 two-node EP16 (``is_internode_mega``), else
    MegaMoEV2."""
    from atom.config import is_internode_mega

    if is_internode_mega(config):
        from atom.model_ops.fused_moe.megamoe_internode_experts import (
            MEGA_INTERNODE,
        )

        return MEGA_INTERNODE
    return MEGA_V2
