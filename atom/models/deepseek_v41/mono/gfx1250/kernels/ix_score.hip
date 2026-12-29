// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Adapted from ROCm/aiter, pa_mqa_logits_mxfp4_gfx1250_h32.cuh.
// H32 NATURAL decode only. Use AITER's layout and reduction
// helpers. Keep the two launch shapes separate from AITER's registry.
//
// On a full layer a CTA shares each tile across six query rows. Wave 0
// issues the entire 64-key payload and wave 1 issues its scale plane.
// A single TDM per wave lets us keep the next two tiles in flight. On a
// reindex layer one wave gathers eight candidate blocks for a single row.
// Non-temporal reads leave cache space for logits and subsequent selection.
#include "pa_mqa_logits_mxfp4.h"
#include <cstddef>
#include <opus/dtypes.hpp>

// Keep the HIP descriptor in sync with ix_native._Score. If AITER
// changes this ABI the host loader can still use the stock scorer.
static_assert(sizeof(mqa_logits_mxfp4_kargs) == 128);
static_assert(offsetof(mqa_logits_mxfp4_kargs, bt_stride) == 88);
static_assert(offsetof(mqa_logits_mxfp4_kargs, weight_scale) == 108);
static_assert(offsetof(mqa_logits_mxfp4_kargs, kv_last_row) == 120);

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1250__)
#include "pa_mqa_logits_mxfp4_gfx1250_common.cuh"

namespace opus_logits::gfx1250 {
constexpr int lds_byte(int row, int block) {
    // Pad each pair of 64-byte keys by one 16-byte LDS bank group.
    return row * 64 + block * 16 + (row / 2) * 16;
}
constexpr int lds_scale_byte(int row) { return 4608 + 4 * row; }

template <bool Gather, bool Adaptive = false>
__global__ __launch_bounds__(Gather ? 32 : 64, 1) void ix_logits(mqa_logits_mxfp4_kargs k) {
    using D_BYTE = opus::u8_t;
    using D_SCALE = int;
    using D_WEIGHT = opus::dtypes::bf16;
    using Mma = opus::wmma<opus::fp4_t, opus::fp4_t, float, 32, 16, 128, 32>;
    Mma mma;
    constexpr int R = Gather ? 1 : 3, NT = 4, EC = 16, WAVE = 32, PACK_W = 8;
    constexpr int DW = 4, GRP_DW = 4, TK = 64, STAGES = 3, STAGE_BYTES = 4864;
    __shared__ __attribute__((aligned(16))) D_BYTE smem_buf[STAGES * STAGE_BYTES];
    const int tid = opus::thread_id_x();
    const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE);
    const int lane = tid % WAVE;
    const int lane_m0 = lane % 16;
    const int lane_g = lane / 16;

    int num_rows = k.num_rows;
    float weight_scale = k.weight_scale;
    int tpb_shift = k.tpb_shift;
    pin_sgpr(num_rows);
    pin_sgpr(weight_scale);
    pin_sgpr(tpb_shift);

    mqa_work wk;
    if constexpr (Gather) {
        // The dense candidate table binds precisely one independent row
        // per sequence. Empty chunks and padding do not issue any loads.
        if constexpr (Adaptive) {
            // At ~288 rows a dense set of 2048 blocks benefits from 16
            // splits. More dispersed reads are better with 14 in flight.
            // In gather mode query_start_loc is otherwise unused. Sample
            // the original lengths at both ends on replay. The decision
            // is grid-uniform and only affects how the row is divided.
            int id = blockIdx.x;
            const int *src = k.ptr_query_start_loc;
            bool dense = __builtin_amdgcn_readfirstlane(
                int(max(src[0], src[k.num_rows - 1]) <= 128 * 1024 + 8));
            if (!dense && id >= 14 * k.num_rows) {
                return;
            }
            int row = __builtin_amdgcn_readfirstlane(dense ? id / 16 : id / 14);
            int part = __builtin_amdgcn_readfirstlane(dense ? id % 16 : id % 14);
            int tiles = __builtin_amdgcn_readfirstlane((k.ptr_row_ends[row] + 63) / 64);
            int lo = dense ? part * tiles / 16 : part * tiles / 14;
            int hi = dense ? (part + 1) * tiles / 16 : (part + 1) * tiles / 14;
            if (lo == hi) {
                return;
            }
            wk = {row, row, 1, lo, hi - lo, hi - lo};
            pin_sgpr(wk.row_id);
            pin_sgpr(wk.batch_id);
            wk.chunk_start = __builtin_amdgcn_readfirstlane(wk.chunk_start);
            wk.chunk_count = __builtin_amdgcn_readfirstlane(wk.chunk_count);
            wk.chunk_max = __builtin_amdgcn_readfirstlane(wk.chunk_max);
        } else {
            const int parts = k.prefill_parts;
            const int row = blockIdx.x / parts, part = blockIdx.x % parts;
            const int tiles = (k.ptr_row_ends[row] + 63) / 64;
            const int lo = part * tiles / parts, hi = (part + 1) * tiles / parts;
            if (lo == hi) {
                return;
            }
            wk = {row, row, 1, lo, hi - lo, hi - lo};
            pin_sgpr(wk.row_id);
            pin_sgpr(wk.batch_id);
            pin_sgpr(wk.chunk_start);
            pin_sgpr(wk.chunk_count);
            pin_sgpr(wk.chunk_max);
        }
    } else {
        // Each lane reads two sequences. A proportional split keeps a
        // single long request from extending the tail of the entire
        // batch. The bounds are recomputed from device data on replay.
        const int seqs = k.num_seqs;
        const int u = 2 * lane;
        const int row0 = k.ptr_query_start_loc[min(u, seqs)];
        const int row1 = k.ptr_query_start_loc[min(u + 1, seqs)];
        const int row2 = k.ptr_query_start_loc[min(u + 2, seqs)];
        const int x0 = k.ptr_row_ends[max(0, min(row1, k.num_rows) - 1)];
        const int x1 = k.ptr_row_ends[max(0, min(row2, k.num_rows) - 1)];
        const int n0 = row1 > row0 ? (x0 + TK - 1) / TK : 0;
        const int n1 = row2 > row1 ? (x1 + TK - 1) / TK : 0;
        const int sum = wave32_incl_scan(n0 + n1, lane);
        const int total = __builtin_amdgcn_readlane(sum, 31);
        if (!total) {
            return;
        }
        // Give every sequence one slot, distribute the rest by tile
        // count. Adjacent intervals share the same rounded boundary.
        const float scale = float(k.cta_target - seqs) / total;
        auto cut = [&](int b, int tiles) { return b + int(tiles * scale + 0.5f); };
        const int last = cut(u + 2, sum), mid = cut(u + 1, sum - n1), first = cut(u, sum - n1 - n0);
        unsigned mask = __builtin_amdgcn_ballot_w32(int(blockIdx.x) < last);
        int owner = __ffs(mask) - 1;
        int left = blockIdx.x < mid;
        auto take = [&](int v) { return __builtin_amdgcn_readlane(v, owner); };
        const int b = take(u + 1 - left);
        const int row = take(left ? row0 : row1);
        const int end = take(left ? row1 : row2);
        const int slots = take(left ? mid - first : last - mid);
        const int nt = take(left ? n0 : n1);
        if (nt <= 0 || end > k.num_rows) {
            return;
        }
        // Rotate launches across the sequence's tiles to spread
        // simultaneous loads across physical pages.
        const int part = (int(blockIdx.x) - take(left ? first : mid) + b) % slots;
        int lo = part * nt / slots, hi = (part + 1) * nt / slots;
        if (lo == hi) {
            return;
        }
        wk = {row, b, end - row, lo, hi - lo, hi - lo};
        pin_sgpr(wk.row_id);
        pin_sgpr(wk.batch_id);
        pin_sgpr(wk.chunk_start);
        pin_sgpr(wk.chunk_count);
        pin_sgpr(wk.chunk_max);
    }
    const int chunk_start = wk.chunk_start; // absolute tile index
    const int tile_count = wk.chunk_count;
    const int chunk_max = wk.chunk_max; // the priority's scale
    int batch_id = wk.batch_id;
    pin_sgpr(batch_id);

    // ---- the tile's 64 rows: block table -> plane row, TDM into the LDS ring ----
    // The table through the constant address space so its words come from s_load.
    using bt_scalar_ptr = const int __attribute__((address_space(4))) *;
    auto bt_c = reinterpret_cast<bt_scalar_ptr>(
        reinterpret_cast<__UINTPTR_TYPE__>(k.ptr_block_tables + (size_t)batch_id * k.bt_stride));
    const int tpb_mask = (1 << tpb_shift) - 1;
    // What tile t's issue reads from the table: its entry, or (candidate rows) its 8 page ids --
    // one s_load_dwordx8, the row's table is wave-uniform.
    constexpr int BTW = Gather ? 8 : 1;
    auto bt_words = [&](int t, int (&wds)[BTW]) {
        if constexpr (Gather) {
            opus::static_for<BTW>(
                [&](auto i) { wds[i.value] = bt_c[(chunk_start + t) * 8 + i.value]; });
        } else {
            wds[0] = bt_c[(chunk_start + t) >> tpb_shift];
        }
    };

    // CU scope, not opus's device default (which defeats the L2). Legal only because KV and
    // scales are read-only for the launch: nothing may write the KV cache during the launch.
    using fp4x2 = opus::array<opus::fp4_t, 2>;
    constexpr int TDM_CACHE = opus::tdm_traits::make_cache_policy(
        opus::tdm_traits::load_temporal_hint::non_temporal, opus::tdm_traits::scope::cu);
    using Cache = opus::tdm_traits::cache<TDM_CACHE>;
    using Pad = opus::tdm_traits::padding<fp4x2, 128, 16>;
    using KvWin = opus::tdm<fp4x2, opus::seq<64, 64>, Pad, Cache>;
    using KvsWin = opus::tdm<opus::u8_t, opus::seq<4, 64>, Cache>;
    constexpr opus::u32_t TDM_EXTENT = 1u << 30; // rows; the address moves, the extent clamps
    const int kv_lds_base = static_cast<int>(reinterpret_cast<uintptr_t>(smem_buf));
    const int kvs_lds_base = kv_lds_base + lds_scale_byte(0);
    auto kv_win =
        opus::make_tdm<KvWin>((opus::u32_t)kv_lds_base, reinterpret_cast<const D_BYTE *>(k.ptr_kv),
                              (opus::u32_t)64, TDM_EXTENT, (opus::u64_t)64, 0u, 0u);
    auto kvs_win = opus::make_tdm<KvsWin>((opus::u32_t)kvs_lds_base,
                                          reinterpret_cast<const D_BYTE *>(k.ptr_kv_scale),
                                          (opus::u32_t)4, TDM_EXTENT, (opus::u64_t)4, 0u, 0u);
    // Candidate layers: the planes as [num_pages][512 B] / [num_pages][32 B], one gather of the
    // tile's 8 page ids each. The pad runs on across gathered rows, so the LDS image is the
    // contiguous tile's byte for byte, and the ids need not be sorted.
    constexpr int PAGE_VAL_BYTES = 8 * 64; // 512
    constexpr int PAGE_SCL_BYTES = 8 * 4;  // 32
    using KvgWin =
        opus::tdm<fp4x2, opus::seq<PAGE_VAL_BYTES, 8>, Pad, opus::tdm_traits::gather<32>, Cache>;
    auto kvg_win = opus::make_tdm<KvgWin>(
        (opus::u32_t)kv_lds_base, reinterpret_cast<const D_BYTE *>(k.ptr_kv),
        (opus::u32_t)PAGE_VAL_BYTES, TDM_EXTENT, (opus::u64_t)PAGE_VAL_BYTES, 0u, 0u);
    // Each window's D# at origin 0, built once; a tile's issue patches only what changes -- the
    // global address (or, gathering, the page ids) and the LDS stage.
    const typename KvWin::descriptor kv_d0 = kv_win.make_descriptor();
    const typename KvsWin::descriptor kvs_d0 = kvs_win.make_descriptor();
    typename KvgWin::descriptor kvg_d0 = kvg_win.make_descriptor();
    kvg_d0.set_tile_dim1(8);
    // The pool's last whole 8-row page within a 32-bit row: every gathered id is clamped to it.
    [[maybe_unused]] const opus::u32_t last_page = (k.kv_last_row - (8 - 1)) / 8;
    const opus::u64_t kv_g = reinterpret_cast<opus::u64_t>(k.ptr_kv);
    const opus::u64_t kvs_g = reinterpret_cast<opus::u64_t>(k.ptr_kv_scale);
    // Tile t of the chunk into ring slot `slot`. Nothing is issued past the chunk -- the wait below
    // drains instead -- so a short chunk does not fetch the ring's depth of duplicate tiles.
    int kvs_ring[STAGES][NT / 2];
    auto issue_tile = [&](int t, auto slot_c, const int (&wds)[BTW]) {
        constexpr int slot = decltype(slot_c)::value;
        if (t >= tile_count) {
            return;
        }
        const opus::u32_t stage = (opus::u32_t)(slot * STAGE_BYTES);
        if constexpr (Gather) {
            // The last tile's ids run past the row's window into slots the caller may have
            // padded with anything; clamped into the pool, each reads a real page, whose keys
            // are then never stored. Unsigned, so a negative id clamps too.
            int ids[8];
            opus::static_for<8>([&](auto i) {
                const opus::u32_t id = (opus::u32_t)wds[i.value];
                ids[i.value] = (int)(id < last_page ? id : last_page);
            });
            auto gd = kvg_d0;
            gd.set_lds_addr((opus::u32_t)kv_lds_base + stage);
            gd.groups23.group2 = opus::impl::tdm_sgpr4{ids[0], ids[1], ids[2], ids[3]};
            gd.groups23.group3 = opus::impl::tdm_sgpr4{ids[4], ids[5], ids[6], ids[7]};
            KvgWin::async_load(gd);
            opus::static_for<2>([&](auto uc) {
                constexpr int u = uc.value;
                const int key = u * 32 + lane;
                int pid = ids[0];
                opus::static_for<8>([&](auto i) {
                    int id = ids[i.value];
                    pin_sgpr(id);
                    pid = (key >> 3) == i.value ? id : pid;
                });
                kvs_ring[slot][u] = *reinterpret_cast<const int *>(
                    kvs_g + (size_t)(unsigned)pid * PAGE_SCL_BYTES + (key & 7) * 4);
            });
            return;
        }
        const unsigned row0 =
            ((unsigned(wds[0]) << tpb_shift) + ((chunk_start + t) & tpb_mask)) * TK;
        if (!wave) {
            auto d = kv_d0;
            d.set_lds_addr(kv_lds_base + stage);
            d.set_global_addr(kv_g + (opus::u64_t)row0 * 64);
            KvWin::async_load(d);
        } else {
            auto d = kvs_d0;
            d.set_lds_addr(kvs_lds_base + stage);
            d.set_global_addr(kvs_g + (opus::u64_t)row0 * 4);
            KvsWin::async_load(d);
        }
    };
    auto s_dw = opus::make_smem(reinterpret_cast<D_SCALE *>(smem_buf));
    const int lds_lane_dw = lds_byte(lane_m0, lane_g) / DW;
    auto read_kv = [&](typename Mma::vtype_b(&kv)[NT], int (&kvs)[NT / 2], auto slot_c) {
        constexpr int slot = decltype(slot_c)::value;
        const int stage_dw = slot * STAGE_BYTES / DW;
        opus::static_for<NT / 2>([&](auto uc) {
            constexpr int u = uc.value;
            if constexpr (!Gather) {
                kvs[u] = opus::load<1>(s_dw, stage_dw + lds_scale_byte(u * 2 * 16) / DW + lane)[0];
            } else {
                kvs[u] = kvs_ring[slot][u];
            }
        });
        opus::static_for<NT>([&](auto ntc) {
            constexpr int nt = ntc.value;
            constexpr int base = nt * 1152 / DW;
            opus::static_for<2>([&](auto vc) {
                constexpr int v = vc.value;
                constexpr int imm = v * 2 * 16 / DW;
                auto x = opus::load<GRP_DW>(s_dw, stage_dw + base + imm + lds_lane_dw);
                opus::set_slice(kv[nt], x, opus::number<v * GRP_DW>{},
                                opus::number<(v + 1) * GRP_DW>{});
            });
        });
    };

    // relu x weight summed over the lane's 16 heads, as two independent pk_fma chains joined by
    // one pk_add: one chain of 8 dependent steps stalls at these occupancies.
    // With few rows a NaN key (its scales hold a 0xFF byte), which makes every head of its column
    // NaN, is carried to the logit by one element a lane through the IEEE maximum, and no per-tile
    // test of the key scales is needed. asm, or -fno-honor-nans lets the compiler pick max_num; a
    // VGPR operand, so only at R <= 2 (well under 256 VGPRs).
    constexpr bool NAN_ELEM = Gather;
    auto head_sum = [&](const typename Mma::vtype_c &c, const opus::vector_t<float, EC> &wr) {
        opus::vector_t<float, 2> s2[2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        opus::static_for<EC / 2>([&](auto pc) {
            constexpr int p = pc.value;
            opus::vector_t<float, 2> wv{wr[2 * p], wr[2 * p + 1]};
            opus::vector_t<float, 2> rv{relu_num(c[2 * p]), relu_num(c[2 * p + 1])};
            if constexpr (NAN_ELEM && p == 0) {
                float x = c[0];
                asm volatile("v_maximum_f32 %0, %0, 0" : "+v"(x));
                rv[0] = x;
            }
            s2[p % 2] = rv * wv + s2[p % 2];
        });
        return s2[0] + s2[1]; // (even heads, odd heads): the pair finish adds the halves
    };
    constexpr int LEAD = STAGES - 1; // tiles in flight ahead of the one being computed
    opus::static_for<LEAD>([&](auto sc) {
        if (sc.value < tile_count) {
            int wds[BTW];
            bt_words(sc.value, wds);
            issue_tile(sc.value, sc, wds);
        }
    });
    int pf[BTW]; // the words of the next tile to issue, read one tile ahead
    if (LEAD < tile_count) {
        bt_words(LEAD, pf);
    }
    // ---- this wave's R rows: Q, its scales, the weights, and an out V# a row ----
    // Read after the first tiles' TDM is issued, so the two start-up latencies overlap.
    // A slot past the group's rows runs with its first row's operands and a zero-record V#, so it
    // stores nothing and the CTA's barrier count stays uniform.
    typename Mma::vtype_a q_a[R];
    int q_sc[R];
    opus::vector_t<float, EC> w[R];
    float *out_ptr[R]; // each row's window: base and byte count, uniform (SGPR)
    unsigned out_bytes[R];
    unsigned q_nan_rows = 0; // bit r = row r's q scales hold a NaN (uniform)
    // A row's window and out offset through the constant address space, as the table: s_load.
    // Plain loads here come after a TDM issue, which clang 24 counts as a store to any memory, so
    // they would be global_loads, and the out V# built from them a waterfall loop around each
    // store.
    using row_scalar_ptr = const int __attribute__((address_space(4))) *;
    const auto row_ends =
        reinterpret_cast<row_scalar_ptr>(reinterpret_cast<__UINTPTR_TYPE__>(k.ptr_row_ends));
    const auto out_offsets =
        reinterpret_cast<row_scalar_ptr>(reinterpret_cast<__UINTPTR_TYPE__>(k.ptr_out_offsets));
    opus::static_for<R>([&](auto rc) {
        constexpr int r = rc.value;
        const int slot = wave * R + r;
        const bool ok = slot < wk.group_rows && wk.row_id + slot < num_rows;
        int row = wk.row_id + (ok ? slot : 0);
        pin_sgpr(row);
        int end = ok ? row_ends[row] : 0;
        end = __builtin_amdgcn_readfirstlane(end);

        auto g_q = opus::make_gmem(reinterpret_cast<const D_SCALE *>(
            reinterpret_cast<const D_BYTE *>(k.ptr_q) + (size_t)row * 2048));
        opus::static_for<4>([&](auto vc) {
            constexpr int v = vc.value;
            const int head = lane_m0 + (v >= 2 ? 16 : 0);
            const int block = lane_g + (v % 2 ? 2 : 0);
            auto x = opus::load<GRP_DW>(g_q, (head * 64 + block * 16) / DW);
            opus::set_slice(q_a[r], x, opus::number<v * GRP_DW>{},
                            opus::number<(v + 1) * GRP_DW>{});
        });
        auto g_qs =
            opus::make_gmem(reinterpret_cast<const D_SCALE *>(k.ptr_q_scale) + (size_t)row * 32);
        q_sc[r] = opus::load<1>(g_qs, lane)[0];
        auto g_w =
            opus::make_gmem(reinterpret_cast<const D_WEIGHT *>(k.ptr_weights) + (size_t)row * 32);
        opus::static_for<2>([&](auto hc) {
            constexpr int h = hc.value;
            auto wv = opus::load<PACK_W>(g_w, (h ? 16 : 0) + lane_g * PACK_W);
            opus::static_for<PACK_W>(
                [&](auto jc) { w[r][h * PACK_W + jc.value] = (float)wv[jc.value] * weight_scale; });
        });
        // An offset is >= 0: zero-extended, it needs no wait for its load here, as a sign would.
        const long long base = k.ptr_out_offsets ? (long long)(unsigned)out_offsets[row]
                                                 : (long long)row * k.out_stride;
        out_ptr[r] = k.ptr_out + base;
        out_bytes[r] = (unsigned)(end > 0 ? end : 0) * (unsigned)sizeof(float);
    });

    // Lane h holds head h's four block scales: a row's logits are all NaN if any is 0xFF. Tested
    // after every prologue load is out: tested per row as it loaded, the branch made each row's
    // loads wait for the previous row's scales.
    opus::static_for<R>([&](auto rc) {
        if (__builtin_amdgcn_ballot_w32(e8m0x4_has_nan((unsigned)q_sc[rc.value]))) {
            q_nan_rows |= 1u << rc.value;
        }
    });
    typename Mma::vtype_b kv_b[NT];
    int kvs[NT / 2];
    // Unrolled by the ring depth so every slot index is a compile-time constant (a register ring
    // cannot be indexed at run time without going to scratch).
    for (int tb = 0; tb < tile_count; tb += STAGES) {
        opus::static_for<STAGES>([&](auto sc) {
            constexpr int S = sc.value;
            const int t = tb + S;
            if (t >= tile_count) {
                return; // CTA-uniform
            }
            set_prio_by_progress(tile_count - t, chunk_max);
            // Tile t has landed once at most the tiles issued after it are outstanding. Near the
            // end fewer were issued, and the constant would no longer cover t: drain instead.
            if (tile_count - 1 - t >= LEAD - 1) {
                opus::s_wait_tensorcnt<1>();
            } else {
                opus::s_wait_tensorcnt<0>();
            }
            cta_sync();
            issue_tile(t + LEAD, opus::number<(S + LEAD) % STAGES>{}, pf);
            if (t + LEAD + 1 < tile_count) {
                bt_words(t + LEAD + 1, pf);
            }
            read_kv(kv_b, kvs, sc);
            __builtin_amdgcn_sched_barrier(0);

            // Accumulator j of the tile is n-tile j / R of row j % R. Its partial (the lane's head
            // group) waits for the pair partner, n-tile nt ^ 1, and the odd one finishes the pair:
            // row r's keys 32u + lane, in out[r][u].
            float out[R][NT / 2];
            constexpr bool FIN_ASM = Gather;
            opus::vector_t<float, 2> part[R][NT];
            auto finish = [&](auto jc, opus::vector_t<float, 2> v) {
                constexpr int j = decltype(jc)::value, nt = j / R, r = j % R;
                part[r][nt] = v;
                if constexpr (nt % 2 == 1) {
                    out[r][nt / 2] = pair_head_reduce(pair_sum<FIN_ASM>(part[r][nt - 1]),
                                                      pair_sum<FIN_ASM>(part[r][nt]));
                }
            };
            constexpr int A = NT * R;
            auto wmma_j = [&](auto jc) {
                constexpr int j = decltype(jc)::value, nt = j / R, r = j % R;
                return mma(q_a[r], kv_b[nt], q_sc[r], kvs[nt / 2], opus::number<0>{},
                           opus::number<nt % 2>{});
            };
            auto epilogue_j = [&](auto jc, const typename Mma::vtype_c &c) {
                constexpr int r = decltype(jc)::value % R;
                finish(jc, head_sum(c, w[r]));
            };
            // Pipelined by pairs: pair m's two WMMAs, then pair m-1's two epilogues, each step
            // fenced so the WMMAs lead. A relu then never sits right behind the WMMA it reads, and
            // the two epilogues' dependent chains interleave, which one epilogue alone cannot do.
            typename Mma::vtype_c c0 = wmma_j(opus::number<0>{}), c1 = wmma_j(opus::number<1>{});
            opus::static_for<A / 2 - 1>([&](auto mc) {
                constexpr int m = mc.value + 1;
                __builtin_amdgcn_sched_barrier(0);
                typename Mma::vtype_c n0 = wmma_j(opus::number<2 * m>{});
                typename Mma::vtype_c n1 = wmma_j(opus::number<2 * m + 1>{});
                __builtin_amdgcn_sched_barrier(0);
                epilogue_j(opus::number<2 * m - 2>{}, c0);
                epilogue_j(opus::number<2 * m - 1>{}, c1);
                c0 = n0;
                c1 = n1;
            });
            __builtin_amdgcn_sched_barrier(0);
            epilogue_j(opus::number<A - 2>{}, c0);
            epilogue_j(opus::number<A - 1>{}, c1);
            // The stores go after the tile's compute, not as each pair finishes: a store's data
            // registers are the accumulator's, the next WMMA rewrites them, and that waits on the
            // store reading them out (s_wait_xcnt) -- behind the HBM write queue.
            const int tile_off = (chunk_start + t) * TK + lane;
            // NaN back where max_num dropped it: lane L of out[r][u] is key 32u + L, whose scale
            // dword is kvs[u] in the same lane. With few rows the keys' NaN rode the relu and only
            // a NaN q row is left; with many rows only a sequence's first compressed row (or a NaN
            // q row) takes the branch.
            {
                bool kff[NT / 2];
                opus::static_for<NT / 2>([&](auto uc) {
                    kff[uc.value] = NAN_ELEM ? false : e8m0x4_has_nan((unsigned)kvs[uc.value]);
                });
                auto restore = [&]() {
                    opus::static_for<R>([&](auto rc) {
                        opus::static_for<NT / 2>([&](auto uc) {
                            const bool nan = kff[uc.value] || ((q_nan_rows >> rc.value) & 1u);
                            out[rc.value][uc.value] = std::bit_cast<float>(
                                nan ? 0x7fc00000u
                                    : std::bit_cast<unsigned>(out[rc.value][uc.value]));
                        });
                    });
                };
                if constexpr (NAN_ELEM) {
                    if (q_nan_rows) {
                        restore();
                    }
                } else {
                    unsigned kany = q_nan_rows;
                    opus::static_for<NT / 2>(
                        [&](auto uc) { kany |= __builtin_amdgcn_ballot_w32(kff[uc.value]); });
                    if (kany) {
                        restore();
                    }
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            opus::static_for<R>([&](auto rc) {
                constexpr int r = rc.value;
                // A window-sized V#: the hardware's range check masks the tail.
                auto g_out = opus::make_gmem(out_ptr[r], out_bytes[r]);
                opus::static_for<NT / 2>([&](auto uc) {
                    constexpr int u = uc.value;
                    g_out.template store<1>(out[r][u], tile_off + u * 2 * 16);
                });
            });
            __builtin_amdgcn_sched_barrier(0);
        });
    }
}

} // namespace opus_logits::gfx1250

#else
namespace opus_logits::gfx1250 {
template <bool Gather, bool Adaptive = false> __global__ void ix_logits(mqa_logits_mxfp4_kargs) {}
} // namespace opus_logits::gfx1250
#endif
using namespace opus_logits::gfx1250;
extern "C" int ix_score(const mqa_logits_mxfp4_kargs *args, hipStream_t stream, int n) {
    auto k = *args;
    if (k.num_rows != n) {
        return hipErrorInvalidValue;
    }
    if (k.ptr_out_offsets) {
        if (k.num_seqs < 1 || k.num_seqs > 64 || k.cta_target < k.num_seqs) {
            return hipErrorInvalidValue;
        }
        int grid = k.cta_target;
        ix_logits<false><<<grid, 64, 0, stream>>>(k);
    } else if (k.prefill_parts == 14 && k.ptr_query_start_loc) {
        ix_logits<true, true><<<n * 16, 32, 0, stream>>>(k);
    } else {
        ix_logits<true><<<n * k.prefill_parts, 32, 0, stream>>>(k);
    }
    return hipGetLastError();
}
