// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Qwen3.8-Flash-Next QSA preprocessing on gfx1250 (MI455X) for a verify batch, from the qkv and index-qk
// projections to the inputs of the indexer scoring and the sparse attention, in one launch: the q / k Gemma RMSNorm
// and partial NeoX mRoPE, the K / V cache writes, the indexer's q RMSNorm and mRoPE, the raw index key (and mRoPE
// position) cache writes, and the pooled group key of every row that closes a group (mean of its four raw keys,
// RMSNorm, mRoPE at the group's first token) into the compressed cache.
//
// A CTA is a (row, part): parts 0-2 take eight query heads each, part 3 the two key and value heads, the indexer
// heads and the raw key, part 4 the group. A group's raw keys from this step are read from the projection output, the older ones from the cache, so
// no CTA reads what another writes.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace qsap {

constexpr int NQH = 24, KVH = 2, D = 256, QS = NQH * D, KVS = KVH * D, QKV = 2 * QS + 2 * KVS;
constexpr int NIH = 4, DI = 128, IQK = (NIH + 1) * DI;
constexpr int HALF = 32;  // half of the 64 rotary dimensions (both the attention and the indexer heads)
constexpr int CR = 4;     // group (compression) ratio
constexpr int NTHR = 256, PARTS = 5;

struct Params {
  const uint16_t* qkv; long qkv_stride;       // [T][QKV] bf16 [gate | q | k | v]
  const uint16_t* iqk; long iqk_stride;       // [T][IQK] bf16 [index q (4 x 128) | raw index k]
  const int64_t* pos; long pos_axis, pos_tok;  // mRoPE positions [axis][token] (axis stride 0 for 1-D)
  const float* qw; const float* kw; float qk_eps;    // attention q / k norm weights (Gemma: x * (1 + w))
  const float* iqw; const float* ikw; float idx_eps; // indexer q / pooled-k norm weights
  const float* cos; const float* sin;          // [max_pos][HALF] attention rotary cache
  const float* icos; const float* isin;        // indexer rotary cache
  int sec_t, sec_h, sec_w, interleaved;        // mRoPE sections
  uint16_t* k_cache; uint16_t* v_cache;        // [slots][KVH][D]
  uint16_t* raw_cache;                         // [slots][DI]
  uint16_t* cmp_cache;                         // [compressed slots][DI]
  int64_t* pos_cache;                          // [slots][3], null for text
  long posc_slot, posc_axis;
  const int* block_tables; long bt_stride; int bt_width; int num_pages; int num_reqs; int page_size;
  const int64_t* slots; const int64_t* cslots; const int* tok2req; const int64_t* lpos;
  long num_slots;
  uint16_t* query;                             // [T][NQH][D]
  uint16_t* index_q;                           // [T][NIH][DI]
};

__device__ __forceinline__ float bf2f(uint32_t b) { return __uint_as_float(b << 16); }
// RNE, NaN quieted: v_cvt_pk_bf16_f32
__device__ __forceinline__ uint32_t f2bf(float f) { return __builtin_bit_cast(uint16_t, (__bf16)f); }
__device__ __forceinline__ float rbf(float f) { return bf2f(f2bf(f)); }

template <int K>
__device__ __forceinline__ float lane_xor(float v) {
  int i = __float_as_int(v);
  if constexpr (K == 16) i = __builtin_amdgcn_permlanex16(i, i, 0x76543210, 0xfedcba98, false, false);
  else i = __builtin_amdgcn_update_dpp(0, i, 0x160 | K, 0xf, 0xf, false);
  return __int_as_float(i);
}
__device__ __forceinline__ float wave_sum(float v) {
  v += lane_xor<16>(v); v += lane_xor<8>(v); v += lane_xor<4>(v); v += lane_xor<2>(v); v += lane_xor<1>(v);
  return v;
}

__device__ __forceinline__ int rope_axis(const Params& p, int f) {
  if (p.interleaved) return (f % 3 == 1 && f < 3 * p.sec_h) ? 1 : (f % 3 == 2 && f < 3 * p.sec_w) ? 2 : 0;
  return f < p.sec_t ? 0 : f < p.sec_t + p.sec_h ? 1 : 2;
}

// One head of N = DIM / 32 contiguous values a lane: Gemma RMSNorm (rounded to bf16), then the partial NeoX
// mRoPE over its first 64 dimensions at the three axis positions pos3 -- cos / sin and each product rounded to
// bf16 as the reference does. The rotary pair (d, d +- 32) sits in lane l ^ (32 / N).
template <int N>
__device__ __forceinline__ void norm_rope(float (&x)[N], const float* w, float eps, const float* cs, const float* sn,
                                          const Params& p, const int64_t (&pos3)[3]) {
  constexpr int DIM = N * 32;
  int l = threadIdx.x & 31;
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < N; ++i) ss += x[i] * x[i];
  float rstd = rsqrtf(wave_sum(ss) / DIM + eps);
#pragma unroll
  for (int i = 0; i < N; ++i) x[i] = rbf(x[i] * rstd * (w[l * N + i] + 1.0f));
  float y[N];
#pragma unroll
  for (int i = 0; i < N; ++i) {
    if constexpr (N == 8) y[i] = lane_xor<4>(x[i]);
    else y[i] = lane_xor<8>(x[i]);
  }
  if (l * N < 2 * HALF) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      int d = l * N + i, f = d % HALF;
      long ps = pos3[rope_axis(p, f)];
      float c = rbf(cs[ps * HALF + f]), s = rbf(sn[ps * HALF + f]);
      float yy = d < HALF ? -y[i] : y[i];
      x[i] = rbf(rbf(x[i] * c) + rbf(yy * s));
    }
  }
}

template <int N>
__device__ __forceinline__ void load_row(float (&x)[N], const uint16_t* src) {
  int l = threadIdx.x & 31;
  if constexpr (N == 8) {
    uint4 v = *(const uint4*)(src + l * 8);
    uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) { x[2 * i] = bf2f(u[i] & 0xffff); x[2 * i + 1] = bf2f(u[i] >> 16); }
  } else {
    uint2 v = *(const uint2*)(src + l * 4);
    x[0] = bf2f(v.x & 0xffff); x[1] = bf2f(v.x >> 16); x[2] = bf2f(v.y & 0xffff); x[3] = bf2f(v.y >> 16);
  }
}

template <int N>
__device__ __forceinline__ void store_row(uint16_t* dst, const float (&x)[N]) {
  int l = threadIdx.x & 31;
  uint32_t u[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) u[i] = f2bf(x[2 * i]) | (f2bf(x[2 * i + 1]) << 16);
  if constexpr (N == 8) *(uint4*)(dst + l * 8) = uint4{u[0], u[1], u[2], u[3]};
  else *(uint2*)(dst + l * 4) = uint2{u[0], u[1]};
}

// (graph padding rows may carry a negative position; their outputs are never read)
__device__ __forceinline__ void token_pos(const Params& p, int t, int64_t (&pos3)[3]) {
#pragma unroll
  for (int a = 0; a < 3; ++a) pos3[a] = max(p.pos[a * p.pos_axis + t * p.pos_tok], (int64_t)0);
}

// the flat cache row of request req's logical position, or -1 past its block table
__device__ __forceinline__ long cache_row(const Params& p, int req, long position) {
  long page = position / p.page_size;
  if (page >= p.bt_width) return -1;
  int phys = p.block_tables[req * p.bt_stride + page];
  if (phys < 0 || phys >= p.num_pages) return -1;
  return (long)phys * p.page_size + position % p.page_size;
}

__global__ __launch_bounds__(NTHR) void qsa_prep(Params p) {
  const int t = blockIdx.x, part = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31;
  const uint16_t* row = p.qkv + t * p.qkv_stride;
  int64_t pos3[3];
  token_pos(p, t, pos3);
  const long slot = p.slots[t];
  const bool store = slot >= 0 && slot < p.num_slots;
  if (part < 3) {
    int h = part * 8 + w;
    float x[8];
    load_row<8>(x, row + QS + h * D);
    norm_rope<8>(x, p.qw, p.qk_eps, p.cos, p.sin, p, pos3);
    store_row<8>(p.query + ((long)t * NQH + h) * D, x);
    return;
  }
  const uint16_t* irow = p.iqk + t * p.iqk_stride;
  if (part == 3 && w < KVH) {  // key heads: norm, mRoPE, cache
    float x[8];
    load_row<8>(x, row + 2 * QS + w * D);
    norm_rope<8>(x, p.kw, p.qk_eps, p.cos, p.sin, p, pos3);
    if (store) store_row<8>(p.k_cache + (slot * KVH + w) * D, x);
  } else if (part == 3 && w == KVH) {  // value heads
    if (store)
#pragma unroll
      for (int c = 0; c < KVS / 256; ++c)
        *(uint4*)(p.v_cache + slot * KVS + c * 256 + l * 8) = *(const uint4*)(row + 2 * QS + KVS + c * 256 + l * 8);
  } else if (part == 3 && w < KVH + 1 + NIH) {  // indexer query heads
    int h = w - KVH - 1;
    float x[4];
    load_row<4>(x, irow + h * DI);
    norm_rope<4>(x, p.iqw, p.idx_eps, p.icos, p.isin, p, pos3);
    store_row<4>(p.index_q + ((long)t * NIH + h) * DI, x);
  } else if (part == 3) {  // raw index key (and its positions)
    if (store) {
      *(uint2*)(p.raw_cache + slot * DI + l * 4) = *(const uint2*)(irow + NIH * DI + l * 4);
      if (p.pos_cache && l < 3) p.pos_cache[slot * p.posc_slot + l * p.posc_axis] = pos3[l];
    }
  } else if (w == 0) {  // part 4: the group this row closes
    const long cslot = p.cslots[t];
    const int req = p.tok2req[t];
    const long end = p.lpos[t];
    if (cslot < 0 || req < 0 || req >= p.num_reqs || end < CR - 1) return;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    int64_t first3[3] = {end - (CR - 1), end - (CR - 1), end - (CR - 1)};
    for (int o = 0; o < CR; ++o) {
      long position = end - (CR - 1 - o);
      int r = t - (CR - 1 - o);
      // this step's rows of a request are consecutive positions
      bool here = r >= 0 && p.tok2req[r] == req && p.lpos[r] == position;
      float x[4] = {0.f, 0.f, 0.f, 0.f};
      if (here) {
        load_row<4>(x, p.iqk + r * p.iqk_stride + NIH * DI);
        if (o == 0 && p.pos_cache) token_pos(p, r, first3);
      } else {
        long cr = cache_row(p, req, position);
        if (cr >= 0) {
          load_row<4>(x, p.raw_cache + cr * DI);
          if (o == 0 && p.pos_cache)
#pragma unroll
            for (int a = 0; a < 3; ++a) first3[a] = p.pos_cache[cr * p.posc_slot + a * p.posc_axis];
        } else if (o == 0 && p.pos_cache) {
          first3[0] = first3[1] = first3[2] = 0;
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] += x[i];
    }
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = rbf(acc[i] / CR);
    norm_rope<4>(x, p.ikw, p.idx_eps, p.icos, p.isin, p, first3);
    store_row<4>(p.cmp_cache + cslot * DI, x);
  }
}

}  // namespace qsap

// ------------------------------------------------------------------ torch binding
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>

namespace {
template <typename T>
T* ptr(const torch::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }
}  // namespace

// wt: q_norm, k_norm, index q_norm, index k_norm (fp32), cos, sin, index cos, index sin (fp32 [max_pos][32])
// caches: k_cache, v_cache [slots * 2][256], raw [slots][128], compressed [cslots][128] (bf16, flat), optional
//   position cache [slots][>=3] int64
// meta: positions, block_tables, slot_mapping, compressed_slot_mapping, token_to_req, logical_positions
std::vector<torch::Tensor> mono_qsa_prep(torch::Tensor qkv, torch::Tensor iqk, std::vector<torch::Tensor> wt,
                                         std::vector<double> eps, std::vector<int64_t> sections,
                                         std::vector<torch::Tensor> caches, c10::optional<torch::Tensor> pos_cache,
                                         std::vector<torch::Tensor> meta, int64_t page_size) {
  using namespace qsap;
  int T = qkv.size(0);
  TORCH_CHECK(qkv.dim() == 2 && qkv.size(1) == QKV && qkv.stride(1) == 1, "qkv layout");
  TORCH_CHECK(iqk.dim() == 2 && iqk.size(1) == IQK && iqk.stride(1) == 1 && iqk.size(0) == T, "index qk layout");
  TORCH_CHECK(wt.size() == 8 && eps.size() == 2 && sections.size() == 4 && caches.size() == 4 && meta.size() == 6,
              "argument counts");
  Params p{};
  p.qkv = ptr<uint16_t>(qkv); p.qkv_stride = qkv.stride(0);
  p.iqk = ptr<uint16_t>(iqk); p.iqk_stride = iqk.stride(0);
  const auto& pos = meta[0];
  TORCH_CHECK(pos.scalar_type() == torch::kLong && pos.size(-1) >= T, "positions");
  p.pos = ptr<int64_t>(pos);
  p.pos_axis = pos.dim() == 2 && pos.size(0) == 3 ? pos.stride(0) : 0;
  p.pos_tok = pos.stride(-1);
  p.qw = ptr<float>(wt[0]); p.kw = ptr<float>(wt[1]); p.iqw = ptr<float>(wt[2]); p.ikw = ptr<float>(wt[3]);
  p.cos = ptr<float>(wt[4]); p.sin = ptr<float>(wt[5]); p.icos = ptr<float>(wt[6]); p.isin = ptr<float>(wt[7]);
  p.qk_eps = (float)eps[0]; p.idx_eps = (float)eps[1];
  p.sec_t = sections[0]; p.sec_h = sections[1]; p.sec_w = sections[2]; p.interleaved = (int)sections[3];
  p.k_cache = ptr<uint16_t>(caches[0]); p.v_cache = ptr<uint16_t>(caches[1]);
  p.raw_cache = ptr<uint16_t>(caches[2]); p.cmp_cache = ptr<uint16_t>(caches[3]);
  p.num_slots = caches[2].size(0);
  if (pos_cache.has_value()) {
    p.pos_cache = ptr<int64_t>(*pos_cache); p.posc_slot = pos_cache->stride(0); p.posc_axis = pos_cache->stride(1);
  }
  const auto& bt = meta[1];
  p.block_tables = ptr<int>(bt); p.bt_stride = bt.stride(0); p.bt_width = bt.size(1); p.num_reqs = bt.size(0);
  p.page_size = (int)page_size; p.num_pages = caches[2].size(0) / page_size;
  p.slots = ptr<int64_t>(meta[2]); p.cslots = ptr<int64_t>(meta[3]);
  p.tok2req = ptr<int>(meta[4]); p.lpos = ptr<int64_t>(meta[5]);
  auto query = torch::empty({T, NQH, D}, qkv.options());
  auto index_q = torch::empty({T, NIH, DI}, qkv.options());
  p.query = ptr<uint16_t>(query); p.index_q = ptr<uint16_t>(index_q);
  if (T > 0)
    hipLaunchKernelGGL(qsa_prep, dim3(T, PARTS), dim3(NTHR), 0, at::hip::getCurrentHIPStream(), p);
  return {query, index_q};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &mono_qsa_prep); }
