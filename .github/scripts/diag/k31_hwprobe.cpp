// SPDX-License-Identifier: MIT
// k31_hwprobe: raw-AQL probe for the MI350X early barrier-AND pass (diagnostic only).
//
// Per GPU (all GPUs in parallel, one host thread and one AQL queue each) it replays the
// packet pattern of every in-situ early pass seen in the Kimi DSpark CI (the first fork
// of a graph replay, on a side queue that went idle):
//
//   idle gap -> barrier-AND (no dep) -> barrier-AND (no dep) -> barrier-AND (dep S == 1)
//            -> k_mark, one workgroup per XCC
//
// The host holds S at 1 for 20 us after the second barrier completed, then releases it
// and waits for k_mark. A k_mark workgroup that reads S still at 1 started before the
// release, so the XCC it ran on passed the barrier early. S cycles through a pool of 512
// signals the way ROCclr recycles its marker signals.
//
// It also measures, per idle-gap bucket: doorbell -> first barrier start (CP wake-up),
// release -> dependent barrier end, the spread of k_mark start times across XCCs, the
// queue read index each workgroup sees, and single-load latency from host memory of each
// NUMA node. Phase "busy" repeats the hammer while an FMA kernel loads the GPU.
//
// Usage: k31_hwprobe <k31_hwk.hsaco> [seconds per phase] [k_mark workgroups]
#include <hsa/amd_hsa_queue.h>
#include <hsa/amd_hsa_signal.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CK(x)                                                                      \
  do {                                                                             \
    hsa_status_t s_ = (x);                                                         \
    if (s_ != HSA_STATUS_SUCCESS && s_ != HSA_STATUS_INFO_BREAK) {                 \
      const char* m_ = nullptr;                                                    \
      hsa_status_string(s_, &m_);                                                  \
      fprintf(stdout, "K31-HWP fatal %s:%d %s: %s\n", __FILE__, __LINE__, #x,      \
              m_ ? m_ : "?");                                                      \
      fflush(stdout);                                                              \
      exit(2);                                                                     \
    }                                                                              \
  } while (0)

using Clock = std::chrono::steady_clock;
static double us_since(Clock::time_point t) {
  return std::chrono::duration<double, std::micro>(Clock::now() - t).count();
}
static void spin_us(double us) {
  const auto t = Clock::now();
  while (us_since(t) < us) _mm_pause();
}

static double g_sys_ns = 1.0;  // ns per HSA system timestamp tick
static uint64_t sys_now() {
  uint64_t t = 0;
  hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP, &t);
  return t;
}

struct CpuPools {
  hsa_amd_memory_pool_t fine{}, kern{};
  bool has_fine = false, has_kern = false;
};
static std::vector<hsa_agent_t> g_gpus;
static std::vector<CpuPools> g_cpus;

static hsa_status_t pool_cb(hsa_amd_memory_pool_t p, void* d) {
  auto* c = static_cast<CpuPools*>(d);
  hsa_amd_segment_t seg;
  CK(hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg));
  if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
  uint32_t fl = 0;
  CK(hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &fl));
  if ((fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) && !c->has_kern) {
    c->kern = p;
    c->has_kern = true;
  } else if ((fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) && !c->has_fine) {
    c->fine = p;
    c->has_fine = true;
  }
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t agent_cb(hsa_agent_t a, void*) {
  hsa_device_type_t t;
  CK(hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t));
  if (t == HSA_DEVICE_TYPE_GPU) {
    g_gpus.push_back(a);
  } else if (t == HSA_DEVICE_TYPE_CPU) {
    CpuPools c;
    CK(hsa_amd_agent_iterate_memory_pools(a, pool_cb, &c));
    g_cpus.push_back(c);
  }
  return HSA_STATUS_SUCCESS;
}

// Fine-grained host memory of CPU agent (NUMA node) `node`, visible to every GPU.
static void* host_alloc(size_t n, size_t node, bool kernarg = false) {
  if (node >= g_cpus.size()) return nullptr;
  const CpuPools& c = g_cpus[node];
  hsa_amd_memory_pool_t pool;
  if (kernarg && c.has_kern) {
    pool = c.kern;
  } else if (c.has_fine) {
    pool = c.fine;
  } else if (c.has_kern) {
    pool = c.kern;
  } else {
    return nullptr;
  }
  void* p = nullptr;
  if (hsa_amd_memory_pool_allocate(pool, n, 0, &p) != HSA_STATUS_SUCCESS) return nullptr;
  CK(hsa_amd_agents_allow_access(g_gpus.size(), g_gpus.data(), nullptr, p));
  memset(p, 0, n);
  return p;
}

struct Kern {
  uint64_t obj = 0;
  uint32_t grp = 0, priv = 0;
};

static void load_kernels(hsa_agent_t a, const std::string& blob, Kern* mark, Kern* lat,
                         Kern* burn) {
  hsa_code_object_reader_t r;
  CK(hsa_code_object_reader_create_from_memory(blob.data(), blob.size(), &r));
  hsa_profile_t prof;
  CK(hsa_agent_get_info(a, HSA_AGENT_INFO_PROFILE, &prof));
  hsa_executable_t ex;
  CK(hsa_executable_create_alt(prof, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &ex));
  CK(hsa_executable_load_agent_code_object(ex, a, r, nullptr, nullptr));
  CK(hsa_executable_freeze(ex, nullptr));
  auto get = [&](const char* name, Kern* k) {
    hsa_executable_symbol_t s;
    CK(hsa_executable_get_symbol_by_name(ex, name, &a, &s));
    CK(hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &k->obj));
    CK(hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE,
                                      &k->grp));
    CK(hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE,
                                      &k->priv));
  };
  get("k_mark.kd", mark);
  get("k_lat.kd", lat);
  get("k_burn.kd", burn);
}

// The headers ROCclr uses: barriers at system scope, dispatches at agent scope
// (AMD_OPT_FLUSH=1), both with the barrier bit.
static constexpr uint16_t kBarrierHeader =
    (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) | (1 << HSA_PACKET_HEADER_BARRIER) |
    (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
    (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
static constexpr uint16_t kDispatchHeader =
    (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
    (1 << HSA_PACKET_HEADER_BARRIER) |
    (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
    (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);

// ROCclr's order: reserve the index, copy the packet with an INVALID header, publish
// the header with a release store, ring the doorbell.
static uint64_t submit(hsa_queue_t* q, const void* pkt, uint16_t header, uint16_t setup) {
  const uint64_t i = hsa_queue_add_write_index_screlease(q, 1);
  while (i - hsa_queue_load_read_index_scacquire(q) >= q->size - 1) _mm_pause();
  auto* slot = static_cast<uint8_t*>(q->base_address) + (i & (q->size - 1)) * 64;
  uint8_t tmp[64];
  memcpy(tmp, pkt, 64);
  const uint32_t invalid = HSA_PACKET_TYPE_INVALID << HSA_PACKET_HEADER_TYPE;
  memcpy(tmp, &invalid, 4);
  memcpy(slot, tmp, 64);
  __atomic_store_n(reinterpret_cast<uint32_t*>(slot), header | (uint32_t(setup) << 16),
                   __ATOMIC_RELEASE);
  hsa_signal_store_screlease(q->doorbell_signal, i);
  return i;
}

static uint64_t barrier(hsa_queue_t* q, hsa_signal_t dep, hsa_signal_t comp) {
  hsa_barrier_and_packet_t p;
  memset(&p, 0, sizeof p);
  p.dep_signal[0] = dep;
  p.completion_signal = comp;
  return submit(q, &p, kBarrierHeader, 0);
}

static uint64_t dispatch(hsa_queue_t* q, const Kern& k, void* karg, uint32_t nwg, uint32_t wgs,
                         hsa_signal_t comp) {
  hsa_kernel_dispatch_packet_t p;
  memset(&p, 0, sizeof p);
  p.setup = 1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
  p.workgroup_size_x = wgs;
  p.workgroup_size_y = p.workgroup_size_z = 1;
  p.grid_size_x = nwg * wgs;
  p.grid_size_y = p.grid_size_z = 1;
  p.private_segment_size = k.priv;
  p.group_segment_size = k.grp;
  p.kernel_object = k.obj;
  p.kernarg_address = karg;
  p.completion_signal = comp;
  return submit(q, &p, kDispatchHeader, p.setup);
}

static bool wait0(hsa_signal_t s, double us) {
  const auto t = Clock::now();
  while (hsa_signal_load_scacquire(s) != 0) {
    if (us_since(t) > us) return false;
    _mm_pause();
  }
  return true;
}

static amd_signal_t* amd(hsa_signal_t s) { return reinterpret_cast<amd_signal_t*>(s.handle); }

struct Dist {
  std::vector<double> v;
  void add(double x) { v.push_back(x); }
  std::string str() {
    if (v.empty()) return "{n=0}";
    std::sort(v.begin(), v.end());
    auto q = [&](double f) { return v[std::min(v.size() - 1, size_t(f * v.size()))]; };
    char b[200];
    snprintf(b, sizeof b, "{n=%zu p50=%.2f p90=%.2f p99=%.2f max=%.2f}", v.size(), q(.5),
             q(.9), q(.99), v.back());
    return b;
  }
};

static const char* kGapName[4] = {"<10us", "10-100us", "0.1-1ms", ">=1ms"};
static int gap_bucket(double us) { return us < 10 ? 0 : us < 100 ? 1 : us < 1000 ? 2 : 3; }
// queue read index seen by a k_mark workgroup, relative to k_mark's own packet index
static int rd_bucket(int64_t rel) { return rel <= -3 ? 0 : rel >= 3 ? 6 : int(rel) + 3; }

struct Phase {
  uint64_t iters = 0, early = 0, early_wgs = 0, c3_pre = 0, stuck = 0;
  uint64_t early_xcc[16] = {}, wg_xcc[16] = {}, popc[17] = {}, rd[2][7] = {};
  Dist wake[4], depres[4], spread[4], kstart[4];
  std::vector<std::string> events;
};

struct Gpu {
  int idx = 0;
  hsa_agent_t a{};
  uint32_t bdf = 0, cus = 0;
  Kern mark, lat, burn;
  hsa_queue_t *q = nullptr, *qb = nullptr;
  Phase ph[2];
};

struct MarkArgs {
  uint64_t* rec;
  const volatile int64_t* sval;
  const uint64_t* qrd;
};
struct LatArgs {
  uint64_t* out;
  const uint64_t* buf;
  uint32_t n, stride, mask, start;
};
struct BurnArgs {
  uint64_t ticks;
  float* sink;
};

static void hammer(Gpu& g, int phase, double seconds, uint32_t nwg) {
  Phase& st = g.ph[phase];
  constexpr int kPool = 512;
  std::vector<hsa_signal_t> deps(kPool);
  for (auto& s : deps) CK(hsa_amd_signal_create(0, 0, nullptr, HSA_AMD_SIGNAL_AMD_GPU_ONLY, &s));
  hsa_signal_t c1, c2, c3, ck, c4, cb;
  for (hsa_signal_t* s : {&c1, &c2, &c3, &ck, &c4, &cb})
    CK(hsa_amd_signal_create(1, 0, nullptr, HSA_AMD_SIGNAL_AMD_GPU_ONLY, s));
  auto* rec = static_cast<uint64_t*>(host_alloc(nwg * 32, 0));
  auto* ka = static_cast<MarkArgs*>(host_alloc(64, 0, true));
  auto* kb = static_cast<BurnArgs*>(host_alloc(64, 0, true));
  auto* sink = static_cast<float*>(host_alloc(64, 0));
  if (!rec || !ka || !kb || !sink) {
    printf("K31-HWP gpu=%d alloc failed\n", g.idx);
    return;
  }
  ka->rec = rec;
  ka->qrd = reinterpret_cast<const uint64_t*>(reinterpret_cast<const char*>(g.q) +
                                              offsetof(amd_queue_t, read_dispatch_id));
  if (phase == 1) {
    kb->ticks = uint64_t((seconds + 2.0) * 1e8);
    kb->sink = sink;
    dispatch(g.qb, g.burn, kb, g.cus * 2, 256, cb);
    spin_us(50000);
  }
  std::mt19937_64 rng(1234 + g.idx * 7 + phase);
  std::uniform_real_distribution<double> lg(std::log(2.0), std::log(3000.0));
  const auto t_end = Clock::now() + std::chrono::duration<double>(seconds);
  uint64_t n = 0;
  while (Clock::now() < t_end) {
    const double gap = std::exp(lg(rng));
    const hsa_signal_t S = deps[n++ % kPool];
    memset(rec, 0, nwg * 32);
    for (hsa_signal_t s : {c1, c2, c3, ck, c4}) {
      amd(s)->start_ts = amd(s)->end_ts = 0;
      hsa_signal_silent_store_relaxed(s, 1);
    }
    ka->sval = &amd(S)->value;
    spin_us(gap);  // the queue has drained: it idles for `gap`
    hsa_signal_silent_store_relaxed(S, 1);  // ROCclr ActiveSignal on the producer side
    const uint64_t ts0 = sys_now();
    barrier(g.q, hsa_signal_t{0}, c1);
    barrier(g.q, hsa_signal_t{0}, c2);
    barrier(g.q, S, c3);
    const uint64_t ik = dispatch(g.q, g.mark, ka, nwg, 64, ck);
    // The side queue's last packet before it idles is a marker barrier (the join).
    barrier(g.q, hsa_signal_t{0}, c4);
    if (!wait0(c2, 2e5)) {
      st.stuck++;
      printf("K31-HWP-STUCK gpu=%d phase=%d it=%lu: second barrier not done after 200 ms\n",
             g.idx, phase, (unsigned long)n);
      hsa_signal_store_screlease(S, 0);  // let the queue drain before the signals go
      wait0(c4, 2e6);
      break;
    }
    spin_us(20);
    int pre = 0;
    for (uint32_t w = 0; w < nwg; ++w)
      if (__atomic_load_n(rec + 4 * w, __ATOMIC_ACQUIRE) & 1) ++pre;
    const bool c3pre = hsa_signal_load_scacquire(c3) == 0;
    const uint64_t trel = sys_now();
    hsa_signal_store_screlease(S, 0);
    if (!wait0(c4, 2e6)) {
      st.stuck++;
      printf("K31-HWP-STUCK gpu=%d phase=%d it=%lu: k_mark not done 2 s after release\n",
             g.idx, phase, (unsigned long)n);
      break;
    }
    uint32_t mask = 0;
    int nearly = 0;
    uint64_t tmin = ~0ull, tmax = 0;
    std::string wgs;
    for (uint32_t w = 0; w < nwg; ++w) {
      const uint64_t v0 = __atomic_load_n(rec + 4 * w, __ATOMIC_ACQUIRE);
      if (!(v0 & 1)) continue;
      const uint64_t t = rec[4 * w + 1], v = rec[4 * w + 2], r = rec[4 * w + 3];
      const uint32_t xcc = (v0 >> 8) & 0xf;
      const bool e = v != 0;
      st.wg_xcc[xcc]++;
      if (e) {
        mask |= 1u << xcc;
        ++nearly;
        st.early_xcc[xcc]++;
      }
      st.rd[e][rd_bucket(int64_t(r - ik))]++;
      tmin = std::min(tmin, t);
      tmax = std::max(tmax, t);
      char b[64];
      snprintf(b, sizeof b, " %u:%d:%+ld:%lu", xcc, int(e), long(int64_t(r - ik)),
               (unsigned long)t);
      wgs += b;
    }
    st.iters++;
    const int gb = gap_bucket(gap);
    if (nearly || pre || c3pre) {
      st.early++;
      st.early_wgs += nearly;
      st.popc[__builtin_popcount(mask)]++;
      if (c3pre) st.c3_pre++;
      if (st.events.size() < 16) {
        char b[512];
        snprintf(b, sizeof b,
                 "it=%lu gap_us=%.1f pre_release_wgs=%d early_wgs=%d xcc_mask=0x%x c3_done_pre=%d"
                 " c1=[%lu,%lu] c3=[%lu,%lu] k=[%lu] wgs(xcc:early:rd-k:t)=",
                 (unsigned long)n, gap, pre, nearly, mask, int(c3pre),
                 (unsigned long)amd(c1)->start_ts, (unsigned long)amd(c1)->end_ts,
                 (unsigned long)amd(c3)->start_ts, (unsigned long)amd(c3)->end_ts,
                 (unsigned long)amd(ck)->start_ts);
        st.events.push_back(std::string(b) + wgs);
      }
      continue;
    }
    uint64_t s = 0;
    if (amd(c1)->start_ts &&
        hsa_amd_profiling_convert_tick_to_system_domain(g.a, amd(c1)->start_ts, &s) ==
            HSA_STATUS_SUCCESS)
      st.wake[gb].add(double(int64_t(s - ts0)) * g_sys_ns / 1e3);
    if (amd(c3)->end_ts &&
        hsa_amd_profiling_convert_tick_to_system_domain(g.a, amd(c3)->end_ts, &s) ==
            HSA_STATUS_SUCCESS)
      st.depres[gb].add(double(int64_t(s - trel)) * g_sys_ns / 1e3);
    if (tmax >= tmin) st.spread[gb].add(double(tmax - tmin) / 100.0);
    if (amd(ck)->start_ts && tmax >= tmin)
      st.kstart[gb].add(double(int64_t(tmin - amd(ck)->start_ts)) / 100.0);
  }
  if (phase == 1) wait0(cb, 10e6);
  for (auto& s : deps) hsa_signal_destroy(s);
  for (hsa_signal_t s : {c1, c2, c3, ck, c4, cb}) hsa_signal_destroy(s);
}

static void latency(Gpu& g, int node, uint64_t* buf, uint32_t words) {
  auto* out = static_cast<uint64_t*>(host_alloc(8 * 1024, 0));
  auto* ka = static_cast<LatArgs*>(host_alloc(64, 0, true));
  hsa_signal_t c;
  CK(hsa_amd_signal_create(1, 0, nullptr, HSA_AMD_SIGNAL_AMD_GPU_ONLY, &c));
  std::string line;
  struct {
    const char* name;
    uint32_t stride;
  } pats[] = {{"same_line", 0}, {"new_page", 4096 / 8}, {"new_2MiB", ((2u << 20) + 4096) / 8}};
  for (auto& p : pats) {
    Dist d;
    for (int rep = 0; rep < 4; ++rep) {
      hsa_signal_store_relaxed(c, 1);
      ka->out = out;
      ka->buf = buf;
      ka->start = rep * (256u * 4096 / 8) + rep * 8;  // fresh pages per repeat (wraps in buf)
      ka->n = 255;
      ka->stride = p.stride;
      ka->mask = words - 1;
      dispatch(g.q, g.lat, ka, 1, 64, c);
      if (!wait0(c, 2e6)) {
        printf("K31-HWP-LAT gpu=%d node=%d stuck\n", g.idx, node);
        return;
      }
      for (int i = 1; i < 255; ++i) d.add(double(out[i]) * 10.0);  // ns
    }
    line += std::string(" ") + p.name + "_ns" + d.str();
  }
  printf("K31-HWP-LAT gpu=%d bdf=%04x mem_node=%d%s\n", g.idx, g.bdf, node, line.c_str());
  hsa_signal_destroy(c);
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s <k31_hwk.hsaco> [seconds per phase] [workgroups]\n", argv[0]);
    return 1;
  }
  const double seconds = argc > 2 ? atof(argv[2]) : 25.0;
  const uint32_t nwg = argc > 3 ? uint32_t(atoi(argv[3])) : 8;
  std::ifstream f(argv[1], std::ios::binary);
  const std::string blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (blob.size() < 64) {
    printf("K31-HWP cannot read %s\n", argv[1]);
    return 1;
  }
  CK(hsa_init());
  uint64_t freq = 0;
  CK(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq));
  g_sys_ns = 1e9 / double(freq);
  CK(hsa_iterate_agents(agent_cb, nullptr));
  printf("K31-HWP start gpus=%zu cpu_agents=%zu seconds_per_phase=%.0f k_mark_wgs=%u\n",
         g_gpus.size(), g_cpus.size(), seconds, nwg);
  std::vector<Gpu> gpus(g_gpus.size());
  for (size_t i = 0; i < gpus.size(); ++i) {
    Gpu& g = gpus[i];
    g.idx = int(i);
    g.a = g_gpus[i];
    CK(hsa_agent_get_info(g.a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &g.bdf));
    CK(hsa_agent_get_info(g.a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT, &g.cus));
    load_kernels(g.a, blob, &g.mark, &g.lat, &g.burn);
    CK(hsa_queue_create(g.a, 16384, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, UINT32_MAX,
                        UINT32_MAX, &g.q));
    CK(hsa_queue_create(g.a, 4096, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, UINT32_MAX,
                        UINT32_MAX, &g.qb));
    CK(hsa_amd_profiling_set_profiler_enabled(g.q, 1));
  }
  // Host-memory load latency, one GPU at a time, from each NUMA node's memory.
  constexpr uint32_t kWords = (64u << 20) / 8;
  for (size_t node = 0; node < g_cpus.size(); ++node) {
    auto* buf = static_cast<uint64_t*>(host_alloc(size_t(kWords) * 8, node));
    if (!buf) {
      printf("K31-HWP-LAT mem_node=%zu allocation failed\n", node);
      continue;
    }
    for (Gpu& g : gpus) latency(g, int(node), buf, kWords);
  }
  fflush(stdout);
  for (int phase = 0; phase < 2; ++phase) {
    std::vector<std::thread> th;
    for (Gpu& g : gpus) th.emplace_back(hammer, std::ref(g), phase, seconds, nwg);
    for (auto& t : th) t.join();
    const char* pname = phase ? "busy" : "idle";
    for (Gpu& g : gpus) {
      Phase& st = g.ph[phase];
      std::string ex, wx, pc, rok, rer;
      for (int x = 0; x < 8; ++x) ex += (x ? "," : "") + std::to_string(st.early_xcc[x]);
      for (int x = 0; x < 8; ++x) wx += (x ? "," : "") + std::to_string(st.wg_xcc[x]);
      for (int k = 0; k <= 8; ++k) pc += (k ? "," : "") + std::to_string(st.popc[k]);
      for (int b = 0; b < 7; ++b) {
        rok += (b ? "," : "") + std::to_string(st.rd[0][b]);
        rer += (b ? "," : "") + std::to_string(st.rd[1][b]);
      }
      printf("K31-HWP gpu=%d bdf=%04x phase=%s iters=%lu early=%lu early_wgs=%lu c3_done_pre=%lu"
             " stuck=%lu early_by_xcc=[%s] wgs_by_xcc=[%s] early_xcc_count_hist=[%s]"
             " rd_minus_k(<=-3..>=3)_ok=[%s] _early=[%s]\n",
             g.idx, g.bdf, pname, (unsigned long)st.iters, (unsigned long)st.early,
             (unsigned long)st.early_wgs, (unsigned long)st.c3_pre, (unsigned long)st.stuck,
             ex.c_str(), wx.c_str(), pc.c_str(), rok.c_str(), rer.c_str());
      for (int b = 0; b < 4; ++b)
        printf("K31-HWP-T gpu=%d phase=%s gap=%s wake_us%s depres_us%s xcc_spread_us%s"
               " kstart_us%s\n",
               g.idx, pname, kGapName[b], st.wake[b].str().c_str(), st.depres[b].str().c_str(),
               st.spread[b].str().c_str(), st.kstart[b].str().c_str());
      for (auto& e : st.events) printf("K31-HWP-EV gpu=%d phase=%s %s\n", g.idx, pname, e.c_str());
    }
    fflush(stdout);
  }
  for (Gpu& g : gpus) {
    hsa_queue_destroy(g.q);
    hsa_queue_destroy(g.qb);
  }
  printf("K31-HWP done\n");
  hsa_shut_down();
  return 0;
}
