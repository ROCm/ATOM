// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors

// C++ issue loop for the side-stream per-expert products of the routed-expert backward (slot34c_v4.py). Built by
// build_native.sh as slot34c_v2_ext. Besides the products below, it has:
//
//  1. Warm-up (KL_SLOT34C_WARM, default 1). When a pool is created (first call with that n), each worker in turn
//     (never two at once) switches to its side stream, runs one tiny BF16 and one tiny FP32 at::mm, then
//     synchronizes its side stream and the device's default (legacy null) stream. That creates the worker's
//     hipBLASLt handle (hipblasLtCreate in ROCm 7.2: hipMalloc + hipMemset of the per-handle 25 MiB Synchronizer,
//     the memset on the null stream) and torch's (handle, stream) workspace before any real product runs, and
//     before any other worker's GEMM can run next to it. Without it, 8 handles would be created at once in the
//     middle of the first backward, at near-peak memory. Writes no user tensor; cannot change the bytes of the
//     real products.
//  2. Serial mode (KL_SLOT34C_SERIAL=1, diagnostic only, default 0). Worker k issues only after worker k-1 has
//     issued, and side stream k first waits for an event recorded at the end of side stream k-1's work, so the
//     side GEMMs never overlap each other on the GPU. Same threads, handles, streams and kernels as the
//     concurrent mode; it separates GPU-side concurrency effects from host-side (thread, handle or allocation)
//     ones.
//  3. Evidence: one stderr line per process when a pool is created (SLOT34C_V2 ...: pid, n, mode, device, stream
//     ids, worker thread ids) and, on the first fan1 / fan3 call, the dtype of the first weight and whether
//     w.to(bfloat16) makes a copy. A copy is a temporary allocated on the side stream (from that stream's
//     caching-allocator pool); with BF16 weights there is none. KL_SLOT34C_REQUIRE_BF16=1 refuses non-BF16
//     weights before any thread runs. stats() returns {casts, pools, serial, warm}.
//
// One pool per n, one std::thread per side stream, c10::StreamGuard, GIL released for the call, exceptions
// rethrown by stream index.
//
// The products: one persistent native std::thread per side stream (so each has its own torch BLAS / hipBLASLt
// handle, which torch keys by thread), current stream switched to that side stream with c10::StreamGuard, then the same
// ATen ops, shapes, strides and out= slices as the Python lambdas, in the plan order of that stream:
//   fan1: at::mm_out(main[s:e], go[s:e], w2[j].bfloat16())
//         at::mm_out(extra[s:e], dr[s:e], wide_c[j])
//         at::mm_out(dc_f[j], weighted[s:e].T, wide[s:e])
//   fan_sum: at::sum_out(sums[s:e], dot[s:e], {-1})
//   fan3: at::mm_out(db_f[j], dz[s:e].T, left[s:e])
//         at::mm_out(ordered_dt[s:e], dz[s:e], wide_b[j])
//         at::mm_out(ordered_dx[s:e], packed[s:e], w13[j].bfloat16())
// The caller (Python) records the fan-out event before and joins (events, current stream waits) after.
#include <torch/extension.h>
#include <c10/core/Event.h>
#include <c10/core/Stream.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>

#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <tuple>
#include <vector>

namespace {

using Item = std::tuple<int64_t, int64_t, int64_t>;  // (expert j, row start, row stop)
using Items = std::vector<std::vector<Item>>;        // per side stream, in plan order
using Packed = std::vector<std::tuple<int64_t, int64_t, int64_t>>;  // per side stream: (stream_id, index, type)
using Weights = std::vector<std::vector<at::Tensor>>;              // per side stream, per item

bool env_flag(const char* name, bool dflt) {
  const char* v = std::getenv(name);
  if (v == nullptr || *v == '\0') return dflt;
  return v[0] == '1';
}

const bool kWarm = env_flag("KL_SLOT34C_WARM", true);
const bool kSerial = env_flag("KL_SLOT34C_SERIAL", false);
const bool kRequireBf16 = env_flag("KL_SLOT34C_REQUIRE_BF16", false);
std::atomic<int64_t> g_casts{0};
std::atomic<bool> g_logged_w{false};

class Worker {
 public:
  Worker() : thread_([this] { loop(); }) {}
  void submit(std::function<void()> job) {
    std::lock_guard<std::mutex> lk(mu_);
    job_ = std::move(job);
    err_ = nullptr;
    busy_ = true;
    cv_.notify_all();
  }
  std::exception_ptr wait() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [this] { return !busy_; });
    return err_;
  }
  std::thread::id id() const { return thread_.get_id(); }

 private:
  void loop() {
    for (;;) {
      std::function<void()> job;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return busy_ && job_; });
        job = std::move(job_);
        job_ = nullptr;
      }
      std::exception_ptr err;
      try {
        job();
      } catch (...) {
        err = std::current_exception();
      }
      job = nullptr;  // drop tensor references before reporting done
      {
        std::lock_guard<std::mutex> lk(mu_);
        err_ = err;
        busy_ = false;
      }
      cv_.notify_all();
    }
  }
  std::mutex mu_;
  std::condition_variable cv_;
  std::function<void()> job_;
  std::exception_ptr err_;
  bool busy_ = false;
  std::thread thread_;  // last member: starts after the state above is initialised
};

// One persistent pool per stream count; never destroyed (threads stay parked at exit).
std::mutex g_pools_mu;
std::map<size_t, std::vector<Worker*>>* g_pools = new std::map<size_t, std::vector<Worker*>>();
std::map<size_t, std::mutex*>* g_call_mu = new std::map<size_t, std::mutex*>();

c10::Stream unpack(const Packed& streams, size_t k) {
  return c10::Stream::unpack3(std::get<0>(streams[k]), static_cast<c10::DeviceIndex>(std::get<1>(streams[k])),
                              static_cast<c10::DeviceType>(std::get<2>(streams[k])));
}

// v2 change 1: create every worker's BLAS handle and (handle, stream) workspace one worker at a time, each
// followed by a synchronization of its side stream and of the device's default stream, before the first real
// product. Rethrows the first error (the pool is then unusable for this n: the caller sees the exception).
void warm(std::vector<Worker*>& pool, const Packed& streams) {
  for (size_t k = 0; k < pool.size(); ++k) {
    c10::Stream s = unpack(streams, k);
    if (s.device_type() == c10::DeviceType::CPU) continue;  // CPU logic test: no BLAS handle to create
    pool[k]->submit([s] {
      c10::StreamGuard guard(s);
      const auto o = at::TensorOptions().device(s.device());
      for (auto dt : {at::kBFloat16, at::kFloat}) {
        at::Tensor a = at::ones({256, 256}, o.dtype(dt));
        at::Tensor c = at::mm(a, a);
        (void)c;
      }
      s.synchronize();
      c10::impl::VirtualGuardImpl impl(s.device_type());
      impl.getDefaultStream(s.device()).synchronize();  // hipblasLtCreate's hipMemset ran on the null stream
    });
    std::exception_ptr e = pool[k]->wait();
    if (e) std::rethrow_exception(e);
  }
}

void log_pool(size_t n, const Packed& streams, const std::vector<Worker*>& pool) {
  std::ostringstream os;
  os << "SLOT34C_V2 pool pid=" << getpid() << " n=" << n << " warm=" << kWarm << " serial=" << kSerial
     << " require_bf16=" << kRequireBf16;
  if (!streams.empty()) {
    c10::Stream s0 = unpack(streams, 0);
    os << " device=" << static_cast<int>(s0.device_index()) << " type=" << static_cast<int>(s0.device_type());
  }
  os << " streams=[";
  for (size_t k = 0; k < streams.size(); ++k) os << (k ? "," : "") << std::get<0>(streams[k]);
  os << "] threads=[";
  for (size_t k = 0; k < pool.size(); ++k) os << (k ? "," : "") << pool[k]->id();
  os << "]\n";
  std::fputs(os.str().c_str(), stderr);
  std::fflush(stderr);
}

void run(const Packed& streams, const std::function<void(size_t)>& body) {
  const size_t n = streams.size();
  TORCH_CHECK(n > 0, "slot34c: no side streams");
  std::vector<Worker*>* pool;
  std::mutex* call_mu;
  bool fresh = false;
  {
    std::lock_guard<std::mutex> lk(g_pools_mu);
    auto& p = (*g_pools)[n];
    if (p.empty()) {
      for (size_t k = 0; k < n; ++k) p.push_back(new Worker());
      (*g_call_mu)[n] = new std::mutex();
      fresh = true;
    }
    pool = &p;
    call_mu = (*g_call_mu)[n];
  }
  std::lock_guard<std::mutex> call(*call_mu);
  if (fresh) {
    log_pool(n, streams, *pool);
    if (kWarm) warm(*pool, streams);
  }
  std::exception_ptr first;
  if (kSerial) {
    // v2 change 2 (diagnostic): side stream k starts after side stream k-1's work; host issue is serial too.
    std::shared_ptr<c10::Event> prev;
    for (size_t k = 0; k < n; ++k) {
      c10::Stream s = unpack(streams, k);
      const bool gpu = s.device_type() != c10::DeviceType::CPU;
      std::shared_ptr<c10::Event> done = gpu ? std::make_shared<c10::Event>(s.device_type()) : nullptr;
      (*pool)[k]->submit([s, k, &body, prev, done] {
        c10::StreamGuard guard(s);
        if (prev) prev->block(s);
        body(k);
        if (done) done->record(s);
      });
      std::exception_ptr e = (*pool)[k]->wait();
      if (e && !first) first = e;
      prev = done;
    }
  } else {
    for (size_t k = 0; k < n; ++k) {
      c10::Stream s = unpack(streams, k);
      (*pool)[k]->submit([s, k, &body] {
        c10::StreamGuard guard(s);  // sets this thread's current device and stream (restored on exit)
        body(k);
      });
    }
    for (size_t k = 0; k < n; ++k) {
      std::exception_ptr e = (*pool)[k]->wait();
      if (e && !first) first = e;
    }
  }
  if (first) std::rethrow_exception(first);
}

inline at::Tensor rows(const at::Tensor& t, int64_t s, int64_t e) { return t.slice(0, s, e, 1); }

// Python w.bfloat16() = w.to(torch.bfloat16, non_blocking=False, copy=False, memory_format=preserve_format)
inline at::Tensor bf16(const at::Tensor& w) {
  if (w.scalar_type() != at::kBFloat16) g_casts.fetch_add(1, std::memory_order_relaxed);
  return w.to(at::kBFloat16, /*non_blocking=*/false, /*copy=*/false, c10::MemoryFormat::Preserve);
}

void check_shape(const Packed& streams, const Items& items, const Weights* w) {
  TORCH_CHECK(items.size() == streams.size(), "slot34c: items per stream ", items.size(), " vs streams ", streams.size());
  if (w) {
    TORCH_CHECK(w->size() == streams.size(), "slot34c: weights per stream");
    for (size_t k = 0; k < items.size(); ++k) TORCH_CHECK((*w)[k].size() == items[k].size(), "slot34c: weights per item");
  }
}

// v2 change 3: weight dtype evidence (and the optional BF16 requirement), before any thread runs.
void check_weights(const char* fan, const Weights& w) {
  for (const auto& per : w) {
    for (const auto& t : per) {
      if (!g_logged_w.exchange(true)) {
        std::ostringstream os;
        os << "SLOT34C_V2 weights pid=" << getpid() << " fan=" << fan << " dtype=" << t.scalar_type()
           << " bf16_copy=" << (t.scalar_type() != at::kBFloat16) << "\n";
        std::fputs(os.str().c_str(), stderr);
        std::fflush(stderr);
      }
      TORCH_CHECK(!kRequireBf16 || t.scalar_type() == at::kBFloat16, "slot34c v2: KL_SLOT34C_REQUIRE_BF16=1 but ",
                  fan, " weight dtype is ", t.scalar_type());
    }
  }
}

void fan1(const Packed& streams, const Items& items, const Weights& w2, const at::Tensor& go, const at::Tensor& dr,
          const at::Tensor& wide_c, const at::Tensor& weighted, const at::Tensor& wide, const at::Tensor& main,
          const at::Tensor& extra, const at::Tensor& dc_f) {
  check_shape(streams, items, &w2);
  check_weights("fan1", w2);
  run(streams, [&](size_t k) {
    for (size_t i = 0; i < items[k].size(); ++i) {
      const auto [j, s, e] = items[k][i];
      {
        at::Tensor o = rows(main, s, e);
        at::mm_out(o, rows(go, s, e), bf16(w2[k][i]));
      }
      {
        at::Tensor o = rows(extra, s, e);
        at::mm_out(o, rows(dr, s, e), wide_c.select(0, j));
      }
      {
        at::Tensor o = dc_f.select(0, j);
        at::mm_out(o, rows(weighted, s, e).numpy_T(), rows(wide, s, e));
      }
    }
  });
}

void fan_sum(const Packed& streams, const Items& items, const at::Tensor& dot, const at::Tensor& sums) {
  check_shape(streams, items, nullptr);
  run(streams, [&](size_t k) {
    for (const auto& [j, s, e] : items[k]) {
      (void)j;
      at::Tensor o = rows(sums, s, e);
      at::sum_out(o, rows(dot, s, e), at::IntArrayRef{-1}, /*keepdim=*/false, /*dtype=*/std::nullopt);
    }
  });
}

void fan3(const Packed& streams, const Items& items, const Weights& w13, const at::Tensor& dz, const at::Tensor& left,
          const at::Tensor& wide_b, const at::Tensor& packed, const at::Tensor& db_f, const at::Tensor& ordered_dt,
          const at::Tensor& ordered_dx) {
  check_shape(streams, items, &w13);
  check_weights("fan3", w13);
  run(streams, [&](size_t k) {
    for (size_t i = 0; i < items[k].size(); ++i) {
      const auto [j, s, e] = items[k][i];
      {
        at::Tensor o = db_f.select(0, j);
        at::mm_out(o, rows(dz, s, e).numpy_T(), rows(left, s, e));
      }
      {
        at::Tensor o = rows(ordered_dt, s, e);
        at::mm_out(o, rows(dz, s, e), wide_b.select(0, j));
      }
      {
        at::Tensor o = rows(ordered_dx, s, e);
        at::mm_out(o, rows(packed, s, e), bf16(w13[k][i]));
      }
    }
  });
}

int64_t pools() {
  std::lock_guard<std::mutex> lk(g_pools_mu);
  int64_t t = 0;
  for (auto& kv : *g_pools) t += static_cast<int64_t>(kv.second.size());
  return t;
}

std::map<std::string, int64_t> stats() {
  return {{"casts", g_casts.load()}, {"pools", pools()}, {"serial", kSerial ? 1 : 0}, {"warm", kWarm ? 1 : 0}};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Side-stream issue of the routed-expert backward products: warm-up of each worker's BLAS handle/workspace, serial diagnostic mode, evidence lines";
  m.def("fan1", &fan1, py::call_guard<py::gil_scoped_release>());
  m.def("fan_sum", &fan_sum, py::call_guard<py::gil_scoped_release>());
  m.def("fan3", &fan3, py::call_guard<py::gil_scoped_release>());
  m.def("threads", &pools, "number of persistent worker threads started so far");
  m.def("stats", &stats, "casts (w.to(bfloat16) copies on side streams), pools, serial, warm");
}
