// K31 coherence shim (diagnostic, LD_PRELOAD).
//
// Question: when the GPU command processor retires a barrier-AND whose dependency signal
// still reads 1, did it read a stale copy of host memory? ROCclr resets a signal to 1 on
// the CPU, writes the AQL packet, publishes the header with a release store and rings
// the doorbell. If the GPU reads that memory without snooping the CPU caches, it can see
// DRAM's old value while the new one sits dirty in a CPU cache.
//
// K31_SHIM_MODE=flush : after every host signal store, clflush the signal's value line;
//                       before every doorbell, clflush the AQL packet lines written since
//                       the last doorbell on that queue. DRAM then holds what the CPU wrote.
// K31_SHIM_MODE=dummy : same interposition, same fences, but flush a private line instead.
//                       This is the timing control for "flush".
// K31_SHIM_MODE=hdp   : for HSA_ALLOCATE_QUEUE_DEV_MEM=1 (AQL rings in VRAM). The CPU writes
//                       packets through the PCIe BAR, so they pass HDP and are visible to the
//                       CP only after an HDP flush (or a read-back). ROCm 7.2 CLR writes the
//                       packet and ROCr rings the doorbell with only an sfence, so the CP can
//                       fetch a stale packet body. Before every doorbell: sfence, write the
//                       agent's HDP_MEM_FLUSH_CNTL, read it back. Host signal stores untouched.
//
// libamdhip64 calls these HSA functions through dynamic symbols (hsa_*@ROCR_1), so this
// library interposes them when it is in LD_PRELOAD. Built with a version script that gives
// the definitions the ROCR_1 version.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <immintrin.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct { uint64_t handle; } hsa_signal_t;
typedef struct { uint64_t handle; } hsa_agent_t;
typedef int64_t hsa_signal_value_t;
typedef int hsa_status_t;
typedef struct hsa_queue_s {
  uint32_t type;
  uint32_t features;
  void* base_address;
  hsa_signal_t doorbell_signal;
  uint32_t size;
  uint32_t reserved1;
  uint64_t id;
} hsa_queue_t;
typedef void (*queue_cb_t)(hsa_status_t, hsa_queue_t*, void*);

typedef hsa_status_t (*queue_create_t)(hsa_agent_t, uint32_t, uint32_t, queue_cb_t, void*, uint32_t,
                                       uint32_t, hsa_queue_t**);
typedef void (*store_t)(hsa_signal_t, hsa_signal_value_t);

typedef hsa_status_t (*agent_get_info_t)(hsa_agent_t, int, void*);
typedef struct { uint32_t* mem; uint32_t* reg; } hdp_flush_t;  // hsa_amd_hdp_flush_t
#define AGENT_INFO_HDP_FLUSH 0xA00E                              // HSA_AMD_AGENT_INFO_HDP_FLUSH

static queue_create_t real_queue_create;
static store_t real_store_relaxed, real_silent_store_relaxed, real_store_screlease;
static agent_get_info_t real_agent_get_info;

enum { MODE_OFF = 0, MODE_FLUSH = 1, MODE_DUMMY = 2, MODE_HDP = 3 };
static int mode = -1;

#define MAXQ 256
typedef struct {
  _Atomic uint64_t doorbell;  // doorbell signal handle, 0 = free slot
  hsa_queue_t* q;
  _Atomic uint64_t flushed;  // packets below this index are flushed
  volatile uint32_t* hdp;    // HDP_MEM_FLUSH_CNTL of the queue's agent (MODE_HDP)
} qent_t;
static qent_t queues[MAXQ];
static _Atomic int nqueues;
static pthread_mutex_t qlock = PTHREAD_MUTEX_INITIALIZER;

static _Atomic uint64_t n_store, n_doorbell, n_lines;
static _Atomic int announced;
static char dummy_line[256] __attribute__((aligned(64)));

static void resolve(void) {
  if (mode >= 0) return;
  // torch loads the HIP stack with RTLD_LOCAL, so RTLD_NEXT cannot see libhsa-runtime64.
  // It is loaded by the time HIP calls into it: take its handle and look the symbols up there.
  void* h = dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_NOLOAD);
  if (!h) h = dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    fprintf(stderr, "K31-SHIM pid=%d cannot find libhsa-runtime64: %s\n", getpid(), dlerror());
    abort();
  }
  real_queue_create = (queue_create_t)dlvsym(h, "hsa_queue_create", "ROCR_1");
  real_store_relaxed = (store_t)dlvsym(h, "hsa_signal_store_relaxed", "ROCR_1");
  real_silent_store_relaxed = (store_t)dlvsym(h, "hsa_signal_silent_store_relaxed", "ROCR_1");
  real_store_screlease = (store_t)dlvsym(h, "hsa_signal_store_screlease", "ROCR_1");
  real_agent_get_info = (agent_get_info_t)dlvsym(h, "hsa_agent_get_info", "ROCR_1");
  if (!real_queue_create || !real_store_relaxed || !real_silent_store_relaxed || !real_store_screlease ||
      !real_agent_get_info) {
    fprintf(stderr, "K31-SHIM pid=%d missing HSA symbols\n", getpid());
    abort();
  }
  const char* m = getenv("K31_SHIM_MODE");
  int v = MODE_OFF;
  if (m && !strcmp(m, "flush")) v = MODE_FLUSH;
  if (m && !strcmp(m, "dummy")) v = MODE_DUMMY;
  if (m && !strcmp(m, "hdp")) v = MODE_HDP;
  mode = v;
}

static void announce(const char* what) {
  if (atomic_exchange(&announced, 1)) return;
  fprintf(stderr, "K31-SHIM pid=%d mode=%s first=%s real=%p/%p/%p/%p\n", getpid(),
          mode == MODE_FLUSH ? "flush" : mode == MODE_DUMMY ? "dummy" : mode == MODE_HDP ? "hdp" : "off", what,
          (void*)real_queue_create, (void*)real_store_relaxed, (void*)real_silent_store_relaxed,
          (void*)real_store_screlease);
}

static inline void flush_line(const void* p) {
  _mm_clflush(mode == MODE_FLUSH ? p : (const void*)dummy_line);
}

static qent_t* find_queue(uint64_t doorbell) {
  int n = atomic_load_explicit(&nqueues, memory_order_acquire);
  for (int i = 0; i < n; i++)
    if (atomic_load_explicit(&queues[i].doorbell, memory_order_relaxed) == doorbell) return &queues[i];
  return NULL;
}

// Flush the packets written since the last doorbell, then the doorbell write happens in ROCr.
static void before_doorbell(qent_t* e) {
  if (mode == MODE_HDP) {
    // Drain this core's WC buffers to PCIe, then flush HDP and wait for it (read-back), so the
    // packets written so far are in VRAM before the CP is told about them.
    _mm_sfence();
    if (e->hdp) {
      *e->hdp = 1u;
      (void)*e->hdp;
      atomic_fetch_add_explicit(&n_lines, 1, memory_order_relaxed);
    }
    _mm_mfence();
    uint64_t d = atomic_fetch_add_explicit(&n_doorbell, 1, memory_order_relaxed);
    if (d == 0) announce("doorbell");
    return;
  }
  hsa_queue_t* q = e->q;
  // amd_queue_t starts with hsa_queue_t; write_dispatch_id is at offset 56.
  uint64_t wid = *(volatile uint64_t*)((char*)q + 56);
  uint64_t from = atomic_exchange(&e->flushed, wid);
  if (wid > from) {
    uint64_t cnt = wid - from;
    if (cnt > q->size) cnt = q->size;
    for (uint64_t i = wid - cnt; i < wid; i++)
      flush_line((char*)q->base_address + (size_t)(i & (q->size - 1)) * 64);
    atomic_fetch_add_explicit(&n_lines, cnt, memory_order_relaxed);
  }
  _mm_mfence();
  uint64_t d = atomic_fetch_add_explicit(&n_doorbell, 1, memory_order_relaxed);
  if (d == 0) announce("doorbell");
  if (d >= (1u << 20) && !(d & (d - 1)))
    fprintf(stderr, "K31-SHIM pid=%d queues=%d stores=%lu doorbells=%lu lines=%lu\n", getpid(),
            atomic_load(&nqueues), (unsigned long)atomic_load(&n_store), (unsigned long)d,
            (unsigned long)atomic_load(&n_lines));
}

static void after_store(hsa_signal_t s) {
  flush_line((const char*)(uintptr_t)s.handle + 8);  // amd_signal_t.value
  _mm_mfence();
  uint64_t c = atomic_fetch_add_explicit(&n_store, 1, memory_order_relaxed);
  if (c == 0) announce("store");
}

__attribute__((visibility("default"))) hsa_status_t hsa_queue_create(
    hsa_agent_t agent, uint32_t size, uint32_t type, queue_cb_t cb, void* data, uint32_t priv,
    uint32_t group, hsa_queue_t** queue) {
  resolve();
  hsa_status_t st = real_queue_create(agent, size, type, cb, data, priv, group, queue);
  if (st == 0 && queue && *queue && mode != MODE_OFF) {
    pthread_mutex_lock(&qlock);
    int n = atomic_load(&nqueues);
    if (n < MAXQ) {
      queues[n].q = *queue;
      uint64_t wid = *(volatile uint64_t*)((char*)*queue + 56);
      atomic_store(&queues[n].flushed, wid);
      queues[n].hdp = NULL;
      if (mode == MODE_HDP) {
        hdp_flush_t hi = {0, 0};
        hsa_status_t gs = real_agent_get_info(agent, AGENT_INFO_HDP_FLUSH, &hi);
        queues[n].hdp = gs == 0 ? hi.mem : NULL;
        fprintf(stderr, "K31-SHIM pid=%d hdp queue=%d ring=%p hdp_mem_flush=%p status=%d\n", getpid(), n,
                (*queue)->base_address, (void*)hi.mem, gs);
      }
      atomic_store(&queues[n].doorbell, (*queue)->doorbell_signal.handle);
      atomic_store_explicit(&nqueues, n + 1, memory_order_release);
    }
    pthread_mutex_unlock(&qlock);
  }
  return st;
}

__attribute__((visibility("default"))) void hsa_signal_silent_store_relaxed(hsa_signal_t s,
                                                                             hsa_signal_value_t v) {
  resolve();
  real_silent_store_relaxed(s, v);
  if (mode == MODE_FLUSH || mode == MODE_DUMMY) after_store(s);
}

__attribute__((visibility("default"))) void hsa_signal_store_relaxed(hsa_signal_t s,
                                                                      hsa_signal_value_t v) {
  resolve();
  qent_t* e = mode != MODE_OFF ? find_queue(s.handle) : NULL;
  if (e) before_doorbell(e);
  real_store_relaxed(s, v);
  if ((mode == MODE_FLUSH || mode == MODE_DUMMY) && !e) after_store(s);
}

__attribute__((visibility("default"))) void hsa_signal_store_screlease(hsa_signal_t s,
                                                                        hsa_signal_value_t v) {
  resolve();
  qent_t* e = mode != MODE_OFF ? find_queue(s.handle) : NULL;
  if (e) before_doorbell(e);
  real_store_screlease(s, v);
  if ((mode == MODE_FLUSH || mode == MODE_DUMMY) && !e) after_store(s);
}

__attribute__((destructor)) static void k31_shim_fini(void) {
  if (!atomic_load(&announced)) return;
  fprintf(stderr, "K31-SHIM pid=%d exit queues=%d stores=%lu doorbells=%lu lines=%lu\n", getpid(),
          atomic_load(&nqueues), (unsigned long)atomic_load(&n_store),
          (unsigned long)atomic_load(&n_doorbell), (unsigned long)atomic_load(&n_lines));
}
