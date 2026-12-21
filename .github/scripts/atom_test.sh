#!/bin/bash
set -euo pipefail

TYPE=${1:-launch}
MODEL_PATH=${2:-meta-llama/Meta-Llama-3-8B-Instruct}
EXTRA_ARGS=("${@:3}")
ATOM_DOCKER_IMAGE=${ATOM_DOCKER_IMAGE:-}
ATOM_SERVER_PORT=${ATOM_SERVER_PORT:-8000}

# [Diag] The Kimi DSpark hang cases only mean something on the do pool's MI350X
# VMs (PCI device 0x75b0); the same runner label also lands on MI355X hosts.
if [ -n "${ATOM_DIAG_MI350X_ONLY:-}${ATOM_DUAL_STREAM_DEVICE_FENCE:-}${ATOM_DIAG_PROBE:-}" ] && [ "$TYPE" = "launch" ]; then
  # Driver knobs that decide how VRAM is cached (mtype_local etc.): do vs pitt.
  echo "K31-DIAG-ENV amdgpu $(cat /sys/module/amdgpu/version 2>/dev/null || echo '?') kernel $(uname -r)"
  for _p in /sys/module/amdgpu/parameters/*; do
    [ -r "$_p" ] && printf '%s=%s ' "${_p##*/}" "$(head -c 200 "$_p" 2>/dev/null | tr '\n' ',')"
  done | fold -w 4000 | sed 's/^/K31-DIAG-ENV params: /' || true
  echo
  # Platform firmware: the do pool's hang rate splits on the IFWI (VBIOS 1K1-030A
  # vs 1K2-040D), so record what the guest sees of it (card0 = first GPU).
  for _c in /sys/class/drm/card*/device; do
    [ -r "$_c/vbios_version" ] || continue
    echo "K31-DIAG-FW vbios=$(cat "$_c/vbios_version" 2>/dev/null) $(for _f in "$_c"/fw_version/*; do printf '%s=%s ' "${_f##*/}" "$(cat "$_f" 2>/dev/null)"; done)"
    # What the SMU firmware turns on (power features, DPM levels) and the PCIe
    # link the command processor polls host-memory signals over.
    echo "K31-DIAG-SMU features: $(head -c 3000 "$_c/pp_features" 2>/dev/null | tr -s ' \n' ' ')"
    for _f in power_dpm_force_performance_level pp_power_profile_mode pp_od_clk_voltage pp_dpm_sclk pp_dpm_mclk pp_dpm_fclk pp_dpm_socclk pp_dpm_pcie current_link_speed current_link_width max_link_speed max_link_width numa_node; do
      printf '%s=%s | ' "$_f" "$(head -c 400 "$_c/$_f" 2>/dev/null | tr '\n' ',')"
    done | sed 's/^/K31-DIAG-SMU /'
    echo
    break
  done
  # Per-GPU placement (HIP device i = i-th GPU KFD node): in-situ early passes
  # cluster on one device index, so record each GPU's bus location and NUMA node.
  for _n in /sys/class/kfd/kfd/topology/nodes/*; do
    _p="$_n/properties"
    [ -r "$_p" ] || continue
    _g=$(awk '$1=="gfx_target_version"{print $2}' "$_p")
    [ "${_g:-0}" != "0" ] || continue
    _r=$(awk '$1=="drm_render_minor"{print $2}' "$_p")
    _bdf=$(basename "$(readlink -f /sys/class/drm/renderD$_r/device 2>/dev/null)" 2>/dev/null)
    echo "K31-DIAG-TOPO kfdnode=${_n##*/} render=$_r bdf=$_bdf $(awk '$1~/^(location_id|domain|numa_node|num_xcc|unique_id)$/{printf "%s=%s ", $1, $2}' "$_p") pcie=$(cat /sys/class/drm/renderD$_r/device/current_link_speed 2>/dev/null | tr -d ' ')x$(cat /sys/class/drm/renderD$_r/device/current_link_width 2>/dev/null) dev_numa=$(cat /sys/class/drm/renderD$_r/device/numa_node 2>/dev/null)"
  done 2>/dev/null || true
  # Perf level as this job runs with it (ATOM_DIAG_PERFLEVEL arms set it from the
  # runner; the PCIe / IRQ / debugfs snapshot needs privileges, so it is printed
  # there too, by k31_perf_runner.sh -> k31_node_priv.sh).
  for _c in /sys/class/drm/card*/device; do
    [ -r "$_c/power_dpm_force_performance_level" ] || continue
    _bdf=$(basename "$(readlink -f "$_c")")
    echo "K31-DIAG-PERF bdf=$_bdf want=${ATOM_DIAG_PERFLEVEL:-auto} level=$(cat "$_c/power_dpm_force_performance_level" 2>/dev/null) sclk=[$(head -c 200 "$_c/pp_dpm_sclk" 2>/dev/null | tr -s ' \n' ' ')] busy=$(cat "$_c/gpu_busy_percent" 2>/dev/null)"
  done
  # The host as the VM sees it: a hypervisor or host change would show here.
  echo "K31-DIAG-HOST dmi: $(for _f in sys_vendor product_name product_version bios_vendor bios_version board_vendor board_name; do printf '%s=%s; ' "$_f" "$(cat /sys/class/dmi/id/$_f 2>/dev/null)"; done)"
  echo "K31-DIAG-HOST cpu: $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2) x$(nproc) hv=$(grep -m1 -o hypervisor /proc/cpuinfo 2>/dev/null) numa=$(ls -d /sys/devices/system/node/node* 2>/dev/null | wc -l) cmdline: $(cat /proc/cmdline 2>/dev/null)"
  # Arm knobs: graph queue count (HIP) and the K3 dual-stream MoE bound.
  env | grep -E '^(DEBUG_HIP_|DEBUG_CLR_|AMD_DIRECT_DISPATCH|HIP_|HSA_|ROC_|ATOM_DUAL_STREAM|ATOM_DIAG_COH)' | sed 's/^/K31-DIAG-ARM /' || true
  # Which placement knobs this image's runtime knows (an unknown one is a no-op).
  _libs=$(ls /opt/rocm/lib/libamdhip64.so.* /opt/rocm/lib/libhsa-runtime64.so.* 2>/dev/null | tr '\n' ' ')
  echo "K31-DIAG-KNOBS $(for _k in HSA_ALLOCATE_QUEUE_DEV_MEM DEBUG_CLR_DEV_SIGNALS DEBUG_CLR_GRAPH_DEV_SIGNALS DEBUG_CLR_AQL_DEV_QUEUE DEBUG_CLR_AQL_BARRIER_OPT ROC_SYSTEM_SCOPE_SIGNAL HIP_FORCE_DEV_KERNARG HSA_NO_SCRATCH_RECLAIM; do printf '%s=%s ' "$_k" "$(cat $_libs 2>/dev/null | grep -a -c "$_k")"; done)libs=[$_libs]"
fi
# [Diag] Raw-AQL probe (k31_hwprobe), on both pools before the server starts:
# replays the in-situ early-pass packet pattern (idle queue, two dependency-free
# barriers, a barrier on a held signal, one k_mark workgroup per XCC) on every GPU
# and records which XCC passed early, plus CP wake-up / dependency latency, XCC
# start spread and host-memory load latency, to compare 1K1-030A, 1K2-040D, pitt.
if [ "${ATOM_DIAG_HWPROBE:-${ATOM_DIAG_MI350X_ONLY:-0}}" = "1" ] && [ "$TYPE" = "launch" ]; then
  _hw=/tmp/k31_hwprobe
  _arch=$( (/opt/rocm/llvm/bin/amdgpu-arch 2>/dev/null || true) | head -1)
  _arch=${_arch:-gfx950}
  if /opt/rocm/bin/hipcc --genco --offload-arch="$_arch" --no-gpu-bundle-output -O3 \
       -o "$_hw.hsaco" .github/scripts/diag/k31_hwk.hip > /tmp/k31_hwk.log 2>&1 \
     && /opt/rocm/llvm/bin/clang++ -O2 -std=c++17 -I/opt/rocm/include -o "$_hw" \
       .github/scripts/diag/k31_hwprobe.cpp -L/opt/rocm/lib -lhsa-runtime64 -lpthread \
       -Wl,-rpath,/opt/rocm/lib >> /tmp/k31_hwk.log 2>&1; then
    if head -c 24 "$_hw.hsaco" | grep -q CLANG_OFFLOAD_BUNDLE; then
      /opt/rocm/llvm/bin/clang-offload-bundler --type=o --unbundle --input="$_hw.hsaco" \
        --output="$_hw.elf" --targets="hipv4-amdgcn-amd-amdhsa--$_arch" >> /tmp/k31_hwk.log 2>&1 \
        && mv "$_hw.elf" "$_hw.hsaco"
    fi
    echo "K31-HWP-BUILD arch=$_arch"
    K31_HWP_PHASES="${ATOM_DIAG_HWPROBE_PHASES:-}" \
      timeout -k 10 300 "$_hw" "$_hw.hsaco" "${ATOM_DIAG_HWPROBE_SECONDS:-25}" 8 2>&1 \
      | grep -a -E '^K31-HWP' | head -900 || true
  else
    echo "K31-HWP-BUILD failed: $(tail -c 1500 /tmp/k31_hwk.log | tr '\n' ' ')"
  fi
fi
if [ "${ATOM_DIAG_MI350X_ONLY:-0}" = "1" ] && [ "$TYPE" != "stop" ]; then
  _dids=$( (cat /sys/class/drm/card*/device/device 2>/dev/null || true) | sort -u | tr '\n' ' ')
  if ! grep -q 0x75b0 <<< "$_dids"; then
    echo "K31-DIAG-SKIP ${TYPE}: not an MI350X runner (PCI device ids: ${_dids:-none})"
    exit 0
  fi
fi

# [Diag] ATOM_DIAG_PREGEMM=1: serve with aiter's Kimi-K3 BF16 GEMM table minus
# the 255 rows aiter #9181 added (all M >= 132, i.e. mixed/prefill steps), to
# test whether they are what raised the do-pool hang rate after 12-14.
if [ "${ATOM_DIAG_PREGEMM:-0}" = "1" ] && [ "$TYPE" = "launch" ]; then
  _k3="$(python3 -c 'import importlib.util,os;print(os.path.dirname(importlib.util.find_spec("aiter").origin))')/configs/model_configs/kimik3_bf16_tuned_gemm.csv"
  cp .github/benchmark/diag/kimik3_bf16_tuned_gemm_pre9181.csv "$_k3"
  echo "K31-DIAG-PREGEMM $(($(wc -l < "$_k3") - 1)) rows in $_k3"
fi

# [Diag] ATOM_DIAG_PROBE=1: no server. Launch runs a standalone probe that counts
# HIP cross-stream waits letting the waiting stream run early (the Kimi DSpark
# hang's first step), on whichever pool the job lands; every other step is a no-op.
if [ "${ATOM_DIAG_PROBE:-0}" = "1" ] && [ "$TYPE" != "stop" ]; then
  if [ "$TYPE" = "launch" ]; then
    echo "K31-PROBE pool pci=$( (cat /sys/class/drm/card*/device/device 2>/dev/null || true) | sort -u | tr '\n' ' ') amdgpu=$(cat /sys/module/amdgpu/version 2>/dev/null || echo '?') kernel=$(uname -r)"
    # v4: the server's early passes come at a graph's first fork (side queue idle,
    # main stream a few ms behind), so replay a dual-stream graph that starts with
    # main-stream work, host sync after each replay; the HIP fence counts early passes.
    # (v1-v3, eager fork/join with and without the custom all-reduce: no hit in 50M+ forks.)
    timeout 1200 python3 .github/scripts/diag/k31_graph_probe.py "${ATOM_DIAG_PROBE_SECONDS:-600}" 60 4 500 2>&1 | grep -a -E 'K31-PROBE|Error|error|Traceback' | head -60 || true
  fi
  echo "K31-DIAG-PROBE-ONLY ${TYPE}"
  exit 0
fi

print_device_mapping_debug() {
  [ "${ATOM_DEBUG_DEVICE_MAPPING:-0}" = "1" ] || return 0

  echo ""
  echo "========== PyTorch HIP device mapping before ATOM launch =========="
  python3 - <<'PY'
import os

keys = [
    "HIP_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "LOCAL_RANK",
    "RANK",
    "WORLD_SIZE",
]
for key in keys:
    print(f"{key}={os.environ.get(key)}")

try:
    import torch
except Exception as exc:
    print(f"torch import failed: {type(exc).__name__}: {exc}")
    raise SystemExit(0)

print(f"torch.version.hip={getattr(torch.version, 'hip', None)}")
print(f"torch.cuda.is_available={torch.cuda.is_available()}")
try:
    count = torch.cuda.device_count()
    print(f"torch.cuda.device_count={count}")
    for index in range(count):
        print(f"device[{index}]={torch.cuda.get_device_name(index)}")
except Exception as exc:
    print(f"torch cuda probe failed: {type(exc).__name__}: {exc}")
PY
}

if [ "$TYPE" == "launch" ]; then
  echo ""
  echo "========== Launching ATOM server =========="
  # Clear stale compile cache to avoid NameError from outdated generated code
  echo "Clearing compile cache..."
  rm -rf ~/.cache/atom/*
  PROFILER_ARGS=""
  if [ "${ENABLE_TORCH_PROFILER:-0}" == "1" ]; then
    PROFILER_ARGS="--torch-profiler-dir /app/trace --mark-trace"
    echo "Torch profiler enabled, trace output: /app/trace"
  fi

  # RTL (rocm-trace-lite) GPU kernel tracing
  RTL_CMD=""
  if [ "${ENABLE_RTL_PROFILER:-0}" == "1" ]; then
    RTL_TRACE_DIR="${ATOM_RTL_TRACE_DIR:-/app/rtl_traces}"
    mkdir -p "$RTL_TRACE_DIR"
    if command -v rtl &>/dev/null; then
      RTL_CMD="rtl trace -o ${RTL_TRACE_DIR}/trace.db --"
      echo "RTL profiler enabled, trace output: ${RTL_TRACE_DIR}"
    else
      echo "WARNING: RTL profiler requested but rtl command not found, skipping"
    fi
  fi

  ATOM_SERVER_LOG="${ATOM_SERVER_LOG:-/tmp/atom_server.log}"
  # Set by the workflow for output_length_check cases; the accuracy step's
  # collect_diagnostics.sh reads the same directory from the repo root.
  if [ -n "${ATOM_DIAG_DIR:-}" ]; then
    [[ "$ATOM_DIAG_DIR" = /* ]] || ATOM_DIAG_DIR="$PWD/$ATOM_DIAG_DIR"
    mkdir -p "$ATOM_DIAG_DIR"
    export ATOM_DIAG_DIR
    echo "ATOM_DIAG_DIR=$ATOM_DIAG_DIR"
    # The checkpoint on disk, hashed while the server loads it, so a bad run
    # shows whether the file itself differs from the hub. Detached: the
    # accuracy step (a separate docker exec) waits on the .done marker.
    if [ -d "$MODEL_PATH" ]; then
      rm -f "$ATOM_DIAG_DIR/verify_model_files.done"
      setsid nohup bash -c 'python3 .github/scripts/verify_model_files.py \
          --model-dir "$1" --repo-id "${1#/models/}" --out "$2" --workers 8; \
          touch "$2/verify_model_files.done"' _ "$MODEL_PATH" "$ATOM_DIAG_DIR" \
        > "$ATOM_DIAG_DIR/verify_model_files.log" 2>&1 < /dev/null &
    fi
  fi
  SERVER_PORT_ARGS=("--server-port" "$ATOM_SERVER_PORT")
  print_device_mapping_debug
  # [Diag] ATOM_DIAG_COH_SHIM=flush|dummy|hdp: LD_PRELOAD k31_coh_shim into the server. flush
  # writes every host signal reset and every new AQL packet back to DRAM (clflush) before
  # the doorbell; dummy does the same calls and fences on a private line (timing control);
  # hdp flushes HDP before every doorbell (for AQL rings in VRAM, HSA_ALLOCATE_QUEUE_DEV_MEM=1).
  if [ -n "${ATOM_DIAG_COH_SHIM:-}" ]; then
    _shim_cc=$(command -v /opt/rocm/llvm/bin/clang gcc cc 2>/dev/null | head -1)
    if "$_shim_cc" -O2 -shared -fPIC -o /tmp/k31_coh_shim.so .github/scripts/diag/k31_coh_shim.c \
        -Wl,--version-script=.github/scripts/diag/k31_coh_shim.map -ldl -lpthread; then
      export K31_SHIM_MODE="$ATOM_DIAG_COH_SHIM"
      export LD_PRELOAD="/tmp/k31_coh_shim.so${LD_PRELOAD:+:$LD_PRELOAD}"
      echo "K31-DIAG-SHIM built with $_shim_cc mode=$K31_SHIM_MODE: $(nm -D --defined-only /tmp/k31_coh_shim.so 2>/dev/null | grep -c hsa_) hsa symbols"
    else
      echo "K31-DIAG-SHIM build failed with ${_shim_cc:-no compiler}"
      exit 1
    fi
  fi
  echo ""
  echo "========== ATOM server command =========="
  echo "PYTHONUNBUFFERED=1 $RTL_CMD python -m atom.entrypoints.openai_server --model $MODEL_PATH ${SERVER_PORT_ARGS[@]} $PROFILER_ARGS ${EXTRA_ARGS[@]}"
  echo "=========================================="
  if [[ "${ATOM_BENCHMARK_CAPTURE:-0}" == 1 ]]; then
    python3 -m atom.benchmarks.results capture-launch \
      --output /tmp/atom-benchmark-launch.json -- \
      --model "$MODEL_PATH" "${SERVER_PORT_ARGS[@]}" $PROFILER_ARGS "${EXTRA_ARGS[@]}"
  fi
  PYTHONUNBUFFERED=1 $RTL_CMD python -m atom.entrypoints.openai_server --model "$MODEL_PATH" "${SERVER_PORT_ARGS[@]}" $PROFILER_ARGS "${EXTRA_ARGS[@]}" > "$ATOM_SERVER_LOG" 2>&1 &
  atom_server_pid=$!
  # The tail ends with this script (--pid), however it exits: no EXIT trap,
  # which every child this shell forks would inherit until it execs.
  tail -f --pid=$$ "$ATOM_SERVER_LOG" &
  _tail_launch_pid=$!

  echo ""
  echo "========== Waiting for ATOM server to start =========="
  # Phase 1: Wait for HTTP server to be up via /health endpoint (45 min max)
  max_retries=45
  retry_interval=60
  server_up=false
  for ((i=1; i<=max_retries; i++)); do
      if ! kill -0 $atom_server_pid 2>/dev/null; then
          echo "ATOM server process exited unexpectedly."
          echo "Last 50 lines of server log:"
          tail -50 "$ATOM_SERVER_LOG" 2>/dev/null || true
          exit 1
      fi
      if curl -sf "http://localhost:${ATOM_SERVER_PORT}/health" -o /dev/null; then
          echo "ATOM server HTTP endpoint is up."
          server_up=true
          break
      fi
      echo "Waiting for ATOM server to be ready... ($i/$max_retries)"
      sleep $retry_interval
  done
  if [ "$server_up" = false ]; then
      echo "ATOM server did not start after $((max_retries * retry_interval)) seconds."
      kill $atom_server_pid
      exit 1
  fi

  # Checksum the weights as loaded, before any request runs, so post_eval can
  # tell a bad load (pre_eval already off) from a write during the run.
  if [ -n "${ATOM_DIAG_DIR:-}" ]; then
    bash .github/scripts/collect_diagnostics.sh "$ATOM_SERVER_PORT" \
      accuracy_test_results/diag pre_eval || true
  fi

  # Phase 2: Warmup - send a real completion request to ensure model is fully ready
  # (CUDA graph capture, JIT compilation, etc. may still be in progress after /health returns OK)
  echo "========== Warming up ATOM server =========="
  warmup_retries=10
  warmup_interval=30
  warmup_done=false
  for ((i=1; i<=warmup_retries; i++)); do
      if ! kill -0 $atom_server_pid 2>/dev/null; then
          echo "ATOM server process exited unexpectedly during warmup."
          echo "Last 50 lines of server log:"
          tail -50 "$ATOM_SERVER_LOG" 2>/dev/null || true
          exit 1
      fi
      if curl -sf "http://localhost:${ATOM_SERVER_PORT}/v1/completions" \
          -H "Content-Type: application/json" \
          -d '{"model":"'"$MODEL_PATH"'","prompt":"hi","max_tokens":1}' \
          -o /dev/null --max-time 120; then
          echo "ATOM server warmup completed successfully."
          warmup_done=true
          break
      fi
      echo "Warmup attempt $i/$warmup_retries failed, retrying in ${warmup_interval}s..."
      sleep $warmup_interval
  done
  if [ "$warmup_done" = false ]; then
      echo "ATOM server warmup failed after $((warmup_retries * warmup_interval)) seconds."
      kill $atom_server_pid
      exit 1
  fi

  # Stop streaming server log now that launch is complete;
  # test phases (accuracy/benchmark) keep their output clean.
  # Full server log is available via the workflow "Dump server log" step.
  kill $_tail_launch_pid 2>/dev/null || true
fi

if [ "$TYPE" == "accuracy" ]; then
  echo ""
  if ! command -v lm_eval >/dev/null 2>&1; then
    echo "========== Installing lm-eval =========="
    pip install lm-eval[api]
  else
    echo "========== lm-eval already installed; skipping installation =========="
  fi

  echo ""
  echo "========== Running accuracy test =========="
  ATOM_CLIENT_LOG="${ATOM_CLIENT_LOG:-/tmp/atom_client.log}"
  ACCURACY_TIMEOUT_MINUTES="${ACCURACY_TIMEOUT_MINUTES:-30}"
  if ! [[ "$ACCURACY_TIMEOUT_MINUTES" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: ACCURACY_TIMEOUT_MINUTES must be a positive integer, got '${ACCURACY_TIMEOUT_MINUTES}'"
    exit 2
  fi
  # Set umask so files created by lm_eval are world-readable (container runs as root,
  # host runner user needs to read results via the shared volume mount)
  umask 0022
  mkdir -p accuracy_test_results
  RUN_TAG=$(date +%Y%m%d%H%M%S)
  OUTPUT_PATH=accuracy_test_results/${RUN_TAG}
  FLAT_RESULT_FILE=accuracy_test_results/${RUN_TAG}.json
  CLIENT_COMMAND="${CLIENT_COMMAND:-}"
  if [[ "${CLIENT_COMMAND}" == "null" ]]; then
    CLIENT_COMMAND=""
  fi

  if [[ -n "${CLIENT_COMMAND}" ]]; then
    CLIENT_COMMAND_ARGS=()
    while IFS= read -r -d '' token; do
      CLIENT_COMMAND_ARGS+=("${token}")
    done < <(
      CLIENT_COMMAND="${CLIENT_COMMAND}" \
      MODEL_PATH_VALUE="${MODEL_PATH}" \
      OUTPUT_PATH_VALUE="${OUTPUT_PATH}" \
      python3 - <<'PY'
import os
import shlex
import sys

client_command = os.environ["CLIENT_COMMAND"]
replacements = {
    "${MODEL_PATH}": os.environ["MODEL_PATH_VALUE"],
    "$MODEL_PATH": os.environ["MODEL_PATH_VALUE"],
    "${OUTPUT_PATH}": os.environ["OUTPUT_PATH_VALUE"],
    "$OUTPUT_PATH": os.environ["OUTPUT_PATH_VALUE"],
}
for src, dst in replacements.items():
    client_command = client_command.replace(src, dst)

for token in shlex.split(client_command):
    sys.stdout.write(token)
    sys.stdout.write("\0")
PY
    )

    if [[ ${#CLIENT_COMMAND_ARGS[@]} -eq 0 ]]; then
      echo "ERROR: CLIENT_COMMAND is set but empty after parsing."
      exit 2
    fi

    for arg in "${CLIENT_COMMAND_ARGS[@]}"; do
      if [[ "${arg}" =~ \$\{[A-Z0-9_]+\} ]] || [[ "${arg}" =~ \$[A-Z_][A-Z0-9_]* ]]; then
        echo "ERROR: CLIENT_COMMAND contains unresolved placeholder after expansion: ${arg}"
        exit 2
      fi
    done

    echo "Using custom lm-eval command from client_command: ${CLIENT_COMMAND}"
    # Background the client + tee pipeline in its own process group so
    # wait_infer_drain.sh can supervise the engine in the foreground and we
    # can SIGTERM the whole group on hang/fault. `set -m` (job control)
    # gives each backgrounded pipeline its own pgid == $!.
    set -m
    ( "${CLIENT_COMMAND_ARGS[@]}" 2>&1 | tee "$ATOM_CLIENT_LOG" ) &
    CLIENT_PID=$!
    set +m
  else
    echo "Using default lm-eval command."
    # output_length_check cases keep every response (copied to the diag artifact).
    LOG_SAMPLES_ARGS=()
    if [ "${OUTPUT_LENGTH_CHECK:-0}" = "1" ]; then
      LOG_SAMPLES_ARGS=("--log_samples")
    fi
    set -m
    (
      lm_eval --model local-completions \
              --model_args "model=${MODEL_PATH},base_url=http://localhost:${ATOM_SERVER_PORT}/v1/completions,num_concurrent=65,max_retries=3,tokenized_requests=False,trust_remote_code=True" \
              --tasks gsm8k \
              --num_fewshot 3 \
              --output_path "${OUTPUT_PATH}" \
              ${LOG_SAMPLES_ARGS[@]+"${LOG_SAMPLES_ARGS[@]}"} \
              2>&1 | tee "$ATOM_CLIENT_LOG"
    ) &
    CLIENT_PID=$!
    set +m
  fi

  # Supervise: drain detects engine fault (exit 2 in <=10s), engine hang
  # (exit 1 in <=60s), clean completion (exit 0 when client gone + no
  # pending output), or timeout (exit 4 at MAX_MIN). Without this the
  # accuracy step burns the full `timeout-minutes` whenever an aiter
  # kernel asserts mid-prefill or a GPU faults — lm_eval just keeps
  # retrying against a dead engine for 30 min.
  echo "========== Supervising client with wait_infer_drain.sh =========="
  # STUCK_POLLS=18 (×10s = 3 min) keeps drain patient through:
  #   - benchmark warmup phases (tqdm rarely flushes during the initial
  #     concurrency burst on short ISL configs)
  #   - DP-attention SHM coordination warnings (`shared memory broadcast
  #     block found in 60.0 seconds` is CPU-idle waiting, not a hang)
  # Real GPU hangs / faults still surface within ACCURACY_TIMEOUT_MINUTES.
  DRAIN_RC=0
  bash scripts/wait_infer_drain.sh 8000 "$ACCURACY_TIMEOUT_MINUTES" 10 "$ATOM_CLIENT_LOG" 18 || DRAIN_RC=$?
  if [ "$DRAIN_RC" -ne 0 ]; then
    if [ "$DRAIN_RC" -eq 1 ]; then
      # Engine hang: keep the evidence before anything is killed (uploaded with the diag artifact).
      bash .github/scripts/atom_stall_capture.sh accuracy_test_results/diag/gpu-stall || true
    fi
    echo "wait_infer_drain.sh exit=$DRAIN_RC — killing client pgid $CLIENT_PID"
    # `kill -- -PGID` signals the whole group (set -m made CLIENT_PID == pgid).
    # Negative target requires `--` separator so bash doesn't parse it as a flag.
    kill -TERM -- -"$CLIENT_PID" 2>/dev/null || true
    for _ in 1 2 3 4 5; do
      kill -0 "$CLIENT_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL -- -"$CLIENT_PID" 2>/dev/null || true
    wait "$CLIENT_PID" 2>/dev/null || true
    exit "$DRAIN_RC"
  fi
  # Drain clean: client should be near-done. Reap exit status.
  wait "$CLIENT_PID" || true

  RESULT_FILENAME=$(
    python3 - <<PY
from pathlib import Path

candidate_roots = [Path("${OUTPUT_PATH}"), Path("accuracy_test_results")]
json_candidates = []
for root in candidate_roots:
    if root.is_file() and root.suffix == ".json":
        json_candidates.append(root)
    elif root.is_dir():
        for path in root.rglob("*.json"):
            if path.is_file():
                json_candidates.append(path)

if not json_candidates:
    print("")
else:
    latest = max(json_candidates, key=lambda path: path.stat().st_mtime_ns)
    print(str(latest))
PY
  )
  if [[ -z "${RESULT_FILENAME}" || ! -f "${RESULT_FILENAME}" ]]; then
    echo "ERROR: No results JSON file found under ${OUTPUT_PATH} or accuracy_test_results"
    exit 2
  fi

  if [[ "${RESULT_FILENAME}" != "${FLAT_RESULT_FILE}" ]]; then
    cp -f "${RESULT_FILENAME}" "${FLAT_RESULT_FILE}"
    RESULT_FILENAME="${FLAT_RESULT_FILE}"
  fi

  if [ -n "${ATOM_DOCKER_IMAGE:-}" ] || [ -n "${GPU_NAME:-}" ] || [ -n "${GPU_VRAM_GB:-}" ] || [ -n "${ROCM_VERSION:-}" ]; then
    RESULT_FILE="${RESULT_FILENAME}" \
    ATOM_DOCKER_IMAGE="${ATOM_DOCKER_IMAGE:-}" \
    GPU_NAME="${GPU_NAME:-}" \
    GPU_VRAM_GB="${GPU_VRAM_GB:-}" \
    ROCM_VERSION="${ROCM_VERSION:-}" \
    python3 - <<'PY'
import json
import os

result_file = os.environ["RESULT_FILE"]
with open(result_file, "r", encoding="utf-8") as f:
    data = json.load(f)

metadata = data.setdefault("atom_ci_metadata", {})
if os.environ.get("ATOM_DOCKER_IMAGE"):
    metadata["docker_image"] = os.environ["ATOM_DOCKER_IMAGE"]
if os.environ.get("GPU_NAME"):
    metadata["gpu_name"] = os.environ["GPU_NAME"]
if os.environ.get("GPU_VRAM_GB"):
    try:
        metadata["gpu_vram_gb"] = int(float(os.environ["GPU_VRAM_GB"]))
    except ValueError:
        pass
if os.environ.get("ROCM_VERSION"):
    metadata["rocm_version"] = os.environ["ROCM_VERSION"]

with open(result_file, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)
PY
  fi

  # Extract MTP acceptance rate from server log (if present)
  ATOM_SERVER_LOG="${ATOM_SERVER_LOG:-/tmp/atom_server.log}"
  if [ -f "$ATOM_SERVER_LOG" ]; then
    RESULT_FILE="${RESULT_FILENAME}" \
    ATOM_SERVER_LOG="$ATOM_SERVER_LOG" \
    python3 - <<'PY'
import json, os, re

result_file = os.environ["RESULT_FILE"]
server_log = os.environ["ATOM_SERVER_LOG"]

with open(result_file, "r", encoding="utf-8") as f:
    data = json.load(f)

with open(server_log, encoding="utf-8", errors="replace") as f:
    for line in reversed(f.readlines()):
        if "[MTP Stats " in line and "Interval" not in line:
            m = re.search(
                r"Average toks/fwd: ([\d.]+).*Acceptance rate: ([\d.]+)%",
                line,
            )
            if m:
                meta = data.setdefault("atom_ci_metadata", {})
                meta["mtp_acceptance_rate"] = float(m.group(2))
                meta["avg_tokens_per_forward"] = float(m.group(1))
                break

with open(result_file, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)
PY
  fi

  # Catalog cases with output_length_check: the server is still up; flag a run
  # whose every request ran to the generation limit (no stop ever emitted).
  # Reads /metrics only; reporting only, pass/fail is unchanged.
  # Then the host fingerprint and every rank's state checksums, kept for every
  # run of such a case so a bad run has good ones of the same commit to diff.
  if [ "${OUTPUT_LENGTH_CHECK:-0}" = "1" ]; then
    python3 .github/scripts/output_length_health.py \
      --result-file "${RESULT_FILENAME}" \
      --port "$ATOM_SERVER_PORT" || true
    # lm_eval's per-request responses (--log_samples), into the diag artifact.
    mkdir -p accuracy_test_results/diag
    find "${OUTPUT_PATH}" -name 'samples_*.jsonl' \
      -exec cp -f {} accuracy_test_results/diag/ \; || true
    bash .github/scripts/collect_diagnostics.sh "$ATOM_SERVER_PORT" \
      accuracy_test_results/diag post_eval || true
    # The on-disk checkpoint hash started at launch: wait for it (30 min max).
    vlog=accuracy_test_results/diag/verify_model_files.log
    if [ -f "$vlog" ]; then
      for ((i = 0; i < 180; i++)); do
        [ -f accuracy_test_results/diag/verify_model_files.done ] && break
        sleep 10
      done
      [ -f accuracy_test_results/diag/verify_model_files.done ] \
        || echo "verify_model_files: still hashing after 30 min; not waiting"
      cat "$vlog" || true
    fi
  fi

  echo "Accuracy test results saved to ${RESULT_FILENAME}"
fi

if [ "$TYPE" == "stop" ]; then
  echo ""
  echo "========== Stopping ATOM server =========="

  # Generate RTL trace summary before killing the server
  RTL_TRACE_DIR="${ATOM_RTL_TRACE_DIR:-/app/rtl_traces}"
  if [ -d "$RTL_TRACE_DIR" ] && ls "$RTL_TRACE_DIR"/trace*.db 1>/dev/null 2>&1; then
    echo "Generating RTL trace summary..."
    for db in "$RTL_TRACE_DIR"/trace*.db; do
      rtl summary "$db" > "${db%.db}_summary.txt" 2>/dev/null || true
    done
    echo "RTL traces: $(ls "$RTL_TRACE_DIR"/*.db 2>/dev/null | wc -l) db files"
  fi

  # Wait for trace files to finish writing (before killing the server process)
  TRACE_DIR="${TORCH_PROFILER_DIR:-/app/trace}"
  if [ -d "$TRACE_DIR" ]; then
    echo "Waiting for trace files to finish writing..."
    for i in $(seq 1 120); do
      TMP_COUNT=$(find "$TRACE_DIR" -name '*.tmp' 2>/dev/null | wc -l)
      if [ "$TMP_COUNT" -eq 0 ]; then
        echo "Trace files ready after ${i}s"
        break
      fi
      [ "$i" -eq 120 ] && echo "WARNING: trace .tmp files still present after 120s"
      sleep 1
    done
  fi

  # Kill server processes
  pkill -f 'atom.entrypoints' || true
  sleep 2
  pkill -9 -f 'multiprocessing.spawn' || true
  pkill -9 -f 'multiprocessing.resource_tracker' || true

  # Wait for GPU memory to release
  echo "Waiting for GPU memory to release..."
  for i in $(seq 1 60); do
    USED_GPUS=$(rocm-smi --showmemuse 2>/dev/null | grep "VRAM%" | awk '{print $NF}' | awk '$1 > 0' | wc -l 2>/dev/null || echo "0")
    if [ "$USED_GPUS" -eq 0 ]; then
      echo "GPU memory released after ${i}s"
      break
    fi
    if [ "$i" -eq 60 ]; then
      echo "WARNING: GPU memory still in use after 60s, force killing GPU processes"
      rocm-smi --showpidgpus 2>&1 | grep -oP 'PID \K\d+' | while read pid; do
        kill -9 "$pid" 2>/dev/null || true
      done
      sleep 5
    fi
    sleep 1
  done
  echo "Server stopped."
fi

if [ "$TYPE" == "benchmark" ]; then
  echo ""
  echo "========== Running benchmark test =========="
  ATOM_CLIENT_LOG="${ATOM_CLIENT_LOG:-/tmp/atom_client.log}"
  RESULT_FILENAME=${RESULT_FILENAME:-benchmark_result}
  BENCH_KIND="${BENCH_KIND:-random}"
  ATOM_BUNDLE_WORK="${ATOM_BUNDLE_WORK:-$PWD/benchmark-evidence/${RESULT_FILENAME}}"
  mkdir -p "$ATOM_BUNDLE_WORK"
  AGENTIC_OUT_DIR="$ATOM_BUNDLE_WORK/aiperf"
  bundle_kind=random
  bundle_records=(--records "$ATOM_BUNDLE_WORK/requests.jsonl")
  if [ "$BENCH_KIND" == "aiperf_agentic" ]; then
    # Replays AgentX session traces instead of the random ISL/OSL sweep.
    # `agentic_prepare` sets AGENTIC_OUT_DIR and BENCH_MAX_MIN.
    # shellcheck source=aiperf_agentic.sh
    source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/aiperf_agentic.sh"
    agentic_prepare
    export AGENTX_VENV
    # The harness identity the bundle's configuration records.
    harness_identity=()
    mapfile -t harness_identity < <(PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" "${AGENTX_VENV}/bin/python" -c \
      'from atom.benchmarks.results.metadata import installed_package; h=installed_package("agentx-harness"); print(h["version"] or ""); print(h["sha"] or "")')
    export ATOM_HARNESS_VERSION="${harness_identity[0]:-}"
    export ATOM_HARNESS_SHA="${harness_identity[1]:-}"
    bundle_kind=agentic
    bundle_records=(--record-format aiperf --records "$AGENTIC_OUT_DIR/profile_export.jsonl" --raw-dir "$AGENTIC_OUT_DIR")
  else
    BENCH_MAX_MIN=${ATOM_BENCHMARK_MAX_MINUTES:-120}
  fi
  bundle_flags=()
  [[ "${ATOM_BUNDLE_REQUIRE_FULL:-0}" == 1 ]] && bundle_flags+=(--require-full)
  # The replay wrapper's bounded stop_profile request flushes traces on a stop.
  [[ "${ENABLE_TORCH_PROFILER:-0}" == 1 ]] && bundle_flags+=(--stop-grace 135)
  # The phase (benchmark_phase.sh) runs in another process: what it reads.
  export MODEL_PATH ATOM_SERVER_PORT ATOM_CLIENT_LOG RESULT_FILENAME BENCH_KIND \
    ATOM_BUNDLE_WORK AGENTIC_OUT_DIR BENCH_MAX_MIN
  # One process owns the cell's bundle: it runs the phase (client, drain
  # supervision, result post-processing) and packages whatever way the phase
  # ends; this shell neither traps nor packages.
  python3 -m atom.benchmarks.results run \
    --kind "$bundle_kind" --model "$MODEL_PATH" --concurrency "$CONC" \
    --work "$ATOM_BUNDLE_WORK" \
    --output "${ATOM_BUNDLE_OUTPUT:-$PWD/benchmark-bundles/${RESULT_FILENAME}}" \
    --server-url "http://localhost:${ATOM_SERVER_PORT}/metrics" \
    --launch /tmp/atom-benchmark-launch.json \
    "${bundle_records[@]}" \
    --client-log "$ATOM_CLIENT_LOG" \
    --server-log "${ATOM_SERVER_LOG:-/tmp/atom_server.log}" \
    --harness-summary "${RESULT_FILENAME}.json" \
    "${bundle_flags[@]}" \
    -- bash "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/benchmark_phase.sh"
fi
