#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# ATOMESH_SUBMIT_MODE=held: run a benchmark cell on nodes the team already holds
# with scheduler hold jobs, without submitting a job of its own.
#
# Why: on TW every amd-atom-qos node is taken by the team's hold jobs (the QOS
# caps the group at 19 nodes), so a cell submitted with sbatch waits on
# QOSGrpNodeLimit for ever. The held nodes are reachable by ssh and shared
# through the team GPU pool (gpool), so the cell takes a pool lease for its
# nodes and starts the same per-node worker the Spur path starts with srun
# (`pd_slurm_job.sh --spur-worker`). Everything after the workers -- rank rc
# files, result reconciliation, reports -- is the Spur path's.
#
# Sourced by pd_submit.sh after its environment is exported. Needs an explicit
# node list (cell nodes), one node per rank. Settings:
#   ATOMESH_GPOOL_BIN         gpool CLI (default: the team's shared install)
#   ATOMESH_HELD_GPOOL        auto (default): lease the nodes unless the pool
#                             shows all of them as excluded (an owner's
#                             exclusive nodes hand out no lease); 0: never lease
#   ATOMESH_HELD_LEASE_WAIT   how long to queue for the lease (default 12h: a
#                             busy pool hands two whole nodes out late, and
#                             the job itself may run for a day)
# A held run never kills GPU holders and never stops other jobs' containers: a
# busy GPU fails the cell in the preflight.

ATOMESH_GPOOL_BIN="${ATOMESH_GPOOL_BIN:-/share_nfs/yajizhan/gpu-pool/bin/gpool}"
HELD_LEASE=""
HELD_WORKER_PIDS=()
HELD_SSH=(ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o StrictHostKeyChecking=accept-new)

held_log() { echo "[held] $*"; }

# gpool's -t takes a rough run time of at most four hours.
held_lease_estimate() {
  local limit="${SLURM_TIME_LIMIT:-04:00:00}" h=4 m=0
  if [[ "${limit}" =~ ^([0-9]+):([0-9]+)(:[0-9]+)?$ ]]; then
    h=$((10#${BASH_REMATCH[1]})); m=$((10#${BASH_REMATCH[2]}))
  fi
  local minutes=$(( h * 60 + m ))
  (( minutes > 240 )) && minutes=240
  (( minutes < 10 )) && minutes=10
  echo "${minutes}m"
}

# 0 when the pool shows every node as excluded, 1 when none is, 2 when mixed.
held_nodes_excluded() {
  local status node short excluded=0 pooled=0
  status="$("${ATOMESH_GPOOL_BIN}" status 2>/dev/null)" || return 1
  for node in "${NODE_ARRAY[@]}"; do
    short="${node##*-}"
    if awk -v n="${short}" '$1 == n' <<< "${status}" | grep -q 'excluded'; then
      excluded=$((excluded + 1))
    else
      pooled=$((pooled + 1))
    fi
  done
  if (( pooled == 0 )); then return 0; fi
  if (( excluded == 0 )); then return 1; fi
  return 2
}

held_acquire_lease() {
  local mode="${ATOMESH_HELD_GPOOL:-auto}" short_nodes=() node out rc
  if [[ "${mode}" == "0" ]]; then
    held_log "no pool lease asked for (ATOMESH_HELD_GPOOL=0)"
    return 0
  fi
  if [[ ! -x "${ATOMESH_GPOOL_BIN}" ]]; then
    echo "ERROR: held submit needs the gpool CLI at ${ATOMESH_GPOOL_BIN} (or ATOMESH_HELD_GPOOL=0 on nodes outside the pool)" >&2
    return 2
  fi
  rc=0; held_nodes_excluded || rc=$?
  if (( rc == 0 )); then
    held_log "${NODE_LIST}: excluded from the pool by their owner, no lease to take"
    return 0
  fi
  if (( rc == 2 )); then
    echo "ERROR: ${NODE_LIST} mixes pool nodes and nodes excluded from the pool; pick one kind" >&2
    return 2
  fi
  for node in "${NODE_ARRAY[@]}"; do short_nodes+=("${node##*-}"); done
  held_log "asking the pool for ${NUM_NODES} whole node(s) among ${short_nodes[*]} (queueing up to ${ATOMESH_HELD_LEASE_WAIT:-12h})"
  out="$("${ATOMESH_GPOOL_BIN}" acquire -n "${NUM_NODES}" -g 8 \
    --node "$(IFS=,; echo "${short_nodes[*]}")" -t "$(held_lease_estimate)" \
    --wait --timeout "${ATOMESH_HELD_LEASE_WAIT:-12h}" \
    -p "atomesh CI ${ATOMESH_CELL_ID} (run ${GITHUB_RUN_ID:-local}, ${GITHUB_ACTOR:-$(id -un)})" 2>&1)" || {
    echo "${out}"
    echo "ERROR: no pool lease for ${NODE_LIST}" >&2
    return 1
  }
  echo "${out}"
  HELD_LEASE="$(grep -o 'GRANTED L[0-9a-f]*' <<< "${out}" | head -n 1 | cut -d' ' -f2)"
  if [[ -z "${HELD_LEASE}" ]]; then
    echo "ERROR: could not read the lease id from gpool's answer" >&2
    return 1
  fi
  printf '%s\n' "${HELD_LEASE}" > "${RESULT_DIR}/${ATOMESH_CELL_ID}.gpool-lease"
}

held_release_lease() {
  [[ -n "${HELD_LEASE}" ]] || return 0
  local note="$1" i
  for i in 1 2 3 4 5 6; do
    if "${ATOMESH_GPOOL_BIN}" release "${HELD_LEASE}" --note "${note}" >/dev/null 2>&1; then
      held_log "released ${HELD_LEASE}: ${note}"
      HELD_LEASE=""
      return 0
    fi
    # gpool refuses while the GPUs still hold memory; the containers are gone,
    # the driver frees the memory a little later.
    sleep 20
  done
  echo "WARNING: could not release pool lease ${HELD_LEASE}; release it by hand: gpool release ${HELD_LEASE}" >&2
}

# The environment a worker inherits from srun, written once to shared storage.
held_write_env() {
  local file="$1"
  export -p | grep -Ev '^declare -x (PATH|HOME|USER|LOGNAME|SHELL|PWD|OLDPWD|HOSTNAME|TMPDIR|TERM|SHLVL|MAIL|_|LS_COLORS|SSH_[A-Z_]*|XDG_[A-Z_]*|DBUS_[A-Z_]*|RUNNER_TEMP|RUNNER_TOOL_CACHE)=' > "${file}"
  chmod 0600 "${file}"
}

held_stop_workers() {
  local pid
  for pid in "${HELD_WORKER_PIDS[@]}"; do
    kill -TERM "${pid}" 2>/dev/null || true
  done
  # A killed ssh does not take the remote worker with it: stop this job's
  # containers by name, which ends the workers through their own cleanup.
  local idx node suffix
  for idx in "${!NODE_ARRAY[@]}"; do
    node="${NODE_ARRAY[$idx]}"
    for suffix in "" "-benchmark" "-eval"; do
      "${HELD_SSH[@]}" "${node}" "docker rm -f atomesh-${ATOMESH_CELL_ID}-${JOB_ID}-${idx}${suffix}" >/dev/null 2>&1 || true
    done
    "${HELD_SSH[@]}" "${node}" "pkill -TERM -f 'pd_slurm_job.sh --spur-worker.*' -u \"\$(id -u)\"" >/dev/null 2>&1 || true
  done
}

# A cancelled workflow gives the step about ten seconds before it kills its
# process tree; stopping the workers over ssh and waiting for the GPU memory
# to go takes longer, and a submitter killed halfway keeps the lease (run
# 46529635691). So the cleanup runs in a session of its own and outlives it.
# Without RUNNER_TRACKING_ID: at the end of a job the runner kills every
# process that still carries it, which ended the first detached cleanup
# before its release (run 46571519225).
held_on_signal() {
  trap '' INT TERM HUP
  trap - EXIT
  local log="${SLURM_STATUS_DIR:-${LOG_ROOT}}/held-cleanup.log"
  echo "=== held submit interrupted; stopping workers on ${NODE_LIST} and releasing ${HELD_LEASE:-no lease} (log: ${log}) ===" >&2
  env -u RUNNER_TRACKING_ID setsid bash -c "
    $(declare -p ATOMESH_GPOOL_BIN ATOMESH_CELL_ID JOB_ID HELD_LEASE NODE_ARRAY HELD_SSH HELD_WORKER_PIDS)
    $(declare -f held_log held_stop_workers held_release_lease)
    held_stop_workers
    held_release_lease interrupted
  " < /dev/null >> "${log}" 2>&1 &
  exit 143
}

held_submit() {
  local idx node ip peers=() env_file rc worker_rc=0 preflight_rc=0 remote
  if [[ -z "${NODE_LIST}" || "${#NODE_ARRAY[@]}" -ne "${NUM_NODES}" ]]; then
    echo "ERROR: held submit needs exactly ${NUM_NODES} named node(s), got '${NODE_LIST}'" >&2
    return 2
  fi
  export ATOMESH_RUN_TOKEN="$(python3 -c 'import uuid; print(uuid.uuid4().hex)')"
  # Numeric like a scheduler id (container names and their stale-job check
  # parse it), and far above anything the scheduler hands out.
  JOB_ID="9$(date +%s)"
  echo "${JOB_ID}" | tee "${RESULT_DIR}/${ATOMESH_CELL_ID}.slurm-job-id"
  SLURM_STATUS_DIR="${LOG_ROOT}/slurm_job-${JOB_ID}"
  mkdir -p "${SLURM_STATUS_DIR}"

  trap held_on_signal INT TERM HUP
  trap 'held_stop_workers; held_release_lease "submitter exited"' EXIT
  held_acquire_lease || return $?

  for node in "${NODE_ARRAY[@]}"; do
    ip="$("${HELD_SSH[@]}" "${node}" "ip route get 1.1.1.1 | awk '/src/ {print \$7; exit}'" 2>/dev/null)" || ip=""
    if [[ -z "${ip}" ]]; then
      echo "ERROR: cannot reach ${node} by ssh or resolve its address" >&2
      held_release_lease "not started: ${node} unreachable"
      return 1
    fi
    peers+=("${ip}")
  done

  # What the Spur scheduler would put into each worker's environment.
  export SPUR_JOB_ID="${JOB_ID}"
  export SPUR_PEER_NODES="$(IFS=,; echo "${peers[*]}")"
  export SPUR_NODELIST="${NODE_LIST}"
  export ATOMESH_HELD_SUBMIT=1
  export ATOMESH_KILL_GPU_HOLDERS=0
  export GITHUB_WORKSPACE="${REPO_ROOT}"
  env_file="${LOG_ROOT}/held-env-${JOB_ID}.sh"
  held_write_env "${env_file}"
  remote="set -a; source $(printf '%q' "${env_file}"); set +a; cd /tmp"

  echo "=== held job ${JOB_ID}: GPU preflight on ${NODE_LIST} ==="
  for idx in "${!NODE_ARRAY[@]}"; do
    "${HELD_SSH[@]}" "${NODE_ARRAY[$idx]}" \
      "${remote}; SPUR_TASK_OFFSET=${idx} bash $(printf '%q' "${JOB_SCRIPT}") --spur-preflight" \
      2>&1 | sed -u "s/^/[held:preflight:${idx}] /" || preflight_rc=$?
  done
  if [[ "${preflight_rc}" -ne 0 ]]; then
    echo "=== held job ${JOB_ID}: GPU preflight failed; busy: $(ls "${SLURM_STATUS_DIR}/gpu-busy" 2>/dev/null | paste -sd, -) ===" >&2
    held_release_lease "not started: GPUs busy"
    SLURM_STATE=FAILED; SLURM_EXIT_CODE="${preflight_rc}:0"; SLURM_JOB_RC="${preflight_rc}"; SBATCH_RC="${preflight_rc}"
    return 0
  fi

  # The pool takes back GPUs that hold no memory for 30 minutes, and a cell
  # first pulls its image, builds the router and brings its Store up (19
  # minutes without GPU memory on the prefill node of a 1 TiB cell). One touch
  # as the start-up begins, as the pool's rules provide for; no touch loop.
  if [[ -n "${HELD_LEASE}" ]]; then
    "${ATOMESH_GPOOL_BIN}" touch "${HELD_LEASE}" >/dev/null 2>&1 || true
  fi
  echo "=== held job ${JOB_ID}: starting ${NUM_NODES} node worker(s) on ${NODE_LIST} ==="
  for idx in "${!NODE_ARRAY[@]}"; do
    (
      set -o pipefail
      rank_rc=0
      "${HELD_SSH[@]}" "${NODE_ARRAY[$idx]}" \
        "${remote}; SPUR_TASK_OFFSET=${idx} bash $(printf '%q' "${JOB_SCRIPT}") --spur-worker" \
        2>&1 | tee "${SLURM_STATUS_DIR}/held-rank-${idx}.out" | sed -u "s/^/[held:${idx}] /" || rank_rc=$?
      # The submitter reads each rank's code from here: `wait -n` loses the
      # code of a rank that ended before it was called.
      printf '%s\n' "${rank_rc}" > "${SLURM_STATUS_DIR}/held-rank-${idx}.rc.tmp"
      mv "${SLURM_STATUS_DIR}/held-rank-${idx}.rc.tmp" "${SLURM_STATUS_DIR}/held-rank-${idx}.rc"
    ) &
    HELD_WORKER_PIDS+=("$!")
  done
  # srun --kill-on-bad-exit: the first failed rank ends the others.
  local done_ranks=0 stopped=0
  while (( done_ranks < NUM_NODES )); do
    done_ranks=0
    for idx in "${!NODE_ARRAY[@]}"; do
      [[ -f "${SLURM_STATUS_DIR}/held-rank-${idx}.rc" ]] || continue
      done_ranks=$((done_ranks + 1))
      rc="$(cat "${SLURM_STATUS_DIR}/held-rank-${idx}.rc")"
      if [[ "${rc}" != "0" && "${worker_rc}" == "0" ]]; then
        worker_rc="${rc}"
      fi
    done
    if (( worker_rc != 0 && stopped == 0 && done_ranks < NUM_NODES )); then
      echo "=== held job ${JOB_ID}: a rank failed rc=${worker_rc}; stopping the others ===" >&2
      held_stop_workers
      stopped=1
    fi
    if (( done_ranks < NUM_NODES )); then
      # A rank whose subshell died without writing its code must not hang the cell.
      # `jobs -pr` also reaps: `kill -0` still answers for an unreaped child.
      if [[ -z "$(jobs -pr)" ]] && ! compgen -G "${SLURM_STATUS_DIR}/held-rank-*.rc.tmp" >/dev/null; then
        sleep 1
        for idx in "${!NODE_ARRAY[@]}"; do
          [[ -f "${SLURM_STATUS_DIR}/held-rank-${idx}.rc" ]] || { (( worker_rc == 0 )) && worker_rc=1; printf '1\n' > "${SLURM_STATUS_DIR}/held-rank-${idx}.rc"; }
        done
      fi
      sleep "${ATOMESH_HELD_POLL_SECONDS:-2}"
    fi
  done
  wait 2>/dev/null || true
  HELD_WORKER_PIDS=()
  install_slurm_cancel_traps

  if (( worker_rc == 0 )); then SLURM_STATE=COMPLETED; else SLURM_STATE=FAILED; fi
  SLURM_EXIT_CODE="${worker_rc}:0"
  SLURM_JOB_RC="${worker_rc}"
  SBATCH_RC="${worker_rc}"
  echo "held_state=${SLURM_STATE}"
  echo "held job exit code: ${SBATCH_RC}"
  held_release_lease "cell ${ATOMESH_CELL_ID}: ${SLURM_STATE} rc=${worker_rc}"
}
