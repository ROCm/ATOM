#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# One copy of this script runs on each node in the Ray topology. Rank 0 is the
# Ray head and runs the launcher; the other ranks join it and wait for the exit
# code. scripts/launch_multinode.sh starts all of them.
set -euo pipefail

: "${SLURM_PROCID:?Set one rank per node}"
: "${SLURM_NTASKS:?Set the topology node count}"
if (( SLURM_NTASKS < 2 )); then
    echo "Expected at least two tasks, got ${SLURM_NTASKS}." >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXAMPLE_PATH="${1:-$SCRIPT_DIR}"
EXAMPLE_NAME="$(basename "$EXAMPLE_PATH")"
RANK="${SLURM_PROCID}"
DRAFT_NODE_RANK="${ATOMRL_DRAFT_NODE_RANK:-$((SLURM_NTASKS - 1))}"
if (( DRAFT_NODE_RANK < 0 || DRAFT_NODE_RANK >= SLURM_NTASKS )); then
    echo "Invalid ATOMRL_DRAFT_NODE_RANK=${DRAFT_NODE_RANK} " \
        "for ${SLURM_NTASKS} nodes." >&2
    exit 2
fi
HOST="$(hostname)"
HOST_IP="$(hostname -I | awk '{print $1}')"
RUN_ID="${ATOMRL_RUN_ID:-${SLURM_JOB_ID:-manual}}"

: "${DATA_ROOT:?Set DATA_ROOT to node-local storage holding the model}"
: "${SHARED_ROOT:?Set SHARED_ROOT to storage every node mounts at the same path}"
LOG_ROOT="${LOG_ROOT:-${SHARED_ROOT}/logs}"
MODEL_PATH="${MODEL_PATH:-${DATA_ROOT}/models/Kimi-K3}"
: "${DATASET_PATH:?Set DATASET_PATH to the training data train.jsonl}"
CONFIG_NAME="${CONFIG_NAME:-train_from_scratch.yaml}"
RECIPE="${CONFIG_NAME%.yaml}"
# The MXFP4 recipes keep their checkpoints and logs apart from the bf16 ones.
# scripts/launch_multinode.sh waits on COORD_DIR, so it names them the same way.
if [[ "${EXAMPLE_NAME}" == Kimi_K3_1_Pro_SDDD_MI350_ATOM ]]; then
    RUN_PREFIX=kimi_k3_1_pro_dspark_atom
    if [[ "$CONFIG_NAME" == smoke_test.yaml ]]; then RUN_PREFIX="${RUN_PREFIX}_smoke"; fi
elif [[ "${RECIPE}" == *_mxfp4 ]]; then
    RUN_PREFIX=kimi_k3_dspark_mxfp4_atom
else
    RUN_PREFIX=kimi_k3_dspark_atom
fi
CKPT_DIR="${CKPT_DIR:-${SHARED_ROOT}/checkpoints/${RUN_PREFIX}}"
CACHE_DIR="${CACHE_DIR:-${SHARED_ROOT}/cache/${RUN_PREFIX}}"
if [[ "${EXAMPLE_NAME}" == Kimi_K3_1_Pro_SDDD_MI350_ATOM ]]; then
    TOKEN_CACHE_DIR="${TOKEN_CACHE_DIR:-${DATA_ROOT}/cache/kimi_k3_1_pro_dspark_atom}"
else
    TOKEN_CACHE_DIR="${TOKEN_CACHE_DIR:-${DATA_ROOT}/cache/atomrl}"
fi
# Only train_from_scratch.yaml and train_from_scratch_mxfp4.yaml read the fixed
# eval slice.
EVAL_FIXED_PATH="${EVAL_FIXED_PATH:-}"
LOG_DIR="${LOG_DIR:-${LOG_ROOT}/${RUN_PREFIX}_${RUN_ID}}"
COORD_DIR="${SHARED_ROOT}/coord/${RUN_PREFIX}_${RUN_ID}"
DOCKER_IMAGE="${DOCKER_IMAGE:-kimi_k3_dspark_atom:latest}"
CONTAINER_NAME="kimi-k3-dspark-${RUN_ID}"
# Where the image holds the AtomRL project (docker/Dockerfile).
CONTAINER_REPO_DIR=/opt/atomrl/ATOM/atomrl
CONTAINER_EXAMPLE_DIR="${CONTAINER_REPO_DIR}/examples/SDDD/${EXAMPLE_NAME}"
CONTAINER_LAUNCHER="${CONTAINER_REPO_DIR}/examples/SDDD/Kimi_K3_SDDD_MI350_ATOM/ray_multinode_launcher.py"
RAY_PORT="${RAY_PORT:-26379}"
# Containers run with --network host, so Ray's default auxiliary ports are shared
# with everything else on the node. If another process already holds 10001 (the
# Ray client server), `ray start --head` fails with "Failed to bind to address
# 127.0.0.1:10001" and exits, which shows up only as "Ray cluster has 0/N active
# nodes". Nothing here uses a ray:// client or the dashboard, so move one and
# switch the other off.
RAY_CLIENT_PORT="${RAY_CLIENT_PORT:-26380}"

# Hidden states move over Mooncake TCP, not RDMA. Where an HCA accepts one RDMA
# client per process, a teacher's producer pool is capped at (number of HCAs) x
# 2 GiB, while one batch of 128 sequences publishes about 24 GiB, so the
# producer stalls until extract_hidden times out with zero steps completed. TCP
# has no memory-region limit and measured 2.0 GiB/s put plus 4.44 GiB/s
# cross-node get with eight fetchers. Set MOONCAKE_PROTOCOL=rdma only where that
# limit does not apply, and then also set MOONCAKE_DEVICE_NAME.
export MOONCAKE_PROTOCOL="${MOONCAKE_PROTOCOL:-tcp}"
export MOONCAKE_DEVICE_NAME="${MOONCAKE_DEVICE_NAME:-}"
# One teacher segment must hold every 32768-window batch that teacher has in
# flight. Memory is touched lazily. The launcher passes this value as a config
# override, so the yaml's global_segment_size does not take effect; change it
# here, and change both of the 256GB values together.
export MOONCAKE_GLOBAL_SEGMENT_SIZE="${MOONCAKE_GLOBAL_SEGMENT_SIZE:-256GB}"
export MOONCAKE_LOCAL_BUFFER_SIZE="${MOONCAKE_LOCAL_BUFFER_SIZE:-8GB}"
# Draft ranks only read, and all eight of them register a segment on one node.
export ATOMRL_DRAFT_MOONCAKE_SEGMENT_SIZE="${ATOMRL_DRAFT_MOONCAKE_SEGMENT_SIZE:-4GB}"
# The segmented producer pool exists to work around the per-registration size
# limit on RDMA. Over TCP a single store takes an arbitrarily large segment, so
# the pool collapses to one store.
export ATOMRL_TEACHER_MOONCAKE_SEGMENT_POOL_SIZE="${ATOMRL_TEACHER_MOONCAKE_SEGMENT_POOL_SIZE:-1}"
export ATOMRL_TEACHER_MOONCAKE_SEGMENT_SIZE="${ATOMRL_TEACHER_MOONCAKE_SEGMENT_SIZE:-256GB}"
export ATOMRL_TEACHER_MOONCAKE_POOL_WAIT_SECONDS="${ATOMRL_TEACHER_MOONCAKE_POOL_WAIT_SECONDS:-300}"
# A teacher has taken between five and twenty minutes to become ready,
# depending on storage. The engine's own limit is 600 s; a worker that dies
# while loading is reported at once either way.
export ATOMRL_TEACHER_READY_TIMEOUT_SECONDS="${ATOMRL_TEACHER_READY_TIMEOUT_SECONDS:-1800}"

for required in "${MODEL_PATH}" "${DATASET_PATH}"; do
    [[ -e "${required}" ]] || {
        echo "${HOST}: required path missing: ${required}" >&2
        exit 2
    }
done
CONFIG_FILE="${EXAMPLE_PATH}/configs/${CONFIG_NAME}"
[[ -f "${CONFIG_FILE}" ]] || {
    echo "${HOST}: no such config: ${CONFIG_FILE}" >&2
    exit 2
}
if grep -q 'oc.env:EVAL_FIXED_PATH' "${CONFIG_FILE}" && [[ ! -e "${EVAL_FIXED_PATH}" ]]; then
    echo "${HOST}: ${CONFIG_NAME} needs EVAL_FIXED_PATH, missing: ${EVAL_FIXED_PATH:-<unset>}" >&2
    exit 2
fi
IMAGE_ID="$(docker image inspect --format '{{.Id}}' "${DOCKER_IMAGE}")"

mkdir -p "${COORD_DIR}" "${LOG_DIR}" "${CKPT_DIR}" "${CACHE_DIR}" "${TOKEN_CACHE_DIR}"
# A remote-exec tool may replay a detached command while it sets the step up.
# An atomic per-rank directory makes the launch idempotent so only one process
# can create the Ray container for this RUN_ID.
RANK_LAUNCH_LOCK="${COORD_DIR}/rank-${RANK}.launch-lock"
if ! mkdir "${RANK_LAUNCH_LOCK}" 2>/dev/null; then
    echo "${HOST}: duplicate rank launch ignored for run ${RUN_ID}"
    exit 0
fi
printf '%s %s\n' "${HOST}" "${HOST_IP}" >"${COORD_DIR}/node-${RANK}"
printf '%s\n' "${IMAGE_ID}" >"${COORD_DIR}/image-${RANK}"

cleanup() {
    docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
}
on_exit() {
    rc=$?
    if (( RANK == 0 )) && [[ ! -f "${COORD_DIR}/exit-code" ]]; then
        echo "${rc}" >"${COORD_DIR}/exit-code"
    fi
    cleanup
    rmdir "${RANK_LAUNCH_LOCK}" >/dev/null 2>&1 || true
}
trap on_exit EXIT
cleanup

exit_if_requested() {
    local requested_rc
    [[ -f "${COORD_DIR}/exit-code" ]] || return 0
    requested_rc="$(<"${COORD_DIR}/exit-code")"
    [[ "${requested_rc}" =~ ^[0-9]+$ ]] || requested_rc=2
    echo "${HOST}: startup abort requested (exit=${requested_rc})" >&2
    exit "${requested_rc}"
}

exit_if_requested

# 600, not 120. A scheduler starts the tasks together, but when the ranks are
# started through separate remote-exec calls each call can take about 100 s to
# return, so the node files can be minutes apart. Waiting longer costs nothing;
# timing out here costs a full restart.
for _ in {1..600}; do
    exit_if_requested
    shopt -s nullglob
    node_files=("${COORD_DIR}"/node-*)
    image_files=("${COORD_DIR}"/image-*)
    (( ${#node_files[@]} == SLURM_NTASKS \
        && ${#image_files[@]} == SLURM_NTASKS )) && break
    sleep 1
done
if (( ${#node_files[@]} != SLURM_NTASKS \
    || ${#image_files[@]} != SLURM_NTASKS )); then
    echo "${HOST}: node/image discovery timed out " \
        "(${#node_files[@]}/${#image_files[@]}/${SLURM_NTASKS})." >&2
    exit 1
fi
exit_if_requested
# Every node must run the same image: a base image pulled twice can differ.
read -r EXPECTED_IMAGE_ID <"${COORD_DIR}/image-0"
for image_file in "${image_files[@]}"; do
    read -r observed_image_id <"${image_file}"
    if [[ "${observed_image_id}" != "${EXPECTED_IMAGE_ID}" ]]; then
        echo "${HOST}: image mismatch: ${image_file} has " \
            "${observed_image_id}, expected ${EXPECTED_IMAGE_ID}" >&2
        exit 2
    fi
done
echo "${HOST}: image=${IMAGE_ID}"
read -r HEAD_HOST HEAD_IP <"${COORD_DIR}/node-0"
read -r DRAFT_HOST DRAFT_IP <"${COORD_DIR}/node-${DRAFT_NODE_RANK}"
if (( RANK == 0 )); then
    echo "Ray head: host=${HEAD_HOST} ip=${HEAD_IP}"
    echo "Draft target: rank=${DRAFT_NODE_RANK} host=${DRAFT_HOST} ip=${DRAFT_IP}"
fi

COMMON_DOCKER_ARGS=(
    --name "${CONTAINER_NAME}"
    --network host
    --ipc host
    # A fresh /tmp per container: a stale AITER JIT lock left in /tmp by an
    # earlier run makes the first kernel compilation wait forever.
    --tmpfs /tmp:exec
    --ulimit memlock=-1:-1
    --device /dev/kfd
    --device /dev/dri
    --group-add video
    --group-add render
    --cap-add SYS_PTRACE
    --security-opt seccomp=unconfined
    -v /dev/shm:/dev/shm
    -v "${DATA_ROOT}:${DATA_ROOT}"
    -v "${SHARED_ROOT}:${SHARED_ROOT}"
    -w "${CONTAINER_REPO_DIR}"
    -e PYTHONUNBUFFERED=1
    -e NCCL_TIMEOUT=7200
    -e RAY_DEDUP_LOGS=0
    -e "ATOMRL_DRAFT_NODE_IP=${DRAFT_IP}"
    # Without a flight recorder a hung collective reports only "Stack trace of
    # the failed collective not found". It costs a small ring buffer per rank
    # and only produces output when a collective actually times out. The
    # variable was renamed between PyTorch releases, so both names are set.
    -e TORCH_FR_BUFFER_SIZE=2048
    -e TORCH_NCCL_TRACE_BUFFER_SIZE=2048
    -e "MOONCAKE_PROTOCOL=${MOONCAKE_PROTOCOL}"
    -e "MOONCAKE_DEVICE_NAME=${MOONCAKE_DEVICE_NAME}"
    -e "MOONCAKE_GLOBAL_SEGMENT_SIZE=${MOONCAKE_GLOBAL_SEGMENT_SIZE}"
    -e "MOONCAKE_LOCAL_BUFFER_SIZE=${MOONCAKE_LOCAL_BUFFER_SIZE}"
    -e "ATOMRL_DRAFT_MOONCAKE_SEGMENT_SIZE=${ATOMRL_DRAFT_MOONCAKE_SEGMENT_SIZE}"
    -e "ATOMRL_TEACHER_MOONCAKE_SEGMENT_POOL_SIZE=${ATOMRL_TEACHER_MOONCAKE_SEGMENT_POOL_SIZE}"
    -e "ATOMRL_TEACHER_MOONCAKE_SEGMENT_SIZE=${ATOMRL_TEACHER_MOONCAKE_SEGMENT_SIZE}"
    -e "ATOMRL_TEACHER_MOONCAKE_POOL_WAIT_SECONDS=${ATOMRL_TEACHER_MOONCAKE_POOL_WAIT_SECONDS}"
    -e "ATOMRL_TEACHER_READY_TIMEOUT_SECONDS=${ATOMRL_TEACHER_READY_TIMEOUT_SECONDS}"
    # The configs take these three paths from the environment.
    -e "MODEL_PATH=${MODEL_PATH}"
    -e "DATASET_PATH=${DATASET_PATH}"
    -e "EVAL_FIXED_PATH=${EVAL_FIXED_PATH}"
)
# Settings that are passed into the containers only when set:
#   NCCL_*                       NCCL carries draft gradients inside the draft
#                                node and the teachers' tensor-parallel
#                                collectives; its fabric is site-specific.
#   ATOMRL_DISAGG_PREFETCH       0 switches the draft trainer's fetch thread
#                                off, for debugging.
#   MOONCAKE_KV_LEASE_TTL_S, ATOMRL_TORCH_MASTER_PORT,
#   ATOMRL_TEACHER_ACTOR_PREFIX, ATOMRL_LOG_LEVEL
#                                read by ray_multinode_launcher.py, which
#                                has a default for each.
for optional_setting in \
    NCCL_SOCKET_IFNAME NCCL_IB_HCA NCCL_IB_GID_INDEX NCCL_DMABUF_ENABLE \
    ATOMRL_DISAGG_PREFETCH \
    MOONCAKE_KV_LEASE_TTL_S ATOMRL_TORCH_MASTER_PORT \
    ATOMRL_TEACHER_ACTOR_PREFIX ATOMRL_LOG_LEVEL; do
    if [[ -n "${!optional_setting:-}" ]]; then
        COMMON_DOCKER_ARGS+=(-e "${optional_setting}=${!optional_setting}")
    fi
done
# DATA_ROOT is node-local and mounted in the container.
if [[ "${RECIPE}" == *_mxfp4 ]]; then
    triton_cache="${DATA_ROOT}/cache/triton"
    mkdir -p "${triton_cache}"
    COMMON_DOCKER_ARGS+=(-e "TRITON_CACHE_DIR=${triton_cache}")
fi
if [[ "${LOG_ROOT}" != "${SHARED_ROOT}" && "${LOG_ROOT}" != "${SHARED_ROOT}/"* ]]; then
    COMMON_DOCKER_ARGS+=(-v "${LOG_ROOT}:${LOG_ROOT}")
fi
if [[ -d /dev/infiniband ]]; then
    COMMON_DOCKER_ARGS+=(-v /dev/infiniband:/dev/infiniband)
    for rdma_device in /dev/infiniband/*; do
        if [[ -c "${rdma_device}" ]]; then
            COMMON_DOCKER_ARGS+=(--device "${rdma_device}:${rdma_device}")
        fi
    done
fi
# On hosts with Pensando Ionic HCAs the image can ship an older userspace
# provider than the host kernel driver. Mount the host's matching pieces so
# libibverbs accepts the devices.
HOST_IBVERBS_PROVIDER=/usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so
HOST_IONIC_LIB=/usr/lib/x86_64-linux-gnu/libionic.so.1
if [[ -f "${HOST_IBVERBS_PROVIDER}" && -f "${HOST_IONIC_LIB}" ]]; then
    COMMON_DOCKER_ARGS+=(
        -v "${HOST_IBVERBS_PROVIDER}:${HOST_IBVERBS_PROVIDER}:ro"
        -v "${HOST_IONIC_LIB}:${HOST_IONIC_LIB}:ro"
    )
fi

exit_if_requested
if (( RANK == 0 )); then
    docker run -d "${COMMON_DOCKER_ARGS[@]}" "${DOCKER_IMAGE}" \
        ray start --head --node-ip-address="${HOST_IP}" --port="${RAY_PORT}" \
        --ray-client-server-port="${RAY_CLIENT_PORT}" --include-dashboard=false \
        --num-gpus=8 --block
else
    docker run -d "${COMMON_DOCKER_ARGS[@]}" "${DOCKER_IMAGE}" \
        ray start --address="${HEAD_IP}:${RAY_PORT}" \
        --node-ip-address="${HOST_IP}" --num-gpus=8 --block
fi
touch "${COORD_DIR}/ray-${RANK}"

if (( RANK == 0 )); then
    for _ in {1..120}; do
        exit_if_requested
        ray_files=("${COORD_DIR}"/ray-*)
        (( ${#ray_files[@]} == SLURM_NTASKS )) && break
        sleep 1
    done
    if (( ${#ray_files[@]} != SLURM_NTASKS )); then
        echo "Ray process startup timed out (${#ray_files[@]}/${SLURM_NTASKS})." >&2
        echo 1 >"${COORD_DIR}/exit-code"
        exit 1
    fi

    active_nodes=0
    for _ in {1..120}; do
        exit_if_requested
        active_nodes="$(
            docker exec "${CONTAINER_NAME}" python3 -c \
                'import ray; ray.init(address="auto"); print(sum(1 for n in ray.nodes() if n["Alive"]))' \
                2>/dev/null | awk 'NF {value=$NF} END {print value+0}' || true
        )"
        [[ "${active_nodes}" == "${SLURM_NTASKS}" ]] && break
        sleep 2
    done
    if [[ "${active_nodes}" != "${SLURM_NTASKS}" ]]; then
        echo "Ray cluster has ${active_nodes}/${SLURM_NTASKS} active nodes." >&2
        # The probe above hides stderr, so on its own this message says nothing
        # about why. A head container that died during `ray start` is the usual
        # cause and its log names the reason outright.
        echo "--- head container state and log ---" >&2
        docker inspect -f 'running={{.State.Running}} exit={{.State.ExitCode}}' \
            "${CONTAINER_NAME}" >&2 2>/dev/null || true
        docker logs --tail 40 "${CONTAINER_NAME}" >&2 2>&1 || true
        echo 1 >"${COORD_DIR}/exit-code"
        exit 1
    fi

    OVERRIDES=(
        "cluster.num_nodes=1"
        "cluster.gpus_per_node=8"
        "controller.ray.enabled=false"
        "policy.model_name=${MODEL_PATH}"
        "algorithm.teacher.model_name=${MODEL_PATH}"
        "reward.dataset=${DATASET_PATH}"
        "dataset.cache_dir=${TOKEN_CACHE_DIR}"
        "checkpointing.checkpoint_dir=${CKPT_DIR}"
    )
    if [[ -n "${EXTRA_OVERRIDES:-}" ]]; then
        read -r -a USER_OVERRIDES <<<"${EXTRA_OVERRIDES}"
        OVERRIDES+=("${USER_OVERRIDES[@]}")
    fi
    printf -v OVERRIDE_STRING '%q ' "${OVERRIDES[@]}"

    if [[ "$EXAMPLE_NAME" == Kimi_K3_1_Pro_SDDD_MI350_ATOM ]]; then
        docker exec "${CONTAINER_NAME}" \
            python3 "${CONTAINER_EXAMPLE_DIR}/selfcheck/preflight.py" \
            --config "${CONTAINER_EXAMPLE_DIR}/configs/${CONFIG_NAME}" \
            "${OVERRIDES[@]}"
    fi
    ready_tmp="${COORD_DIR}/.cluster-ready-${RANK}-$$"
    printf '%s\n' "${SLURM_NTASKS}" >"${ready_tmp}"
    mv "${ready_tmp}" "${COORD_DIR}/cluster-ready"

    set +e
    docker exec \
        -e "ATOMRL_NUM_NODES=${SLURM_NTASKS}" \
        -e ATOMRL_GPUS_PER_NODE=8 \
        -e "ATOMRL_REPO_ROOT=${CONTAINER_REPO_DIR}" \
        -e "ATOMRL_CONFIG=${CONTAINER_EXAMPLE_DIR}/configs/${CONFIG_NAME}" \
        -e "ATOMRL_LOG_DIR=${LOG_DIR}" \
        -e "ATOMRL_SHARED_CACHE_DIR=${CACHE_DIR}" \
        -e "ATOMRL_OVERRIDES=${OVERRIDE_STRING}" \
        "${CONTAINER_NAME}" \
        python3 "${CONTAINER_LAUNCHER}"
    rc=$?
    set -e
    echo "${rc}" >"${COORD_DIR}/exit-code"
else
    while [[ ! -f "${COORD_DIR}/exit-code" ]]; do
        sleep 2
    done
    rc="$(<"${COORD_DIR}/exit-code")"
fi

exit "${rc}"
