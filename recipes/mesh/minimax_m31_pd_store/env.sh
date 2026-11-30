# Shared settings of the M3.1 1P1D recipe, sourced inside each container.
export MODEL=${MODEL:-/share_nfs/models/amd/MiniMax-M3.1-Flash-Quark-MXFP4}
# The address on the interface that owns the default route (eno0 on pit2-p03; eno1 is firewalled).
# Read with Python's socket calls: the image ships no iproute2. A UDP connect sends nothing; it
# picks the source address the kernel would route 1.1.1.1 from, as `ip route get` reports it.
export NODE_IP=${NODE_IP:-$(python3 -c 'import socket
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.connect(("1.1.1.1", 80))
print(s.getsockname()[0])')}
NODE_IF=$(python3 -c 'import fcntl, socket, struct, sys
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
for _, name in socket.if_nameindex():
    try:
        addr = fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", name[:15].encode()))[20:24]
    except OSError:
        continue
    if socket.inet_ntoa(addr) == sys.argv[1]:
        print(name)
        break' "${NODE_IP}")
export ATOM_HOST_IP=${NODE_IP}
export GLOO_SOCKET_IFNAME=${NODE_IF} MORI_SOCKET_IFNAME=${NODE_IF} NCCL_SOCKET_IFNAME=${NODE_IF}
# Both roles sit on one node: RCCL needs no IB (its probe of the host's ionic provider can fault).
export NCCL_IB_DISABLE=1 RCCL_IB_DISABLE=1 NCCL_NET_PLUGIN=none
export AITER_LOG_LEVEL=WARNING PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1
# One P/D transfer engine QP per endpoint on both sides (the Store's clients need it;
# endpoints with different QP counts cannot connect), and RDMA rather than HIP IPC.
export MC_NUM_QP_PER_EP=1 MC_DISABLE_HIP=1
# Numerics: shared expert as its own MXFP8 MLP, bf16 all-reduce.
export ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4=0
unset AITER_QUICK_REDUCE_QUANTIZATION
export STORE_MASTER_PORT=${STORE_MASTER_PORT:-26051}
export STORE_METADATA_PORT=${STORE_METADATA_PORT:-26080}
export STORE_METRICS_PORT=${STORE_METRICS_PORT:-26090}
export P_PORT=8010 D_PORT=8020 ROUTER_PORT=8000
# KV and index cache dtype, the same on both roles: nvfp4 (default) or fp8.
export KV_DTYPE=${KV_DTYPE:-nvfp4}
export SPEC_ARGS="--method dspark --draft-model ${MODEL}/dspark --num-speculative-tokens 7"
# FORCE_AL=4.04 for benchmark runs (InferenceX golden AL for DSpark k=7); empty = real acceptance.
export FORCE_AL=${FORCE_AL:-}
AL_ARGS=""
[[ -n "${FORCE_AL}" ]] && AL_ARGS="--spec-decode-acceptance-length ${FORCE_AL}"
export AL_ARGS
export RUN=${RUN:-/runs/${TAG:-manual}}
mkdir -p "${RUN}"
