#!/bin/bash
# launch_p.sh <TAG>: P half of a U-run (Jasen's recipe + UMBP) with the knobs in env:
#   P_MAX_SEQS (48; P_NO_MAX_SEQS=1 for ATOM's 512), P_UMBP_BIN (tiandi's best), P_BIND (tiandi's binding dir),
#   P_UMBP_EXTRA (publish, no load-remove), P_ATOM_EXTRA (extra ATOM env words, appended last), P_MAX_BATCHED.
Z=/tmp/zejchen_c200/zj; T=$1; L=/tmp/zejchen_c200/work/logs/$T
[ -n "$T" ] || { echo "usage: launch_p.sh <TAG>"; exit 1; }
mkdir -p $L
bash $Z/bg.sh $T samp sampler.sh $L/samp_11.csv 3600
export P_NO_MAX_SEQS=${P_NO_MAX_SEQS:-0} P_MAX_SEQS=${P_MAX_SEQS:-48}
export P_UMBP_BIN=${P_UMBP_BIN:-/kit/umbp_best/p/umbp_standalone_server}
export P_UMBP_EXTRA="${P_UMBP_EXTRA-UMBP_L1_DRAM_WRITE=publish UMBP_L1_DRAM_LOAD_REMOVE=0}"
[ -n "${P_MAX_BATCHED:-}" ] && export P_MAX_BATCHED
echo "launch_p $T: MAX_SEQS=$P_MAX_SEQS NO_MAX_SEQS=$P_NO_MAX_SEQS BIN=$P_UMBP_BIN BIND=${P_BIND:-/kit/umbp_bind} UMBP_EXTRA=$P_UMBP_EXTRA ATOM_EXTRA=${P_ATOM_EXTRA:-ATOM_POOL_COPY_BUDGET=0.15} MAX_BATCHED=${P_MAX_BATCHED:-16384}" | tee $L/launch_p.txt
bash $Z/bg.sh $T up_p up_umbp.sh p $T 4.04 ATOM_UMBP_RESERVE=1 PYTHONPATH=${P_BIND:-/kit/umbp_bind}:/kit/pyhooks:/kit/m31f_ext ${P_ATOM_EXTRA:-ATOM_POOL_COPY_BUDGET=0.15}
for i in $(seq 1 60); do grep -q 'listening grpc=' $L/umbp-p.log 2>/dev/null && break; sleep 2; done
grep -m1 -oE 'listening grpc=[^ ]+' $L/umbp-p.log