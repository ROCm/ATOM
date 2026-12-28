#!/bin/bash
# launch_d.sh <TAG>: D half of a U-run: D_UMBP_GB (1600), D_UMBP_BIN (tiandi's best), D_UMBP_EXTRA (no load-remove),
#   D_LB (least_requests), D_ATOM_EXTRA (extra ATOM env words).
Z=/tmp/zejchen_c200/zj; T=$1; L=/tmp/zejchen_c200/work/logs/$T
[ -n "$T" ] || { echo "usage: launch_d.sh <TAG>"; exit 1; }
mkdir -p $L
bash $Z/bg.sh $T samp sampler.sh $L/samp_18.csv 3600
export D_UMBP_GB=${D_UMBP_GB:-1600} D_UMBP_EXTRA="${D_UMBP_EXTRA-UMBP_L1_DRAM_LOAD_REMOVE=0}" D_LB=${D_LB-least_requests}
[ -n "${D_UMBP_BIN:-}" ] && export D_UMBP_BIN
echo "launch_d $T: DRAM=$D_UMBP_GB BIN=${D_UMBP_BIN:-best} UMBP_EXTRA=$D_UMBP_EXTRA LB=$D_LB ATOM_EXTRA=${D_ATOM_EXTRA:-}" | tee $L/launch_d.txt
bash $Z/bg.sh $T up_d up_umbp.sh d $T 4.04 ${D_ATOM_EXTRA:-}