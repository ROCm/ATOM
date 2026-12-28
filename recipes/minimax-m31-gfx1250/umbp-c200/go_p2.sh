#!/bin/bash
# On P's host: Jasen's 3d with tiandi's 1217l routing (and the routing note's D-1): the router does not pick D's DP rank
# (no --dp-aware), balance thresholds 0 / 1.0; D picks the rank itself (fab_up.sh D_LB=least_requests, affinity 0).
# usage: go_p2.sh <TAG> [AL=4.04] [DUR=900]
TAG=$1; AL_=${2:-4.04}; DUR=${3:-900}
D0=/tmp/zejchen_c200; KIT=$D0/recipe1215/kit
cd $KIT; set -a; . ./site.env; set +a
cd $KIT && ROUTER_EXTRA='' ROUTER_XARGS='--max-tree-size 1073741824 --balance-abs-threshold 0 --balance-rel-threshold 1.0' \
  AL=$AL_ WARMUP_PER_LANE=1 ./fab_go.sh $TAG 200 $DUR
