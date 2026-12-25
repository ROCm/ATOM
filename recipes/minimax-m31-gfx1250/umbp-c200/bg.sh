#!/bin/bash
# bg.sh <TAG> <name> <zj script> [args...]: run it detached; output in $WORK/logs/<TAG>/<name>.out
TAG=$1; NAME=$2; shift 2
L=/tmp/zejchen_c200/work/logs/$TAG; mkdir -p $L
setsid nohup bash /tmp/zejchen_c200/zj/"$@" > $L/$NAME.out 2>&1 < /dev/null &
echo "[$(date +%T)] $(hostname -s | sed 's/.*-//'): started $NAME (pid $!)"
