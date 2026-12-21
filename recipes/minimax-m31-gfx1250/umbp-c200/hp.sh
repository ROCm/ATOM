#!/bin/bash
# Huge pages for the UMBP runs, with tiandi's pages.py (saves the previous counts and NUMA balancing, restores them).
# usage: hp.sh check|reserve|restore p|d   HP_D16=1: D gets P's target (2 x 410112 pages, 1602 GiB) for a 1600 GiB D tier.
# HP_DROP_CACHES=1 (reserve): sync and drop the page cache first, so each NUMA node has the free memory the pages need.
# Exits with pages.py's status.
PY=/tmp/zejchen_c200/zj/pages.py
if [ "${HP_D16:-0}" = 1 ]; then
  sed 's/TARGET = {"p": \[410112, 410112\], "d": \[190195, 169229\]}/TARGET = {"p": [410112, 410112], "d": [410112, 410112]}/' $PY > /tmp/zejchen_c200/zj/pages16.py
  grep -q '"d": \[410112, 410112\]' /tmp/zejchen_c200/zj/pages16.py || { echo "could not set the 1600 GiB D target"; exit 1; }
  PY=/tmp/zejchen_c200/zj/pages16.py
fi
if [ "$1" = reserve ] && [ "${HP_DROP_CACHES:-0}" = 1 ]; then
  sync && echo 1 | sudo -n tee /proc/sys/vm/drop_caches > /dev/null && echo "page cache dropped"
  numactl -H | grep -E 'node [01] free' | tr '\n' ' '; echo
fi
python3 $PY "$1" "$2" /tmp/zejchen_c200/work/hp-$2
rc=$?
grep -E 'HugePages_(Total|Free)' /proc/meminfo | tr -s ' ' | tr '\n' ' '; echo "numa_balancing=$(cat /proc/sys/kernel/numa_balancing)"
exit $rc
