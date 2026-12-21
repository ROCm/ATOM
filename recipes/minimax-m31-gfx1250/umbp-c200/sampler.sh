#!/bin/bash
# On a host, in the background: every 5 s, per GPU busy % and VRAM GiB, host MemAvailable GiB, physical-NIC rx/tx
# bytes, load average. Stops when $OUT.stop exists or after MAX s. usage: sampler.sh <out.csv> [MAX=5400]
OUT=$1; MAX=${2:-5400}; rm -f $OUT.stop
cards=$(ls -d /sys/class/drm/card*/device 2>/dev/null | while read d; do [ -r $d/gpu_busy_percent ] && echo $d; done)
hdr="ts"; i=0; for d in $cards; do hdr="$hdr,busy$i,vram$i"; i=$((i+1)); done
echo "$hdr,mem_avail_gib,nic_rx,nic_tx,lo_rx,load1" > $OUT
end=$(( $(date +%s) + MAX ))
while [ ! -e $OUT.stop ] && [ $(date +%s) -lt $end ]; do
  row=$(date +%s)
  for d in $cards; do row="$row,$(cat $d/gpu_busy_percent 2>/dev/null),$(( $(cat $d/mem_info_vram_used 2>/dev/null || echo 0) >> 30 ))"; done
  ma=$(awk '/^MemAvailable:/ {print int($2/1048576)}' /proc/meminfo)
  nic=$(awk 'NR>2 { sub(/:/, " "); $0 = $0; if ($1 == "lo") lo += $2; if ($1 ~ /^(lo|docker|veth|br-)/) next; rx += $2; tx += $10 } END { printf "%d,%d,%d", rx, tx, lo }' /proc/net/dev)
  echo "$row,$ma,$nic,$(cut -d' ' -f1 /proc/loadavg)" >> $OUT
  sleep 5
done
