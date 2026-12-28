#!/bin/bash
# ana_u.sh <TAG>: UMBP-side time series of a U-run on this host (P: L1 backing store + evictions + scheduler + PD
# backpressure; D: store offload/load/evict per minute). Values are the last sample of each minute.
TAG=$1; L=/tmp/zejchen_c200/work/logs/$TAG
U=$L/umbp-p.log
if [ -e $U ]; then
  echo "== P L1 backing store (per minute, cumulative; summed over the PP ranks' pools)"
  grep 'backing store pool=' $U | sed -E 's/^\[[0-9-]+ ([0-9]+:[0-9]+):.*pool=([^ ]+) published=([0-9]+) offered=([0-9]+) written_at_eviction=([0-9]+) written_ahead=([0-9]+) unstored=([0-9]+) loaded=([0-9]+) lost=([0-9]+).*/\1 \2 \3 \4 \5 \6 \7 \8 \9/' |
    awk '{last[$1" "$2]=$0; if (!($1 in seen)) {seen[$1]=1; ord[++n]=$1}; pools[$2]=1} END {for (i=1;i<=n;i++) {m=ord[i]; split("",s); for (p in pools) {k=m" "p; if (k in last) {split(last[k],a," "); for (j=3;j<=9;j++) s[j]+=a[j]}} printf "%s published %9d offered %9d at_evict %8d ahead %9d unstored %7d loaded %8d lost %7d\n", m, s[3], s[4], s[5], s[6], s[7], s[8], s[9]}}'
  echo "== P L1 evictions (last per pool)"
  grep 'evictions pool=' $U | awk '{for (i=1;i<=NF;i++) if ($i ~ /^pool=/) p=$i; last[p]=$0} END {for (p in last) print substr(last[p], 1, 220)}'
  echo "== P adaptive / pressure / errors"
  grep -iE 'store requested space|adaptive:|pressure|\[warn|\[error' $U | head -8 | cut -c1-260
  echo "== P [UMBP] per-minute lines (last 20)"
  grep -E '\[UMBP\] 60' $U | tail -20 | cut -c1-260
fi
S=$L/server-p.log
if [ -e $S ]; then
  echo "== P scheduler (per minute: passes, total ms, admission ms, pool copy asks / copied nothing)"
  grep 'Scheduling passes since last report' $S | sed -E 's/^\[atom ([0-9]+:[0-9]+):[0-9]+\] Scheduling passes since last report: ([0-9]+), ([0-9.]+) ms in all:.*admission ([0-9.]+) ms \| pool copy asks: ([0-9]+) \(([0-9]+) copied nothing\).*/\1 \2 \3 \4 \5 \6/' |
    awk 'NF==6 {k=$1; n[k]+=$2; t[k]+=$3; a[k]+=$4; c[k]+=$5; z[k]+=$6; if (!(k in s)) {s[k]=1; o[++m]=k}} END {for (i=1;i<=m;i++) {k=o[i]; printf "%s passes %5d sched %8.0f ms admission %8.0f ms | copy asks %5d copied-nothing %5d\n", k, n[k], t[k], a[k], c[k], z[k]}}'
  echo "== P backpressure (per minute avg: parked waiting running kv)"
  grep 'PD backpressure' $S | sed -E 's/^\[atom ([0-9]+:[0-9]+):[0-9]+\].*parked=([0-9]+), waiting=([0-9]+), running=([0-9]+), resident=[0-9]+\/[0-9]+, kv_usage=([0-9.]+).*/\1 \2 \3 \4 \5/' |
    awk 'NF==5 {k=$1; n[k]++; p[k]+=$2; w[k]+=$3; r[k]+=$4; u[k]+=$5; if ($3>mw[k]) mw[k]=$3; if (!(k in s)) {s[k]=1; o[++m]=k}} END {for (i=1;i<=m;i++) {k=o[i]; printf "%s n=%3d parked %5.1f waiting %6.1f (max %4d) running %5.1f kv %.2f\n", k, n[k], p[k]/n[k], w[k]/n[k], mw[k], r[k]/n[k], u[k]/n[k]}}'
fi
UD=$L/umbp-d.log
[ -e $UD ] && { echo "== D store per minute"; grep -E '\[UMBP\] 60' $UD | sed -E 's/^\[[0-9-]+ ([0-9:]+)\.[0-9]+\].*60.0s: /\1 /' | cut -c1-200 | tail -30; }
