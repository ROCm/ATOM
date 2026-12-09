#!/bin/bash
# bootbatch.sh <node> [<node> ...]: read-only check of the nodes a run uses (455-CI guide §2.5; a hard preflight for
# a multi-tray Kimi-K3 run). 455-k3-recipe.md (Host preparation): power-cycle the trays in one batch, load amdgpu on
# all of them at the same moment, and only once per boot; on 11-28..12-02 runs with mixed boot or load times took
# trays down.
# Per tray (local if it is this host, else ssh): boot time, amdgpu loads this boot (journalctl -k, one load = the
# per-GPU "initializing kernel modesetting" lines within 60 s of each other), module parameters, UALink vPOD.
# FAIL if a tray has no load or more than one load this boot, if the boot times spread over BOOT_SPREAD_S or the
# load times over LOAD_SPREAD_S (60 min: on 12-02 e15-06+07 ran with loads 31 min apart, on 12-04 e15-07+09 both died
# with loads 1,011 min apart; the boot limit is still a placeholder), if the vPODs differ, or
# if the trays differ in driver mode (mtype_local/noretry/gpu_recovery/halt_if_hws_hang). NOTE if they differ in the
# GPU voltage offset of this boot's perf-setup report (/opt/amd-apps/perf_*report*.log newer than the boot; "native"
# = SKIPPED or no report): compare only runs at one voltage.
set -uo pipefail
BOOT_SPREAD_S=${BOOT_SPREAD_S:-1800}
LOAD_SPREAD_S=${LOAD_SPREAD_S:-3600}
probe='b=$(date -d "$(uptime -s)" +%s)
if sudo -n journalctl -k -b -n 1 > /dev/null 2>&1; then
  l=$(sudo -n journalctl -k -b -o short-unix --no-pager 2> /dev/null | grep "amdgpu .*initializing kernel modesetting" | cut -d" " -f1 | cut -d. -f1 |
      awk "NR == 1 || \$1 - p > 60 {printf \"%s%s\", s, \$1; s = \",\"} {p = \$1}")
else
  l=unreadable
fi
v=$(cat /sys/bus/pci/devices/*/ualink/vpod_id 2> /dev/null | sort -u | paste -sd/)
m=$(for x in mtype_local noretry gpu_recovery halt_if_hws_hang; do cat /sys/module/amdgpu/parameters/$x 2> /dev/null || echo -; done | paste -sd/)
o=$(for r in $(ls -tr /opt/amd-apps/perf_*report*.log 2> /dev/null); do [ "$(stat -c %Y "$r")" -gt "$b" ] && sed -n "s/^ *Voltage offset: *\([^ ]*\).*/\1/p" "$r"; done | tail -1)
case "$o" in "" | SKIPPED) o=native ;; esac
echo "BB $(hostname -s) $b ${l:-none} $m ${v:-none} $o"'
rows=""
for t in "$@"; do
  if [ "$t" = "$(hostname)" ] || [ "$t" = "$(hostname -s)" ]; then r=$(bash -c "$probe")
  else r=$(ssh -o BatchMode=yes -o ConnectTimeout=10 -o LogLevel=ERROR "$t" "$probe" 2> /dev/null); fi
  r=$(grep "^BB " <<< "$r" | tail -1)
  [ -n "$r" ] || r="BB $t - unreachable - - - -"
  rows+="$r"$'\n'
done
utc() { date -u -d "@$1" '+%m-%d %T'; }
bad=0
echo "tray                       boot (UTC)      amdgpu loads this boot (UTC)   mtype/noretry/recov/halt  vPOD  voltage offset"
while read -r _ h b l p v o; do
  [ -n "$h" ] || continue
  if [ "$l" = unreachable ]; then echo "  FAIL $h: cannot read it"; bad=1; continue; fi
  if [ "$l" = unreadable ]; then echo "  FAIL $h: cannot read the kernel log (journalctl needs passwordless sudo)"; bad=1; continue; fi
  loads=$(tr , ' ' <<< "$l"); n=$(wc -w <<< "$loads")
  [ "$l" = none ] && n=0
  printf '  %-24s %s  %-30s %-25s %-5s %s\n' "$h" "$(utc "$b")" "$( [ "$n" = 0 ] && echo none || for x in $loads; do utc "$x"; done | paste -sd' ')" "$p" "$v" "$o"
  if [ "$n" != 1 ]; then echo "  FAIL $h: amdgpu loaded $n times this boot (one load per boot)"; bad=1; fi
done <<< "$rows"
spread() { awk -v c="$1" 'NF && $4 != "none" && $4 != "unreadable" && $3 != "-" {split($c, a, ","); x = a[1]; if (min == "" || x < min) min = x; if (x > max) max = x} END {print max - min}' <<< "$rows"; }
sb=$(awk 'NF && $3 != "-" {print $3}' <<< "$rows" | sort -n | awk 'NR == 1 {a = $1} {b = $1} END {print b - a}')
sl=$(spread 4)
vp=$(awk 'NF && $3 != "-" {print $6}' <<< "$rows" | sort -u | wc -l)
if [ "$sb" -le "$BOOT_SPREAD_S" ]; then echo "  OK   boots within $((sb / 60)) min"; else echo "  FAIL boots $((sb / 60)) min apart (limit $((BOOT_SPREAD_S / 60)) min): not one power-cycle batch"; bad=1; fi
if [ "$sl" -le "$LOAD_SPREAD_S" ]; then echo "  OK   amdgpu loads within $((sl / 60)) min"; else echo "  FAIL amdgpu loads $((sl / 60)) min apart (limit $((LOAD_SPREAD_S / 60)) min)"; bad=1; fi
if [ "$vp" = 1 ]; then echo "  OK   one UALink vPOD"; else echo "  FAIL $vp different UALink vPODs"; bad=1; fi
for c in 5:"driver mode" 7:"voltage offset"; do
  k=$(awk -v c="${c%%:*}" 'NF && $3 != "-" {print $c}' <<< "$rows" | sort -u)
  if [ "$(wc -l <<< "$k")" = 1 ]; then echo "  OK   one ${c#*:} ($k)"
  elif [ "${c%%:*}" = 7 ]; then echo "  NOTE voltage offset differs: $(paste -sd' ' <<< "$k"): compare only runs at one voltage"
  else echo "  FAIL ${c#*:} differs: $(paste -sd' ' <<< "$k")"; bad=1; fi
done
[ $bad = 0 ] && echo "BOOT BATCH PASS" || echo "BOOT BATCH FAIL"
exit $bad
