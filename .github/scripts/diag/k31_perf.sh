#!/bin/bash
# [Diag] Set or restore the GPU performance level of every amdgpu card. Needs a
# writable /sys (root on the runner, or a privileged container).
#   k31_perf.sh check  exit 0 when every card's level file is writable here
#   k31_perf.sh auto   restore the driver default (dynamic clocks)
#   k31_perf.sh det    performance determinism at the top SCLK (no DPM swings)
#   k31_perf.sh pin    manual, soft min = soft max = top SCLK
#   k31_perf.sh high   the generic "high" level (not every SMU supports it)
# Every card prints one K31-PERF line: level and current SCLK before/after.
set -u
mode=${1:-auto}
cards=()
for c in /sys/class/drm/card*/device; do
  [ -e "$c/power_dpm_force_performance_level" ] && cards+=("$c")
done
if [ ${#cards[@]} -eq 0 ]; then
  echo "K31-PERF no amdgpu power_dpm_force_performance_level under /sys/class/drm"
  exit 1
fi
if [ "$mode" = check ]; then
  for c in "${cards[@]}"; do
    [ -w "$c/power_dpm_force_performance_level" ] || exit 1
  done
  exit 0
fi

cur_sclk() { grep -a '\*' "$1/pp_dpm_sclk" 2>/dev/null | head -1 | awk '{print $2}'; }
# Highest SCLK the card allows: the OD range, else the last DPM level.
top_sclk() {
  local m
  m=$(awk '/^SCLK:/{v=$3} END{gsub(/[Mm][Hh]z/,"",v); print v}' "$1/pp_od_clk_voltage" 2>/dev/null)
  [ -n "$m" ] || m=$(tail -1 "$1/pp_dpm_sclk" 2>/dev/null | awk '{v=$2; gsub(/[Mm][Hh]z/,"",v); print v}')
  echo "$m"
}
put() {  # put <file> <value>: write, report the error if any
  local err
  if ! err=$( { printf '%s\n' "$2" > "$1"; } 2>&1); then
    echo "write '$2' > ${1##*/} failed: ${err##*: }"
    return 1
  fi
}

rc_all=0
for c in "${cards[@]}"; do
  bdf=$(basename "$(readlink -f "$c")")
  before="$(cat "$c/power_dpm_force_performance_level" 2>/dev/null)/$(cur_sclk "$c")"
  top=$(top_sclk "$c")
  msg=""
  case "$mode" in
    auto)
      if [ "$(cat "$c/power_dpm_force_performance_level" 2>/dev/null)" != auto ]; then
        msg+=$(put "$c/power_dpm_force_performance_level" auto)
      fi
      ;;
    det)
      msg+=$(put "$c/power_dpm_force_performance_level" perf_determinism) &&
        msg+=$(put "$c/pp_od_clk_voltage" "s 1 $top") &&
        msg+=$(put "$c/pp_od_clk_voltage" c)
      ;;
    pin)
      msg+=$(put "$c/power_dpm_force_performance_level" manual) &&
        msg+=$(put "$c/pp_od_clk_voltage" "s 0 $top") &&
        msg+=$(put "$c/pp_od_clk_voltage" "s 1 $top") &&
        msg+=$(put "$c/pp_od_clk_voltage" c)
      ;;
    high)
      msg+=$(put "$c/power_dpm_force_performance_level" high)
      ;;
    *)
      echo "K31-PERF unknown mode $mode"
      exit 2
      ;;
  esac
  [ -z "$msg" ] || rc_all=1
  sleep 0.2
  after="$(cat "$c/power_dpm_force_performance_level" 2>/dev/null)/$(cur_sclk "$c")"
  od=$(grep -a -A2 '^OD_SCLK' "$c/pp_od_clk_voltage" 2>/dev/null | tail -2 | tr -s ' \n' ' ')
  echo "K31-PERF mode=$mode bdf=$bdf top=${top}MHz before=$before after=$after od_sclk=[${od}] ${msg:+err=[$msg]}"
done
exit $rc_all
