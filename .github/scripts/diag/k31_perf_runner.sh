#!/bin/bash
# [Diag] Runs on the runner, outside the test container. Diag arms only
# (ATOM_DIAG_MI350X_ONLY=1 in the container's env), MI350X VMs only.
#   set      called by setup-gpu-container right after the container starts:
#            apply ATOM_DIAG_PERFLEVEL (det|pin|high) from the container's env.
#            Arms without it get "auto", which undoes a level left behind by an
#            earlier job that died before its restore. A non-auto level also
#            starts a watcher that restores auto once the container is gone.
#   restore  put the cards back to auto if this job changed them (called from
#            the always() "Compare checksums" step, before the container stops).
# The container's /sys is read-only, so the writes go through the runner itself
# or, failing that, a privileged throwaway container. Never fails the job: what
# happened shows in the K31-PERF lines here and in the K31-DIAG-PERF readback
# that atom_test.sh prints before the server.
set -u
act=${1:-set}
here=$(cd "$(dirname "$0")" && pwd)
script="$here/k31_perf.sh"
state="${RUNNER_TEMP:-/tmp}/k31_perf_state"

apply() {  # apply <mode> <via> <image>
  case "$2" in
    runner) bash "$script" "$1" ;;
    privileged)
      docker run --rm -i --privileged --network none --entrypoint bash "$3" -s "$1" < "$script" ;;
  esac
}

case "$act" in
  set)
    c=${CONTAINER_NAME:?}
    rm -f "$state"
    if [ "$(docker exec "$c" printenv ATOM_DIAG_MI350X_ONLY 2>/dev/null)" != 1 ]; then
      echo "K31-PERF skip: not a diag arm"
      exit 0
    fi
    if ! docker exec "$c" sh -c 'cat /sys/class/drm/card*/device/device' 2>/dev/null | grep -q 0x75b0; then
      echo "K31-PERF skip: not an MI350X runner"
      exit 0
    fi
    mode=$(docker exec "$c" printenv ATOM_DIAG_PERFLEVEL 2>/dev/null || true)
    mode=${mode:-auto}
    img=$(docker inspect -f '{{.Config.Image}}' "$c" 2>/dev/null)
    via=none
    if [ "$(id -u)" = 0 ] && bash "$script" check; then
      via=runner
    elif [ -n "$img" ] && docker run --rm -i --privileged --network none --entrypoint bash \
        "$img" -s check < "$script"; then
      via=privileged
    fi
    echo "K31-PERF act=set mode=$mode via=$via uid=$(id -u) image=$img runner=${RUNNER_NAME:-?}"
    [ "$via" != none ] || exit 0
    # Privileged node snapshot (full PCIe config, interrupts, debugfs), every diag arm.
    bdfs=$(docker exec "$c" sh -c 'for d in /sys/class/drm/card*/device; do
      [ -e "$d/power_dpm_force_performance_level" ] && basename "$(readlink -f "$d")"; done' 2>/dev/null)
    case "$via" in
      runner) bash "$here/k31_node_priv.sh" $bdfs ;;
      privileged)
        docker run --rm --privileged --network none -v "$here":/k31:ro --entrypoint bash \
          "$img" /k31/k31_node_priv.sh $bdfs ;;
    esac 2>&1 | head -120
    apply "$mode" "$via" "$img" || true
    [ "$mode" = auto ] && exit 0
    printf '%s %s %s\n' "$via" "$img" "$c" > "$state"
    # Fallback restore: when the container is gone (Clean Up), unless the
    # always() step already did it. Detached from the runner's job tracking.
    nohup env -u RUNNER_TRACKING_ID setsid bash "$0" watch > /dev/null 2>&1 < /dev/null &
    ;;
  restore | watch)
    [ -s "$state" ] || exit 0
    read -r via img c < "$state"
    if [ "$act" = watch ]; then
      while docker inspect "$c" > /dev/null 2>&1; do sleep 2; done
      [ -s "$state" ] || exit 0
      docker image inspect "$img" > /dev/null 2>&1 || img=rocm/atom-dev:latest
    fi
    rm -f "$state"
    echo "K31-PERF act=$act mode=auto via=$via"
    apply auto "$via" "$img" || true
    ;;
esac
exit 0
