#!/bin/bash
# kernel_ab.sh <old image> <new image> <model regex> [out dir]: kernel-level A/B of one model's GEMMs (455-CI guide
# §3.7). The model's GEMM shapes (kernel_ab.py shapes: its model_configs rows in the new image) run through each image's
# production ops on one GPU (aiter's tuners with --run_config and no CSV: the lookup serving does), then the old image
# again as the run-to-run noise. Per family: <out>/<label>_<family>.log and <out>/summary_<family>.txt.
# GPU (default 0) and ARCH (default gfx1250, the image's atom venv) as env; REPEAT=0 skips the noise run.
# The node must be idle: no KFD process.
set -uo pipefail
OLD=${1:?usage: kernel_ab.sh <old image> <new image> <model regex> [out dir]} NEW=${2:?new image} MODEL=${3:?model regex}
OUT=$(realpath -m "${4:-kernel_ab_$(date +%Y%m%d_%H%M%S)}")
GPU=${GPU:-0} REPEAT=${REPEAT:-1} ARCH=${ARCH:-gfx1250}
TOOLS=$(cd "$(dirname "$0")" && pwd)
n=$(ls /sys/class/kfd/kfd/proc 2> /dev/null | wc -l)
[ "$n" = 0 ] || { echo "$n GPU processes on this node: wait until it is idle"; exit 2; }
mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/run.log"; }
# One container per image, so the old image's repeat reuses its JIT builds; removed at the end
C_OLD=kab_old_$$ C_NEW=kab_new_$$
trap 'docker rm -f $C_OLD $C_NEW > /dev/null 2>&1' EXIT
for c in "$C_OLD:$OLD" "$C_NEW:$NEW"; do
  docker run -d --name "${c%%:*}" --network none --ipc=host --device=/dev/kfd --device=/dev/dri \
    --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
    --security-opt seccomp=unconfined -e ROCR_VISIBLE_DEVICES="$GPU" -e HIP_VISIBLE_DEVICES=0 -e AITER_LOG_LEVEL=WARNING \
    -v "$OUT:/out" -v "$TOOLS:/tools:ro" --entrypoint sleep "${c#*:}" infinity > /dev/null || exit 1
done
# as the image's entrypoint does: the atom venv if the image has one
ex() { docker exec "$1" bash -c "a=/root/venv/atom-venv-$ARCH/bin/activate; [ -f \"\$a\" ] && . \"\$a\"; cd /app/aiter; $2"; }
ex $C_NEW "python3 /tools/kernel_ab.py shapes /app/aiter '$MODEL' /out" | tee -a "$OUT/run.log"
[ -s "$OUT/families.txt" ] || { log "no shapes for '$MODEL'"; exit 1; }
passes=("old $C_OLD" "new $C_NEW")
[ "$REPEAT" = 1 ] && passes+=("old2 $C_OLD")
for pass in "${passes[@]}"; do
  set -- $pass
  while read -r fam tuner; do
    log "$1 ($fam): start"; s=$(date +%s)
    ex $2 "python3 $tuner -i /out/shapes_$fam.csv --run_config > /out/${1}_$fam.log 2>&1"
    log "$1 ($fam): exit $? in $(( $(date +%s) - s )) s"
  done < "$OUT/families.txt"
done
while read -r fam _; do
  python3 "$TOOLS/kernel_ab.py" compare "$OUT/old_$fam.log" "$OUT/new_$fam.log" \
    $([ "$REPEAT" = 1 ] && echo "$OUT/old2_$fam.log") > "$OUT/summary_$fam.txt"
  log "summary_$fam.txt:"; head -3 "$OUT/summary_$fam.txt" | tee -a "$OUT/run.log"
done < "$OUT/families.txt"
