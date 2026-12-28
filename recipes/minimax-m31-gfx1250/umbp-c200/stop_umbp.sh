#!/bin/bash
# Stop a U-run on this host, keeping the container: router/client (P), the ATOM server, then the UMBP service and
# (P) master, the sampler; then give the huge pages back. usage: stop_umbp.sh <TAG> <p|d> [keep-pages]
TAG=$1; R=$2
D0=/tmp/zejchen_c200; KIT=$D0/recipe1215/kit; CT=zejchen_m31_c200; L=$D0/work/logs/$TAG
pkill -f "[z]j/up_umbp.sh"; pkill -f "[f]ab_up.sh $R"; pkill -f "[p]d_up.sh $R"; pkill -f "[z]j/go_p.sh"; pkill -f "[f]ab_go.sh"
if [ "$R" = p ]; then docker exec $CT pkill -f '[a]tomesh launch'; docker exec $CT pkill -f '[a]iperf profile'; fi
cd $KIT && CONTAINER=$CT ./down.sh
for b in umbp_standalone_server umbp_master; do
  docker exec $CT pkill -TERM -f "[/]$b" 2> /dev/null
  for _ in $(seq 1 24); do docker exec $CT pgrep -f "[/]$b" > /dev/null || break; sleep 5; done
  docker exec $CT pgrep -f "[/]$b" > /dev/null && { echo "$b still running; KILL"; docker exec $CT pkill -KILL -f "[/]$b"; sleep 3; }
done
touch $L/sampler-$R.csv.stop 2> /dev/null; sleep 6
[ "${3:-}" = keep-pages ] || bash $D0/zj/hp.sh restore $R
echo "$(hostname -s | sed 's/.*-//'): kfd procs $(ls /sys/class/kfd/kfd/proc | wc -l), mem avail $(awk '/^MemAvailable:/ {print int($2/1048576)}' /proc/meminfo) GiB, container procs: $(docker top $CT -eo args 2>/dev/null | grep -cvE '^(ARGS|COMMAND|sleep infinity)')"
