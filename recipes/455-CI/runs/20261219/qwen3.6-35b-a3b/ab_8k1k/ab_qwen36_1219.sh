#!/bin/bash
# 2026-12-19: guide §3.7 fixed-load A/B for Qwen3.6-35B-A3B's Endpoint c64 -4.1 % (20261219 vs 20261216).
# Same tray (e15-07), same server command (s19-qwen3.6-35b-a3b.sh), same weights, same bench client image;
# only the server image differs: 20261216 (ATOM cb55b491b / aiter a99c3807c, FlyDSL 0.5.5) vs 20261219
# (ATOM 09f0f52cc / aiter 1c7856f86, FlyDSL 0.6.0). Load: recipe 8K/1K bench (random, ignore-eos), c4 and c64.
# A small holder on GPU 3 (cmdline marker ab_hold) keeps run_k3_1219.sh from starting between the two arms;
# the driver ignores it through KFD_IGNORE_RE.
B=/mnt/data/qichu/ci455; S=$B/scripts; R=$B/runs/20261219
log() { echo "$(TZ=Asia/Shanghai date '+%F %T') [ab-qwen36] $*" | tee -a $R/ab_qwen36.log; }
cd $S/models
for a in 1216 1219; do
  sed -e "s#^SCENARIO=endpoint; SLUG=qwen3.6-35b-a3b;#SCENARIO=8k1k; SLUG=ab19-qwen3.6-img$a; SKIP_GSM8K=1;#" \
      -e "1s#^.*#\# 2026-12-19 fixed-load A/B arm: server image 2026$a, 8K/1K c4/c64, no GSM8K. From s19-qwen3.6-35b-a3b.sh.#" \
      s19-qwen3.6-35b-a3b.sh > ab19-qwen3.6-img$a.sh
  grep -q "^SCENARIO=8k1k; SLUG=ab19-qwen3.6-img$a; SKIP_GSM8K=1; MOUNTS=" ab19-qwen3.6-img$a.sh || { log "ABORT: config edit failed ($a)"; exit 2; }
done
docker rm -f ci455-abhold >/dev/null 2>&1
# The tray has 4 GPUs (0-3); a 1-element tensor on GPU 3 holds one HIP context, the same in both arms.
# (The first version asked for GPU 7 and exited; at 14:07 the holder below was started by hand while arm 1 loaded.)
docker run -d --name ci455-abhold --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  -e HIP_VISIBLE_DEVICES=3 rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261219 \
  bash -c "python3 -u -c \"import torch, time; x = torch.zeros(1, device='cuda'); print('held', flush=True); time.sleep(86400)  # ab_hold\"" >/dev/null
sleep 30; log "holder: $(docker ps --filter name=ci455-abhold --format '{{.Status}}')"
export DATE=20261219 CLIENT_IMG=rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261121 VENV=/root/venv/atom-venv-gfx1250 KFD_IGNORE_RE=ab_hold
for a in 1216 1219; do
  log "arm img$a start"
  IMG=rocm/fw-bringup-mlperf:gfx1250-atom-ci455-2026$a bash $S/run_model_v9.sh ab19-qwen3.6-img$a "4 64" >> $R/ab_qwen36.log 2>&1
  log "arm img$a rc=$?"
done
docker rm -f ci455-abhold >/dev/null 2>&1
log "ABDONE"
