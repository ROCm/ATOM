#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# bench_k3_moe_iod.sh: kernel-level A/B of IOD-local MoE weight placement (AITER_MOE_LOC) on Kimi-K3's decode MoE, with
# aiter's op_tests/multigpu_tests/bench_mega_moe.py. It chains MegaMoEGfx1250 layers the way D runs them: hidden 3584,
# inter 3072, 112 experts a rank, top-16, SiTUv2, MXFP4 a4w4, compact dispatch + S1F stage 1 + fused-scatter GEMM2, fp4
# dispatch wire, bf16 combine (what D's decode steps use), an instance sized for 16384 tokens a rank. Every run checks
# the fp32 reference (MEGA-CHECK) and dumps its logits; the report compares each arm's logits with loc0's. Needs aiter
# with ROCm/aiter#8728 + #8997 + #8880 and the bench's --act / --sim_ep (install_branches.sh). Runs inside the K3
# container, on idle GPUs only.
#
#   one tray, EP4 simulating EP8 (-e 448 --sim_ep 8):  MODE=ep4sim bash bench_k3_moe_iod.sh
#   two trays, real EP8 (-e 896), started together:    MODE=ep8 NODE_RANK=0 MASTER_ADDR=<TRAY0_IP> bash bench_k3_moe_iod.sh
#                                                       MODE=ep8 NODE_RANK=1 MASTER_ADDR=<TRAY0_IP> bash bench_k3_moe_iod.sh
#   the report again:                                   bash bench_k3_moe_iod.sh report <OUT>
#
# Env: TPRS ("64 128 192 256 400", tokens a rank), ARMS ("loc0 loc1"), LAYERS (8), WARMUP (50), ITERS (500),
#   SMI_S (10: seconds of power / GFX clock sampling a run after the timed replays; 0 = off), OUT
#   (/root/.cache/k3_iod_bench/<MODE>), AITER_DIR (/app/aiter), IFNAME (data-plane NIC of the two-tray run, default
#   enp4s0np0), MASTER_PORT (29511, + the run's index), BENCH_ARGS (more bench arguments).
# Arms:
#   loc0    AITER_MOE_LOC=0                             stock layout; S1F stage 1 in the global GEMM1 order
#   loc1    AITER_MOE_LOC=1                             W13 placed (W2 stays unplaced at K3's hidden 3584); S1F per-XCC
#                                                       GEMM1 queues on placed W1 below tile_m 128 (#8997), per-domain
#                                                       queues at 128 (400 tokens a rank)
#   loc1xq  AITER_MOE_LOC=1 AITER_MEGA_S1F_XCC_QUEUE=1  per-XCC queues at every tile, 128 included
#   loc1g   AITER_MOE_LOC=1 AITER_MEGA_S1F_XCC_QUEUE=0  placed W1 in the global GEMM1 order (#8728 without #8997)
set -euo pipefail

report() {  # report <OUT>: one table over every <mode>_<arm>_tpr<T>.log in OUT, also written to OUT/report.md
  python3 - "$1" <<'PY'
import glob
import json
import os
import re
import sys

out = sys.argv[1]
ARMS = ["loc0", "loc1", "loc1xq", "loc1g"]
TAG = re.compile(r"_(xq|locg|loc|bp\dg\d+|ls\d)(?=_|$)")
runs, notes = {}, {}
for path in sorted(glob.glob(os.path.join(out, "*.log"))):
    m = re.fullmatch(r"(?P<mode>[a-z0-9]+)_(?P<arm>[a-z0-9]+)_tpr(?P<tpr>\d+)\.log", os.path.basename(path))
    if not m:
        continue
    r = {"summary": None, "kernels": [], "denom": None, "smi": []}
    for line in open(path, errors="replace"):
        line = line.rstrip("\n")
        if line.startswith("AITER_SMI_RESULT "):
            r["smi"].append(json.loads(line.split(" ", 1)[1]))
        elif line.startswith('{"name": '):
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            name, rows = obj.get("name", ""), obj.get("rows") or []
            if name == "mega_moe summary" and rows:
                r["summary"] = rows[0]
            elif name.startswith("mega_moe kernel profile summary") and rows:
                if rows[0].get("device_us_per_layer"):
                    r["denom"] = rows[0]["total_self_device_us"] / rows[0]["device_us_per_layer"]
            elif name.startswith("mega_moe kernel profile ["):
                r["kernels"] = rows
        elif "[iod_locality]" in line:
            msg = re.sub(r"^.*\[iod_locality\] ", "", line)
            if msg.startswith("placed weight"):
                msg = msg.split(":")[0]  # the page and probe counts differ per rank
            key = (m["arm"], msg[:200])
            notes[key] = notes.get(key, 0) + 1
    runs[(m["mode"], int(m["tpr"]), m["arm"])] = r


def per_layer(r):
    """us a layer and name tags of S1F stage 1, gate_up (K 3584) and down (K 3072)."""
    us, tags = {}, {}
    for k in r["kernels"]:
        n = k["kernel"]
        c = None
        if n.startswith("s1f_stage1"):
            c = "s1f"
        elif n.startswith("mxfp4_tdm"):
            c = "gate_up" if "_K3584" in n else "down" if "_K3072" in n else None
        if c is None or not r["denom"]:
            continue
        us[c] = us.get(c, 0.0) + k["avg_us"] * k["calls"] / r["denom"]
        tags.setdefault(c, set()).update(TAG.findall(n))
    return us, tags


def smi(r, key):
    vals = [x["metrics"][key]["median"] for x in r["smi"] if key in x.get("metrics", {})]
    return f"{sum(vals) / len(vals):.0f}" if vals else "-"


try:
    import torch
except ImportError:
    torch = None


def logits_vs_loc0(mode, tpr, arm):
    if arm == "loc0":
        return ""
    if torch is None:
        return "no torch"
    files = sorted(glob.glob(os.path.join(out, "dump", f"{mode}_{arm}_tpr{tpr}_*_r*.pt")))
    if not files:
        return "-"
    equal, worst = True, 0.0
    for fa in files:
        fb = os.path.join(os.path.dirname(fa), os.path.basename(fa).replace(f"_{arm}_", "_loc0_", 1))
        if not os.path.exists(fb):
            return "no loc0 dump"
        a, b = torch.load(fa), torch.load(fb)
        equal = equal and torch.equal(a, b)
        worst = max(worst, (a.float() - b.float()).abs().max().item())
    return f"bitwise ({len(files)} ranks)" if equal else f"DIFFER, max abs {worst:.3g}"


def fmt(v):
    return f"{v:.1f}" if isinstance(v, float) else "-"


def order(k):
    return (k[0], k[1], ARMS.index(k[2]) if k[2] in ARMS else len(ARMS), k[2])


lines = [
    "| mode | tokens/rank | arm | us/layer | vs loc0 | S1F stage 1 | gate_up | down | tags (S1F; gate_up; down) "
    "| power W | GFX MHz | MEGA-CHECK | logits vs loc0 |",
    "|" + "---|" * 13,
]
for mode, tpr, arm in sorted(runs, key=order):
    r = runs[(mode, tpr, arm)]
    s = r["summary"] or {}
    base = (runs.get((mode, tpr, "loc0")) or {}).get("summary") or {}
    lay, b = s.get("per_layer_us"), base.get("per_layer_us")
    delta = f"{(lay / b - 1) * 100:+.1f}%" if lay and b and arm != "loc0" else ""
    us, tags = per_layer(r)
    tag = "; ".join(",".join(sorted(tags.get(c, ()))) or "-" for c in ("s1f", "gate_up", "down"))
    check = f"{s.get('accuracy', '-')} ({s['logits_diff']:.4g})" if "logits_diff" in s else s.get("accuracy", "-")
    lines.append(
        f"| {mode} | {tpr} | {arm} | {fmt(lay)} | {delta} | {fmt(us.get('s1f'))} | {fmt(us.get('gate_up'))} "
        f"| {fmt(us.get('down'))} | {tag} | {smi(r, 'power_w')} | {smi(r, 'gfx_clk_mhz')} | {check} "
        f"| {logits_vs_loc0(mode, tpr, arm)} |"
    )
lines += [
    "",
    "us/layer: the chain's median replay / layers (graph replays, glue included). S1F / gate_up / down: per-layer "
    "device us from the kernel table (profiling pass). Tags: S1F xq = per-XCC GEMM1 queues, loc = per-domain queues, "
    "locg = placed W1 in the global order; bp1g2 = placed B read by the GEMM, ls1 = its domain-parity schedule.",
]
if notes:
    lines += ["", "aiter [iod_locality] lines (arm: message x count over runs and ranks):"]
    lines += [f"- {arm}: {msg} x{n}" for (arm, msg), n in sorted(notes.items())]
text = "\n".join(lines)
print(text)
open(os.path.join(out, "report.md"), "w").write(text + "\n")
PY
}

if [ "${1:-}" = report ]; then
  report "${2:?usage: bench_k3_moe_iod.sh report <OUT>}"
  exit 0
fi

MODE=${MODE:-ep4sim}
TPRS=${TPRS:-64 128 192 256 400}
ARMS=${ARMS:-loc0 loc1}
LAYERS=${LAYERS:-8}
WARMUP=${WARMUP:-50}
ITERS=${ITERS:-500}
SMI_S=${SMI_S:-10}
AITER_DIR=${AITER_DIR:-/app/aiter}
OUT=${OUT:-/root/.cache/k3_iod_bench/$MODE}
BENCH=$AITER_DIR/op_tests/multigpu_tests/bench_mega_moe.py
grep -q -- '--sim_ep' "$BENCH" || { echo "$BENCH has no --act / --sim_ep: run install_branches.sh first" >&2; exit 1; }
test -f "$AITER_DIR/aiter/ops/flydsl/iod_locality.py" || { echo "this aiter has no IOD placement (#8728)" >&2; exit 1; }

case $MODE in
  ep4sim)
    E=448 SIM=(--sim_ep 8) LAUNCH=(torchrun --standalone --nproc_per_node=4) ;;
  ep8)
    : "${NODE_RANK:?MODE=ep8 needs NODE_RANK: 0 on the first tray, 1 on the second}"
    : "${MASTER_ADDR:?MODE=ep8 needs MASTER_ADDR: the data-plane IP of the first tray}"
    IF=${IFNAME:-enp4s0np0}
    export MORI_SOCKET_IFNAME=$IF GLOO_SOCKET_IFNAME=$IF NCCL_SOCKET_IFNAME=$IF
    E=896 SIM=() LAUNCH=(torchrun --nnodes=2 --nproc_per_node=4 --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR") ;;
  *) echo "MODE must be ep4sim or ep8, got $MODE" >&2; exit 2 ;;
esac

# D's environment where it touches these kernels (recipes/455-k3-recipe.md, "Server script"); the arms set the rest.
export PYTORCH_ROCM_ARCH=gfx1250 GPU_ARCHS=gfx1250 GPU_ARCH_LIST=gfx1250 MORI_GPU_ARCHS=gfx1250 GPU_TARGETS=gfx1250
export HSA_OVERRIDE_GFX_VERSION=12.5.0 ENABLE_CK=0 HSA_USE_SVM=1 HSA_ENABLE_SDMA=1
export MORI_AMD_SMI_PATH=${MORI_AMD_SMI_PATH:-/usr/local/lib/python3.12/dist-packages/_rocm_sdk_core/lib/libamd_smi.so.27}
export HSA_XNACK=$([ "$(cat /sys/module/amdgpu/parameters/noretry 2>/dev/null)" = 1 ] && echo 0 || echo 1)
export AITER_USE_GROUPED_GEMM=1 AITER_MEGA_S1F=1 AITER_MEGA_PLAN_PREFETCH=0   # ATOM never prefetches the plan
unset AITER_MOE_LOC AITER_MEGA_S1F_XCC_QUEUE AITER_MEGA_S1F_LOC_QUEUE AITER_MOE_LOC_PW
if [ "$SMI_S" != 0 ]; then
  export AITER_SMI_MONITOR=1 AITER_SMI_DURATION=$SMI_S AITER_SMI_INTERVAL=0.1
fi

ARGS=(-q a4w4_mxfp4 -e "$E" -k 16 -hd 3584 -id 3072 --act situv2 --max_tpr 16384 "${SIM[@]}"
  --stage1_fused true --stage2_fused true --dispatch_wire fp4 --combine_quant none
  --layers "$LAYERS" --warmup "$WARMUP" --iters "$ITERS" --acc_verify 1 --profile_table 1)
mkdir -p "$OUT/dump"
cd "$OUT"   # not under /app, whose checkouts would shadow the installed packages
# Without amdsmi the bench's SMI replay fails the run; record no power / clock then.
if [ "$SMI_S" != 0 ] && ! python3 -c 'from aiter.smi_monitor import _import_amdsmi; _import_amdsmi()' >/dev/null 2>&1; then
  echo "note: amdsmi does not import, so no power / clock in the runs; log them with amd-smi alongside" >&2
  unset AITER_SMI_MONITOR AITER_SMI_DURATION AITER_SMI_INTERVAL
fi

i=0
for T in $TPRS; do
  for arm in $ARMS; do
    case $arm in
      loc0) AENV=(AITER_MOE_LOC=0) ;;
      loc1) AENV=(AITER_MOE_LOC=1) ;;
      loc1xq) AENV=(AITER_MOE_LOC=1 AITER_MEGA_S1F_XCC_QUEUE=1) ;;
      loc1g) AENV=(AITER_MOE_LOC=1 AITER_MEGA_S1F_XCC_QUEUE=0) ;;
      *) echo "unknown arm $arm (loc0 / loc1 / loc1xq / loc1g)" >&2; exit 2 ;;
    esac
    tag=${MODE}_${arm}_tpr${T}
    PORT=()
    [ "$MODE" = ep8 ] && PORT=(--master_port=$((${MASTER_PORT:-29511} + i)))
    i=$((i + 1))
    echo "=== $tag: ${AENV[*]} ($(date -u +%FT%TZ))"
    # shellcheck disable=SC2086  # BENCH_ARGS is split into arguments on purpose
    env "${AENV[@]}" MEGA_OUT_DUMP="$OUT/dump/$tag" AITER_SMI_LABEL="k3_iod/$tag" \
      "${LAUNCH[@]}" "${PORT[@]}" "$BENCH" "${ARGS[@]}" -tpr "$T" ${BENCH_ARGS:-} 2>&1 | tee "$OUT/$tag.log" ||
      echo "!!! $tag failed; see $OUT/$tag.log"
  done
done

if [ "$MODE" = ep8 ] && [ "$NODE_RANK" != 0 ]; then
  echo "done; the report is on the first tray"
  exit 0
fi
report "$OUT"
