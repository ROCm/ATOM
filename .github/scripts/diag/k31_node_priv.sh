#!/bin/bash
# [Diag] Node snapshot that needs CAP_SYS_ADMIN, so k31_perf_runner.sh runs it on
# the runner or in a privileged throwaway container: the full PCIe config of each
# GPU up to its root port (an unprivileged reader only gets the first 64 bytes),
# the interrupt setup, and amdgpu's debugfs firmware / power-state reports.
# Usage: k31_node_priv.sh <gpu bdf>...
here=$(cd "$(dirname "$0")" && pwd)
# SR-IOV VF or plain passthrough? amdgpu forces num_kcq=2 (amdgpu_virt_init_setting)
# and leaves no HDP remap page (nbio_v7_9_set_reg_remap) only on a VF; dmesg has the
# guest<->host mailbox / pf2vf messages on a VF.
echo "K31-DIAG-VIRT num_kcq=$(cat /sys/module/amdgpu/parameters/num_kcq 2>/dev/null)" \
  "dmesg=[$(dmesg 2>/dev/null | grep -i -E 'sriov|sr-iov|REQ_INIT_DATA|vf2pf|pf2vf|from pf|mailbox|passthrough|virtual display|FLR|unrecoverable' \
    | tail -12 | cut -c1-150 | tr '\n' '|')]" \
  "dmesg_lines=$(dmesg 2>/dev/null | wc -l)"
python3 "$here/k31_pcicfg.py" "$@" 2>&1 | head -64
irq=$(grep amdgpu /proc/interrupts 2>/dev/null)
echo "K31-DIAG-IRQ amdgpu_vectors=$(printf '%s' "$irq" | grep -c amdgpu)" \
  "chips=[$(printf '%s\n' "$irq" | awk 'NF{print $(NF-2), $(NF-1)}' | sed -E 's/-[0-9a-f]{4}:[0-9a-f:.]+//' | sort | uniq -c | tr -s ' \n' ' ')]" \
  "iommu=[$(ls /sys/class/iommu 2>/dev/null | tr '\n' ' ')] iommu_groups=$(ls /sys/kernel/iommu_groups 2>/dev/null | wc -l)"
mountpoint -q /sys/kernel/debug || mount -t debugfs none /sys/kernel/debug 2>/dev/null
n=0
for d in /sys/kernel/debug/dri/[0-9]*; do
  case ${d##*/} in *:*) continue ;; esac
  [ -r "$d/amdgpu_firmware_info" ] || continue
  if [ $n -eq 0 ]; then
    echo "K31-DIAG-FWINFO $(head -c 4000 "$d/amdgpu_firmware_info" 2>/dev/null | tr -s ' \n' ' ')"
  fi
  echo "K31-DIAG-PMINFO dri=${d##*/} $(head -c 1500 "$d/amdgpu_pm_info" 2>/dev/null | tr -s ' \t\n' ' ')"
  n=$((n + 1))
  [ $n -lt 8 ] || break
done
[ $n -gt 0 ] || echo "K31-DIAG-FWINFO debugfs not available"
exit 0
