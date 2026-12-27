#!/usr/bin/env bash
# GPU failure report for one node, in one text file: what the kernel, the NVIDIA driver, PCIe and the BMC say about
# the GPUs, plus the errors our workers logged. Read-only: no GPU load, no installs, no changes to the system.
# A normal user gets what it may read; run it with sudo (an admin) for the kernel log, the BMC event log and the
# full PCIe status (those parts say "needs root" otherwise).
#
#   bash gpu_diag.sh [-o OUT.txt] [-n NOTES.txt] [-w WORKDIR]
#
# OUT defaults to /tmp/gpu_diag_<host>_<time>_<user>.txt (mode 644). NOTES (what was observed, for whoever reads the
# report) defaults to assets/notes/rtx5090_36_gpu_failures.txt next to this script, WORKDIR (our run and worker logs)
# to /scratch/hhy/pave/work.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT=""
NOTES="$HERE/assets/notes/rtx5090_36_gpu_failures.txt"
WORK="/scratch/hhy/pave/work"
while getopts "o:n:w:" opt; do
  case $opt in
    o) OUT=$OPTARG ;;
    n) NOTES=$OPTARG ;;
    w) WORK=$OPTARG ;;
    *) echo "usage: bash gpu_diag.sh [-o OUT.txt] [-n NOTES.txt] [-w WORKDIR]" >&2; exit 2 ;;
  esac
done
[ -n "$OUT" ] || OUT="/tmp/gpu_diag_$(hostname)_$(date +%Y%m%d_%H%M%S)_$(id -un).txt"
ROOT=0
[ "$(id -u)" = 0 ] && ROOT=1
PAT='NVRM|Xid|fallen off|AER|PCIe Bus Error|pcieport|nvidia|mce|Hardware Error|EDAC|thermal|over-?current|power supply|PSU|surprise|link down|Link Down'
SPAM='Error while waiting for GPU progress'   # nvidia-modeset repeats this every 5 s for a lost GPU; it buried the Xid lines
ERRPAT='unspecified launch failure|fallen off|Xid|CUDA error|No accelerator|CUDA sees no device'

sec() { printf '\n========== %s ==========\n' "$*"; }
run() {          # run "command string" [max lines]
  printf '\n$ %s\n' "$1"
  timeout 120 bash -c "$1" 2>&1 | head -n "${2:-400}"
}
root_run() {     # the same, for what only root may read
  if [ "$ROOT" = 1 ]; then run "$@"; else printf '\n$ %s\n(needs root: run this script with sudo)\n' "$1"; fi
}
have() { command -v "$1" >/dev/null 2>&1; }

exec 3>&1
exec >"$OUT" 2>&1

echo "GPU diagnostic report"
echo "generated $(date '+%F %T %z') on $(hostname), user $(id -un), root=$ROOT"
echo "script $HERE/gpu_diag.sh (read-only; no GPU load)"

if [ -f "$NOTES" ]; then
  sec "Notes: what we observed"
  cat "$NOTES"
fi

sec "System and reboots"
run "uptime; uptime -s"
run "uname -a"
run "grep -E '^(PRETTY_NAME|VERSION)=' /etc/os-release"
run "ip -4 -brief addr"
run "cat /proc/cmdline"
run "last -x -F | head -n 20"
run "free -g"
run "lscpu | grep -E 'Model name|Socket|NUMA node[0-9]'"

sec "NVIDIA driver and GPUs (a GPU that fell off the bus shows as 'Unable to determine the device handle')"
run "cat /proc/driver/nvidia/version"
run "nvidia-smi"
run "nvidia-smi --query-gpu=index,pci.bus_id,uuid,name,serial,vbios_version,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,temperature.gpu,power.draw,power.limit,enforced.power.limit,power.max_limit,clocks.sm,clocks.max.sm,pstate --format=csv"
run "nvidia-smi topo -m"
run 'for f in /proc/driver/nvidia/gpus/*/information; do echo "## $f"; cat "$f"; done' 300
run "nvidia-smi -q" 6000

sec "PCIe: link speed/width and AER error counters of every NVIDIA GPU and of each bridge above it (sysfs)"
run "lspci -tv" 300
echo
echo "(each line: device, current/max link speed, current/max width; then the non-zero AER counters)"
for d in /sys/bus/pci/devices/*; do
  [ "$(cat "$d/vendor" 2>/dev/null)" = "0x10de" ] || continue
  case "$(cat "$d/class" 2>/dev/null)" in 0x030000|0x030200) ;; *) continue ;; esac
  echo
  echo "## GPU $(basename "$d")  numa_node=$(cat "$d/numa_node" 2>/dev/null)"
  p=$(readlink -f "$d")
  while [ -n "$p" ]; do
    b=$(basename "$p")
    case "$b" in [0-9a-f][0-9a-f][0-9a-f][0-9a-f]:*) ;; *) break ;; esac
    line="  $b  $(cat "$p/current_link_speed" 2>/dev/null)/$(cat "$p/max_link_speed" 2>/dev/null)  x$(cat "$p/current_link_width" 2>/dev/null)/x$(cat "$p/max_link_width" 2>/dev/null)"
    for k in aer_dev_correctable aer_dev_nonfatal aer_dev_fatal; do
      if [ -r "$p/$k" ]; then
        nz=$(awk '$2 != 0 {printf "%s=%s ", $1, $2}' "$p/$k" 2>/dev/null)
        line="$line  ${k#aer_dev_}: ${nz:-0}"
      fi
    done
    echo "$line"
    p=$(dirname "$p")
  done
done
root_run 'for g in $(lspci -D -d 10de: | awk "/VGA|3D/{print \$1}"); do p=$(readlink -f /sys/bus/pci/devices/$g); while b=$(basename $p); [[ $b =~ ^[0-9a-f]{4}: ]]; do echo "## $b"; lspci -vvv -s $b | grep -E "LnkCap:|LnkSta:|DevSta:|UESta:|CESta:|Kernel driver"; p=$(dirname $p); done; done' 600

sec "Kernel log: NVIDIA Xid codes, GPU fell off the bus, PCIe AER, machine checks"
echo "(Xid 79 = GPU fell off the bus; look at the times of our failures in the notes)"
if [ "$ROOT" = 1 ]; then
  run "dmesg -T | grep -iE '$PAT' | grep -v '$SPAM' | tail -n 300" 300
  run "journalctl --list-boots --no-pager | tail -n 6"
  run "journalctl -k -b -1 --no-pager | grep -iE '$PAT' | grep -v '$SPAM' | tail -n 300" 300
  run "journalctl -b -1 --no-pager | tail -n 60" 60
else
  run "journalctl -k -b 0 --no-pager -q 2>&1 | grep -iE '$PAT|insufficient|permission' | grep -v '$SPAM' | tail -n 200" 200
  run "journalctl -k -b -1 --no-pager -q 2>&1 | grep -iE '$PAT|insufficient|permission' | grep -v '$SPAM' | tail -n 200" 200
  echo
  echo "(dmesg, the previous boot's full journal and its last lines need root: run this script with sudo)"
fi

sec "BMC / IPMI: power supplies, temperatures, event log"
if have ipmitool; then
  root_run "ipmitool sel elist | tail -n 80" 80
  root_run "ipmitool sdr type 'Power Supply'"
  root_run "ipmitool sdr type Temperature"
  root_run "ipmitool dcmi power reading"
else
  echo "ipmitool is not installed: the BMC's web page has the same event log (power supply, temperature, PCIe events)"
fi
if have sensors; then run "sensors" 200; fi

sec "Our runs on this node: worker errors (times in worker logs are the container's clock, UTC)"
if [ -d "$WORK" ]; then
  run "docker ps -a --format '{{.Names}}  {{.Status}}  created {{.CreatedAt}}'"
  run "docker inspect pave_ae --format '{{json .Config.Env}}' | tr ',' '\n' | grep NVIDIA_VISIBLE_DEVICES"
  for lg in "$WORK"/runs*.log; do
    [ -f "$lg" ] || continue
    grep -q FAILED "$lg" || continue
    run "grep -m2 -A3 FAILED '$lg' | cut -c1-600" 20
  done
  echo
  echo "## worker logs with a CUDA error (first spawn line: gpus=[n] is the GPU number inside the container)"
  grep -l -E "$ERRPAT" "$WORK"/agent/*.log 2>/dev/null | head -n 20 | while read -r f; do
    echo
    echo "# $f  (last written $(date -r "$f" '+%F %T %z'))"
    grep -m1 '^==== spawn' "$f" | cut -c1-160
    grep -m3 -E "$ERRPAT" "$f" | cut -c1-300
  done
else
  echo "$WORK not found"
fi

sec "End"
echo "For NVIDIA support an admin can also run: sudo nvidia-bug-report.sh (writes nvidia-bug-report.log.gz)"
exec 1>&3 2>&1
chmod 644 "$OUT" 2>/dev/null
echo "report written to $OUT ($(wc -l < "$OUT") lines)"
