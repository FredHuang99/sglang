#!/usr/bin/env bash
# Configuration probe for GPUs that fall off the bus (Xid 79), for one node, in one text file. Read-only: no GPU load,
# no installs, no settings changed. It collects what the GPU-drop threads on GitHub (NVIDIA/open-gpu-kernel-modules)
# and the NVIDIA forums ask about and gpu_diag.sh does not show: whether the BMC event log still records, every BMC
# sensor and the PSU FRU data, BIOS / board / slot data, the PCIe error-reporting masks and retimer status of every GPU
# link, GPU power limits and error counters, driver parameters and packages, the Xid/PCIe lines of the last boots
# (without the nvidia-modeset lines that buried them), and a checklist of what only a person at the machine, in the
# BIOS or on the BMC web page can answer. It also answers what it can of that checklist: the card model clues (subsystem
# id, VBIOS, number of fans), what the cards say about their 16-pin cables, the PSU redundancy sensors, and the BIOS
# settings visible from Linux; with -r it also asks the BMC over Redfish (read-only) for the PSU models and redundancy
# mode, firmware versions and the BIOS settings themselves, after asking on the terminal for the BMC user and password
# (never shown or stored). Run it as root (an admin): ipmitool, dmidecode, full lspci and the kernel log need root;
# without root those parts say so.
#
#   sudo bash hw_probe.sh [-r] [-H BMC_ADDRESS] [-o OUT.txt]   the snapshot (-H: if the BMC address cannot be read)
#   sudo bash hw_probe.sh -t SECONDS [-o OUT.txt]              watch instead, for SECONDS: start it before a load test
#
# Watch mode writes, with a letter in front of each line: G every GPU once a second (power, clocks, temperature,
# utilisation, PCIe link, clock-event reasons), B the BMC power reading and each PSU's input power every 5 s,
# R every GPU's PCIe error counters (its own, see hw_query.py pcie), power-brake and thermal-slowdown time every 30 s,
# K kernel Xid/PCIe lines as they come.
# The file is synced to disk every 5 s, so a hard reset loses at most a few seconds.
# OUT defaults to /tmp/hw_probe_<host>_<time>_<user>.txt (mode 644).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT=""
WATCH=0
REDFISH=0
BMC=""
while getopts "o:t:rH:" opt; do
  case $opt in
    o) OUT=$OPTARG ;;
    t) WATCH=$OPTARG ;;
    r) REDFISH=1 ;;
    H) BMC=$OPTARG ;;
    *) echo "usage: sudo bash hw_probe.sh [-r] [-H BMC_ADDRESS] [-o OUT.txt] | -t WATCH_SECONDS [-o OUT.txt]" >&2; exit 2 ;;
  esac
done
case $WATCH in ''|*[!0-9]*) echo "-t takes whole seconds" >&2; exit 2 ;; esac
[ -n "$OUT" ] || OUT="/tmp/hw_probe_$(hostname)_$(date +%Y%m%d_%H%M%S)_$(id -un).txt"
ROOT=0
[ "$(id -u)" = 0 ] && ROOT=1
SPAM='Error while waiting for GPU progress'
XPAT='NVRM: Xid|fallen off|GPU recovery|pcieport|AER|PCIe Bus Error|Hardware Error|GHES|mce:|Machine Check|DPC|pciehp|Surprise|Link Down|link down'

sec() { printf '\n========== %s ==========\n' "$*"; }
run() {          # run "command string" [max lines]
  printf '\n$ %s\n' "$1"
  timeout 120 bash -c "$1" 2>&1 | head -n "${2:-400}"
}
root_run() {     # the same, for what only root may read
  if [ "$ROOT" = 1 ]; then run "$@"; else printf '\n$ %s\n(needs root: run this script with sudo)\n' "$1"; fi
}
have() { command -v "$1" >/dev/null 2>&1; }
bmc_addr() {     # the BMC's IP address from IPMI LAN settings (first channel that has one)
  local ch ip
  for ch in 1 2 3 8; do
    ip=$(timeout 10 ipmitool lan print "$ch" 2>/dev/null | awk -F': *' '/^IP Address  /{print $2; exit}')
    case $ip in ''|0.0.0.0) ;; *) echo "$ip"; return ;; esac
  done
}

klog() {         # klog BOOT: the Xid / PCIe / machine-check lines of one boot, nvidia-modeset spam left out
  local b=$1 n
  printf '\n$ journalctl -k -b %s  (Xid, PCIe and machine-check lines)\n' "$b"
  if ! journalctl -k -b "$b" -n 1 --no-pager -q >/dev/null 2>&1; then
    echo "(no such boot in the journal, or no permission)"
    return
  fi
  journalctl -k -b "$b" --no-pager -o short-iso 2>&1 | grep -v "$SPAM" | grep -E "$XPAT" | head -n 80
  printf 'Xid lines in this boot: '
  journalctl -k -b "$b" --no-pager 2>/dev/null | grep -oE 'NVRM: Xid \(PCI:[^)]*\): [0-9]+' | awk '{print $NF}' \
    | sort -n | uniq -c | awk '{printf "Xid %s x%s   ", $2, $1}'
  n=$(journalctl -k -b "$b" --no-pager 2>/dev/null | grep -c "$SPAM")
  printf '\nnvidia-modeset "%s" lines left out: %s\n' "$SPAM" "$n"
}

snapshot() {
  echo "hw_probe snapshot on $(hostname) at $(date '+%F %T %z') as $(id -un)"

  sec "Checklist: what only a person at the machine, in the BIOS or on the BMC web page can answer"
  cat <<'EOF'
下面几节已经尽量用命令读了；读不到的请管理员补：
1. 卡：卡上标签的型号和料号（Palit 哪一款），散热形式（涡轮 / 开放式风扇 / 被动），是否同一批次。
   掉过线的两张：总线 B8（PEIB 0 Slot 8）和 27（PEIB 0 Slot 4）。下面 "Cards" 一节有子系统号、VBIOS、风扇数。
2. 供电线（命令读不到）：每张卡的 12V-2x6 线是原生 16-pin 还是 8-pin 转接，从哪块电源背板 / PDB 引出；
   B8 和 27 的线两头有无发黄、发黑、变形、插不到底，线是否贴着接头急弯。拍照最好。
3. PEIB 0 / PEIB 1 两块转接板（命令读不到）：PCIe 是金手指直插还是线缆；供电从哪里来、是否同一组；是否插牢。
4. 电源：冗余模式（N+N、N+1、冷冗余 cold redundancy）先看 "Redfish" 和 "PSU redundancy" 两节；
   没有就看 BMC 网页。另外：输入电压，4 个电源是否接不同 PDU / 回路，PDU 的额定电流。
5. BIOS：先看 "Redfish" 一节（如果 BMC 提供 BIOS 设置）和 "BIOS settings visible from Linux" 一节；
   没有的话，下次重启时进 BIOS 拍下 PCIe（每个槽的速率 Gen5/Gen4、ASPM、错误上报）、电源和风扇几页。
6. 机房：进风温度；机箱风扇策略（自动 / 满速）。
EOF

  if [ "$REDFISH" = 1 ]; then
    sec "Redfish (read-only, from the BMC): firmware versions, PSUs and their redundancy mode, fans, BIOS settings"
    if [ -z "$BMC" ] && have ipmitool; then BMC=$(bmc_addr); fi
    echo "BMC address: ${BMC:-unknown (give it with -H)}"
    if have python3; then
      python3 -I "$HERE/hw_query.py" redfish ${BMC:+--host "$BMC"}
    else
      echo "python3 not found"
    fi
  fi

  sec "Cards: model clues (the exact model is on the card's label)"
  run "lspci -nn -d 10de: | grep -E 'VGA|3D'; lspci -vnn -d 10de: | grep -E '^[0-9a-f]|Subsystem' | grep -B1 Subsystem | grep -v '^--' | head -n 40" 60
  if have nvidia-smi; then
    run "nvidia-smi --query-gpu=index,pci.bus_id,uuid,name,vbios_version,inforom.img --format=csv"
    run "nvidia-smi -q | grep -E '^GPU 0000|Board ID|GPU Part Number|Board Part Number|Product Brand'" 80
  fi
  if have python3; then run "python3 -I '$HERE/hw_query.py' fans" 30; fi
  root_run "dmidecode -t 9 | grep -E 'Designation|Current Usage|Bus Address'" 120
  echo "(on .36 the GPU slots are numbered 2, 4, 6, 8 on each PEIB board: two slot positions per card, so the cards"
  echo " should be two slots thick - to be checked on the cards themselves)"

  sec "Power cables: what software can tell (the cable type and its seating need a look)"
  echo "(An RTX 5090 caps its power limit at what the 16-pin cable's sense pins announce: 600 W, 450 W, 300 W or 150 W."
  echo " A maximum limit of 575 W means the cable was recognised as a 600 W cable, by NVIDIA's design; see 'Cards' above.)"
  if have ipmitool; then
    root_run "ipmitool sdr type Voltage" 80
    root_run "ipmitool sdr type Current" 40
  fi

  sec "PSU redundancy: what the BMC's sensors say"
  if have ipmitool; then
    root_run "ipmitool sdr elist all | grep -iE 'redund|power unit|psu|ps[0-9]|pwr'" 80
    root_run "ipmitool sdr type 'Power Unit'" 40
  fi
  root_run "dmidecode -t 39 | grep -E 'Power Unit Group|Location|Name|Manufacturer|Model Part|Max Power|Status|Input Voltage|Hot Replaceable|Plugged'" 120

  sec "BIOS settings visible from Linux"
  echo "(Target Link Speed 32GT/s = the BIOS lets the GPU slots run Gen5; 16GT/s would mean Gen4. Region 1 / BAR 1 32G ="
  echo " Above 4G decoding and Resizable BAR on. ASPM and the error masks are in the PCIe section below.)"
  root_run 'for g in $(lspci -D -d 10de: | awk "/VGA|3D/{print \$1}"); do rp=$(basename "$(dirname "$(readlink -f /sys/bus/pci/devices/$g)")"); printf "%s (root port %s): %s | %s\n" "$g" "$rp" "$(lspci -vvv -s $rp | grep -o "Target Link Speed: [^,]*")" "$(lspci -vvv -s $g | grep -oE "Region 1: [^[]*\[size=[^]]*\]|BAR 1: current size: [^,]*" | tr "\n" " ")"; done' 40
  run "lscpu | grep -E 'Model name|NUMA node\(s\)|Socket\(s\)'"
  run "cat /sys/devices/system/cpu/intel_pstate/status /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null"
  run 'for d in /sys/devices/system/cpu/cpu0/cpuidle/state*; do printf "%s disabled=%s latency_us=%s\n" "$(cat $d/name)" "$(cat $d/disable)" "$(cat $d/latency)"; done' 20
  root_run "dmesg | grep -iE 'DMAR: IOMMU enabled|DMAR-IR|iommu: Default domain|x2apic' | head -n 8" 10

  sec "PCIe link errors: per slot (root port and device), counters kept by each GPU, PCIe events in the BMC log"
  echo "(The BIOS masks correctable and link-down errors, so they reach neither Linux nor the BMC; these three views do"
  echo " not depend on that: the root ports' error-source register, the GPUs' own counters, and the older BMC events.)"
  if have python3; then
    root_run "python3 -I '$HERE/hw_query.py' aer" 200
    run "python3 -I '$HERE/hw_query.py' pcie" 30
    root_run "python3 -I '$HERE/hw_query.py' sel" 100
  fi

  sec "System"
  run "uptime; uptime -s"
  run "uname -r; cat /proc/cmdline"
  run "journalctl --list-boots --no-pager 2>&1 | tail -n 8"
  run "last -x -F reboot shutdown crash | head -n 12"
  run "grep -m1 microcode /proc/cpuinfo"

  sec "BMC: is the event log (SEL) still recording? On .36 its last entry was 2026-12-13, even for later reboots"
  if have ipmitool; then
    root_run "ipmitool mc info"
    root_run "ipmitool lan print 1 | grep -E 'IP Address|MAC Address|Subnet Mask|Default Gateway IP'"
    root_run "ipmitool sel info"
    root_run "ipmitool sel time get; date"
    root_run "ipmitool sel elist | tail -n 80" 80
  else
    echo "ipmitool is not installed: the BMC web page shows the same event log and sensors"
  fi

  sec "Power: every BMC sensor, the PSU and board FRU data, chassis power"
  if have ipmitool; then
    root_run "ipmitool sdr elist full" 300
    root_run "ipmitool sensor | grep -iE 'psu|vin|vout|iin|iout|pin|pout|12v|volt|curr|power'" 120
    root_run "ipmitool fru print" 300
    root_run "ipmitool dcmi power reading"
    root_run "ipmitool dcmi power get_limit"
    root_run "ipmitool chassis status"
  fi
  root_run "dmidecode -t 39" 120

  sec "Firmware, board and slots"
  root_run "dmidecode -t 0 -t 1 -t 2 -t 3" 150
  root_run "dmidecode -t 9" 300

  sec "PCIe error reporting, link and retimers of each NVIDIA GPU and the bridge above it (the CPU root port here)"
  echo "(CEMsk: correctable errors masked; UEMsk SDES+: surprise link-down masked. A masked error is never reported,"
  echo " to the OS or to the BMC. RootCmd: whether the root port reports errors at all. LnkSta2 Retimer+: a retimer"
  echo " sits in the link. An idle GPU drops its link to 2.5 GT/s on purpose; the speed under load is in watch mode.)"
  root_run 'for g in $(lspci -D -d 10de: | awk "/VGA|3D/{print \$1}"); do rp=$(basename "$(dirname "$(readlink -f /sys/bus/pci/devices/$g)")"); for d in $rp $g; do echo "## $d  $(lspci -s $d | cut -d" " -f2-)"; lspci -vvv -s $d | grep -E "Physical Slot|DevCtl:|MaxPayload .* MaxReadReq|LnkCap:|LnkCtl:|LnkSta:|LnkCap2|LnkCtl2|LnkSta2|Retimer|Slot #|UESta|UEMsk|UESvrt|CESta|CEMsk|RootCmd|RootSta|ErrorSrc|AERCap"; echo "   power/control=$(cat /sys/bus/pci/devices/$d/power/control 2>/dev/null) runtime_status=$(cat /sys/bus/pci/devices/$d/power/runtime_status 2>/dev/null)"; done; echo; done' 900
  run "cat /sys/module/pcie_aspm/parameters/policy"
  root_run "journalctl -k -b 0 --no-pager | grep -iE '_OSC|APEI|GHES|HEST|firmware first|AER|DPC|EDR' | grep -v '$SPAM' | head -n 40" 40

  sec "GPUs: power limits, PCIe replay counters, clock-event counters (counters run since the driver loaded)"
  if have nvidia-smi; then
    run "nvidia-smi -q | grep -E '^GPU 0000|Unable to determine|VBIOS Version|Board ID|GPU Part Number|Persistence Mode|GPU Recovery Action|Replays Since Reset|Replay Number Rollovers|Fan Speed|SW Power Capping|HW Thermal Slowdown +: [0-9]|HW Power Braking|GPU Current Temp|Current Power Limit +: [0-9]|Default Power Limit +: [0-9]|Min Power Limit +: [0-9]|Max Power Limit +: [0-9]'" 400
    run "nvidia-smi --query-gpu=index,pci.bus_id,vbios_version,power.limit,power.default_limit,power.min_limit,power.max_limit,enforced.power.limit,clocks.max.sm,clocks.max.mem,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,temperature.gpu,fan.speed,persistence_mode,pstate --format=csv"
    run "nvidia-smi --query-compute-apps=pid,process_name,gpu_bus_id,used_memory --format=csv"
  else
    echo "nvidia-smi not found"
  fi
  run "cat /proc/driver/nvidia/version"
  run "cat /proc/driver/nvidia/params" 80
  run "systemctl is-enabled nvidia-persistenced; systemctl is-active nvidia-persistenced"
  run "systemctl get-default; systemctl is-active display-manager; pgrep -a Xorg | cut -c1-200"
  run "dpkg -l | grep -iE 'nvidia-(driver|dkms|kernel|firmware|utils|compute|persistenced)|linux-modules-nvidia' | awk '{print \$1, \$2, \$3}'" 60
  run "apt-cache search --names-only '^nvidia-driver-[0-9]+(-server)?-open\$' | sort -V | tail -n 12" 20

  sec "Kernel log of the last boots: Xid, PCIe and machine-check lines"
  if [ "$ROOT" = 1 ]; then
    for b in 0 -1 -2 -3; do klog "$b"; done
  else
    klog 0
    echo "(earlier boots and the full kernel log need root: run this script with sudo)"
  fi
}

watch_mode() {   # watch_mode SECONDS
  local dur=$1 end want help fields="" f
  end=$((SECONDS + dur))
  echo "hw_probe watch on $(hostname) from $(date '+%F %T %z') for ${dur} s as $(id -un)"
  echo "G: nvidia-smi once a second   B: BMC power and PSU input power every 5 s   R: counters every 30 s   K: kernel lines"
  want="timestamp index pci.bus_id power.draw power.draw.instant clocks.sm clocks.mem temperature.gpu utilization.gpu"
  want="$want pcie.link.gen.current pcie.link.width.current clocks_event_reasons.active fan.speed pstate"
  if have nvidia-smi; then
    help=$(nvidia-smi --help-query-gpu 2>/dev/null)
    for f in $want; do grep -qF "\"$f\"" <<<"$help" && fields="$fields,$f"; done
    fields=${fields#,}
    echo "G fields: $fields"
    timeout "$dur" nvidia-smi --query-gpu="$fields" --format=csv,noheader -lms 1000 2>&1 | sed -u 's/^/G,/' &
  else
    echo "G (nvidia-smi not found)"
  fi
  counters() {
    local t
    t=$(date +%T)
    timeout 30 nvidia-smi -q 2>/dev/null | awk -v t="$t" '/^GPU 0000/{g=$2}
      /HW Power Braking|HW Thermal Slowdown +: [0-9]/{sub(/^ +/, ""); gsub(/ +/, " "); print "R " t " " g " " $0}'
    have python3 && timeout 30 python3 -I "$HERE/hw_query.py" pcie 2>&1 | sed "s/^/R $t /"
  }
  if have nvidia-smi; then
    counters
    ( while left=$((end - SECONDS)); [ "$left" -gt 0 ]; do
        sleep $((left < 30 ? left : 30))
        [ "$SECONDS" -lt "$end" ] && counters
      done ) &
  fi
  if [ "$ROOT" = 1 ] && have ipmitool; then
    ( while [ "$SECONDS" -lt "$end" ]; do
        printf 'B %s total %s |%s\n' "$(date +%T)" \
          "$(timeout 10 ipmitool dcmi power reading 2>/dev/null | awk -F: '/Instantaneous/{gsub(/^ +| +$/, "", $2); print $2}')" \
          "$(timeout 10 ipmitool sdr type 'Power Supply' 2>/dev/null | awk -F'|' '/_PIN/ && !/Disabled/{gsub(/ +/, "", $1); gsub(/^ +| +$/, "", $5); printf " %s %s", $1, $5}')"
        sleep 5
      done ) &
  else
    echo "B (BMC readings need root and ipmitool)"
  fi
  if journalctl -k -n 1 --no-pager -q >/dev/null 2>&1; then
    timeout "$dur" journalctl -k -f -n 0 -o short-iso --no-pager 2>&1 | grep --line-buffered -v "$SPAM" \
      | grep --line-buffered -E "$XPAT" | sed -u 's/^/K /' &
  else
    echo "K (the kernel log needs root)"
  fi
  ( while [ "$SECONDS" -lt "$end" ]; do sleep 5; sync "$OUT" 2>/dev/null || sync; done ) &
  wait
  counters
  echo "watch ended $(date '+%F %T %z')"
}

: > "$OUT" || exit 1
exec 3>&1 >>"$OUT" 2>&1
trap 'kill $(jobs -p) 2>/dev/null' EXIT
if [ "$WATCH" -gt 0 ]; then
  echo "watching for $WATCH s; writing to $OUT (Ctrl-C stops early)" >&3
  watch_mode "$WATCH"
else
  snapshot
fi
sync "$OUT" 2>/dev/null
exec 1>&3 2>&1
chmod 644 "$OUT" 2>/dev/null
echo "written to $OUT ($(wc -l < "$OUT") lines)"
