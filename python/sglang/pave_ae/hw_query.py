#!/usr/bin/env python3
"""Read-only hardware queries for hw_probe.sh. Standard library only, so it also runs outside our container and on a
laptop:

  python3 hw_query.py fans
      Per GPU, from NVML (libnvidia-ml.so.1, part of the NVIDIA driver): name, PCI bus, subsystem id (the card maker's
      model code), number of fans and their speeds, default / minimum / maximum power limit. One fan usually means a
      blower ("turbo") card, two or three an open-air cooler, none (not supported) a passive card cooled by the chassis.
      An RTX 5090 caps its power limit at what its 16-pin cable's sense pins announce, so 575 W means the cable was
      recognised as a 600 W cable (by NVIDIA's design; the cable type and seating still need a look).

  python3 hw_query.py pcie
      Per GPU, the PCIe link error counters the GPU itself keeps since the driver loaded (replays, recoveries,
      correctable, receiver, bad TLP / DLLP, NAKs, LCRC, lane, non-fatal, fatal errors). They count whatever the BIOS
      masks. A link-speed change (idle <-> load) also passes through recovery, so compare recoveries between GPUs.

  sudo python3 hw_query.py aer
      For every slot dmidecode lists: the PCIe error status of its root port (and which device last sent it a
      correctable-error message) and of the device in it.

  sudo python3 hw_query.py sel
      The BMC event log's PCIe (Critical Interrupt) and power events, with byte 2 of the PCIe events' Event Data read
      as the bus of the device (a common OEM layout, to be confirmed) and mapped to its slot.

  python3 hw_query.py redfish [--host BMC] [--user USER]
      Read-only GET requests to the BMC's Redfish service: BMC and firmware versions, power supplies (model,
      firmware, capacity, input voltage, input and output power), their redundancy mode, fans, the BIOS settings with
      their menu names (if the BMC publishes them), and the PCIe devices the BMC knows. Asks on the terminal for what is
      not given; the password is never echoed, printed or written anywhere (--password-env NAME reads it from an
      environment variable instead, for scripted use). BMCs use self-signed certificates, so the certificate is not
      checked; requests only go to the host given, never to an address a reply names.
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import getpass
import json
import os
import re
import ssl
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

# --------------------------------------------------------------------------------------------------- NVML (ctypes)


class _PciInfo(ctypes.Structure):    # nvmlPciInfo_t
    _fields_ = [("busIdLegacy", ctypes.c_char * 16), ("domain", ctypes.c_uint), ("bus", ctypes.c_uint),
                ("device", ctypes.c_uint), ("pciDeviceId", ctypes.c_uint), ("pciSubSystemId", ctypes.c_uint),
                ("busId", ctypes.c_char * 32)]


def _call(nv, fn, *args):
    """NVML return code of nv.fn(*args), or None if this driver has no such function."""
    f = getattr(nv, fn, None)
    return None if f is None else f(*args)


def _nvml():
    """Loaded and initialised NVML, or None (reason printed)."""
    try:
        nv = ctypes.CDLL("libnvidia-ml.so.1")
    except OSError as exc:
        print(f"NVML library libnvidia-ml.so.1 not found ({exc})")
        return None
    rc = nv.nvmlInit_v2()
    if rc:
        print(f"nvmlInit failed (NVML error {rc})")
        return None
    return nv


def _gpus(nv):
    """(index, handle or None, NVML error, PCI bus id) for every GPU NVML lists."""
    n = ctypes.c_uint(0)
    nv.nvmlDeviceGetCount_v2(ctypes.byref(n))
    for i in range(n.value):
        h = ctypes.c_void_p()
        rc = nv.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h))
        if rc:
            yield i, None, rc, "?"
            continue
        pci = _PciInfo()
        bus = pci.busId.decode(errors="replace") if _call(nv, "nvmlDeviceGetPciInfo_v3", h, ctypes.byref(pci)) == 0 \
            else "?"
        yield i, h, 0, bus


def _uuid(nv, h) -> str:
    buf = ctypes.create_string_buffer(96)
    return buf.value.decode(errors="replace") if _call(nv, "nvmlDeviceGetUUID", h, buf, 96) == 0 else "?"


def _slot_map() -> dict:
    """PCI bus (two hex digits) of the device in each slot -> slot name, from dmidecode -t 9 and sysfs (root only)."""
    try:
        out = subprocess.run(["dmidecode", "-t", "9"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    m, name = {}, None
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("Designation:"):
            name = line.split(":", 1)[1].strip()
        elif line.startswith("Bus Address:") and name:
            rp = line.split(":", 1)[1].strip()
            try:
                kids = [k for k in os.listdir(f"/sys/bus/pci/devices/{rp}")
                        if re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", k)]
            except OSError:
                kids = []
            for k in kids:
                m.setdefault(k.split(":")[1], name)
            name = None
    return m


def _slot_of(bus_id: str, slots: dict) -> str:
    """'PEIB 0 Slot 4' for a bus id like 00000000:27:00.0, or ''."""
    parts = bus_id.lower().split(":")
    return slots.get(parts[-2], "") if len(parts) >= 2 else ""


class _Value(ctypes.Union):    # nvmlValue_t
    _fields_ = [("dVal", ctypes.c_double), ("uiVal", ctypes.c_uint), ("ulVal", ctypes.c_ulong),
                ("ullVal", ctypes.c_ulonglong), ("sllVal", ctypes.c_longlong), ("siVal", ctypes.c_int),
                ("usVal", ctypes.c_ushort)]


class _FieldValue(ctypes.Structure):    # nvmlFieldValue_t
    _fields_ = [("fieldId", ctypes.c_uint32), ("scopeId", ctypes.c_uint32), ("timestamp", ctypes.c_int64),
                ("latencyUsec", ctypes.c_int64), ("valueType", ctypes.c_uint), ("nvmlReturn", ctypes.c_uint),
                ("value", _Value)]


PCIE_FIELDS = ((94, "replay"), (95, "replay_rollover"), (169, "recovery"), (173, "correctable"), (175, "receiver"),
               (176, "bad_tlp"), (178, "bad_dllp"), (174, "nak_rcvd"), (177, "nak_sent"), (182, "lcrc"),
               (183, "lane"), (179, "nonfatal"), (180, "fatal"), (181, "unsupp_req"))


def pcie() -> int:
    nv = _nvml()
    if nv is None:
        return 1
    slots = _slot_map()
    try:
        print("PCIe link error counters kept by each GPU since the driver loaded (n/a: not supported, "
              "noperm: needs root, -: GPU unreadable)")
        for i, h, rc, bus in _gpus(nv):
            if h is None:
                print(f"GPU {i}: cannot be opened (NVML error {rc})")
                continue
            arr = (_FieldValue * len(PCIE_FIELDS))()
            for k, (fid, _) in enumerate(PCIE_FIELDS):
                arr[k].fieldId = fid
            rc = _call(nv, "nvmlDeviceGetFieldValues", h, len(PCIE_FIELDS), arr)
            vals = []
            for k, (_, name) in enumerate(PCIE_FIELDS):
                if rc is None or rc:
                    vals.append(f"{name}=-")
                    continue
                r = arr[k].nvmlReturn
                if r == 0:
                    v = arr[k].value
                    x = {0: v.dVal, 1: v.uiVal, 2: v.ulVal, 3: v.ullVal, 4: v.sllVal, 5: v.siVal,
                         6: v.usVal}.get(arr[k].valueType, v.ullVal)
                    vals.append(f"{name}={x:g}" if isinstance(x, float) else f"{name}={x}")
                else:
                    vals.append(f"{name}={'n/a' if r == 3 else 'noperm' if r == 4 else 'e' + str(r)}")
            where = _slot_of(bus, slots)
            print(f"GPU {i}  {bus}" + (f"  ({where})" if where else "") + f"  {_uuid(nv, h)[:12]}  " + " ".join(vals))
    finally:
        nv.nvmlShutdown()
    return 0


def _lspci_lines(bdf: str, keys) -> list:
    try:
        out = subprocess.run(["lspci", "-vvv", "-s", bdf], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [ln.strip() for ln in out.splitlines() if any(ln.strip().startswith(k) for k in keys)]


def aer() -> int:
    try:
        out = subprocess.run(["dmidecode", "-t", "9"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"dmidecode failed ({exc})")
        return 1
    pairs, name = [], None
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("Designation:"):
            name = line.split(":", 1)[1].strip()
        elif line.startswith("Bus Address:") and name:
            pairs.append((name, line.split(":", 1)[1].strip()))
            name = None
    senders = []
    for name, rp in pairs:
        try:
            kids = sorted(k for k in os.listdir(f"/sys/bus/pci/devices/{rp}")
                          if re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", k))
        except OSError:
            continue                                # no such root port (an unavailable slot)
        print(f"## {name}: root port {rp}, device {' '.join(kids) or 'none'}")
        for ln in _lspci_lines(rp, ("UESta", "CESta", "RootSta: CE", "ErrorSrc")):
            print(f"   port   {ln}")
            mm = re.search(r"ERR_COR: ([0-9a-f]{4})", ln)
            if mm and mm.group(1) != "0000":
                v = int(mm.group(1), 16)
                senders.append(f"{name} ({v >> 8:02x}:{(v >> 3) & 0x1f:02x}.{v & 7})")
        for k in kids[:2]:
            for ln in _lspci_lines(k, ("UESta", "CESta")):
                print(f"   {k[5:]} {ln}")
    print("devices that sent their root port a correctable-error message since boot: "
          + (", ".join(senders) if senders else "none"))
    return 0


def sel() -> int:
    try:
        out = subprocess.run(["ipmitool", "sel", "elist"], capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"ipmitool failed ({exc})")
        return 1
    slots = _slot_map()
    picked = [ln.split("|")[0].strip() for ln in out.splitlines()
              if re.search(r"Critical Interrupt|Power Unit|Power Supply", ln)]
    print(f"{len(picked)} PCIe (Critical Interrupt) and power events in the BMC event log; for PCIe events byte 2 of "
          "Event Data is read as the bus of the device (common OEM layout, to be confirmed)")
    per_slot = {}
    for rid in picked[-80:]:
        try:
            rec = subprocess.run(["ipmitool", "sel", "get", "0x" + rid], capture_output=True, text=True,
                                 timeout=30).stdout
        except (OSError, subprocess.TimeoutExpired):
            continue
        ts = desc = data = stype = ""
        for ln in rec.splitlines():
            k, _, v = ln.partition(":")
            k, v = k.strip(), v.strip()
            if k == "Timestamp" and not ts:
                ts = v
            elif k.startswith("Event Data") and not data:
                data = v
            elif k == "Description" and not desc:
                desc = v
            elif k == "Sensor Type" and not stype:
                stype = v
        line = f"  {rid}  {ts}  {stype}: {desc}  data {data}"
        if "Critical Interrupt" in stype and len(data) >= 4:
            bus = data[2:4].lower()
            where = slots.get(bus, "")
            line += f"  -> bus {bus}" + (f" = {where}" if where else "")
            per_slot[f"bus {bus}" + (f" ({where})" if where else "")] = \
                per_slot.get(f"bus {bus}" + (f" ({where})" if where else ""), 0) + 1
        print(line)
    if per_slot:
        print("PCIe events per bus: " + ", ".join(f"{k}: {v}" for k, v in sorted(per_slot.items())))
    return 0


def fans() -> int:
    nv = _nvml()
    if nv is None:
        return 1
    slots = _slot_map()
    try:
        print("fans: 1 = usually a blower card, 2-3 = open-air cooler, not supported = passive card")
        for i, h, rc, bus in _gpus(nv):
            if h is None:
                print(f"GPU {i}: cannot be opened (NVML error {rc}{': GPU is lost' if rc == 15 else ''})")
                continue
            name = ctypes.create_string_buffer(96)
            nv.nvmlDeviceGetName(h, name, 96)
            pci = _PciInfo()
            sub = "?"
            if _call(nv, "nvmlDeviceGetPciInfo_v3", h, ctypes.byref(pci)) == 0:
                sub = f"{pci.pciSubSystemId & 0xFFFF:04x}:{pci.pciSubSystemId >> 16:04x}"
            nf = ctypes.c_uint(0)
            rc = _call(nv, "nvmlDeviceGetNumFans", h, ctypes.byref(nf))
            if rc == 0:
                speeds = []
                for f in range(nf.value):
                    s = ctypes.c_uint(0)
                    speeds.append(f"{s.value}%" if _call(nv, "nvmlDeviceGetFanSpeed_v2", h, f, ctypes.byref(s)) == 0
                                  else "?")
                fan = f"fans {nf.value} ({', '.join(speeds) or 'none'})"
            else:
                fan = "fans: not supported (no fan the driver controls)" if rc == 3 else f"fans: NVML error {rc}"
            d, lo, hi = ctypes.c_uint(0), ctypes.c_uint(0), ctypes.c_uint(0)
            pw = "power limit ?"
            if _call(nv, "nvmlDeviceGetPowerManagementDefaultLimit", h, ctypes.byref(d)) == 0 and \
                    _call(nv, "nvmlDeviceGetPowerManagementLimitConstraints", h, ctypes.byref(lo), ctypes.byref(hi)) == 0:
                pw = f"power limit default {d.value / 1000:.0f} W, settable {lo.value / 1000:.0f}-{hi.value / 1000:.0f} W"
            t = ctypes.c_uint(0)
            temp = f"{t.value} C" if _call(nv, "nvmlDeviceGetTemperature", h, 0, ctypes.byref(t)) == 0 else "? C"
            where = _slot_of(bus, slots)
            print(f"GPU {i}  {bus}" + (f" ({where})" if where else "") + f"  {_uuid(nv, h)}"
                  + f"  {name.value.decode(errors='replace')}  subsystem {sub}  {fan}  {pw}  {temp}")
    finally:
        nv.nvmlShutdown()
    return 0


# ---------------------------------------------------------------------------------------------------------- Redfish

RELEVANT = re.compile(
    r"pci|link speed|linkspeed|aspm|surprise|hot ?plug|retimer|equaliz|above 4g|4g decod|resizable|rebar|mmio|sr-?iov|"
    r"iommu|vt-?d|c-?state|c state|power|redund|psu|fan|slot|riser|payload|read request|completion|ecrc|error|"
    r"logging|event log|\b(aer|ras|dpc|edpc|sel|mca|whea|bar|gen ?[345]|gen)\b", re.IGNORECASE)


class _SameHostRedirect(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to the same scheme, host and port: the Authorization header would go along."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old, new = urllib.parse.urlsplit(req.full_url), urllib.parse.urlsplit(urllib.parse.urljoin(req.full_url, newurl))
        if (old.scheme, old.netloc) != (new.scheme, new.netloc):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _Redfish:
    def __init__(self, host: str, user: str, password: str, timeout: float = 20.0):
        self.base = f"https://{host}"
        self.auth = "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()
        self.ctx = ssl.create_default_context()
        self.ctx.check_hostname = False
        self.ctx.verify_mode = ssl.CERT_NONE       # BMCs ship self-signed certificates
        self.opener = urllib.request.build_opener(_SameHostRedirect, urllib.request.HTTPSHandler(context=self.ctx))
        self.timeout = timeout

    def get(self, path: str, auth: bool = True):
        """(json, None) or (None, error). Only paths on this host: credentials never go to an address a reply names."""
        if not path.startswith("/"):
            return None, f"not followed (not a path on this BMC): {path[:80]}"
        hdr = {"Accept": "application/json"}
        if auth:
            hdr["Authorization"] = self.auth
        try:
            with self.opener.open(urllib.request.Request(self.base + path, headers=hdr), timeout=self.timeout) as r:
                return json.loads(r.read().decode("utf-8", "replace")), None
        except urllib.error.HTTPError as exc:
            return None, f"HTTP {exc.code}"
        except Exception as exc:                    # noqa: BLE001 - report and go on
            return None, f"{type(exc).__name__}: {exc}"


def _link(obj, key):
    v = obj.get(key) if isinstance(obj, dict) else None
    return v.get("@odata.id") if isinstance(v, dict) else None


def _members(rf: _Redfish, path):
    if not path:
        return []
    data, _ = rf.get(path)
    return [m["@odata.id"] for m in (data or {}).get("Members", []) if isinstance(m, dict) and "@odata.id" in m]


def _status(o) -> str:
    s = o.get("Status") or {}
    return "/".join(str(s[k]) for k in ("State", "Health") if s.get(k) is not None) or "-"


def _fields(o: dict, keys) -> str:
    out = []
    for k in keys:
        v = o.get(k)
        if v not in (None, "", [], {}):
            out.append(f"{k}={v}")
    return "  ".join(out)


def _oem(o: dict, label: str) -> None:
    if o.get("Oem"):
        txt = json.dumps(o["Oem"], ensure_ascii=False)
        print(f"    {label} Oem (vendor fields, may hold cold-redundancy settings): {txt[:1500]}"
              + (" ..." if len(txt) > 1500 else ""))


def _power(rf: _Redfish, c: dict) -> None:
    p = _link(c, "Power")
    if p:
        pw, err = rf.get(p)
        if pw is None:
            print(f"  Power: {err}")
        else:
            for pc in pw.get("PowerControl", []):
                lim = (pc.get("PowerLimit") or {}).get("LimitInWatts") or "-"
                print(f"  PowerControl {pc.get('Name', '')}: consumed {pc.get('PowerConsumedWatts')} W, capacity "
                      f"{pc.get('PowerCapacityWatts')} W, limit {lim} W")
            for ps in pw.get("PowerSupplies", []):
                print("  PSU " + _fields(ps, ("Name", "Manufacturer", "Model", "PartNumber", "FirmwareVersion",
                                              "PowerCapacityWatts", "LineInputVoltage", "PowerInputWatts",
                                              "LastPowerOutputWatts", "PowerSupplyType")) + f"  status {_status(ps)}")
            for rd in pw.get("Redundancy", []) or [{"Name": "(none published)"}]:
                print("  Redundancy " + _fields(rd, ("Name", "Mode", "MinNumNeeded", "MaxNumSupported"))
                      + f"  status {_status(rd)}  members {len(rd.get('RedundancySet', []))}")
            for v in pw.get("Voltages", []):
                print(f"  Voltage {v.get('Name')}: {v.get('ReadingVolts')} V  status {_status(v)}")
            _oem(pw, "Power")
    s = _link(c, "PowerSubsystem")
    if s:
        sub, err = rf.get(s)
        if sub is None:
            print(f"  PowerSubsystem: {err}")
            return
        print("  PowerSubsystem " + _fields(sub, ("CapacityWatts", "Allocation")))
        for rd in sub.get("PowerSupplyRedundancy", []) or [{"RedundancyType": "(none published)"}]:
            print("  PowerSupplyRedundancy " + _fields(rd, ("RedundancyType", "MinNeededInGroup",
                                                             "MaxSupportedInGroup")) + f"  status {_status(rd)}")
        for m in _members(rf, _link(sub, "PowerSupplies")):
            ps, err = rf.get(m)
            if ps is None:
                print(f"  PSU {m}: {err}")
                continue
            line = "  PSU " + _fields(ps, ("Name", "Manufacturer", "Model", "PartNumber", "FirmwareVersion",
                                           "PowerCapacityWatts", "LineInputStatus", "PowerSupplyType"))
            met, _ = rf.get(_link(ps, "Metrics") or "-")
            if met:
                for k in ("InputVoltage", "InputPowerWatts", "OutputPowerWatts", "InputCurrentAmps"):
                    if isinstance(met.get(k), dict) and met[k].get("Reading") is not None:
                        line += f"  {k}={met[k]['Reading']}"
            print(line + f"  status {_status(ps)}")
            _oem(ps, "PSU")
        _oem(sub, "PowerSubsystem")


def _fans(rf: _Redfish, c: dict) -> None:
    t = _link(c, "Thermal")
    if t:
        th, _ = rf.get(t)
        for f in (th or {}).get("Fans", []):
            print(f"  Fan {f.get('Name') or f.get('FanName')}: {f.get('Reading')} {f.get('ReadingUnits', '')}"
                  f"  status {_status(f)}")


def _pcie(rf: _Redfish, obj: dict, label: str) -> None:
    coll = obj.get("PCIeDevices")
    paths = _members(rf, coll["@odata.id"]) if isinstance(coll, dict) else \
        [x["@odata.id"] for x in coll or [] if isinstance(x, dict) and "@odata.id" in x]
    for m in paths[:40]:
        d, err = rf.get(m)
        if d is None:
            print(f"  PCIe device {m}: {err}")
            continue
        slot = ((d.get("Slot") or {}).get("Location") or {}).get("PartLocation", {}).get("ServiceLabel", "")
        print(f"  {label} PCIe " + _fields(d, ("Name", "Manufacturer", "Model", "PartNumber", "SKU", "FirmwareVersion",
                                              "DeviceType")) + (f"  slot={slot}" if slot else "") + f"  status {_status(d)}")


def _bios(rf: _Redfish, root: dict, sysobj: dict) -> None:
    b = _link(sysobj, "Bios")
    if not b:
        print("  this BMC does not publish the BIOS settings over Redfish: read them in BIOS setup "
              "(photograph the PCIe, error-reporting and power pages)")
        return
    bios, err = rf.get(b)
    if bios is None:
        print(f"  Bios: {err}")
        return
    attrs = bios.get("Attributes") or {}
    reg_name = bios.get("AttributeRegistry") or ""
    entries = {}
    if reg_name:
        for m in _members(rf, _link(root, "Registries")):
            if "bios" not in m.lower():
                continue
            r, _ = rf.get(m)
            if not r:
                continue
            same = reg_name in (r.get("Id", ""), r.get("Registry", ""), m.rsplit("/", 1)[-1]) or \
                r.get("Registry", "").startswith(reg_name.split(".")[0])
            if not same:
                continue
            for loc in r.get("Location", []):
                reg, _ = rf.get(loc.get("Uri", "-"))
                if reg:
                    entries = {a.get("AttributeName"): a for a in
                               (reg.get("RegistryEntries") or {}).get("Attributes", []) if isinstance(a, dict)}
                    break
            if entries:
                break
    print(f"  {len(attrs)} BIOS attributes; registry {reg_name or '-'}: "
          + (f"{len(entries)} names found" if entries else "not found (attribute names only)"))

    def line(k, v):
        e = entries.get(k, {})
        vd = next((x.get("ValueDisplayName") for x in e.get("Value", []) if x.get("ValueName") == v), None)
        shown = f"{v}" + (f" ({vd})" if vd and vd != v else "")
        return f"    {e.get('MenuPath', '')} | {e.get('DisplayName', '')} | {k} = {shown}"

    def relevant(k):
        e = entries.get(k, {})
        return bool(RELEVANT.search(f"{k} {e.get('DisplayName', '')} {e.get('MenuPath', '')}"))

    order = sorted(attrs, key=lambda k: (entries.get(k, {}).get("MenuPath", "~"), k))
    print("  -- settings about PCIe, errors, power, fans and slots:")
    for k in order:
        if relevant(k):
            print(line(k, attrs[k]))
    print("  -- all settings:")
    for k in order:
        print(line(k, attrs[k]))


def redfish(host: str, user: str, password: str) -> int:
    rf = _Redfish(host, user, password)
    root, err = rf.get("/redfish/v1/", auth=False)
    if root is None:
        print(f"cannot reach https://{host}/redfish/v1/ ({err}). The BMC may sit on a management network this machine "
              f"cannot reach: run 'python3 hw_query.py redfish --host {host}' on a machine that can.")
        return 1
    print("Service: " + _fields(root, ("Vendor", "Product", "RedfishVersion")))
    test, err = rf.get(_link(root, "Systems") or "/redfish/v1/Systems")
    if test is None and err in ("HTTP 401", "HTTP 403"):
        print(f"the BMC refused this user / password ({err}); nothing else was read")
        return 2
    for m in _members(rf, _link(root, "Managers")):
        mg, err = rf.get(m)
        print(f"Manager {m}: " + (_fields(mg, ("Model", "FirmwareVersion", "ManagerType")) + f"  status {_status(mg)}"
                                  if mg else err))
    us, _ = rf.get(_link(root, "UpdateService") or "-")
    inv = _members(rf, _link(us or {}, "FirmwareInventory"))
    if inv:
        print("Firmware inventory (BIOS, BMC, CPLD, PSU ...):")
        for m in inv[:60]:
            fw, err = rf.get(m)
            print(f"  {(fw or {}).get('Name') or m.rsplit('/', 1)[-1]}: {(fw or {}).get('Version', err)}")
    for c in _members(rf, _link(root, "Chassis")):
        ch, err = rf.get(c)
        if ch is None:
            print(f"Chassis {c}: {err}")
            continue
        print(f"Chassis {c}: " + _fields(ch, ("Name", "Manufacturer", "Model", "ChassisType", "PowerState")))
        _power(rf, ch)
        _fans(rf, ch)
        _pcie(rf, ch, "chassis")
    for s in _members(rf, _link(root, "Systems")):
        sy, err = rf.get(s)
        if sy is None:
            print(f"System {s}: {err}")
            continue
        print(f"System {s}: " + _fields(sy, ("Manufacturer", "Model", "BiosVersion", "PowerState")))
        _pcie(rf, sy, "system")
        _bios(rf, root, sy)
    return 0


def _ask(prompt: str) -> str:
    try:                                # a terminal is not seekable: one handle to write, one to read
        with open("/dev/tty", "w") as out, open("/dev/tty") as inp:
            out.write(prompt)
            out.flush()
            return inp.readline().strip()
    except OSError:
        return ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="read-only hardware queries (standard library only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fans", help="GPU fans, subsystem ids and power limits from NVML")
    sub.add_parser("pcie", help="PCIe link error counters each GPU keeps (NVML)")
    sub.add_parser("aer", help="PCIe error status of every slot's root port and device (root)")
    sub.add_parser("sel", help="PCIe and power events in the BMC event log, PCIe events mapped to slots (root)")
    r = sub.add_parser("redfish", help="read-only Redfish queries to the BMC")
    r.add_argument("--host", default="", help="BMC address (asked on the terminal if not given)")
    r.add_argument("--user", default="", help="BMC user (asked on the terminal if not given)")
    r.add_argument("--password-env", default="", help="read the password from this environment variable")
    a = ap.parse_args(argv)
    if a.cmd in ("fans", "pcie", "aer", "sel"):
        return {"fans": fans, "pcie": pcie, "aer": aer, "sel": sel}[a.cmd]()
    host = a.host or _ask("BMC address for Redfish (Enter skips the BMC queries): ")
    if not host:
        print("Redfish skipped (no BMC address)")
        return 0
    probe = _Redfish(host, "", "")
    root, err = probe.get("/redfish/v1/", auth=False)
    if root is None:
        print(f"cannot reach https://{host}/redfish/v1/ ({err}). The BMC may sit on a management network this machine "
              f"cannot reach: run 'python3 hw_query.py redfish --host {host}' on a machine that can.")
        return 1
    user = a.user or _ask(f"BMC user for {host} (Enter skips the BMC queries): ")
    if not user:
        print("Redfish skipped (no BMC user given)")
        return 0
    if a.password_env:
        password = os.environ.get(a.password_env, "")
    else:
        try:
            password = getpass.getpass(f"BMC password for {user}@{host} (not shown): ")
        except (EOFError, OSError):
            password = ""
    if not password:
        print("Redfish skipped (no password)")
        return 0
    return redfish(host, user, password)


if __name__ == "__main__":
    sys.exit(main())
