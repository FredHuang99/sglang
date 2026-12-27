#!/usr/bin/env python3
"""Read-only hardware queries for hw_probe.sh. Standard library only, so it also runs outside our container and on a
laptop:

  python3 hw_query.py fans
      Per GPU, from NVML (libnvidia-ml.so.1, part of the NVIDIA driver): name, PCI bus, subsystem id (the card maker's
      model code), number of fans and their speeds, default / minimum / maximum power limit. One fan usually means a
      blower ("turbo") card, two or three an open-air cooler, none (not supported) a passive card cooled by the chassis.
      An RTX 5090 caps its power limit at what its 16-pin cable's sense pins announce, so 575 W means the cable was
      recognised as a 600 W cable (by NVIDIA's design; the cable type and seating still need a look).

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


def fans() -> int:
    try:
        nv = ctypes.CDLL("libnvidia-ml.so.1")
    except OSError as exc:
        print(f"NVML library libnvidia-ml.so.1 not found ({exc})")
        return 1
    rc = nv.nvmlInit_v2()
    if rc:
        print(f"nvmlInit failed (NVML error {rc})")
        return 1
    try:
        n = ctypes.c_uint(0)
        nv.nvmlDeviceGetCount_v2(ctypes.byref(n))
        print(f"NVML lists {n.value} GPUs (fans: 1 = usually a blower card, 2-3 = open-air cooler, "
              "not supported = passive card)")
        for i in range(n.value):
            h = ctypes.c_void_p()
            rc = nv.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h))
            if rc:
                print(f"GPU {i}: cannot be opened (NVML error {rc}{': GPU is lost' if rc == 15 else ''})")
                continue
            name = ctypes.create_string_buffer(96)
            nv.nvmlDeviceGetName(h, name, 96)
            pci = _PciInfo()
            bus, sub = "?", "?"
            if _call(nv, "nvmlDeviceGetPciInfo_v3", h, ctypes.byref(pci)) == 0:
                bus = pci.busId.decode(errors="replace")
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
            print(f"GPU {i}  {bus}  {name.value.decode(errors='replace')}  subsystem {sub}  {fan}  {pw}  {temp}")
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
    r = sub.add_parser("redfish", help="read-only Redfish queries to the BMC")
    r.add_argument("--host", default="", help="BMC address (asked on the terminal if not given)")
    r.add_argument("--user", default="", help="BMC user (asked on the terminal if not given)")
    r.add_argument("--password-env", default="", help="read the password from this environment variable")
    a = ap.parse_args(argv)
    if a.cmd == "fans":
        return fans()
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
