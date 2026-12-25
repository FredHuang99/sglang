"""Package a campaign directory: MANIFEST.json (commit, environment, command lines, every file with size and sha256)
then a .tar.gz next to it plus a .sha256 file.

usage: python -m pave_sim.osdi.pack <campaign dir> [--exclude-events] [--light]
--light also writes <campaign>_light.tar.gz without the per-request logs (requests/attempts/instances .jsonl.gz);
the MANIFEST inside it still lists every file of the full campaign with its sha256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tarfile
import time
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("campaign")
    ap.add_argument("--exclude-events", action="store_true")
    ap.add_argument("--light", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.campaign).resolve()
    files = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name not in ("MANIFEST.json",) and not (a.exclude_events and p.name == "events.jsonl.gz"):
            files.append({"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": sha256(p)})
    manifest = {"campaign": root.name, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "python": sys.version, "platform": platform.platform(),
                "commit": os.environ.get("PAVE_CODE_COMMIT", "unknown"), "files": files, "file_count": len(files),
                "total_bytes": sum(f["bytes"] for f in files)}
    extra = root / "MANIFEST_extra.json"
    if extra.exists():
        manifest.update(json.loads(extra.read_text()))
    (root / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    tar = root.parent / f"{root.name}.tar.gz"
    with tarfile.open(tar, "w:gz") as t:
        t.add(root / "MANIFEST.json", arcname=f"{root.name}/MANIFEST.json")
        for f in files:
            t.add(root / f["path"], arcname=f"{root.name}/{f['path']}")
    digest = sha256(tar)
    (root.parent / f"{root.name}.tar.gz.sha256").write_text(f"{digest}  {tar.name}\n")
    print(json.dumps({"tar": str(tar), "bytes": tar.stat().st_size, "sha256": digest, "files": len(files)}))
    if a.light:
        heavy = ("requests.jsonl.gz", "attempts.jsonl.gz", "instances.jsonl.gz", "events.jsonl.gz")
        light = [f for f in files if Path(f["path"]).name not in heavy]
        lt = root.parent / f"{root.name}_light.tar.gz"
        with tarfile.open(lt, "w:gz") as t:
            t.add(root / "MANIFEST.json", arcname=f"{root.name}/MANIFEST.json")
            for f in light:
                t.add(root / f["path"], arcname=f"{root.name}/{f['path']}")
        d2 = sha256(lt)
        (root.parent / f"{lt.name}.sha256").write_text(f"{d2}  {lt.name}\n")
        print(json.dumps({"tar": str(lt), "bytes": lt.stat().st_size, "sha256": d2, "files": len(light)}))


if __name__ == "__main__":
    main()
