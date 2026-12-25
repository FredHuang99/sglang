"""Plan v4 packing (plan 10.1, 10.4): SHA256SUMS + MANIFEST.json, then two tarballs in <out>:
<campaign>-summary.tar.gz (everything except raw/) and <campaign>-raw.tar.gz (raw/ only), each with a .sha256 file.
Refuses to pack unless checks/k15_raw.json and checks/k15_summary.json both say ok.

usage: python -m pave_sim.osdi.pack4 <campaign dir> --out <dir> [--expected N] [--command "..."]"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tar(root: Path, members: list[str], dest: Path):
    comp = ["-I", "pigz -p 8"] if shutil.which("pigz") else ["-z"]
    tmp = dest.with_suffix(dest.suffix + ".part")
    subprocess.run(["tar", "-c", *comp, "-f", str(tmp), "-C", str(root.parent), *[f"{root.name}/{m}" for m in members]], check=True)
    os.replace(tmp, dest)
    d = sha256(dest)
    dest.with_name(dest.name + ".sha256").write_text(f"{d}  {dest.name}\n")
    return {"tar": str(dest), "bytes": dest.stat().st_size, "sha256": d}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("campaign")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expected", type=int)
    ap.add_argument("--command", default="")
    ap.add_argument("--force", action="store_true", help="pack even if K15 failed (never for real batches)")
    a = ap.parse_args(argv)
    root = Path(a.campaign).resolve()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ok = {}
    for st in ("raw", "summary"):
        f = root / "checks" / f"k15_{st}.json"
        ok[st] = f.exists() and json.loads(f.read_text()).get("ok") is True
    if not all(ok.values()) and not a.force:
        raise SystemExit(f"STOP: K15 not passed {ok}; nothing packed")
    files, raw_n, raw_b = [], 0, 0
    lines = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name not in ("MANIFEST.json", "SHA256SUMS"):
            rel = str(p.relative_to(root))
            d = sha256(p)
            lines.append(f"{d}  {rel}\n")
            if rel.startswith("raw/"):
                raw_n += 1; raw_b += p.stat().st_size
            else:
                files.append({"path": rel, "bytes": p.stat().st_size, "sha256": d})
    (root / "SHA256SUMS").write_text("".join(lines))
    commit = (root / "inputs" / "commit.txt").read_text().strip() if (root / "inputs" / "commit.txt").exists() else os.environ.get("PAVE_CODE_COMMIT", "unknown")
    exps = sorted(p.name for p in (root / "raw").iterdir() if p.is_dir()) if (root / "raw").exists() else []
    completed = {e: sum(1 for _ in (root / "raw" / e).glob("*/summary.json")) for e in exps}
    manifest = {"campaign": root.name, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "code_commit": commit,
                "python": sys.version, "platform": platform.platform(), "command": a.command, "expected_runs": a.expected,
                "completed_runs": completed, "k15": ok, "raw_files": raw_n, "raw_bytes": raw_b,
                "files_outside_raw": files, "sha256sums": "SHA256SUMS lists every file, raw included"}
    extra = root / "MANIFEST_extra.json"
    if extra.exists():
        manifest.update(json.loads(extra.read_text()))
    (root / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    top = sorted(p.name for p in root.iterdir())
    res = [tar(root, [m for m in top if m != "raw"], out / f"{root.name}-summary.tar.gz")]
    if "raw" in top:
        res.append(tar(root, ["raw"], out / f"{root.name}-raw.tar.gz"))
    for r in res:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
