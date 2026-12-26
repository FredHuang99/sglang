# SPDX-License-Identifier: Apache-2.0
"""CPU test of the Unified Weight Manager (no GPU).

The daemon runs with fake GPUs in shared memory (`--device cpu`). Worker processes build a small model (a norm
initialised to ones that the "checkpoint" lacks, tied embedding/head) with its parameters on the meta device, ask the
daemon for its layout on a fake GPU, bind the parameters to the daemon's buffer and run it:
  1. fake GPU 0, nothing cached: host (the worker loads the checkpoint into the buffer and commits it)
  2. fake GPU 0 again: local (nothing loaded)
  3. fake GPU 1: peer (the daemon copied the layout from GPU 0)
Every output must equal the same model loaded the normal way. Then prefetch, release and drop.

    python -m sglang.pave_ae.tests.test_uwm
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import time

import torch
from torch import nn

from ..uwm import UwmClient, bind_params, import_tensor, inside, layout_of, params_on_meta

PKG = __package__.rsplit(".", 1)[0]          # sglang.pave_ae (or pave_ae through a path shim)


class Norm(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n), requires_grad=False)     # initial value, not in the checkpoint

    def forward(self, x):
        return x * self.weight


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(50, 16)
        self.l1 = nn.Linear(16, 32)
        self.norm = Norm(32)
        self.l2 = nn.Linear(32, 16, bias=False)
        self.head = nn.Linear(16, 50, bias=False)
        self.head.weight = self.emb.weight                                  # tied
        self.register_buffer("scale", torch.full((16,), 0.5))               # a buffer computed at construction

    def forward(self, ids):
        h = self.l2(self.norm(torch.relu(self.l1(self.emb(ids))))) * self.scale
        return self.head(h)


def checkpoint() -> dict:
    g = torch.Generator().manual_seed(1)
    ref = Toy()
    return {k: torch.randn(v.shape, generator=g) for k, v in ref.state_dict().items() if k not in ("norm.weight", "scale")}


def load(model, ckpt):
    params = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in ckpt.items():
            if k in params:
                params[k].data.copy_(v)


IDS = torch.tensor([[1, 7, 3, 42, 9]])


def worker(addr: str, phys: int) -> dict:
    with params_on_meta() as small:
        model = Toy()
    assert all(p.device.type == "meta" for p in model.parameters())
    assert model.scale.device.type == "cpu"
    specs = [[n, list(p.shape), str(p.dtype).replace("torch.", "")] for n, p in model.named_parameters()]
    layout, nbytes = layout_of(specs)
    cli = UwmClient(addr, timeout_s=60)
    key = "toy-" + hashlib.sha256(json.dumps(specs).encode()).hexdigest()[:16]
    rep = cli.call("open", key=key, model="toy", tp=1, rank=0, nbytes=nbytes, layout=layout, pid=os.getpid(), phys=phys)
    flat = import_tensor(rep["handle"])
    params = bind_params(model, flat, layout)
    if rep["path"] == "host":
        for _, p in params:
            if id(p) in small:
                p.data.copy_(small[id(p)])
        load(model, checkpoint())
        cli.call("commit", key=key, phys=phys)
    out = model(IDS)
    return {"path": rep["path"], "inside": inside(model, flat), "out": out.flatten().tolist(),
            "tied": model.head.weight is model.emb.weight, "key": key, "nbytes": nbytes}


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        print("RESULT " + json.dumps(worker(sys.argv[2], int(sys.argv[3]))), flush=True)
        return
    port = free_port()
    addr = f"tcp://127.0.0.1:{port}"
    env = dict(os.environ)
    daemon = subprocess.Popen([sys.executable, "-m", f"{PKG}.uwm", "--device", "cpu", "--fake-gpus", "3", "--host",
                               "127.0.0.1", "--port", str(port)], env=env)
    ok = True
    try:
        cli = UwmClient(addr, timeout_s=30)
        for _ in range(100):
            try:
                cli.call("ping")
                break
            except Exception:
                time.sleep(0.2)
        ref_model = Toy()
        load(ref_model, checkpoint())
        ref = ref_model(IDS).flatten().tolist()

        def run(phys):
            r = subprocess.run([sys.executable, "-m", f"{PKG}.tests.test_uwm", "worker", addr, str(phys)], env=env,
                               capture_output=True, text=True, timeout=120)
            line = next((x for x in r.stdout.splitlines() if x.startswith("RESULT ")), None)
            if line is None:
                raise RuntimeError(f"worker failed:\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}")
            return json.loads(line[7:])

        for phys, want in ((0, "host"), (0, "local"), (1, "peer")):
            res = run(phys)
            good = res["path"] == want and res["inside"] and res["tied"] and res["out"] == ref
            ok &= good
            print(f"{'OK  ' if good else 'FAIL'} fake GPU {phys}: path {res['path']} (want {want}), bound inside the "
                  f"buffer {res['inside']}, tied {res['tied']}, output equal to a normal load {res['out'] == ref}")
        st = cli.call("status")["entries"]
        good = sorted((e["phys"], e["valid"], tuple(e["users"])) for e in st) == [(0, True, ()), (1, True, ())]
        ok &= good
        print(f"{'OK  ' if good else 'FAIL'} status after the workers exited: {[(e['phys'], e['valid'], e['users']) for e in st]}")
        pf = cli.call("prefetch", model="toy", targets=[2, 1])["done"]
        good = [(d["phys"], d["path"]) for d in pf] == [(2, "peer"), (1, "already")]
        ok &= good
        print(f"{'OK  ' if good else 'FAIL'} prefetch to fake GPUs 2 and 1: {[(d['phys'], d['path']) for d in pf]}")
        res = run(2)
        good = res["path"] == "local" and res["out"] == ref
        ok &= good
        print(f"{'OK  ' if good else 'FAIL'} fake GPU 2 after the prefetch: path {res['path']}, output equal {res['out'] == ref}")
        # a layout opened and released before it was loaded goes away; other models' layouts are not touched
        lay, nb = layout_of([["w", [4], "float32"]])
        r = cli.call("open", key="other", model="other", tp=1, rank=0, nbytes=nb, layout=lay, pid=os.getpid(), phys=1)
        cli.call("release", key="other", pid=os.getpid(), phys=1)
        st = cli.call("status")["entries"]
        good = r["path"] == "host" and not any(e["key"] == "other" for e in st) and len(st) == 3
        ok &= good
        print(f"{'OK  ' if good else 'FAIL'} open + release of an unloaded layout: {r['path']}, entries left {len(st)}")
        d = cli.call("drop", phys=0)
        st = cli.call("status")["entries"]
        good = d["freed_bytes"] > 0 and sorted(e["phys"] for e in st) == [1, 2]
        ok &= good
        print(f"{'OK  ' if good else 'FAIL'} drop fake GPU 0: freed {d['freed_bytes']} bytes, left on {sorted(e['phys'] for e in st)}")
    finally:
        try:
            UwmClient(addr, timeout_s=5).call("shutdown")
        except Exception:
            pass
        daemon.wait(timeout=30)
    print("test_uwm: ALL OK" if ok else "test_uwm: FAILED", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
