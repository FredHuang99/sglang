"""CPU test of the n-GPU worker's leader -> follower channel (workers/diffusion.py SpGroup) over gloo.

python -m sglang.pave_ae.tests.test_sp_group [--world 4]
Each rank checks that it received exactly what the leader sent: nested lists with None entries, bf16 / bool / int64 /
0-dim / empty tensors, None fields, a dropped job (None), and that agree() passes on equal values and raises on all
ranks when one rank differs.
"""
from __future__ import annotations

import argparse
import datetime
import os
import socket
import sys


def sample(seed: int) -> dict:
    import torch
    g = torch.Generator().manual_seed(seed)
    return {"prompt_embeds": [torch.randn(1, 7, 5, generator=g).to(torch.bfloat16)],
            "model_outputs": [None, torch.randn(2, 3, generator=g)],
            "mask": torch.rand(4, 4, generator=g) > 0.5,
            "steps": torch.arange(6, dtype=torch.int64),
            "scalar": torch.tensor(3.25),
            "empty": torch.zeros(0, 3),
            "noncontig": torch.randn(4, 6, generator=g).t(),
            "absent": None}


def same(a, b) -> bool:
    import torch
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


def rank_main(rank: int, world: int, port: int) -> None:
    import torch
    import torch.distributed as dist
    from sglang.pave_ae.workers.diffusion import SpGroup
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=120))
    g = SpGroup(rank, world, dist.group.WORLD, dist.group.WORLD, 0, torch.device("cpu"))
    want = {"op": "job", "lane": "DiT", "h": {"request_id": 7, "fields": {"seed": 3, "x": [1, 2.5, None]}}}
    got = g.obj(want if rank == 0 else None)
    assert got == want, (rank, got)
    ref = sample(11)
    got = g.tensors(ref if rank == 0 else None)
    assert set(got) == set(ref), (rank, sorted(got))
    for k in ref:
        assert same(got[k], ref[k] if k != "noncontig" else ref[k].contiguous()), (rank, k)
    assert g.tensors(None) is None                       # a dropped job
    g.agree(123456789012345, "a value")
    try:
        g.agree(5 if rank != world - 1 else 6, "a value that differs on the last rank")
        raise AssertionError(f"rank {rank}: agree() did not raise")
    except RuntimeError as exc:
        assert "disagree" in str(exc), exc
    g.barrier()
    if rank == 0:
        print(f"test_sp_group: {world} ranks OK", flush=True)
    dist.destroy_process_group()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=3)
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--port", type=int, default=None)
    a = ap.parse_args(argv)
    if a.rank is not None:
        rank_main(a.rank, a.world, a.port)
        return
    import subprocess
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    procs = [subprocess.Popen([sys.executable, "-m", __spec__.name, "--world", str(a.world), "--rank", str(r),
                               "--port", str(port)], env=dict(os.environ, OMP_NUM_THREADS="1")) for r in range(a.world)]
    codes = [p.wait(timeout=300) for p in procs]
    if any(codes):
        raise SystemExit(f"test_sp_group FAILED: exit codes {codes}")


if __name__ == "__main__":
    main()
