"""Fake SGLang PE server for tests/fake_e2e.py: same HTTP API subset (/health, /generate streaming, /abort_request).

One request at a time (like --max-running-requests 1). Greedy and deterministic: each next token is a function of the
whole sequence so far, so a request aborted and re-prefilled elsewhere with its prompt + produced tokens continues
with exactly the tokens it would have produced. Timing comes from the request body ("fake": {"ttft", "tpot"}).
"""
from __future__ import annotations

import argparse
import asyncio
import json

from aiohttp import web


def next_token(seq: list[int]) -> int:
    h = len(seq)
    for t in seq[-8:]:
        h = (h * 1000003 + t) % 2147483647
    return 1000 + h % 29000


class FakePE:
    def __init__(self):
        self.lock = asyncio.Lock()
        self.aborted: set[str] = set()

    async def health(self, request):
        return web.Response(text="ok")

    async def abort(self, request):
        body = await request.json()
        if body.get("abort_all"):
            self.aborted.add("*")
        else:
            self.aborted.add(body.get("rid", ""))
        return web.Response(text="ok")

    async def generate(self, request):
        body = await request.json()
        sp = body.get("sampling_params", {})
        n = int(sp.get("max_new_tokens", 16))
        ids = list(body.get("input_ids") or [])
        rid = body.get("rid") or "anon"
        fake = body.get("fake", {})
        ttft, tpot = float(fake.get("ttft", 0.01)), float(fake.get("tpot", 0.001))
        if not body.get("stream"):
            out = []
            for _ in range(n):
                out.append(next_token(ids + out))
            return web.json_response({"text": "", "output_ids": out, "meta_info": {"completion_tokens": n}})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        async with self.lock:
            self.aborted.discard("*")
            out, finish = [], {"type": "length"}
            loop = asyncio.get_running_loop()
            t_next = loop.time() + ttft
            for k in range(n):
                await asyncio.sleep(max(0.0, t_next - loop.time()))
                t_next += tpot
                if rid in self.aborted or "*" in self.aborted:
                    finish = {"type": "abort"}
                    break
                out.append(next_token(ids + out))
                if k % 8 == 7 or k == n - 1:          # coalesce chunks a little (test only)
                    chunk = {"text": "w" * len(out), "output_ids": out, "meta_info": {"completion_tokens": len(out), "finish_reason": None}}
                    await resp.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.aborted.discard(rid)
            chunk = {"text": "w" * len(out), "output_ids": out, "meta_info": {"completion_tokens": len(out), "finish_reason": finish}}
            await resp.write(b"data: " + json.dumps(chunk).encode() + b"\n\ndata: [DONE]\n\n")
        await resp.write_eof()
        return resp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="0.0.0.0")
    a, _ = ap.parse_known_args()
    f = FakePE()
    app = web.Application(client_max_size=64 << 20)
    app.router.add_get("/health", f.health)
    app.router.add_post("/generate", f.generate)
    app.router.add_post("/abort_request", f.abort)
    web.run_app(app, host=a.host, port=a.port, print=None)


if __name__ == "__main__":
    main()
