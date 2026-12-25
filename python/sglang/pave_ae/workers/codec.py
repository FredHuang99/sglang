"""Tensors <-> ZMQ frames without pickling. The orchestrator only forwards the frames (it never imports torch).

A message is [header (JSON bytes), payload frames...]. header["tensors"] lists one entry per payload frame:
{"name": field, "index": list index or None, "dtype": "bfloat16", "shape": [...]}.
"""
from __future__ import annotations

import json

DTYPES = ("float32", "float16", "bfloat16", "int64", "int32", "int16", "int8", "uint8", "bool", "float64")


def pack(header: dict, tensors: dict | None = None) -> list:
    """tensors: {name: tensor | list[tensor] | None}. Returns frames."""
    import torch
    frames, specs = [], []
    for name, value in (tensors or {}).items():
        if value is None:
            continue
        items = list(enumerate(value)) if isinstance(value, (list, tuple)) else [(None, value)]
        for index, t in items:
            if t is None:
                specs.append({"name": name, "index": index, "dtype": None, "shape": None})
                frames.append(b"")
                continue
            if not torch.is_tensor(t):
                raise TypeError(f"{name}[{index}] is not a tensor")
            t = t.detach().contiguous()
            if t.device.type != "cpu":
                t = t.cpu()
            dtype = str(t.dtype).replace("torch.", "")
            specs.append({"name": name, "index": index, "dtype": dtype, "shape": list(t.shape)})
            frames.append(memoryview(t.view(torch.uint8).numpy()) if t.numel() else b"")
    header = dict(header, tensors=specs, list_lengths={n: len(v) for n, v in (tensors or {}).items() if isinstance(v, (list, tuple))})
    return [json.dumps(header).encode()] + frames


def unpack(frames: list, device=None) -> tuple[dict, dict]:
    """Inverse of pack. Returns (header, {name: tensor | list[tensor]})."""
    import torch
    header = json.loads(bytes(frames[0]))
    out: dict = {}
    for spec, buf in zip(header.get("tensors", []), frames[1:]):
        if spec["dtype"] is None:
            t = None
        else:
            dtype = getattr(torch, spec["dtype"])
            raw = bytearray(buf.bytes if hasattr(buf, "bytes") else bytes(buf))
            t = torch.frombuffer(raw, dtype=torch.uint8) if raw else torch.empty(0, dtype=torch.uint8)
            t = t.view(dtype).reshape(spec["shape"])
            if device is not None:
                t = t.to(device, non_blocking=False)
        if spec["index"] is None:
            out[spec["name"]] = t
        else:
            out.setdefault(spec["name"], [None] * header["list_lengths"][spec["name"]])[spec["index"]] = t
    return header, out


def header_of(frames: list) -> dict:
    return json.loads(bytes(frames[0]))


def payload_bytes(frames: list) -> int:
    return sum(len(f) if isinstance(f, (bytes, bytearray)) else memoryview(f).nbytes for f in frames[1:])
