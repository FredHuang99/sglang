# SPDX-License-Identifier: Apache-2.0
"""SGLang model loader for --load-format pave_uwm: the PE side of the Unified Weight Manager (see uwm.py).

The model is built with its parameters on the meta device (no GPU memory), its layout (names, shapes, dtypes) is asked
for on this GPU from the node's UWM, and every parameter is bound to its slice of the UWM's buffer (CUDA IPC mapping).
On a host load the weights are then read from the model files into that buffer; otherwise nothing is read.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import time

from sglang.pave_ae.uwm import UwmClient, bind_params, gpu_uuid, import_tensor, inside, layout_of, params_on_meta, physical_gpu
from sglang.srt.model_loader.loader import DefaultModelLoader

logger = logging.getLogger("sglang.pave_ae.uwm")


class UWMModelLoader(DefaultModelLoader):
    """SGLang model loader for --load-format pave_uwm (see the module docstring). Falls back to SGLang's default loader
    when PAVE_UWM_ADDR is unset, the model is quantized, or the UWM cannot serve the layout."""

    def __init__(self, load_config):
        from sglang.srt.configs.load_config import LoadFormat
        super().__init__(dataclasses.replace(load_config, load_format=LoadFormat.AUTO))   # files read as usual

    def load_model(self, *, model_config, device_config):
        import torch
        from sglang.srt.model_loader import loader as L
        addr = os.environ.get("PAVE_UWM_ADDR")
        quant = L._get_quantization_config(model_config, self.load_config)
        if not addr or quant is not None or getattr(model_config, "modelopt_quant", None):
            logger.warning("PAVE UWM not used (%s): default load", "no PAVE_UWM_ADDR" if not addr else "quantized model")
            return super().load_model(model_config=model_config, device_config=device_config)
        from sglang.srt.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
        t0 = time.perf_counter()
        target = torch.device(device_config.device)
        with L.set_default_torch_dtype(model_config.dtype):
            with target:
                with params_on_meta() as small:
                    model = L._initialize_model(model_config, self.load_config, quant)
        specs = [[n, list(p.shape), str(p.dtype).replace("torch.", "")] for n, p in model.named_parameters()]
        layout, nbytes = layout_of(specs)
        tp, rank = get_tensor_model_parallel_world_size(), get_tensor_model_parallel_rank()
        key = hashlib.sha256(json.dumps([os.path.realpath(model_config.model_path), tp, rank, specs]).encode()).hexdigest()[:24]
        dev = torch.cuda.current_device()
        ident = {"uuid": gpu_uuid(dev), "phys": physical_gpu(dev)}
        cli = UwmClient(addr)
        t1 = time.perf_counter()
        rep = None
        try:
            rep = cli.call("open", key=key, model=model_config.model_path, tp=tp, rank=rank, nbytes=nbytes,
                           layout=layout, pid=os.getpid(), **ident)
            flat = import_tensor(rep["handle"], dev)
            t2 = time.perf_counter()
            params = bind_params(model, flat, layout)
        except Exception as exc:       # e.g. no room for the layout on this GPU: serve anyway, with a normal load
            logger.warning("PAVE UWM: cannot use the UWM (%r): default load", exc)
            if rep is not None:
                try:
                    cli.call("release", key=key, pid=os.getpid(), **ident)
                except Exception:
                    pass
            return super().load_model(model_config=model_config, device_config=device_config)
        t3 = time.perf_counter()
        loaded = 0.0
        if rep["path"] == "host":
            for _, p in params:
                if id(p) in small:
                    p.data.copy_(small[id(p)])
            small.clear()
            self.load_weights_and_postprocess(model, self._get_all_weights(model_config, model), target)
            torch.cuda.synchronize()
            loaded = time.perf_counter() - t3
            if inside(model, flat):
                cli.call("commit", key=key, **ident)
            else:      # a post-processing step re-allocated a parameter: keep serving, but do not cache this layout
                logger.warning("PAVE UWM: parameters left the layout buffer after loading; layout %s not cached", key)
        self.counter_after_loading_weights = time.perf_counter()
        logger.warning("PAVE UWM: path=%s gpu=%s tp=%d rank=%d bytes=%d init_s=%.3f open_s=%.3f bind_s=%.3f "
                       "load_s=%.3f total_s=%.3f", rep["path"], ident["phys"], tp, rank, nbytes, t1 - t0, t2 - t1,
                       t3 - t2, loaded, time.perf_counter() - t0)
        return model.eval()
