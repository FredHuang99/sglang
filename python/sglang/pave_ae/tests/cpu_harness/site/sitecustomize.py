# Cloud CPU harness only (no GPU here). Lets the real worker code run SGLang's diffusion pipeline on CPU:
#  - a few SGLang modules query the CUDA device at import time (Triton autotune configs): answer those queries;
#  - CustomOp sends CPU tensors to CUDA kernels: use each op's PyTorch-native path;
#  - the Wan DiT's blocks call CUDA-only Triton kernels: replace its forward by a cheap deterministic function of
#    (latents, text embeddings, timestep). The tests check our pause/resume/transfer logic, not the model's math.
import importlib.abc, sys as _sys, types
try:
    import torch
    if not torch.cuda.is_available():
        torch.cuda.current_device = lambda: 0
        torch.cuda.get_device_properties = lambda *a, **k: types.SimpleNamespace(warp_size=32, name="cpu-harness",
                                                                                total_memory=8 << 30, major=0, minor=0,
                                                                                multi_processor_count=1)
except Exception:
    pass


def _patch_custom_op(module):
    module.CustomOp.forward_cpu = lambda self, *a, **k: self.forward_native(*a, **k)


def _patch_wan_dit(module):
    import torch

    import os, time
    sleep_s = float(os.environ.get("HARNESS_DIT_SLEEP_S", "0"))   # stand-in for a GPU step's duration (pause tests)

    def fake_forward(self, hidden_states, encoder_hidden_states, timestep, encoder_hidden_states_image=None,
                     guidance=None, **kwargs):
        if sleep_s:
            time.sleep(sleep_s)
        e = encoder_hidden_states if torch.is_tensor(encoder_hidden_states) else encoder_hidden_states[0]
        t = timestep.float().reshape(-1)[0] / 1000.0
        return (0.5 * hidden_states.float() + 0.01 * e.float().mean() + 0.1 * t).to(hidden_states.dtype)
    module.WanTransformer3DModel.forward = fake_forward


PATCHES = {"sglang.multimodal_gen.runtime.layers.custom_op": _patch_custom_op,
           "sglang.multimodal_gen.runtime.models.dits.wanvideo": _patch_wan_dit}


class _PostImportPatch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        fn = PATCHES.get(name)
        if fn is None:
            return None
        for f in _sys.meta_path:
            if f is self or not hasattr(f, "find_spec"):
                continue
            spec = f.find_spec(name, path, target)
            if spec is not None:
                break
        else:
            return None
        orig = spec.loader.exec_module

        def exec_module(module):
            orig(module)
            fn(module)
        spec.loader.exec_module = exec_module
        return spec


_sys.meta_path.insert(0, _PostImportPatch())
