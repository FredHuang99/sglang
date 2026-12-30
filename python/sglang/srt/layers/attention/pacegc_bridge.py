"""PaceGC v4 Runtime Bridge for SGLang (`SGLANG_PACEGC_MODE`).

Modes:
  - `off`           : Default SGLang execution (baseline)
  - `plain_2stream` : Unpartitioned primary-context dual-stream overlap
  - `static_gc`     : Fixed ~22% Green Context partition (no analytical pacing)
  - `table_2d`      : Uniform 2D `(B, S_max)` offline lookup baseline
  - `pacegc_v4`     : Zero-profile 2-SM TPC Green Contexts + Soft-Knee Asymmetric
                      Stall Planner + L2 AccessPolicyWindow + Ragged-Batch solver
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_MODE_VALID = {"off", "plain_2stream", "static_gc", "table_2d", "pacegc_v4"}


def get_pacegc_mode() -> str:
    mode = os.environ.get("SGLANG_PACEGC_MODE", "off").strip().lower()
    return mode if mode in _MODE_VALID else "off"


class SGLangPaceGCBridge:
    """Lazy, thread-safe per-device Green Context controller embedded in SGLang."""

    def __init__(self, device_idx: int) -> None:
        self.device_idx = int(device_idx)
        self.mode = get_pacegc_mode()
        self.available = False
        self.calibration_ms: float = 0.0
        self.pool: Any = None
        self.tiers: List[Any] = []
        self.tier_by_aux: Dict[int, Any] = {}
        self.splits: List[Tuple[int, int]] = []
        self.bw_model: Any = None
        self.planner: Any = None
        self.plain_comp: Optional[torch.cuda.Stream] = None
        self.plain_aux: Optional[torch.cuda.Stream] = None
        self.c_occ_idx: int = 8
        self.total_sms: int = 0
        self._table_2d: Any = None
        self._stats: Dict[str, int] = {"serial": 0, "plain_2stream": 0, "spatial_gc": 0}
        self._init()

    def _init(self) -> None:
        if self.mode == "off" or not torch.cuda.is_available():
            return
        try:
            import pacegc

            t0 = time.perf_counter()
            sm_info = pacegc.get_device_sm_info(self.device_idx)
            self.total_sms = sm_info.total_sms
            if not sm_info.green_ctx_supported:
                logger.warning("PaceGC: Green Contexts unsupported on device %d; disabling.", self.device_idx)
                return

            self.plain_comp = torch.cuda.Stream(device=self.device_idx)
            self.plain_aux = torch.cuda.Stream(device=self.device_idx)
            self.c_occ_idx = pacegc.get_indexer_max_blocks_per_sm(self.device_idx)

            step = 4 if self.total_sms >= 100 else 2
            self.pool = pacegc.NestedGreenPool(
                self.device_idx,
                group_size=step,
                balanced_wq=True,
                ignore_coscheduling=True,
            )
            fracs = (0.10, 0.16, 0.22, 0.30, 0.40, 0.50, 0.62, 0.72)
            seen = set()
            for f in fracs:
                tgt = max(4, int(round(self.total_sms * f)))
                t = self.pool.nearest_for_aux_sms(tgt)
                if t.actual_aux_sms >= 4 and t.actual_comp_sms >= 8 and t.actual_aux_sms not in seen:
                    seen.add(t.actual_aux_sms)
                    self.tiers.append(t)
                    self.tier_by_aux[t.actual_aux_sms] = t
            self.splits = [(t.actual_comp_sms, t.actual_aux_sms) for t in self.tiers]

            # One-shot ~1s Soft-Knee HBM/GDDR6 bandwidth calibration
            n_bytes = 256 * 1024 * 1024
            src = torch.ones((n_bytes // 4,), dtype=torch.int32, device=f"cuda:{self.device_idx}")
            dst = torch.empty_like(src)
            ks, bws = [], []
            probe_s = torch.cuda.Stream(device=self.device_idx)
            for st, k_sm in [(probe_s, self.total_sms)] + [
                (t.aux_stream, t.actual_aux_sms) for t in self.tiers[:: max(1, len(self.tiers) // 5)]
            ]:
                # Lightweight warmup + event timing (CUDA-Graph free for instant startup)
                for _ in range(2):
                    pacegc.dram_stream_copy(src, dst, 0, int(st.cuda_stream))
                st.synchronize()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record(st)
                for _ in range(4):
                    pacegc.dram_stream_copy(src, dst, 0, int(st.cuda_stream))
                e1.record(st)
                e1.synchronize()
                us = max(e0.elapsed_time(e1) * 1000.0 / 4.0, 1.0)
                ks.append(k_sm)
                bws.append((2.0 * n_bytes) / (us * 1e-6) / 1e9)
            del src, dst

            self.bw_model = pacegc.fit_soft_knee_bw(ks, bws)
            props = torch.cuda.get_device_properties(self.device_idx)
            tc_sm = 3.4 if props.major >= 9 else 1.4
            vec_sm = 0.042 if props.major >= 9 else 0.024
            self.planner = pacegc.ZeroProfileAsymPlanner(
                total_sms=self.total_sms,
                bw_model=self.bw_model,
                tflops_Compute_per_sm=tc_sm,
                tflops_vec_per_sm=vec_sm,
                mem_efficiency=0.78,
                alpha_asym=0.55,
                gamma_comp=0.04,
            )
            if self.mode == "table_2d":
                self._table_2d = pacegc.Offline2DLookupTable()
                self._table_2d.populate(
                    lambda b, s: self.planner.plan(
                        *pacegc.build_ragged_sparse_attn_branches(
                            self.total_sms, [s] * b, indexer_max_blocks_per_sm=self.c_occ_idx
                        ),
                        self.splits,
                    )
                )
            self.calibration_ms = (time.perf_counter() - t0) * 1000.0
            self.available = True
            logger.info(
                "[PaceGC v4] SGLang bridge ready (mode=%s, dev=%d, SMs=%d, tiers=%d, "
                "BW_sat=%.1f GB/s, calib=%.1f ms, ignore_cosched=%s)",
                self.mode,
                self.device_idx,
                self.total_sms,
                len(self.tiers),
                self.bw_model.bw_sat,
                self.calibration_ms,
                self.pool.coscheduling_ignored_actual,
            )
        except Exception as exc:
            logger.warning("[PaceGC v4] Failed to initialize SGLang bridge: %s", exc)
            self.available = False

    def select_streams(
        self,
        seq_lens: List[int],
        *,
        k_top_tokens: int = 2048,
        h_q: int = 64,
        h_kv: int = 1,
        d_attn: int = 512,
        h_idx: int = 32,
        is_moe_pair: bool = False,
        m_tokens: int = 1,
    ) -> Tuple[Optional[torch.cuda.Stream], Optional[torch.cuda.Stream], str]:
        """Return `(comp_stream, aux_stream, mode_tag)` or `(None, None, 'serial')`."""
        if not self.available or self.mode == "off":
            return None, None, "serial"
        if self.mode == "plain_2stream":
            self._stats["plain_2stream"] += 1
            return self.plain_comp, self.plain_aux, "plain_2stream"
        if self.mode == "static_gc":
            t = min(self.tiers, key=lambda x: abs(x.actual_aux_sms - int(0.22 * self.total_sms)))
            self._stats["spatial_gc"] += 1
            return t.comp_stream, t.aux_stream, f"static_gc:{t.actual_comp_sms}:{t.actual_aux_sms}"

        import pacegc

        if is_moe_pair:
            # Heterogeneous MoE Routed (Class-P/M heavy) || Shared Expert (small Class-P/M)
            b_a = pacegc.BranchSpec(
                name="moe_routed",
                bytes_moved=float(max(m_tokens, 1) * 8 * 7168 * 2),
                flops=float(max(m_tokens, 1) * 8 * 2 * 7168 * 2048),
                num_blocks=max(16, int(m_tokens * 4)),
                max_blocks_per_sm=2,
                is_compute_heavy=True,
                is_class_p=False,
                uses_tensor_cores=True,
            )
            b_b = pacegc.BranchSpec(
                name="moe_shared",
                bytes_moved=float(max(m_tokens, 1) * 7168 * 2 + 7168 * 2048),
                flops=float(max(m_tokens, 1) * 2 * 7168 * 2048),
                num_blocks=max(8, int(m_tokens)),
                max_blocks_per_sm=4,
                is_compute_heavy=False,
                is_class_p=False,
                uses_tensor_cores=True,
            )
            plan = self.planner.plan(b_a, b_b, self.splits)
        elif self.mode == "table_2d" and self._table_2d is not None:
            plan, _ = self._table_2d.lookup(seq_lens if seq_lens else [1024], index_by="max")
        else:
            ba, bb = pacegc.build_ragged_sparse_attn_branches(
                self.total_sms,
                seq_lens if seq_lens else [1024],
                k_top_tokens=k_top_tokens,
                h_q=h_q,
                h_kv=h_kv,
                d_attn=d_attn,
                h_idx=h_idx,
                indexer_max_blocks_per_sm=self.c_occ_idx,
            )
            plan = self.planner.plan(ba, bb, self.splits)

        if plan.mode == "serial":
            self._stats["serial"] += 1
            return None, None, "serial"
        if plan.mode == "plain_2stream" or not plan.use_green_ctx:
            self._stats["plain_2stream"] += 1
            return self.plain_comp, self.plain_aux, "plain_2stream"
        nearest_k = min(self.tier_by_aux.keys(), key=lambda k: abs(k - plan.k_aux))
        tier = self.tier_by_aux[nearest_k]
        self._stats["spatial_gc"] += 1
        return tier.comp_stream, tier.aux_stream, f"spatial_gc:{tier.actual_comp_sms}:{tier.actual_aux_sms}"

    def run_dual_branch(
        self,
        fn_comp: Callable[[], Any],
        fn_aux: Callable[[], Any],
        seq_lens: Optional[List[int]] = None,
        **plan_kwargs: Any,
    ) -> Tuple[Any, Any]:
        """Fork two independent branches safely inside eager or CUDA Graph capture."""
        cs, as_, _tag = self.select_streams(seq_lens or [1024], **plan_kwargs)
        if cs is None or as_ is None:
            return fn_comp(), fn_aux()

        root = torch.cuda.current_stream(self.device_idx)
        fork_ev = torch.cuda.Event()
        join_c = torch.cuda.Event()
        join_a = torch.cuda.Event()
        fork_ev.record(root)
        cs.wait_event(fork_ev)
        as_.wait_event(fork_ev)
        with torch.cuda.stream(cs):
            out_c = fn_comp()
            join_c.record(cs)
        with torch.cuda.stream(as_):
            out_a = fn_aux()
            join_a.record(as_)
        root.wait_event(join_c)
        root.wait_event(join_a)
        return out_c, out_a


_LOCK = threading.Lock()
_BRIDGES: Dict[int, SGLangPaceGCBridge] = {}


def get_sglang_pacegc_bridge(device_idx: Optional[int] = None) -> SGLangPaceGCBridge:
    if device_idx is None:
        device_idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
    with _LOCK:
        br = _BRIDGES.get(int(device_idx))
        if br is None:
            br = SGLangPaceGCBridge(int(device_idx))
            _BRIDGES[int(device_idx)] = br
        return br
