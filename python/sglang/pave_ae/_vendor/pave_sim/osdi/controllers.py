"""Controllers: when to change the configuration and to what.

Every controller sees only what a real system could see: completed PE lengths (after the PE finishes),
arrivals that already happened, queue states and instance idleness. Oracle is the one exception and is
only a reference line. Decisions are evaluated on the 10 s monitor tick and only when no transition is running.

Rule summaries (also in checks/policy_rules.md):
- static      : never changes the configuration.
- pave_v0     : archived rule. Mean length of PE completions in the last W s vs (lo+hi)/2 +/- margin*(hi-lo);
                jump between the lowest and the highest ladder level.
- pave        : capacity-gap accumulation. Estimate L = mean of the last N completions (<= Tmax old). For each level k:
                R_k <- max(0, R_k + (min(d,C_k(L)) - min(d,C_cur(L))) * dt), d = demand. Add PE when some k>cur has R_k >= h
                (target = best level for the mean of the last 4 completions). Remove PE only after the low phase lasted
                T* = exposure / capacity gain + reverse startup, and R_p >= h. R resets after every transition.
- cornserve   : same estimator as pave; when the independent ILP optimum at L beats the current layout by > alpha,
                re-deploy to it (minimal-change placement), changed instances stop taking work, finish, restart.
- dynamollm   : every P s pick the best ladder level for the mean PE length completed in the previous P s;
                move one level at a time (staggered), no migration.
- splitwise   : if the oldest waiting PE request has waited > theta and an idle donor generator exists, convert that
                idle donor to PE (+1 level). A converted PE idle for >= idle_s goes back (-1 level).
- oracle      : (plan v4 default, OracleQueue) at each minute start, the best level for the mean PE length of requests that
                have not finished PE plus this minute's arrivals; zero startup (reference only). The archived per-minute-
                arrival rule stays available as params.oracle_mode = "arrival".
"""
from __future__ import annotations

import math
from collections import deque

from ..timing import ticks


class Controller:
    name = "base"

    DEFAULTS: dict = {}

    def __init__(self, **params):
        self.params = {**self.DEFAULTS, **params}
        self.sim = None

    def bind(self, sim):
        self.sim = sim

    def observe_pe(self, time: float, length: int) -> None:
        pass

    def tick(self, now: float):
        return None

    def on_complete(self, record: dict) -> None:
        pass

    def state(self) -> dict:
        return {}


class Static(Controller):
    name = "static"


class PaveV0(Controller):
    name = "pave_v0"

    def tick(self, now):
        sim = self.sim
        obs = sim.monitor.length(now)
        lo, hi = sim.settings.short_output_tokens, sim.settings.long_output_tokens
        middle, delta = (lo + hi) / 2, sim.spec.margin * (hi - lo)
        self.last = {"mean": obs["mean"], "samples": obs["samples"], "lower": middle - delta, "upper": middle + delta}
        if obs["mean"] is None or sim.transition is not None:
            return None
        K = sim.ladder.K
        if sim.level == 0 and obs["mean"] > middle + delta:
            return {"kind": "ladder", "to_level": K, "reason": "mean_above_upper"}
        if sim.level == K and obs["mean"] < middle - delta:
            return {"kind": "ladder", "to_level": 0, "reason": "mean_below_lower"}
        return None

    def state(self):
        return getattr(self, "last", {})


class Estimator:
    """Mean of the last N completed PE lengths that are at most Tmax seconds old."""

    def __init__(self, N=16, Tmax=600.0):
        self.N, self.Tmax = N, Tmax
        self.samples = deque()

    def add(self, t, L):
        self.samples.append((t, L))
        while len(self.samples) > self.N:
            self.samples.popleft()

    def trim(self, now):
        while self.samples and now - self.samples[0][0] > self.Tmax:
            self.samples.popleft()

    def mean(self, last=None):
        s = list(self.samples)[-last:] if last else self.samples
        return sum(x for _, x in s) / len(s) if s else None


class Pave(Controller):
    name = "pave"
    DEFAULTS = dict(N=16, Tmax=600.0, h=4.0, min_samples=4, recent=4, Tdet=60.0, risk_half_life=6 * 3600.0,
                    lazy=True, demand=True, demand_window_s=300.0, backlog_tau_s=300.0, fast_up=False)
    indep_menu = None   # set for the pave|indep_plan ablation: execute every decision as a re-deployment to the ILP optimum

    def __init__(self, **params):
        super().__init__(**{**self.DEFAULTS, **params})
        p = self.params
        self.est = Estimator(p["N"], p["Tmax"])
        self.R = None
        self.low_start = None
        self.Lrisk = None
        self.last = {}

    def bind(self, sim):
        super().bind(sim)
        lad = sim.ladder
        self.R = [0.0] * (lad.K + 1)
        self.Lrisk = float(sim.settings.short_output_tokens)
        prof = sim.case.profiles
        pe_raw = lad.levels[1]["instances"][-1] if lad.K else None
        donor = next(i for i in lad.levels[0]["instances"] if i["template"] == lad.recipe.source_template and i["hardware"] == lad.recipe.hardware)
        self.tf = prof.startup(pe_raw, sim.spec.startup_optimized(pe_raw["stages"])) * sim.spec.startup_scale if pe_raw else 0.0
        self.trv = prof.startup(donor, sim.spec.startup_optimized(donor["stages"])) * sim.spec.startup_scale

    def observe_pe(self, time, length):
        self.est.add(time, length)

    def demand_req_min(self, now):
        p = self.params
        w = min(p["demand_window_s"], now) if now > 0 else p["demand_window_s"]
        lam = self.sim.arrivals_between(now - w, now) / w * 60 if w > 0 else 0.0
        backlog = self.sim.waiting_total() / p["backlog_tau_s"] * 60
        return lam + backlog

    def tick(self, now):
        sim, p, lad = self.sim, self.params, self.sim.ladder
        dt = sim.period
        self.est.trim(now)
        if sim.transition is not None or len(self.est.samples) < p["min_samples"]:
            self.last = {"samples": len(self.est.samples), "R": list(self.R), "skipped": True}
            return None
        cur = sim.level
        L = self.est.mean()
        cs = [60 * c for c in lad.caps(L)]
        d = self.demand_req_min(now) if p["demand"] else float("inf")
        eff = [min(d, c) for c in cs]
        if p["fast_up"]:
            # evidence for adding PE uses the larger of the long-run and the recent mean (levels above cur only)
            Lu = max(L, self.est.mean(p["recent"]))
            effu = [min(d, 60 * c) for c in lad.caps(Lu)]
            self.R = [max(0.0, r + ((effu[k] - effu[cur]) if k > cur else (eff[k] - eff[cur])) * dt / 60) for k, r in enumerate(self.R)]
        else:
            self.R = [max(0.0, r + (eff[k] - eff[cur]) * dt / 60) for k, r in enumerate(self.R)]
        decay = 0.5 ** (dt / p["risk_half_life"])
        lo = sim.settings.short_output_tokens
        self.Lrisk = max(L, lo + (self.Lrisk - lo) * decay)
        cr = [60 * c for c in lad.caps(self.Lrisk)]
        best = lad.best(L)
        if best < cur and cs[best] > cs[cur]:
            if self.low_start is None:
                self.low_start = now
        else:
            self.low_start = None
        self.last = {"L": L, "samples": len(self.est.samples), "demand_req_min": d if math.isfinite(d) else None, "caps_req_min": cs, "R": list(self.R),
                     "best": best, "Lrisk": self.Lrisk, "low_start": self.low_start}
        ups = [k for k in range(cur + 1, lad.K + 1) if self.R[k] >= p["h"]]
        if ups:
            rec = self.est.mean(p["recent"])
            c2 = lad.caps(rec)
            tgt = max(range(cur + 1, lad.K + 1), key=lambda k: (c2[k], -k))
            self.last["recent_L"] = rec
            return self.execute({"kind": "ladder", "to_level": tgt, "reason": "add_pe_evidence"}, rec)
        if self.low_start is not None and self.R[best] >= p["h"]:
            if p["lazy"]:
                rho = (cs[best] - cs[cur]) / 60
                kexp = max(0.0, cr[cur] - cr[best]) / 60 * (p["Tdet"] + self.tf)
                dstar = kexp / max(rho, 1e-12) + self.trv
            else:
                dstar = 0.0
            self.last["dstar_s"] = dstar
            if now - self.low_start >= dstar:
                return self.execute({"kind": "ladder", "to_level": best, "reason": "remove_pe_breakeven" if p["lazy"] else "remove_pe_eager"}, L)
        return None

    def execute(self, decision, L):
        """Ladder decision as is, or (pave|indep_plan) a re-deployment to the ILP independent optimum at the estimated
        length, placed with the fewest changes (may restart PE). The controller keeps reasoning on the ladder level it chose."""
        if self.indep_menu is None:
            return decision
        from .model import signature
        sim, menu = self.sim, self.indep_menu
        current = {**dict(menu.plan(menu.grid[0])), "instances": sim.deployment["instances"]}
        target = menu.matched(current, L)
        if signature(target["instances"]) == signature(sim.deployment["instances"]):
            sim.level = decision["to_level"]
            sim.level_log.append((sim.clock, sim.level))
            self.on_complete({})
            return None
        return {"kind": "deployment", "target_instances": target["instances"], "virtual_level": decision["to_level"],
                "reason": decision["reason"] + "|indep_plan", "plan_length": L}

    def on_complete(self, record):
        self.R = [0.0] * len(self.R)
        self.low_start = None

    def state(self):
        return self.last


class Cornserve(Controller):
    name = "cornserve"
    DEFAULTS = dict(N=16, Tmax=600.0, min_samples=4, alpha=0.05)

    def __init__(self, menu, **params):
        super().__init__(**{**self.DEFAULTS, **params})
        self.menu = menu
        self.est = Estimator(self.params["N"], self.params["Tmax"])
        self.last = {}

    def observe_pe(self, time, length):
        self.est.add(time, length)

    def tick(self, now):
        from .model import capacity, signature
        sim, p = self.sim, self.params
        self.est.trim(now)
        if sim.transition is not None or len(self.est.samples) < p["min_samples"]:
            return None
        L = self.est.mean()
        prof, inp = sim.case.profiles, sim.settings.input_tokens
        cur_inst = sim.deployment["instances"]
        opt = self.menu.plan(L)
        c_cur = capacity(prof, cur_inst, sim.deployment["cpu_te"], inp, L)
        c_opt = capacity(prof, opt["instances"], sim.deployment["cpu_te"], inp, L)
        self.last = {"L": L, "grid_L": self.menu.nearest(L), "cap_current": c_cur * 60, "cap_opt": c_opt * 60,
                     "current_sig": signature(cur_inst), "opt_sig": signature(opt["instances"])}
        if signature(opt["instances"]) == signature(cur_inst) or c_opt <= c_cur * (1 + p["alpha"]):
            return None
        current = dict(self.menu.plan(self.menu.grid[0]))
        current = {**current, "instances": cur_inst}
        target = self.menu.matched(current, L)
        return {"kind": "deployment", "target_instances": target["instances"], "reason": "replan", "grid_L": self.menu.nearest(L)}

    def state(self):
        return self.last


class DynamoLLM(Controller):
    name = "dynamollm"
    DEFAULTS = dict(period_s=300.0)

    def __init__(self, **params):
        super().__init__(**{**self.DEFAULTS, **params})
        self.samples = deque()
        self.goal = None
        self.epoch = 0
        self.last = {}

    def observe_pe(self, time, length):
        self.samples.append((time, length))

    def tick(self, now):
        sim, P = self.sim, self.params["period_s"]
        while self.samples and now - self.samples[0][0] > P:
            self.samples.popleft()
        epoch = int(ticks(now) // ticks(P))
        if epoch > self.epoch:
            self.epoch = epoch
            if self.samples:
                L = sum(x for _, x in self.samples) / len(self.samples)
                self.goal = sim.ladder.best(L)
                self.last = {"epoch": epoch, "L_prev_period": L, "samples": len(self.samples), "goal": self.goal}
            else:
                self.last = {"epoch": epoch, "samples": 0, "goal": self.goal}
        if self.goal is None or sim.transition is not None or self.goal == sim.level:
            return None
        step = 1 if self.goal > sim.level else -1
        return {"kind": "ladder", "to_level": sim.level + step, "reason": "periodic_reconfigure"}

    def state(self):
        return self.last


class Splitwise(Controller):
    name = "splitwise"
    DEFAULTS = dict(theta_s=30.0, idle_s=60.0)

    def tick(self, now):
        sim, p, lad = self.sim, self.params, self.sim.ladder
        if sim.transition is not None:
            return None
        wait = sim.oldest_wait_s("PE")
        self.last = {"oldest_pe_wait_s": wait, "level": sim.level}
        if wait > p["theta_s"] and sim.level < lad.K:
            for donor in sim.ready_candidates(lad.recipe):
                since = sim.idle_since(donor)
                if since is not None:
                    return {"kind": "ladder", "to_level": sim.level + 1, "sources": [donor.uid], "reason": "pe_queue_over_threshold"}
        for original, uids in reversed(sim.converted):
            phys = [sim.physicals[u] for u in uids]
            if all(ph.state == "ready" for ph in phys):
                since = [sim.idle_since(ph) for ph in phys]
                if all(s is not None and now - s >= p["idle_s"] for s in since):
                    return {"kind": "ladder", "to_level": sim.level - 1, "sources": list(uids), "reason": "borrowed_pe_idle"}
        return None

    def state(self):
        return getattr(self, "last", {})


class Oracle(Controller):
    name = "oracle"

    def __init__(self, minute_best: list[int], **params):
        super().__init__(**params)
        self.minute_best = minute_best

    def tick(self, now):
        sim = self.sim
        if sim.transition is not None:
            return None
        m = min(int(now // 60), len(self.minute_best) - 1)
        goal = self.minute_best[m]
        if goal != sim.level:
            return {"kind": "ladder", "to_level": goal, "reason": "oracle_minute_best"}
        return None


class OracleQueue(Controller):
    """Reference line (plan v4, 1.3 item 3): at the start of every minute pick the best ladder level for the mean PE
    length of the requests that have not finished PE yet (waiting or running, parked included) plus the requests that
    will arrive during this minute. Zero startup (set by the policy), EC routing, migration on."""
    name = "oracle"

    def __init__(self, **params):
        super().__init__(**params)
        self.minute = -1
        self.goal = 0
        self.last = {}

    def bind(self, sim):
        super().bind(sim)
        arr = sorted((r.arrival_s, r.output_tokens) for r in sim.requests.values())
        self._arr_t = [a for a, _ in arr]
        self._arr_L = [L for _, L in arr]

    def tick(self, now):
        import bisect
        sim = self.sim
        m = int(now // 60)
        if m != self.minute:
            self.minute = m
            pending = [r.output_tokens for rid in sim.arrived for r in (sim.requests[rid],)
                       if r.finished_s is None and r.stage == "PE"]
            lo = bisect.bisect_left(self._arr_t, 60.0 * m)
            hi = bisect.bisect_left(self._arr_t, 60.0 * (m + 1))
            upcoming = self._arr_L[lo:hi]
            Ls = pending + upcoming
            if Ls:
                self.goal = sim.ladder.best(sum(Ls) / len(Ls))
            self.last = {"minute": m, "pending_pe": len(pending), "upcoming": len(upcoming),
                         "mean_L": (sum(Ls) / len(Ls)) if Ls else None, "goal": self.goal}
        if sim.transition is not None or self.goal == sim.level:
            return None
        return {"kind": "ladder", "to_level": self.goal, "reason": "oracle_queue_minute_best"}

    def state(self):
        return self.last


def make(name, **kw):
    return {"static": Static, "pave_v0": PaveV0, "pave": Pave, "cornserve": Cornserve, "dynamollm": DynamoLLM,
            "splitwise": Splitwise, "oracle": Oracle}[name](**kw)
