"""Detector 2: vanishing and exploding gradients.

Gradients live in param.grad between loss.backward() and optimizer.step().
The optimizer's pre-step hook fires exactly in that window, so the user does
not have to change their training loop.

Notes on what the numbers mean:
- With gradient accumulation we see the accumulated gradient at step time.
- If the user clips gradients before optimizer.step(), we see them AFTER clipping.
- With torch.amp.GradScaler, scaler.step() unscales before calling the optimizer,
  so we see real gradient values. A step skipped for inf/NaN gradients never
  reaches the optimizer, so it is not observed.
"""
import math
from collections import deque
from statistics import median

import torch

from .core import Finding, Monitor, Severity, to_cpu_list


class GradientMonitor(Monitor):
    def __init__(self, model, optimizer=None, clock=None, every=1,
                 max_history=500, imbalance_warn=1e3, imbalance_crit=1e5,
                 vanish_rms=1e-7, explode_norm=1e4, spike_factor=10.0,
                 spike_window=20, min_spike_history=5):
        super().__init__(optimizer, clock, every)
        self.model = model
        self.max_history = max_history
        self.imbalance_warn = imbalance_warn
        self.imbalance_crit = imbalance_crit
        self.vanish_rms = vanish_rms
        self.explode_norm = explode_norm
        self.spike_factor = spike_factor
        self.spike_window = spike_window
        self.min_spike_history = min_spike_history
        self.history = deque(maxlen=max_history)
        self._is_weight = {}      # param name -> True if it is a matrix/kernel (ndim > 1)

    def attach(self):
        if self.handles:
            return
        self._hook_optimizer()

    def before_optimizer_step(self):
        if self._sampled():
            self.collect()

    def collect(self):
        """Record gradient statistics for every parameter that has a gradient."""
        names, numels, norms, absmaxs, finites = [], [], [], [], []
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                g = p.grad
                if g is None or g.is_sparse or g.numel() == 0:
                    continue                      # frozen or unused parameter
                g = g.detach().float()
                names.append(name)
                numels.append(g.numel())
                self._is_weight[name] = p.ndim > 1
                norms.append(torch.linalg.vector_norm(g))
                absmaxs.append(g.abs().max())
                finites.append(torch.isfinite(g).all().float())
        if not names:
            return
        norm_v, absmax_v, finite_v = (to_cpu_list(norms), to_cpu_list(absmaxs),
                                      to_cpu_list(finites))
        params = {}
        for name, n, norm, amax in zip(names, numels, norm_v, absmax_v):
            params[name] = {"norm": norm, "rms": norm / math.sqrt(n), "absmax": amax}
        global_norm = math.sqrt(sum(v["norm"] ** 2 for v in params.values()))
        self.history.append({
            "step": self.clock.step,
            "params": params,
            "global_norm": global_norm,
            "nonfinite": [n for n, f in zip(names, finite_v) if f != 1.0],
        })

    # ---- diagnosis ------------------------------------------------------
    def findings(self):
        found = []
        records = list(self.history)
        for i, r in enumerate(records):
            step = r["step"]

            if r["nonfinite"]:
                first = r["nonfinite"][0]
                found.append(Finding(
                    "nonfinite_gradient", Severity.CRITICAL, step,
                    f"{len(r['nonfinite'])} parameter(s) have NaN/Inf gradients, "
                    f"first: '{first}'.", first,
                    {"count": len(r["nonfinite"])},
                    ["Lower the learning rate or add gradient clipping.",
                     "Check the loss for log(0) or division by zero."]))
                continue          # the numbers below would be meaningless

            gn = r["global_norm"]
            if gn >= self.explode_norm:
                found.append(Finding(
                    "exploding_gradient", Severity.CRITICAL, step,
                    f"Global gradient norm is {gn:.3g}, above {self.explode_norm:.3g}.", "",
                    {"global_norm": gn},
                    ["Add gradient clipping (torch.nn.utils.clip_grad_norm_).",
                     "Lower the learning rate.",
                     "Check initialization and add normalization layers."]))

            previous = [p["global_norm"] for p in records[max(0, i - self.spike_window):i]
                        if math.isfinite(p["global_norm"])]
            if len(previous) >= self.min_spike_history:
                base = median(previous)
                if base > 0 and gn > self.spike_factor * base:
                    found.append(Finding(
                        "gradient_spike", Severity.WARNING, step,
                        f"Global gradient norm jumped to {gn:.3g}, "
                        f"{gn / base:.1f}x its recent median ({base:.3g}).", "",
                        {"global_norm": gn, "recent_median": base},
                        ["Check for bad batches or outliers in the data.",
                         "Consider gradient clipping or a lower learning rate."]))

            # Compare weight matrices using RMS (norm / sqrt(size)), so a big layer
            # does not look "larger" only because it has more elements.
            rms = {n: v["rms"] for n, v in r["params"].items() if self._is_weight.get(n)}
            zero = [n for n, v in rms.items() if v == 0.0]
            if zero:
                found.append(Finding(
                    "zero_gradient", Severity.WARNING, step,
                    f"{len(zero)} weight tensor(s) received exactly zero gradient, "
                    f"first: '{zero[0]}'.", "",
                    {"layers": zero[:8]},
                    ["Check for dead activations upstream or a detached graph."]))
            vanishing = {n: v for n, v in rms.items() if 0.0 < v < self.vanish_rms}
            if vanishing:
                worst = min(vanishing, key=vanishing.get)
                found.append(Finding(
                    "vanishing_gradient", Severity.WARNING, step,
                    f"{len(vanishing)} weight tensor(s) have gradient RMS below "
                    f"{self.vanish_rms:.0e}; the smallest is '{worst}' "
                    f"({vanishing[worst]:.2e}).", "",
                    {"layers": sorted(vanishing, key=vanishing.get)[:8],
                     "smallest_rms": vanishing[worst]},
                    ["Use ReLU-family activations and proper initialization.",
                     "Add residual connections or normalization layers."]))
            positive = {n: v for n, v in rms.items() if v > 0 and math.isfinite(v)}
            if len(positive) >= 2:
                hi = max(positive, key=positive.get)
                lo = min(positive, key=positive.get)
                ratio = positive[hi] / positive[lo]
                if ratio >= self.imbalance_warn:
                    sev = Severity.CRITICAL if ratio >= self.imbalance_crit else Severity.WARNING
                    found.append(Finding(
                        "gradient_imbalance", sev, step,
                        f"Gradient RMS of '{hi}' is about {ratio:,.0f}x that of '{lo}'.", "",
                        {"largest": hi, "smallest": lo, "ratio": ratio},
                        ["Large gaps between layers often mean vanishing or exploding "
                         "gradients.", "Check initialization, normalization and depth."]))
        return found
