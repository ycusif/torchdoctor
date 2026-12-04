"""Detector 3: update-to-weight ratio (learning rate sanity check).

Loss alone cannot prove that a learning rate is "too high". What we can measure
is how far each optimizer step moves the weights relative to their size:

    ratio = ||new_weights - old_weights|| / ||old_weights||

A common rule of thumb is that healthy training sits around 1e-3. Ratios near
or above 1e-1 mean the weights are being rewritten every step.
We therefore report "possible instability" with evidence, not a verdict.
"""
from collections import deque
from statistics import median

import torch

from .core import Finding, Monitor, Severity, to_cpu_list


def _size(ratio):
    return f"{ratio:.3g}x their size" if ratio >= 1 else f"{ratio:.1%} of their size"


class UpdateMonitor(Monitor):
    def __init__(self, model, optimizer=None, clock=None, every=1,
                 max_history=500, high_ratio=1e-1, low_ratio=1e-6):
        super().__init__(optimizer, clock, every)
        self.model = model
        self.max_history = max_history
        self.high_ratio = high_ratio
        self.low_ratio = low_ratio
        self.history = deque(maxlen=max_history)
        self._snapshot = None

    def attach(self):
        if self.handles:
            return
        self._hook_optimizer()

    def before_optimizer_step(self):
        """Copy the weights, but only on sampled steps (the copy costs memory)."""
        self._snapshot = None
        if not self._sampled():
            return
        with torch.no_grad():
            self._snapshot = {
                name: p.detach().clone()
                for name, p in self.model.named_parameters()
                if p.grad is not None and p.is_floating_point() and p.ndim > 1
            }

    def after_optimizer_step(self):
        if not self._snapshot:
            self._snapshot = None
            return
        names, ratios = [], []
        with torch.no_grad():
            params = dict(self.model.named_parameters())
            for name, old in self._snapshot.items():
                delta = torch.linalg.vector_norm((params[name].detach() - old).float())
                size = torch.linalg.vector_norm(old.float())
                names.append(name)
                ratios.append(delta / (size + 1e-12))
        values = to_cpu_list(ratios)
        self.history.append({"step": self.clock.step, "ratios": dict(zip(names, values))})
        self._snapshot = None

    def findings(self):
        found = []
        for r in self.history:
            step = r["step"]
            finite = {n: v for n, v in r["ratios"].items() if v == v and v != float("inf")}
            if not finite:
                continue
            med = median(finite.values())
            if med >= self.high_ratio:
                found.append(Finding(
                    "large_updates", Severity.CRITICAL, step,
                    f"Updates are very large: the median step changes weights by "
                    f"{_size(med)} (healthy is often around 0.1% of their size).", "",
                    {"median_ratio": med},
                    ["Possible learning-rate instability: try a lower learning rate.",
                     "Add gradient clipping or a warm-up schedule."]))
            else:
                for name, v in finite.items():
                    if v >= self.high_ratio:
                        found.append(Finding(
                            "large_layer_update", Severity.WARNING, step,
                            f"A single step changed '{name}' by {_size(v)}.", name,
                            {"ratio": v},
                            ["This layer may be unstable; check its gradient and initialization."]))
            if med < self.low_ratio:
                found.append(Finding(
                    "tiny_updates", Severity.INFO, step,
                    f"Updates are tiny (median ratio {med:.1e}); the model may be barely "
                    f"learning.", "", {"median_ratio": med},
                    ["Learning rate may be too low, or the scheduler decayed it to ~0.",
                     "Ignore if this is the end of a decay schedule."]))
        return found
