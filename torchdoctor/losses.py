"""Detectors 3 and 4: loss spikes, stalled loss and overfitting onset.

The user reports losses with doctor.record_loss(train=..., val=...).
Pass the loss TENSOR (not loss.item()): we only convert it on sampled steps,
so a GPU sync happens every N steps instead of every step.
"""
import math
from collections import deque
from itertools import islice
from statistics import mean, median

import torch

from .core import Finding, Monitor, Severity


def _to_float(value):
    if isinstance(value, torch.Tensor):
        return float(value.detach().item())
    return float(value)


class LossMonitor(Monitor):
    def __init__(self, clock=None, every=1, max_history=5000, spike_factor=3.0,
                 spike_window=20, min_history=10, overfit_patience=3,
                 overfit_margin=0.02, stall_window=100, stall_tolerance=0.01):
        super().__init__(None, clock, every)
        self.train = deque(maxlen=max_history)     # (step, loss)
        self.val = []                              # (step, loss), usually few
        self._val_train_means = []                 # one snapshot per validation
        self.spike_factor = spike_factor
        self.spike_window = spike_window
        self.min_history = min_history
        self.overfit_patience = overfit_patience
        self.overfit_margin = overfit_margin
        self.stall_window = stall_window
        self.stall_tolerance = stall_tolerance

    def attach(self):
        pass                      # nothing to hook: the user feeds us loss values

    def record(self, train=None, val=None):
        self._record_at(self.clock.step, train, val)

    def _record_at(self, train_step, train, val):
        if train is not None and train_step % self.every == 0:
            self.train.append((train_step, _to_float(train)))
        if val is not None:
            step = self.clock.step
            self.val.append((step, _to_float(val)))
            # Later training observations can share this step or evict older ones.
            self._val_train_means.append(self._train_around(step))

    # ---- helpers --------------------------------------------------------
    def _train_around(self, step, k=5):
        """Mean of the last k train losses at or before `step`."""
        eligible = (v for s, v in reversed(self.train) if s <= step and math.isfinite(v))
        values = list(islice(eligible, k))
        return mean(values) if values else None

    # ---- diagnosis ------------------------------------------------------
    def findings(self):
        found = []
        train = list(self.train)

        for step, value in self.val:
            if not math.isfinite(value):
                found.append(Finding(
                    "nonfinite_validation_loss", Severity.CRITICAL, step,
                    f"Validation loss is {value}.", "", {"loss": value},
                    ["Check validation targets, model outputs and loss computation."]))

        for i, (step, value) in enumerate(train):
            if not math.isfinite(value):
                found.append(Finding(
                    "nonfinite_loss", Severity.CRITICAL, step,
                    f"Training loss is {value}.", "", {"loss": value},
                    ["See the numerics and gradient findings for the likely source."]))
                continue
            window = [v for _, v in train[max(0, i - self.spike_window):i] if math.isfinite(v)]
            if len(window) >= self.min_history:
                base = median(window)
                if base > 0 and value > self.spike_factor * base:
                    found.append(Finding(
                        "loss_spike", Severity.WARNING, step,
                        f"Training loss spiked to {value:.4g}, {value / base:.1f}x its "
                        f"recent median ({base:.4g}).", "",
                        {"loss": value, "recent_median": base},
                        ["Possible learning-rate instability or a bad batch.",
                         "Compare with gradient spikes at the same step."]))

        if len(train) >= self.stall_window:
            values = [v for _, v in train[-self.stall_window:] if math.isfinite(v)]
            half = len(values) // 2
            if half >= 5:
                old, new = mean(values[:half]), mean(values[half:])
                if old > 0 and (old - new) / old < self.stall_tolerance:
                    found.append(Finding(
                        "loss_stalled", Severity.INFO, train[-1][0],
                        f"Training loss barely improved over the last {self.stall_window} "
                        f"recorded steps ({old:.4g} -> {new:.4g}).", "",
                        {"old": old, "new": new},
                        ["Normal near convergence; otherwise check the learning rate."]))

        found.extend(self._overfitting())
        return found

    def _overfitting(self):
        p = self.overfit_patience
        vals = [(s, v, avg) for (s, v), avg in zip(self.val, self._val_train_means)
                if math.isfinite(v)]
        if len(vals) < p + 1:
            return []
        best_i = min(range(len(vals)), key=lambda i: vals[i][1])
        best_step, best_val, train_then = vals[best_i]
        recent = vals[-p:]
        if best_i > len(vals) - p - 1:
            return []             # the best evaluation is too recent to call it
        if not all(v > best_val * (1 + self.overfit_margin) for _, v, _ in recent):
            return []
        train_now = vals[-1][2]
        if train_then is None or train_now is None or train_now >= train_then:
            return []             # train loss is not still improving, so not classic overfitting
        return [Finding(
            "overfitting", Severity.WARNING, best_step,
            f"Validation loss has been above its best value ({best_val:.4g} at step "
            f"{best_step}) for {p} evaluations while training loss kept falling "
            f"({train_then:.4g} -> {train_now:.4g}). Overfitting likely began near step "
            f"{best_step}.", "",
            {"best_val": best_val, "best_step": best_step, "latest_val": vals[-1][1],
             "train_at_best": train_then, "train_now": train_now},
            ["Add dropout, weight decay or data augmentation.",
             "Use early stopping around the best validation step.",
             "Get more data or use a smaller model."],
            last_step=vals[-1][0])]
