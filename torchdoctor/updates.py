
"""Detector 3: update-to-weight ratio (learning rate sanity check).

Measures how far optimizer steps move weights relative to their size:

    ratio = ||new_weights - old_weights|| / ||old_weights||

Large ratios can indicate possible training instability. They are evidence,
not proof, of an excessive learning rate.
"""

import math
from collections import deque
from statistics import median

import torch

from .core import Finding, Monitor, Severity, to_cpu_list


def _size(ratio):
    return (
        f"{ratio:.3g}x their size"
        if ratio >= 1
        else f"{ratio:.1%} of their size"
    )


class UpdateMonitor(Monitor):
    def __init__(
        self,
        model,
        optimizer=None,
        clock=None,
        every=1,
        max_history=500,
        high_ratio=1e-1,
        low_ratio=1e-6,
    ):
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

    def remove(self):
        # An optimizer exception may prevent the post-step hook from running.
        self._snapshot = None
        super().remove()

    def before_optimizer_step(self):
        """Snapshot eligible parameters on sampled steps."""
        self._snapshot = None

        if not self._sampled():
            return

        with torch.no_grad():
            self._snapshot = {
                name: parameter.detach().clone()
                for name, parameter in self.model.named_parameters()
                if (
                    parameter.grad is not None
                    and parameter.is_floating_point()
                    and parameter.ndim > 1
                )
            }

    def after_optimizer_step(self):
        """Measure relative parameter changes after an optimizer step."""
        snapshot = self._snapshot
        self._snapshot = None
        if not snapshot:
            return

        names = []
        ratios = []

        with torch.no_grad():
            params = dict(self.model.named_parameters())

            for name, old in snapshot.items():
                current = params.get(name)

                # Parameters may have been removed or replaced.
                if (
                    current is None
                    or current.shape != old.shape
                    or current.device != old.device
                    or current.dtype != old.dtype
                ):
                    continue

                dtype = torch.float64 if old.dtype == torch.float64 else torch.float32
                current = current.detach().to(dtype=dtype)
                old = old.to(dtype=dtype)

                delta = torch.linalg.vector_norm(current - old)
                size = torch.linalg.vector_norm(old)

                names.append(name)
                ratios.append(delta / (size + 1e-12))

        if ratios:
            values = to_cpu_list(ratios)

            self.history.append({
                "step": self.clock.step,
                "ratios": dict(zip(names, values)),
            })

    def findings(self):
        found = []

        for record in self.history:
            step = record["step"]

            finite = {
                name: value
                for name, value in record["ratios"].items()
                if math.isfinite(value)
            }

            if not finite:
                continue

            med = median(finite.values())

            if med >= self.high_ratio:
                found.append(
                    Finding(
                        "large_updates",
                        Severity.CRITICAL,
                        step,
                        (
                            f"Updates are very large: the median step changes "
                            f"weights by {_size(med)} "
                            f"(healthy is often around 0.1% of their size)."
                        ),
                        "",
                        {"median_ratio": med},
                        [
                            "Possible learning-rate instability: try a lower learning rate.",
                            "Add gradient clipping or a warm-up schedule.",
                        ],
                    )
                )
            else:
                for name, value in finite.items():
                    if value >= self.high_ratio:
                        found.append(
                            Finding(
                                "large_layer_update",
                                Severity.WARNING,
                                step,
                                (
                                    f"A single step changed '{name}' "
                                    f"by {_size(value)}."
                                ),
                                name,
                                {"ratio": value},
                                [
                                    "This layer may be unstable; check its gradient and initialization."
                                ],
                            )
                        )

            if med < self.low_ratio:
                found.append(
                    Finding(
                        "tiny_updates",
                        Severity.INFO,
                        step,
                        (
                            f"Updates are tiny (median ratio {med:.1e}); "
                            f"the model may be barely learning."
                        ),
                        "",
                        {"median_ratio": med},
                        [
                            "Learning rate may be too low, or the scheduler decayed it to ~0.",
                            "Ignore if this is the end of a decay schedule.",
                        ],
                    )
                )

        return found
