
"""Detector 2: vanishing and exploding gradients.

Gradients live in param.grad between loss.backward() and optimizer.step().
The optimizer's pre-step hook observes them without changing the training loop.

With gradient accumulation, accumulated gradients are observed.
If gradients are clipped before optimizer.step(), the clipped values are observed.
AMP steps skipped because of non-finite gradients are not observed.
"""

import math
from collections import deque
from statistics import median

import torch

from .core import Finding, Monitor, Severity, to_cpu_list


class GradientMonitor(Monitor):
    def __init__(
        self,
        model,
        optimizer=None,
        clock=None,
        every=1,
        max_history=500,
        imbalance_warn=1e3,
        imbalance_crit=1e5,
        vanish_rms=1e-7,
        explode_norm=1e4,
        spike_factor=10.0,
        spike_window=20,
        min_spike_history=5,
    ):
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
        self._is_weight = {
            name: parameter.ndim > 1
            for name, parameter in model.named_parameters()
        }

    def attach(self):
        if self.handles:
            return

        self._hook_optimizer()

    def before_optimizer_step(self):
        if self._sampled():
            self.collect()

    def collect(self):
        """Collect gradient statistics with consolidated CPU transfer."""
        names = []
        numels = []
        norms = []
        absmaxs = []
        complex_finites = []
        complex_names = []

        with torch.no_grad():
            for name, parameter in self.model.named_parameters():
                gradient = parameter.grad

                if (
                    gradient is None
                    or gradient.is_sparse
                    or gradient.numel() == 0
                ):
                    continue

                # Keep float64 gradients in float64 to avoid overflow caused
                # solely by converting a finite gradient to float32.
                dtype = gradient.dtype
                if not gradient.is_complex() and dtype != torch.float64:
                    dtype = torch.float32
                gradient = gradient.detach().to(dtype=dtype)

                names.append(name)
                numels.append(gradient.numel())

                norms.append(torch.linalg.vector_norm(gradient))
                absmaxs.append(gradient.abs().max())
                if gradient.is_complex():
                    # Complex magnitudes can overflow even when both components
                    # are finite, so keep an explicit component check here.
                    complex_names.append(name)
                    complex_finites.append(torch.isfinite(gradient).all())

            if not names:
                return

            # Real absmax is non-finite iff an element is non-finite. Reuse it
            # instead of allocating a full-size isfinite mask for each gradient.
            values = to_cpu_list(norms + absmaxs)
            norm_values = values[:len(names)]
            absmax_values = values[len(names):]
            complex_finite = dict(zip(complex_names, to_cpu_list(complex_finites)))

        params = {}

        for name, count, norm, absmax in zip(
            names, numels, norm_values, absmax_values
        ):
            params[name] = {
                "norm": norm,
                "rms": norm / math.sqrt(count),
                "absmax": absmax,
            }

        # hypot avoids Python overflow when squaring large finite norms.
        global_norm = math.hypot(*(value["norm"] for value in params.values()))

        self.history.append({
            "step": self.clock.step,
            "params": params,
            "global_norm": global_norm,
            "nonfinite": [
                name
                for name, absmax in zip(names, absmax_values)
                if not complex_finite.get(name, math.isfinite(absmax))
            ],
        })

    def findings(self):
        found = []
        records = list(self.history)

        for index, record in enumerate(records):
            step = record["step"]

            if record["nonfinite"]:
                first = record["nonfinite"][0]

                found.append(
                    Finding(
                        "nonfinite_gradient",
                        Severity.CRITICAL,
                        step,
                        (
                            f"{len(record['nonfinite'])} parameter(s) have "
                            f"NaN/Inf gradients, first: '{first}'."
                        ),
                        first,
                        {"count": len(record["nonfinite"])},
                        [
                            "Lower the learning rate or add gradient clipping.",
                            "Check the loss for log(0) or division by zero.",
                        ],
                    )
                )
                continue

            global_norm = record["global_norm"]

            if global_norm >= self.explode_norm:
                found.append(
                    Finding(
                        "exploding_gradient",
                        Severity.CRITICAL,
                        step,
                        (
                            f"Global gradient norm is {global_norm:.3g}, "
                            f"above {self.explode_norm:.3g}."
                        ),
                        "",
                        {"global_norm": global_norm},
                        [
                            "Add gradient clipping (torch.nn.utils.clip_grad_norm_).",
                            "Lower the learning rate.",
                            "Check initialization and add normalization layers.",
                        ],
                    )
                )

            previous = [
                previous_record["global_norm"]
                for previous_record in records[
                    max(0, index - self.spike_window):index
                ]
                if math.isfinite(previous_record["global_norm"])
            ]

            if len(previous) >= self.min_spike_history:
                baseline = median(previous)

                if (
                    baseline > 0
                    and global_norm > self.spike_factor * baseline
                ):
                    found.append(
                        Finding(
                            "gradient_spike",
                            Severity.WARNING,
                            step,
                            (
                                f"Global gradient norm jumped to "
                                f"{global_norm:.3g}, "
                                f"{global_norm / baseline:.1f}x its recent "
                                f"median ({baseline:.3g})."
                            ),
                            "",
                            {
                                "global_norm": global_norm,
                                "recent_median": baseline,
                            },
                            [
                                "Check for bad batches or outliers in the data.",
                                "Consider gradient clipping or a lower learning rate.",
                            ],
                        )
                    )

            rms = {
                name: value["rms"]
                for name, value in record["params"].items()
                if self._is_weight.get(name, False)
            }

            zero = [
                name for name, value in rms.items()
                if value == 0.0
            ]

            if zero:
                found.append(
                    Finding(
                        "zero_gradient",
                        Severity.WARNING,
                        step,
                        (
                            f"{len(zero)} weight tensor(s) received exactly "
                            f"zero gradient, first: '{zero[0]}'."
                        ),
                        "",
                        {"layers": zero[:8]},
                        [
                            "Check for dead activations upstream or a detached graph."
                        ],
                    )
                )

            vanishing = {
                name: value
                for name, value in rms.items()
                if 0.0 < value < self.vanish_rms
            }

            if vanishing:
                worst = min(vanishing, key=vanishing.get)

                found.append(
                    Finding(
                        "vanishing_gradient",
                        Severity.WARNING,
                        step,
                        (
                            f"{len(vanishing)} weight tensor(s) have gradient "
                            f"RMS below {self.vanish_rms:.0e}; the smallest "
                            f"is '{worst}' ({vanishing[worst]:.2e})."
                        ),
                        "",
                        {
                            "layers": sorted(
                                vanishing,
                                key=vanishing.get,
                            )[:8],
                            "smallest_rms": vanishing[worst],
                        },
                        [
                            "Use ReLU-family activations and proper initialization.",
                            "Add residual connections or normalization layers.",
                        ],
                    )
                )

            positive = {
                name: value
                for name, value in rms.items()
                if value > 0 and math.isfinite(value)
            }

            if len(positive) >= 2:
                largest = max(positive, key=positive.get)
                smallest = min(positive, key=positive.get)

                ratio = positive[largest] / positive[smallest]

                if ratio >= self.imbalance_warn:
                    severity = (
                        Severity.CRITICAL
                        if ratio >= self.imbalance_crit
                        else Severity.WARNING
                    )

                    found.append(
                        Finding(
                            "gradient_imbalance",
                            severity,
                            step,
                            (
                                f"Gradient RMS of '{largest}' is about "
                                f"{ratio:,.0f}x that of '{smallest}'."
                            ),
                            "",
                            {
                                "largest": largest,
                                "smallest": smallest,
                                "ratio": ratio,
                            },
                            [
                                "Large gaps between layers often mean vanishing or exploding gradients.",
                                "Check initialization, normalization and depth.",
                            ],
                        )
                    )

        return found
