

"""Activation monitoring for common PyTorch activation layers."""

from collections import deque

import torch
import torch.nn as nn

from .core import Monitor


class ActivationMonitor(Monitor):
    def __init__(
        self,
        model,
        layer_types=(nn.ReLU, nn.LeakyReLU, nn.GELU, nn.SiLU),
        every=1,
        max_history=1000,
        zero_tol=1e-6,
        optimizer=None,
        clock=None,
    ):
        super().__init__(
            optimizer=optimizer,
            clock=clock,
            every=every,
        )

        if max_history < 1:
            raise ValueError("max_history must be >= 1.")

        if zero_tol < 0:
            raise ValueError("zero_tol must be >= 0.")

        self.model = model
        self.layer_types = layer_types
        self.max_history = max_history
        self.zero_tol = zero_tol

        self.history = {}
        self.observations = {}
        self._channel_inactive = {}

    @property
    def step_count(self):
        return self.clock.step

    def attach(self):
        if self.handles:
            return

        for name, module in self.model.named_modules():
            if isinstance(module, self.layer_types):
                self.handles.append(
                    module.register_forward_hook(
                        self._make_hook(name)
                    )
                )

        self._hook_optimizer()

    def inactive_channels(self, min_observations=3):
        """Return channels inactive in every recorded observation."""
        result = {}

        for name, mask in self._channel_inactive.items():
            if self.observations.get(name, 0) >= min_observations:
                result[name] = torch.where(mask)[0].tolist()

        return result

    def _make_hook(self, name):
        def hook(module, inputs, output):
            if not module.training:
                return

            if not isinstance(output, torch.Tensor):
                return

            if not self._sampled():
                return

            with torch.no_grad():
                out = output.detach()

                if out.numel() == 0:
                    return

                # Calculate statistics on-device and transfer together.
                flat = out.reshape(-1)

                finite = torch.isfinite(flat)
                inactive = flat.abs() <= self.zero_tol

                stats = torch.stack([
                    inactive.float().mean(),
                    flat.float().mean(),
                    finite.all().float(),
                ]).cpu().tolist()

                records = self.history.setdefault(
                    name,
                    deque(maxlen=self.max_history),
                )

                records.append({
                    "step": self.clock.step,
                    "zero_rate": stats[0],
                    "mean": stats[1],
                    "finite": bool(stats[2]),
                })

                self.observations[name] = (
                    self.observations.get(name, 0) + 1
                )

                if out.ndim >= 2:
                    per_channel = (
                        out.abs() <= self.zero_tol
                    ).transpose(0, 1).reshape(
                        out.shape[1], -1
                    )

                    current = per_channel.all(dim=1).cpu()
                    previous = self._channel_inactive.get(name)

                    if (
                        previous is None
                        or previous.shape != current.shape
                    ):
                        self._channel_inactive[name] = current
                    else:
                        self._channel_inactive[name] = (
                            previous & current
                        )

        return hook

