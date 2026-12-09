
"""Detector 6: find the first layer that produced NaN or Inf."""

import torch

from .core import Finding, Monitor, Severity, to_cpu_list


def _tensors(obj):
    """Recursively yield tensors from nested containers."""
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from _tensors(item)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from _tensors(item)


def _detach_tree(obj):
    """Detach nested tensors without copying their underlying storage."""
    if isinstance(obj, torch.Tensor):
        return obj.detach()
    if isinstance(obj, tuple):
        return tuple(_detach_tree(item) for item in obj)
    if isinstance(obj, list):
        return [_detach_tree(item) for item in obj]
    if isinstance(obj, dict):
        return {key: _detach_tree(value) for key, value in obj.items()}
    return obj


def _all_finite(obj):
    """Return a Python boolean, or None if no floating-point tensors exist."""
    flags = [
        torch.isfinite(t).all()
        for t in _tensors(obj)
        if t.is_floating_point()
    ]

    if not flags:
        return None

    devices = {flag.device for flag in flags}

    if len(devices) == 1:
        return bool(torch.stack(flags).all().cpu())

    return all(bool(flag.cpu()) for flag in flags)


def _cheap_finite(obj):
    """Check every floating-point element and return a scalar boolean tensor."""
    flags = []

    for tensor in _tensors(obj):
        if tensor.is_floating_point() and tensor.numel() > 0:
            flags.append(torch.isfinite(tensor).all())

    if not flags:
        return None

    if len({flag.device for flag in flags}) == 1:
        return torch.stack(flags).all()

    return torch.tensor(all(to_cpu_list(flags)), dtype=torch.bool)


class NumericsMonitor(Monitor):
    def __init__(self, model, optimizer=None, clock=None, every=1):
        super().__init__(optimizer, clock, every)

        self.model = model
        self.first_event = None
        self.bad_steps = 0
        self.last_bad_step = None
        self._pending = []

    def attach(self):
        if self.handles:
            return

        for name, module in self.model.named_modules():
            if not any(module.children()):
                self.handles.append(
                    module.register_forward_hook(self._make_hook(name or "<root>"))
                )

        self._hook_optimizer()

    def remove(self):
        # Do not keep activation storage alive after an interrupted iteration.
        self._pending.clear()
        super().remove()

    def _make_hook(self, name):
        def hook(module, inputs, output):
            if not module.training or not self._sampled():
                return

            with torch.no_grad():
                output_ok = _cheap_finite(output)

                if output_ok is None:
                    return

                self._pending.append(
                    (name, output_ok, _detach_tree(inputs))
                )

        return hook

    def end_step(self):
        """Resolve pending output checks in forward execution order."""
        if not self._pending:
            return

        pending = self._pending
        self._pending = []

        flags = [flag for _, flag, _ in pending]

        results = to_cpu_list(flags)

        first_bad = next(
            (index for index, good in enumerate(results) if not good),
            None,
        )

        if first_bad is None:
            return

        self.bad_steps += 1
        self.last_bad_step = self.clock.step

        if self.first_event is not None:
            return

        name, _, inputs = pending[first_bad]
        input_finite = _all_finite(inputs)

        self.first_event = {
            "step": self.clock.step,
            "module": name,
            "input_finite": input_finite,
        }

    def findings(self):
        # Preserve the original API: findings() resolves pending events.
        self.end_step()

        event = self.first_event

        if event is None:
            return []

        if event["input_finite"] is False:
            message = (
                f"The first layer with NaN/Inf output was '{event['module']}', "
                "but its input was already non-finite. The problem is in the "
                "data or in an operation outside the layers."
            )

            suggestions = [
                "Check the input data for NaN/Inf.",
                "Check operations outside nn.Modules (functional calls, loss terms).",
            ]
        else:
            message = (
                f"The first layer to produce NaN/Inf was '{event['module']}', "
                "and its input was finite."
            )

            suggestions = [
                "Look for overflow, log(0), division by zero or very large weights.",
                "Lower the learning rate or add gradient clipping.",
                "With mixed precision, check the loss scaling.",
            ]

        return [
            Finding(
                "first_nonfinite",
                Severity.CRITICAL,
                event["step"],
                message,
                event["module"],
                {
                    "input_finite": event["input_finite"],
                    "steps_affected": self.bad_steps,
                },
                suggestions,
                occurrences=self.bad_steps,
                last_step=self.last_bad_step,
            )
        ]
