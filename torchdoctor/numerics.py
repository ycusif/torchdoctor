"""Detector 6: find the FIRST layer that produced NaN or Inf.

Plain PyTorch just says "loss is nan". Here we hook every leaf layer, record
whether its output is finite, and in call order find the first layer that is
not. Because forward hooks fire in execution order, that layer is where the
problem started rather than where it spread to.
"""
import torch

from .core import Finding, Monitor, Severity


def _tensors(obj):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from _tensors(item)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from _tensors(item)


def _all_finite(obj):
    """Exact check: 0-dim bool tensor (True if everything is finite), or None.

    Reads every element, so it is only used once, after a failure was found.
    """
    flags = [torch.isfinite(t).all() for t in _tensors(obj) if t.is_floating_point()]
    if not flags:
        return None
    return torch.stack([f.to(flags[0].device) for f in flags]).all()


def _cheap_finite(obj):
    """Fast check used on every step: is the SUM of each tensor finite?

    A NaN or Inf anywhere makes the sum NaN or Inf, and a sum is one cheap pass
    over the data (isfinite would allocate a mask first). We accumulate in
    float32, so a sum only overflows for values near 1e30, which is already a
    numerical failure. Returns a 0-dim bool tensor, or None if there is nothing
    to check.
    """
    sums = []
    for t in _tensors(obj):
        if t.is_floating_point() and t.numel() > 0:
            dtype = torch.float64 if t.dtype == torch.float64 else torch.float32
            sums.append(t.sum(dtype=dtype))
    if not sums:
        return None
    return torch.isfinite(torch.stack([x.to(sums[0].device).float() for x in sums])).all()


class NumericsMonitor(Monitor):
    def __init__(self, model, optimizer=None, clock=None, every=1):
        super().__init__(optimizer, clock, every)
        self.model = model
        self.first_event = None   # {"step", "module", "input_finite"} of the FIRST failure
        self.bad_steps = 0        # how many sampled steps had NaN/Inf somewhere
        self.last_bad_step = None
        self._pending = []      # (module name, output flag, inputs) in call order

    def attach(self):
        if self.handles:
            return
        for name, module in self.model.named_modules():
            if name and not any(True for _ in module.children()):   # leaf layers only
                self.handles.append(module.register_forward_hook(self._make_hook(name)))
        self._hook_optimizer()

    def _make_hook(self, name):
        def hook(module, inputs, output):
            if not module.training or not self._sampled():
                return
            with torch.no_grad():
                out_ok = _cheap_finite(output)
                if out_ok is None:
                    return
                # Keep a reference to the inputs (no copy) so that, only if this
                # layer turns out to be the first failure, we can check them exactly.
                self._pending.append((name, out_ok, inputs))
        return hook

    def end_step(self):
        """Resolve all flags of this step with ONE sync, then keep the first bad one."""
        if not self._pending:
            return
        pending, self._pending = self._pending, []
        flags = [flag for _, flag, _ in pending]
        if len({f.device for f in flags}) == 1:
            ok = torch.stack(flags).cpu().tolist()
        else:
            ok = [bool(f.cpu()) for f in flags]
        bad = [i for i, good in enumerate(ok) if not good]
        if not bad:
            return
        self.bad_steps += 1
        self.last_bad_step = self.clock.step
        if self.first_event is not None:
            return    # once weights are corrupted, later failures are only consequences
        name, _, inputs = pending[bad[0]]
        in_flag = _all_finite(inputs)                 # exact, and only done once
        self.first_event = {
            "step": self.clock.step,
            "module": name,
            "input_finite": None if in_flag is None else bool(in_flag.cpu()),
        }

    def findings(self):
        self.end_step()           # resolve flags from a step that is still in progress
        e = self.first_event
        if e is None:
            return []
        found = []
        for _ in (e,):
            if e["input_finite"] is False:
                msg = (f"The first layer with NaN/Inf output was '{e['module']}', but its "
                       f"input was already non-finite. The problem is in the data or in an "
                       f"operation outside the layers.")
                tips = ["Check the input data for NaN/Inf.",
                        "Check operations outside nn.Modules (functional calls, loss terms)."]
            else:
                msg = (f"The first layer to produce NaN/Inf was '{e['module']}', "
                       f"and its input was finite.")
                tips = ["Look for overflow, log(0), division by zero or very large weights.",
                        "Lower the learning rate or add gradient clipping.",
                        "With mixed precision, check the loss scaling."]
            found.append(Finding("first_nonfinite", Severity.CRITICAL, e["step"],
                                 msg, e["module"], {"input_finite": e["input_finite"],
                                                    "steps_affected": self.bad_steps}, tips,
                                 occurrences=self.bad_steps, last_step=self.last_bad_step))
        return found
