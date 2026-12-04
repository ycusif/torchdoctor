"""Shared building blocks: findings, the step clock, and the Monitor base class.

Every detector in TorchDoctor is a Monitor. A monitor does two separate jobs:

1. COLLECT: hooks or optimizer callbacks record small summary numbers.
2. DIAGNOSE: findings() reads those numbers and applies rules.

Keeping the two jobs apart means collection stays cheap and the rules can be
changed or tested without running a model.
"""
import dataclasses
from dataclasses import dataclass, field
from enum import IntEnum

import torch


class Severity(IntEnum):
    INFO = 1
    WARNING = 2
    CRITICAL = 3


@dataclass
class Finding:
    """One diagnosed problem, with the evidence behind it."""

    code: str                       # short machine name, e.g. "dead_layer"
    severity: Severity
    step: int                       # first step where it was seen
    message: str
    layer: str = ""                 # layer / parameter name, "" if global
    evidence: dict = field(default_factory=dict)
    suggestions: list = field(default_factory=list)
    occurrences: int = 1
    last_step: int = -1             # last step where it was seen

    def __post_init__(self):
        if self.last_step < 0:
            self.last_step = self.step


def merge_findings(findings):
    """Merge repeats of the same problem (same code and layer) into one finding.

    A dead layer is "seen" at every sampled step. The user wants one line
    saying when it started and how often it was seen, not 5000 lines.
    """
    groups = {}
    for f in findings:
        key = (f.code, f.layer)
        g = groups.get(key)
        if g is None:
            groups[key] = dataclasses.replace(f)
            continue
        g.occurrences += f.occurrences
        g.step = min(g.step, f.step)
        g.last_step = max(g.last_step, f.last_step)
        if f.severity >= g.severity:        # keep the worst / latest evidence
            g.severity = f.severity
            g.message = f.message
            g.evidence = f.evidence
    return sorted(groups.values(), key=lambda f: (f.step, -int(f.severity)))


class Clock:
    """Counts optimizer steps. Shared by all monitors inside one Doctor."""

    def __init__(self):
        self.step = 0


def to_cpu_list(tensors):
    """Move many 0-dim tensors to Python floats with as few GPU syncs as possible.

    Calling .item() on each tensor forces the GPU to finish its work once per
    tensor. Stacking first means one sync for the whole list.
    """
    if not tensors:
        return []
    if len({t.device for t in tensors}) == 1:
        return torch.stack(tensors).cpu().tolist()
    return [t.cpu().item() for t in tensors]


class Monitor:
    """Base class for all detectors."""

    def __init__(self, optimizer=None, clock=None, every=1):
        if every < 1:
            raise ValueError("every must be >= 1")
        self.optimizer = optimizer
        self.clock = clock if clock is not None else Clock()
        self.every = every
        self.handles = []

    # ---- sampling -------------------------------------------------------
    def _sampled(self):
        """True on the steps where this monitor should record."""
        return self.clock.step % self.every == 0

    # ---- lifecycle ------------------------------------------------------
    def attach(self):
        raise NotImplementedError

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def _hook_optimizer(self):
        """When the monitor owns an optimizer, follow its steps automatically.

        Inside a Doctor this is not used: the Doctor registers one pair of
        optimizer hooks and calls every monitor itself.
        """
        if self.optimizer is None:
            return
        self.handles.append(
            self.optimizer.register_step_pre_hook(
                lambda opt, args, kwargs: self.before_optimizer_step()
            )
        )

        def post(opt, args, kwargs):
            self.after_optimizer_step()
            self.step()

        self.handles.append(self.optimizer.register_step_post_hook(post))

    # ---- step callbacks (override as needed) ----------------------------
    def before_optimizer_step(self):
        """Gradients exist, weights not yet updated."""

    def after_optimizer_step(self):
        """Weights have just been updated."""

    def end_step(self):
        """Called once per training step, after the update."""

    def step(self):
        """Finish the current step and move the clock forward."""
        self.end_step()
        self.clock.step += 1

    # ---- diagnosis ------------------------------------------------------
    def findings(self):
        return []

    # ---- context manager ------------------------------------------------
    def __enter__(self):
        self.attach()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.remove()
