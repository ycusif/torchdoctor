
import copy
from dataclasses import dataclass, field
from enum import IntEnum

import torch


class Severity(IntEnum):
    INFO = 1
    WARNING = 2
    CRITICAL = 3


@dataclass
class Finding:
    code: str
    severity: Severity
    step: int
    message: str
    layer: str = ""
    evidence: dict = field(default_factory=dict)
    suggestions: list = field(default_factory=list)
    occurrences: int = 1
    last_step: int = -1

    def __post_init__(self):
        if self.last_step < 0:
            self.last_step = self.step


def merge_findings(findings):
    groups = {}

    for finding in findings:
        key = (finding.code, finding.layer)
        group = groups.get(key)

        if group is None:
            groups[key] = copy.deepcopy(finding)
            continue

        group.occurrences += finding.occurrences
        group.step = min(group.step, finding.step)
        group.last_step = max(group.last_step, finding.last_step)

        if finding.severity >= group.severity:
            group.severity = finding.severity
            group.message = finding.message
            group.evidence = copy.deepcopy(finding.evidence)
            group.suggestions = copy.deepcopy(finding.suggestions)

    return sorted(
        groups.values(),
        key=lambda finding: (finding.step, -int(finding.severity)),
    )


class Clock:
    def __init__(self):
        self.step = 0


def to_cpu_list(tensors):
    """Transfer scalars once per device/dtype, preserving order and precision."""
    groups = {}
    for index, tensor in enumerate(tensors):
        groups.setdefault((tensor.device, tensor.dtype), []).append((index, tensor))

    values = [None] * len(tensors)
    for group in groups.values():
        converted = torch.stack([tensor for _, tensor in group]).cpu().tolist()
        for (index, _), value in zip(group, converted):
            values[index] = value
    return values


class Monitor:
    def __init__(self, optimizer=None, clock=None, every=1):
        if every < 1:
            raise ValueError("every must be >= 1")

        self.optimizer = optimizer
        self.clock = clock if clock is not None else Clock()
        self.every = every
        self.handles = []

    def _sampled(self):
        return self.clock.step % self.every == 0

    def attach(self):
        raise NotImplementedError

    def remove(self):
        handles = self.handles
        self.handles = []

        errors = []

        for handle in handles:
            try:
                handle.remove()
            except Exception as exc:
                errors.append(exc)

        if errors:
            raise errors[0]

    def _hook_optimizer(self):
        if self.optimizer is None:
            return

        handles = []

        try:
            handles.append(
                self.optimizer.register_step_pre_hook(
                    lambda opt, args, kwargs: self.before_optimizer_step()
                )
            )

            def post(opt, args, kwargs):
                self.after_optimizer_step()
                self.step()

            handles.append(
                self.optimizer.register_step_post_hook(post)
            )

        except Exception:
            for handle in handles:
                handle.remove()
            raise

        self.handles.extend(handles)

    def before_optimizer_step(self):
        pass

    def after_optimizer_step(self):
        pass

    def end_step(self):
        pass

    def step(self):
        self.end_step()
        self.clock.step += 1

    def findings(self):
        return []

    def __enter__(self):
        self.attach()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.remove()
