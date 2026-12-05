
import pytest
import torch
import torch.nn as nn

from torchdoctor.core import (
    Clock,
    Finding,
    Monitor,
    Severity,
    merge_findings,
    to_cpu_list,
)


class DummyMonitor(Monitor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.before_calls = 0
        self.after_calls = 0
        self.end_calls = 0

    def attach(self):
        return self

    def before_optimizer_step(self):
        self.before_calls += 1

    def after_optimizer_step(self):
        self.after_calls += 1

    def end_step(self):
        self.end_calls += 1


def make_finding(
    code="test",
    severity=Severity.WARNING,
    step=1,
    layer="",
    occurrences=1,
    last_step=-1,
    message="Test finding",
    evidence=None,
):
    return Finding(
        code=code,
        severity=severity,
        step=step,
        layer=layer,
        occurrences=occurrences,
        last_step=last_step,
        message=message,
        evidence=evidence or {},
    )


def test_severity_values_are_ordered():
    assert Severity.INFO < Severity.WARNING
    assert Severity.WARNING < Severity.CRITICAL


def test_finding_defaults_last_step_to_step():
    finding = make_finding(step=7)

    assert finding.last_step == 7


def test_finding_preserves_explicit_last_step():
    finding = make_finding(step=3, last_step=9)

    assert finding.step == 3
    assert finding.last_step == 9


def test_finding_has_independent_default_collections():
    first = make_finding()
    second = make_finding()

    first.evidence["value"] = 10
    first.suggestions.append("Fix it")

    assert second.evidence == {}
    assert second.suggestions == []


def test_merge_empty_findings():
    assert merge_findings([]) == []


def test_merge_single_finding():
    finding = make_finding(step=4)

    merged = merge_findings([finding])

    assert len(merged) == 1
    assert merged[0].code == finding.code
    assert merged[0].step == 4


def test_merge_same_code_and_layer():
    findings = [
        make_finding(step=2, occurrences=1),
        make_finding(step=5, occurrences=1),
        make_finding(step=8, occurrences=1),
    ]

    merged = merge_findings(findings)

    assert len(merged) == 1
    assert merged[0].occurrences == 3
    assert merged[0].step == 2
    assert merged[0].last_step == 8


def test_merge_keeps_worst_severity_and_its_evidence():
    findings = [
        make_finding(
            severity=Severity.WARNING,
            message="Warning",
            evidence={"source": "first"},
        ),
        make_finding(
            severity=Severity.CRITICAL,
            message="Critical",
            evidence={"source": "second"},
        ),
    ]

    merged = merge_findings(findings)

    assert merged[0].severity == Severity.CRITICAL
    assert merged[0].message == "Critical"
    assert merged[0].evidence == {"source": "second"}


def test_merge_keeps_latest_evidence_when_severity_is_equal():
    findings = [
        make_finding(
            step=1,
            message="Earlier",
            evidence={"version": 1},
        ),
        make_finding(
            step=4,
            message="Later",
            evidence={"version": 2},
        ),
    ]

    merged = merge_findings(findings)

    assert merged[0].message == "Later"
    assert merged[0].evidence == {"version": 2}


def test_merge_does_not_combine_different_layers():
    findings = [
        make_finding(layer="layer1"),
        make_finding(layer="layer2"),
    ]

    merged = merge_findings(findings)

    assert len(merged) == 2


def test_merge_does_not_combine_different_codes():
    findings = [
        make_finding(code="dead_layer"),
        make_finding(code="exploding_gradient"),
    ]

    merged = merge_findings(findings)

    assert len(merged) == 2


def test_merge_sorts_by_step_then_severity():
    findings = [
        make_finding(code="later", step=5),
        make_finding(code="warning", step=2, severity=Severity.WARNING),
        make_finding(code="critical", step=2, severity=Severity.CRITICAL),
        make_finding(code="info", step=2, severity=Severity.INFO),
    ]

    merged = merge_findings(findings)

    assert [f.code for f in merged] == [
        "critical",
        "warning",
        "info",
        "later",
    ]


def test_merge_does_not_mutate_original_findings():
    original = make_finding(occurrences=2, step=3)

    merged = merge_findings([
        original,
        make_finding(occurrences=4, step=5),
    ])

    assert merged[0].occurrences == 6
    assert original.occurrences == 2
    assert original.step == 3


def test_clock_starts_at_zero():
    clock = Clock()

    assert clock.step == 0


def test_monitor_uses_provided_clock():
    clock = Clock()
    monitor = DummyMonitor(clock=clock)

    assert monitor.clock is clock

    monitor.step()

    assert clock.step == 1
    assert monitor.end_calls == 1


def test_monitor_creates_clock_when_none_is_provided():
    first = DummyMonitor()
    second = DummyMonitor()

    assert isinstance(first.clock, Clock)
    assert first.clock is not second.clock


@pytest.mark.parametrize("every", [0, -1, -5])
def test_monitor_rejects_invalid_sampling_interval(every):
    with pytest.raises(ValueError, match="every must be >= 1"):
        DummyMonitor(every=every)


def test_monitor_accepts_sampling_interval_of_one():
    monitor = DummyMonitor(every=1)

    assert monitor.every == 1
    assert monitor._sampled() is True


def test_sampling_interval_one_samples_every_step():
    monitor = DummyMonitor(every=1)

    for _ in range(5):
        assert monitor._sampled()
        monitor.clock.step += 1


def test_sampling_interval_skips_expected_steps():
    monitor = DummyMonitor(every=3)

    sampled = []

    for step in range(7):
        monitor.clock.step = step
        sampled.append(monitor._sampled())

    assert sampled == [True, False, False, True, False, False, True]


def test_monitor_step_calls_end_step_before_incrementing_clock():
    monitor = DummyMonitor()
    observed_steps = []

    def record_step():
        observed_steps.append(monitor.clock.step)

    monitor.end_step = record_step
    monitor.step()

    assert observed_steps == [0]
    assert monitor.clock.step == 1


def test_remove_clears_handles():
    monitor = DummyMonitor()
    model = nn.Linear(2, 2)

    monitor.handles.append(
        model.register_forward_hook(lambda module, inputs, output: None)
    )

    assert len(monitor.handles) == 1

    monitor.remove()

    assert monitor.handles == []
    assert len(model._forward_hooks) == 0


def test_context_manager_attaches_and_removes():
    monitor = DummyMonitor()

    with monitor as entered:
        assert entered is monitor

    assert monitor.handles == []


def test_context_manager_removes_after_exception():
    monitor = DummyMonitor()

    with pytest.raises(RuntimeError):
        with monitor:
            raise RuntimeError("Expected test exception")

    assert monitor.handles == []


def test_optimizer_hooks_track_steps():
    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    monitor = DummyMonitor(optimizer=optimizer)
    monitor._hook_optimizer()

    optimizer.zero_grad()
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()

    assert monitor.before_calls == 1
    assert monitor.after_calls == 1
    assert monitor.end_calls == 1
    assert monitor.clock.step == 1

    monitor.remove()


def test_optimizer_hooks_can_be_removed():
    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    monitor = DummyMonitor(optimizer=optimizer)
    monitor._hook_optimizer()
    monitor.remove()

    optimizer.zero_grad()
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()

    assert monitor.before_calls == 0
    assert monitor.after_calls == 0
    assert monitor.clock.step == 0


def test_hook_optimizer_without_optimizer_is_safe():
    monitor = DummyMonitor()

    monitor._hook_optimizer()

    assert monitor.handles == []


def test_to_cpu_list_empty_input():
    assert to_cpu_list([]) == []


def test_to_cpu_list_converts_scalar_tensors():
    tensors = [
        torch.tensor(1.5),
        torch.tensor(2.5),
        torch.tensor(3.5),
    ]

    result = to_cpu_list(tensors)

    assert result == [1.5, 2.5, 3.5]


def test_to_cpu_list_preserves_negative_and_zero_values():
    tensors = [
        torch.tensor(-2.0),
        torch.tensor(0.0),
        torch.tensor(4.0),
    ]

    assert to_cpu_list(tensors) == [-2.0, 0.0, 4.0]


def test_to_cpu_list_accepts_different_tensor_dtypes():
    tensors = [
        torch.tensor(1, dtype=torch.int64),
        torch.tensor(2.5, dtype=torch.float32),
    ]

    assert to_cpu_list(tensors) == [1, 2.5]

def test_remove_attempts_every_handle_when_one_fails():
    class FakeHandle:
        def __init__(self, should_fail=False):
            self.should_fail = should_fail
            self.removed = False

        def remove(self):
            self.removed = True
            if self.should_fail:
                raise RuntimeError("Removal failed")

    monitor = DummyMonitor()

    first = FakeHandle(should_fail=True)
    second = FakeHandle()
    third = FakeHandle()

    monitor.handles.extend([first, second, third])

    with pytest.raises(RuntimeError, match="Removal failed"):
        monitor.remove()

    assert first.removed
    assert second.removed
    assert third.removed
    assert monitor.handles == []


def test_merged_finding_evidence_is_independent():
    original = make_finding(
        evidence={"details": {"count": 3}}
    )

    merged = merge_findings([original])

    original.evidence["details"]["count"] = 99

    assert merged[0].evidence["details"]["count"] == 3


def test_merged_finding_suggestions_are_independent():
    original = make_finding()
    original.suggestions = ["Original suggestion"]

    merged = merge_findings([original])

    original.suggestions.append("New suggestion")

    assert merged[0].suggestions == ["Original suggestion"]
