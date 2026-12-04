
import torch
import torch.nn as nn

from torchdoctor import NumericsMonitor, Severity


def codes(monitor):
    return {finding.code for finding in monitor.findings()}


class InfLayer(nn.Module):
    def forward(self, x):
        return x * float("inf")


class NaNLayer(nn.Module):
    def forward(self, x):
        return x * float("nan")


class IdentityLayer(nn.Module):
    def forward(self, x):
        return x


def test_normal_forward_produces_no_findings():
    model = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 2),
    )
    monitor = NumericsMonitor(model)
    monitor.attach()

    model(torch.randn(3, 4))
    monitor.end_step()

    assert monitor.findings() == []

    monitor.remove()


def test_detects_first_layer_with_infinite_output():
    model = nn.Sequential(
        nn.Linear(4, 4),
        InfLayer(),
        nn.Linear(4, 2),
    )
    monitor = NumericsMonitor(model)
    monitor.attach()

    model(torch.ones(2, 4))
    findings = monitor.findings()

    finding = next(f for f in findings if f.code == "first_nonfinite")

    assert finding.severity == Severity.CRITICAL
    assert finding.layer == "1"
    assert finding.evidence["input_finite"] is True
    assert finding.evidence["steps_affected"] == 1

    monitor.remove()


def test_detects_nan_output():
    model = nn.Sequential(
        nn.Linear(4, 4),
        NaNLayer(),
    )
    monitor = NumericsMonitor(model)
    monitor.attach()

    model(torch.ones(2, 4))
    findings = monitor.findings()

    finding = next(f for f in findings if f.code == "first_nonfinite")

    assert finding.layer == "1"
    assert finding.evidence["input_finite"] is True

    monitor.remove()


def test_reports_first_bad_layer_not_later_layers():
    model = nn.Sequential(
        nn.Linear(4, 4),
        InfLayer(),
        NaNLayer(),
    )
    monitor = NumericsMonitor(model)
    monitor.attach()

    model(torch.ones(2, 4))
    findings = monitor.findings()

    finding = next(f for f in findings if f.code == "first_nonfinite")

    assert finding.layer == "1"

    monitor.remove()


def test_detects_nonfinite_input_to_first_layer():
    model = nn.Sequential(
        IdentityLayer(),
        nn.Linear(4, 2),
    )
    monitor = NumericsMonitor(model)
    monitor.attach()

    x = torch.tensor([
        [float("nan"), 1.0, 2.0, 3.0],
        [1.0, 2.0, 3.0, 4.0],
    ])

    model(x)
    findings = monitor.findings()

    finding = next(f for f in findings if f.code == "first_nonfinite")

    assert finding.layer == "0"
    assert finding.evidence["input_finite"] is False
    assert "data" in finding.message.lower()

    monitor.remove()


def test_records_bad_step_count():
    model = nn.Sequential(InfLayer())
    monitor = NumericsMonitor(model)
    monitor.attach()

    model(torch.ones(2, 4))
    monitor.findings()

    model(torch.ones(2, 4))
    findings = monitor.findings()

    finding = next(f for f in findings if f.code == "first_nonfinite")

    assert monitor.bad_steps == 2
    assert finding.evidence["steps_affected"] == 2
    assert finding.occurrences == 2
    assert finding.last_step == monitor.clock.step

    monitor.remove()


def test_first_event_is_preserved_after_later_failures():
    model = nn.Sequential(InfLayer())
    monitor = NumericsMonitor(model)
    monitor.attach()

    model(torch.ones(2, 4))
    monitor.end_step()

    first_event = monitor.first_event.copy()

    monitor.clock.step += 1
    model(torch.ones(2, 4))
    monitor.end_step()

    assert monitor.first_event == first_event
    assert monitor.bad_steps == 2

    monitor.remove()


def test_eval_mode_is_ignored():
    model = nn.Sequential(InfLayer())
    model.eval()

    monitor = NumericsMonitor(model)
    monitor.attach()

    model(torch.ones(2, 4))

    assert monitor.findings() == []
    assert monitor.bad_steps == 0

    monitor.remove()


def test_sampling_skips_unsampled_steps():
    model = nn.Sequential(InfLayer())
    monitor = NumericsMonitor(model, every=2)
    monitor.attach()

    model(torch.ones(2, 4))
    monitor.end_step()

    assert monitor.bad_steps == 1

    monitor.clock.step += 1
    model(torch.ones(2, 4))
    monitor.end_step()

    assert monitor.bad_steps == 1

    monitor.clock.step += 1
    model(torch.ones(2, 4))
    monitor.end_step()

    assert monitor.bad_steps == 2

    monitor.remove()


def test_nested_output_structures_are_checked():
    class NestedOutputLayer(nn.Module):
        def forward(self, x):
            return {
                "valid": x,
                "nested": (
                    x * float("inf"),
                    [x],
                ),
            }

    model = nn.Sequential(NestedOutputLayer())
    monitor = NumericsMonitor(model)
    monitor.attach()

    model(torch.ones(2, 4))
    findings = monitor.findings()

    finding = next(f for f in findings if f.code == "first_nonfinite")

    assert finding.layer == "0"
    assert finding.evidence["input_finite"] is True

    monitor.remove()


def test_integer_output_is_not_checked():
    class IntegerOutputLayer(nn.Module):
        def forward(self, x):
            return torch.ones(2, 4, dtype=torch.int64)

    model = nn.Sequential(IntegerOutputLayer())
    monitor = NumericsMonitor(model)
    monitor.attach()

    model(torch.ones(2, 4))

    assert monitor.findings() == []

    monitor.remove()


def test_findings_can_resolve_pending_events():
    model = nn.Sequential(InfLayer())
    monitor = NumericsMonitor(model)
    monitor.attach()

    model(torch.ones(2, 4))

    assert monitor.first_event is None

    findings = monitor.findings()

    assert monitor.first_event is not None
    assert len(findings) == 1
    assert findings[0].code == "first_nonfinite"

    monitor.remove()


def test_attach_is_idempotent():
    model = nn.Sequential(
        nn.Linear(4, 4),
        InfLayer(),
    )
    monitor = NumericsMonitor(model)

    monitor.attach()
    first_handle_count = len(monitor.handles)

    monitor.attach()

    assert len(monitor.handles) == first_handle_count

    monitor.remove()


def test_remove_detaches_forward_hooks():
    model = nn.Sequential(InfLayer())
    monitor = NumericsMonitor(model)

    monitor.attach()
    assert len(monitor.handles) > 0

    monitor.remove()

    assert len(monitor.handles) == 0

    model(torch.ones(2, 4))

    assert monitor.findings() == []
