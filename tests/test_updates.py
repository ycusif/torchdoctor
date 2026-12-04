
import torch
import torch.nn as nn

from torchdoctor import Severity, UpdateMonitor


def make_model():
    return nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 2),
    )


def codes(monitor):
    return {finding.code for finding in monitor.findings()}


def make_optimizer_step(model, optimizer, scale=1.0):
    optimizer.zero_grad()

    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.grad = torch.ones_like(parameter) * scale

    optimizer.step()


def test_normal_updates_produce_no_findings():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
    monitor = UpdateMonitor(model, optimizer=optimizer)

    monitor.attach()
    try:
        make_optimizer_step(model, optimizer)
        assert monitor.history
        assert monitor.findings() == []
    finally:
        monitor.remove()


def test_large_median_updates_are_critical():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    monitor = UpdateMonitor(
        model,
        optimizer=optimizer,
        high_ratio=0.1,
    )

    monitor.attach()
    try:
        make_optimizer_step(model, optimizer, scale=10)

        findings = monitor.findings()
        finding = next(f for f in findings if f.code == "large_updates")

        assert finding.severity == Severity.CRITICAL
        assert finding.evidence["median_ratio"] >= 0.1
    finally:
        monitor.remove()


def test_single_large_layer_update_is_warning():
    model = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 4),
        nn.ReLU(),
        nn.Linear(4, 2),
    )

    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    monitor = UpdateMonitor(
        model,
        optimizer=optimizer,
        high_ratio=0.1,
    )

    parameters = list(model.parameters())

    monitor.attach()
    try:
        optimizer.zero_grad()

        for parameter in parameters:
            parameter.grad = torch.zeros_like(parameter)

        parameters[0].grad.fill_(10)

        optimizer.step()

        findings = monitor.findings()
        finding = next(
            f for f in findings if f.code == "large_layer_update"
        )

        assert finding.severity == Severity.WARNING
        assert finding.layer == "0.weight"
        assert finding.evidence["ratio"] >= 0.1
        assert "large_updates" not in {
            f.code for f in findings
        }
    finally:
        monitor.remove()


def test_tiny_updates_are_reported_as_info():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-12)
    monitor = UpdateMonitor(
        model,
        optimizer=optimizer,
        low_ratio=1e-6,
    )

    monitor.attach()
    try:
        make_optimizer_step(model, optimizer)

        findings = monitor.findings()
        finding = next(f for f in findings if f.code == "tiny_updates")

        assert finding.severity == Severity.INFO
        assert finding.evidence["median_ratio"] < 1e-6
    finally:
        monitor.remove()


def test_bias_parameters_are_excluded():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    monitor = UpdateMonitor(model, optimizer=optimizer)

    monitor.attach()
    try:
        make_optimizer_step(model, optimizer)

        recorded_names = set(monitor.history[0]["ratios"])

        assert recorded_names
        assert all(not name.endswith(".bias") for name in recorded_names)
    finally:
        monitor.remove()


def test_parameters_without_gradients_are_excluded():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    monitor = UpdateMonitor(model, optimizer=optimizer)

    monitor.attach()
    try:
        optimizer.zero_grad()

        first_weight = model[0].weight
        first_weight.grad = torch.ones_like(first_weight)

        optimizer.step()

        recorded_names = set(monitor.history[0]["ratios"])

        assert recorded_names == {"0.weight"}
    finally:
        monitor.remove()


def test_sampling_interval_skips_unsampled_steps():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    monitor = UpdateMonitor(
        model,
        optimizer=optimizer,
        every=2,
    )

    monitor.attach()
    try:
        make_optimizer_step(model, optimizer)
        assert len(monitor.history) == 1

        make_optimizer_step(model, optimizer)
        assert len(monitor.history) == 1

        make_optimizer_step(model, optimizer)
        assert len(monitor.history) == 2
    finally:
        monitor.remove()


def test_history_respects_max_history():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    monitor = UpdateMonitor(
        model,
        optimizer=optimizer,
        max_history=2,
    )

    monitor.attach()
    try:
        for _ in range(5):
            make_optimizer_step(model, optimizer)

        assert len(monitor.history) == 2
    finally:
        monitor.remove()


def test_optimizer_hooks_are_removed():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    monitor = UpdateMonitor(model, optimizer=optimizer)

    monitor.attach()
    monitor.remove()

    make_optimizer_step(model, optimizer)

    assert len(monitor.history) == 0


def test_snapshot_is_cleared_after_optimizer_step():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    monitor = UpdateMonitor(model, optimizer=optimizer)

    monitor.attach()
    try:
        make_optimizer_step(model, optimizer)

        assert monitor._snapshot is None
    finally:
        monitor.remove()
