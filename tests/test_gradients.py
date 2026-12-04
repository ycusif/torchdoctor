import pytest
import torch
import torch.nn as nn

from torchdoctor import GradientMonitor, Severity


def make_model():
    return nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 2),
    )


def assign_gradients(model, value=0.1):
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, value)


def codes(monitor):
    return {finding.code for finding in monitor.findings()}


def test_normal_gradients_produce_no_findings():
    model = make_model()
    monitor = GradientMonitor(model)

    assign_gradients(model)
    monitor.collect()

    assert monitor.findings() == []


def test_nonfinite_gradient_is_critical():
    model = make_model()
    monitor = GradientMonitor(model)

    assign_gradients(model)
    first_parameter = next(model.parameters())
    first_parameter.grad.flatten()[0] = float("nan")

    monitor.collect()

    findings = monitor.findings()
    assert "nonfinite_gradient" in {f.code for f in findings}

    finding = next(f for f in findings if f.code == "nonfinite_gradient")
    assert finding.severity == Severity.CRITICAL
    assert finding.evidence["count"] == 1


def test_infinite_gradient_is_detected():
    model = make_model()
    monitor = GradientMonitor(model)

    assign_gradients(model)
    next(model.parameters()).grad.flatten()[0] = float("inf")

    monitor.collect()

    assert "nonfinite_gradient" in codes(monitor)


def test_exploding_gradient_is_detected():
    model = make_model()
    monitor = GradientMonitor(model, explode_norm=10)

    assign_gradients(model, value=100)

    monitor.collect()

    findings = monitor.findings()
    finding = next(f for f in findings if f.code == "exploding_gradient")

    assert finding.severity == Severity.CRITICAL
    assert finding.evidence["global_norm"] > 10


def test_zero_gradient_is_detected():
    model = make_model()
    monitor = GradientMonitor(model)

    assign_gradients(model, value=0)

    monitor.collect()

    assert "zero_gradient" in codes(monitor)


def test_vanishing_gradient_is_detected():
    model = make_model()
    monitor = GradientMonitor(model, vanish_rms=1e-5)

    assign_gradients(model, value=1e-7)

    monitor.collect()

    assert "vanishing_gradient" in codes(monitor)


def test_gradient_imbalance_is_detected():
    model = make_model()
    monitor = GradientMonitor(
        model,
        imbalance_warn=10,
        imbalance_crit=100,
    )

    parameters = list(model.parameters())

    for parameter in parameters:
        parameter.grad = torch.full_like(parameter, 1.0)

    parameters[0].grad.fill_(1000)

    monitor.collect()

    findings = monitor.findings()
    finding = next(f for f in findings if f.code == "gradient_imbalance")

    assert finding.severity == Severity.CRITICAL
    assert finding.evidence["ratio"] >= 100


def test_gradient_spike_requires_enough_history():
    model = make_model()
    monitor = GradientMonitor(
        model,
        spike_factor=3,
        spike_window=5,
        min_spike_history=3,
    )

    for _ in range(3):
        assign_gradients(model, value=1)
        monitor.collect()
        monitor.clock.step += 1

    assign_gradients(model, value=100)
    monitor.collect()

    assert "gradient_spike" in codes(monitor)


def test_sampling_interval_skips_unsampled_steps():
    model = make_model()
    monitor = GradientMonitor(model, every=2)

    assign_gradients(model)
    monitor.collect()

    assert len(monitor.history) == 1

    monitor.clock.step += 1
    assign_gradients(model, value=100)
    monitor.before_optimizer_step()

    assert len(monitor.history) == 1

    monitor.clock.step += 1
    monitor.before_optimizer_step()

    assert len(monitor.history) == 2


def test_history_respects_max_history():
    model = make_model()
    monitor = GradientMonitor(model, max_history=3)

    for _ in range(5):
        assign_gradients(model)
        monitor.collect()
        monitor.clock.step += 1

    assert len(monitor.history) == 3


def test_optimizer_hooks_collect_gradients_automatically():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    monitor = GradientMonitor(model, optimizer=optimizer)

    monitor.attach()

    try:
        x = torch.randn(8, 4)
        target = torch.randn(8, 2)

        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(x), target)
        loss.backward()
        optimizer.step()

        assert len(monitor.history) == 1
    finally:
        monitor.remove()


def test_remove_detaches_optimizer_hooks():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    monitor = GradientMonitor(model, optimizer=optimizer)

    monitor.attach()
    monitor.remove()

    x = torch.randn(8, 4)
    target = torch.randn(8, 2)

    optimizer.zero_grad()
    loss = nn.functional.mse_loss(model(x), target)
    loss.backward()
    optimizer.step()

    assert len(monitor.history) == 0