

import math

import pytest
import torch

from torchdoctor import LossMonitor, Severity


def codes(monitor):
    return {finding.code for finding in monitor.findings()}


def test_normal_decreasing_loss_produces_no_findings():
    monitor = LossMonitor()

    for value in [2.0, 1.5, 1.2, 0.9, 0.6]:
        monitor.record(train=value)

    assert monitor.findings() == []


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_training_loss_is_critical(bad_value):
    monitor = LossMonitor()

    monitor.record(train=bad_value)

    findings = monitor.findings()
    finding = next(f for f in findings if f.code == "nonfinite_loss")

    assert finding.severity == Severity.CRITICAL
    assert math.isinf(finding.evidence["loss"]) or math.isnan(
        finding.evidence["loss"]
    )


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_validation_loss_is_critical(bad_value):
    monitor = LossMonitor()

    monitor.record(val=bad_value)

    finding = next(
        f for f in monitor.findings()
        if f.code == "nonfinite_validation_loss"
    )

    assert finding.severity == Severity.CRITICAL
    assert math.isinf(finding.evidence["loss"]) or math.isnan(
        finding.evidence["loss"]
    )


def test_finite_validation_loss_does_not_trigger_nonfinite_finding():
    monitor = LossMonitor()

    monitor.record(val=1.25)

    assert "nonfinite_validation_loss" not in codes(monitor)


def test_loss_spike_is_detected():
    monitor = LossMonitor(
        spike_factor=3,
        spike_window=5,
        min_history=3,
    )

    for _ in range(5):
        monitor.record(train=1.0)
        monitor.clock.step += 1

    monitor.record(train=10.0)

    findings = monitor.findings()
    finding = next(f for f in findings if f.code == "loss_spike")

    assert finding.severity == Severity.WARNING
    assert finding.evidence["loss"] == 10.0
    assert finding.evidence["recent_median"] == 1.0


def test_spike_is_not_reported_without_enough_history():
    monitor = LossMonitor(
        spike_factor=3,
        spike_window=10,
        min_history=5,
    )

    for value in [1.0, 1.0, 1.0, 10.0]:
        monitor.record(train=value)
        monitor.clock.step += 1

    assert "loss_spike" not in codes(monitor)


def test_loss_stagnation_is_detected():
    monitor = LossMonitor(
        stall_window=10,
        stall_tolerance=0.01,
    )

    for _ in range(10):
        monitor.record(train=1.0)
        monitor.clock.step += 1

    findings = monitor.findings()
    finding = next(f for f in findings if f.code == "loss_stalled")

    assert finding.severity == Severity.INFO
    assert finding.evidence["old"] == 1.0
    assert finding.evidence["new"] == 1.0


def test_improving_loss_does_not_trigger_stagnation():
    monitor = LossMonitor(
        stall_window=10,
        stall_tolerance=0.01,
    )

    for value in [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]:
        monitor.record(train=float(value))
        monitor.clock.step += 1

    assert "loss_stalled" not in codes(monitor)


def test_overfitting_is_detected():
    monitor = LossMonitor(
        overfit_patience=3,
        overfit_margin=0.02,
    )

    train_values = [1.0, 0.9, 0.8, 0.7, 0.6]
    val_values = [1.0, 0.8, 0.9, 1.0, 1.1]

    for step, (train, val) in enumerate(zip(train_values, val_values)):
        monitor.clock.step = step
        monitor.record(train=train, val=val)

    findings = monitor.findings()
    finding = next(f for f in findings if f.code == "overfitting")

    assert finding.severity == Severity.WARNING
    assert finding.evidence["best_val"] == 0.8
    assert finding.evidence["train_now"] < finding.evidence["train_at_best"]


@pytest.mark.parametrize("max_history,expected_now", [(2, 1.0), (100, 2.0)])
def test_overfitting_uses_history_at_each_validation(max_history, expected_now):
    monitor = LossMonitor(overfit_patience=1, max_history=max_history)
    monitor.record(train=4.0, val=1.0)
    monitor.record(train=2.0, val=float("nan"))
    monitor.record(train=0.0, val=2.0)
    # Same step, but recorded after validation. A small deque also evicts the originals.
    monitor.record(train=100.0)
    monitor.record(train=100.0)

    finding = next(f for f in monitor.findings() if f.code == "overfitting")
    assert finding.evidence["train_at_best"] == 4.0
    assert finding.evidence["train_now"] == expected_now


def test_later_training_cannot_supply_missing_validation_baseline():
    monitor = LossMonitor(overfit_patience=1)
    monitor.record(val=1.0)
    monitor.record(train=4.0)
    monitor.step()
    monitor.record(train=2.0, val=2.0)

    assert "overfitting" not in codes(monitor)


def test_overfitting_is_not_reported_when_training_loss_is_not_improving():
    monitor = LossMonitor(
        overfit_patience=2,
        overfit_margin=0.02,
    )

    train_values = [0.9, 0.9, 0.9, 0.9]
    val_values = [1.0, 0.8, 1.0, 1.1]

    for step, (train, val) in enumerate(zip(train_values, val_values)):
        monitor.clock.step = step
        monitor.record(train=train, val=val)

    assert "overfitting" not in codes(monitor)


def test_recent_best_validation_does_not_trigger_overfitting():
    monitor = LossMonitor(
        overfit_patience=2,
        overfit_margin=0.02,
    )

    for step, (train, val) in enumerate([
        (1.0, 1.0),
        (0.9, 0.9),
        (0.8, 0.7),
    ]):
        monitor.clock.step = step
        monitor.record(train=train, val=val)

    assert "overfitting" not in codes(monitor)


def test_train_sampling_skips_unsampled_steps():
    monitor = LossMonitor(every=2)

    monitor.record(train=1.0, val=2.0)
    assert len(monitor.train) == 1
    assert len(monitor.val) == 1

    monitor.clock.step += 1
    monitor.record(train=0.9, val=1.9)

    assert len(monitor.train) == 1
    assert len(monitor.val) == 2

    monitor.clock.step += 1
    monitor.record(train=0.8, val=1.8)

    assert len(monitor.train) == 2
    assert len(monitor.val) == 3


def test_tensor_losses_are_supported():
    monitor = LossMonitor()

    monitor.record(
        train=torch.tensor(2.5),
        val=torch.tensor(3.5),
    )

    assert monitor.train[0][1] == 2.5
    assert monitor.val[0][1] == 3.5


def test_train_history_respects_max_history():
    monitor = LossMonitor(max_history=3)

    for value in range(5):
        monitor.record(train=float(value))
        monitor.clock.step += 1

    assert len(monitor.train) == 3


def test_validation_history_records_every_value():
    monitor = LossMonitor(every=5)

    for value in range(5):
        monitor.record(val=float(value))
        monitor.clock.step += 1

    assert len(monitor.val) == 5


def test_attach_and_remove_are_safe():
    monitor = LossMonitor()

    monitor.attach()
    monitor.remove()

    monitor.record(train=1.0)

    assert len(monitor.train) == 1
