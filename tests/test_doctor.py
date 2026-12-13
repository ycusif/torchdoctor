
import importlib
import warnings

import pytest
import torch
import torch.nn as nn

from torchdoctor import Doctor, Severity


def make_model():
    return nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 2),
    )


def test_default_checks_include_all_monitors():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    doctor = Doctor(model, optimizer)
    doctor.attach()

    assert set(doctor.monitors) == {
        "activations",
        "gradients",
        "updates",
        "losses",
        "numerics",
    }

    doctor.remove()


def test_selected_checks_only_build_requested_monitors():
    model = make_model()

    doctor = Doctor(
        model,
        checks=["activations", "losses"],
    )
    doctor.attach()

    assert set(doctor.monitors) == {"activations", "losses"}

    doctor.remove()


def test_unknown_check_raises_value_error():
    model = make_model()

    with pytest.raises(ValueError, match="unknown checks"):
        Doctor(model, checks=["unknown"])


def test_optimizer_missing_disables_gradient_and_update_checks():
    model = make_model()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        doctor = Doctor(model)

    assert "gradients" not in doctor.checks
    assert "updates" not in doctor.checks
    assert any("No optimizer given" in str(w.message) for w in caught)


def test_optimizer_missing_keeps_supported_checks():
    model = make_model()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        doctor = Doctor(model)

    doctor.attach()

    assert set(doctor.monitors) == {
        "activations",
        "losses",
        "numerics",
    }

    doctor.remove()


def test_shared_clock_is_used_by_all_monitors():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    doctor = Doctor(model, optimizer)
    doctor.attach()

    assert all(
        monitor.clock is doctor.clock
        for monitor in doctor.monitors.values()
    )

    doctor.remove()


def test_step_increments_shared_clock():
    model = make_model()
    doctor = Doctor(model, checks=["losses"])

    doctor.attach()

    assert doctor.clock.step == 0

    doctor.step()
    assert doctor.clock.step == 1

    doctor.step()
    assert doctor.clock.step == 2

    doctor.remove()


def test_record_loss_updates_loss_monitor():
    model = make_model()
    doctor = Doctor(model, checks=["losses"])
    doctor.attach()

    doctor.record_loss(train=1.5, val=1.8)

    monitor = doctor.monitors["losses"]

    assert monitor.train[-1][1] == 1.5
    assert monitor.val[-1][1] == 1.8

    doctor.remove()


def test_record_loss_without_loss_check_is_safe():
    model = make_model()
    doctor = Doctor(model, checks=["numerics"])
    doctor.attach()

    doctor.record_loss(train=1.0, val=1.2)

    doctor.remove()


def test_optimizer_step_advances_doctor_clock():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    doctor = Doctor(
        model,
        optimizer,
        checks=["gradients", "updates", "losses"],
        every=1,
    )
    doctor.attach()

    x = torch.randn(8, 4)
    target = torch.randn(8, 2)

    optimizer.zero_grad()
    loss = nn.functional.mse_loss(model(x), target)
    loss.backward()
    optimizer.step()

    assert doctor.clock.step == 1

    doctor.remove()


def test_optimizer_step_runs_multiple_training_iterations():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    doctor = Doctor(
        model,
        optimizer,
        checks=["gradients", "updates"],
    )
    doctor.attach()

    for _ in range(5):
        optimizer.zero_grad()
        loss = model(torch.randn(8, 4)).sum()
        loss.backward()
        optimizer.step()

    assert doctor.clock.step == 5

    doctor.remove()


def test_attach_is_idempotent():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    doctor = Doctor(model, optimizer, checks=["losses"])

    doctor.attach()
    first_handle_count = len(doctor._optimizer_handles)

    doctor.attach()

    assert len(doctor._optimizer_handles) == first_handle_count
    assert doctor._attached is True

    doctor.remove()


def test_remove_clears_optimizer_hooks():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    doctor = Doctor(model, optimizer, checks=["losses"])
    doctor.attach()

    assert len(doctor._optimizer_handles) == 2

    doctor.remove()

    assert len(doctor._optimizer_handles) == 0
    assert doctor._attached is False


def test_removed_doctor_no_longer_tracks_optimizer_steps():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    doctor = Doctor(model, optimizer, checks=["losses"])
    doctor.attach()
    doctor.remove()

    optimizer.zero_grad()
    model(torch.randn(8, 4)).sum().backward()
    optimizer.step()

    assert doctor.clock.step == 0


def test_context_manager_attaches_and_removes():
    model = make_model()

    with Doctor(model, checks=["losses"]) as doctor:
        assert doctor._attached is True

    assert doctor._attached is False


def test_findings_returns_merged_findings():
    model = make_model()
    doctor = Doctor(model, checks=["losses"])
    doctor.attach()

    doctor.record_loss(train=float("nan"))

    findings = doctor.findings()

    assert len(findings) == 1
    assert findings[0].code == "nonfinite_loss"
    assert findings[0].severity == Severity.CRITICAL

    doctor.remove()


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_validation_loss_affects_findings_health_and_report(bad_value):
    model = make_model()
    doctor = Doctor(model, checks=["losses"])
    doctor.attach()

    doctor.record_loss(val=bad_value)

    findings = doctor.findings()
    finding = next(f for f in findings if f.code == "nonfinite_validation_loss")
    report = doctor.report()

    assert finding.severity == Severity.CRITICAL
    assert doctor.health() == "CRITICAL"
    assert "Training health: CRITICAL" in report
    assert "[CRIT] nonfinite_validation_loss" in report
    assert "Validation loss is" in report

    doctor.remove()


def test_finite_validation_loss_keeps_doctor_healthy():
    model = make_model()
    doctor = Doctor(model, checks=["losses"])
    doctor.attach()

    doctor.record_loss(val=1.25)

    assert "nonfinite_validation_loss" not in {
        finding.code for finding in doctor.findings()
    }
    assert doctor.health() == "GOOD"
    assert "Training health: GOOD" in doctor.report()

    doctor.remove()


def test_health_reports_healthy_model():
    model = make_model()
    doctor = Doctor(model, checks=["losses"])
    doctor.attach()

    health = doctor.health()

    assert health is not None

    doctor.remove()


def test_report_returns_text():
    model = make_model()
    doctor = Doctor(model, checks=["losses"])
    doctor.attach()

    report = doctor.report()

    assert isinstance(report, str)
    assert len(report) > 0
    assert "TorchDoctor" in report

    doctor.remove()


def test_print_report_writes_to_stdout(capsys):
    model = make_model()
    doctor = Doctor(model, checks=["losses"])
    doctor.attach()

    doctor.print_report()

    captured = capsys.readouterr()

    assert "TorchDoctor" in captured.out

    doctor.remove()


def test_options_override_monitor_defaults():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    doctor = Doctor(
        model,
        optimizer,
        checks=["gradients"],
        options={
            "gradients": {
                "explode_norm": 123.0,
                "max_history": 25,
            }
        },
    )
    doctor.attach()

    monitor = doctor.monitors["gradients"]

    assert monitor.explode_norm == 123.0
    assert monitor.max_history == 25

    doctor.remove()


def test_custom_sampling_interval_reaches_monitors():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    doctor = Doctor(
        model,
        optimizer,
        every=3,
        checks=["gradients", "updates", "activations"],
    )
    doctor.attach()

    assert doctor.monitors["gradients"].every == 3
    assert doctor.monitors["updates"].every == 3
    assert doctor.monitors["activations"].every == 3

    doctor.remove()


def test_remove_allows_reattachment():
    model = make_model()

    doctor = Doctor(model, checks=["losses"])

    doctor.attach()
    doctor.remove()
    doctor.attach()

    assert doctor._attached is True
    assert "losses" in doctor.monitors

    doctor.remove()


def test_attach_rolls_back_previous_monitors_when_later_monitor_fails(
    monkeypatch,
):
    doctor_module = importlib.import_module("torchdoctor.doctor")
    attached = []

    class TrackingMonitor:
        def __init__(self, *args, **kwargs):
            self.removed = False

        def attach(self):
            attached.append(self)

        def remove(self):
            self.removed = True

    class FailingMonitor(TrackingMonitor):
        def attach(self):
            raise RuntimeError("Attachment failed")

    monkeypatch.setattr(
        doctor_module, "ActivationMonitor", TrackingMonitor
    )
    monkeypatch.setattr(
        doctor_module, "LossMonitor", FailingMonitor
    )

    doctor = Doctor(make_model(), checks=["activations", "losses"])

    with pytest.raises(RuntimeError, match="Attachment failed"):
        doctor.attach()

    assert len(attached) == 1
    assert attached[0].removed is True
    assert doctor._attached is False


def test_optimizer_hook_registration_rolls_back_pre_hook(monkeypatch):
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    doctor = Doctor(model, optimizer, checks=["losses"])

    removed = []

    class FakeHandle:
        def remove(self):
            removed.append(True)

    def fail_post_hook(callback):
        raise RuntimeError("Post-hook registration failed")

    monkeypatch.setattr(
        optimizer,
        "register_step_pre_hook",
        lambda callback: FakeHandle(),
    )
    monkeypatch.setattr(
        optimizer,
        "register_step_post_hook",
        fail_post_hook,
    )

    with pytest.raises(RuntimeError, match="Post-hook registration failed"):
        doctor.attach()

    assert removed == [True]
    assert doctor._optimizer_handles == []
    assert doctor._attached is False


def test_remove_continues_when_monitor_cleanup_fails():
    model = make_model()
    doctor = Doctor(model, checks=["activations", "losses"])
    doctor.attach()

    monitors = list(doctor.monitors.values())
    cleaned = []

    def failing_remove():
        raise RuntimeError("Cleanup failed")

    def successful_remove():
        cleaned.append(True)

    monitors[0].remove = failing_remove
    monitors[1].remove = successful_remove

    with pytest.raises(RuntimeError, match="Cleanup failed"):
        doctor.remove()

    assert cleaned == [True]
    assert doctor._attached is False
    assert doctor._optimizer_handles == []


def test_reattach_works_after_failed_attachment(monkeypatch):
    doctor_module = importlib.import_module("torchdoctor.doctor")
    original = doctor_module.LossMonitor
    attempts = []

    class FailingOnce(original):
        def attach(self):
            attempts.append(True)

            if len(attempts) == 1:
                raise RuntimeError("First attachment failed")

            super().attach()

    monkeypatch.setattr(doctor_module, "LossMonitor", FailingOnce)

    doctor = Doctor(make_model(), checks=["losses"])

    with pytest.raises(RuntimeError, match="First attachment failed"):
        doctor.attach()

    assert doctor._attached is False

    doctor.attach()

    assert doctor._attached is True
    assert len(attempts) == 2

    doctor.remove()
