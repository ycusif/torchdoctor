
import copy
import gc
import importlib
import io
import warnings
import weakref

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


@pytest.mark.parametrize("order", ["before", "after"])
@pytest.mark.parametrize("event,every", [(6, 1), (12, 2), (11, 2)])
def test_loss_and_gradient_spikes_share_update_steps(order, event, every):
    model = nn.Linear(1, 1, bias=False)
    nn.init.ones_(model.weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    options = {"losses": {"every": every, "min_history": 5}}
    with Doctor(model, optimizer, every=every, checks=["gradients", "losses"],
                options=options) as doctor:
        for i in range(event + 1):
            optimizer.zero_grad()
            scale = 100.0 if i == event else 1.0
            loss = scale * model(torch.ones(8, 1)).square().mean()
            loss.backward()
            if order == "before":
                doctor.record_loss(train=loss.detach())
            optimizer.step()
            if order == "after":
                doctor.record_loss(train=loss.detach())

        expected = {"gradient_spike": event, "loss_spike": event} if event % every == 0 else {}
        assert {f.code: f.step for f in doctor.findings()} == expected
        steps = list(range(0, event + 1, every))
        assert [r["step"] for r in doctor.monitors["gradients"].history] == steps
        assert list(doctor.monitors["losses"].train) == [
            (s, 100.0 if s == event else 1.0) for s in steps
        ]
        assert doctor.clock.step == event + 1
        report = doctor.report()
        assert f"Steps observed: {event + 1}" in report
        for code in expected:
            assert f"{code} (step {event})" in report


def test_loss_context_across_evaluation_accumulation_and_missing_records():
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    x = torch.ones(1, 1)
    with Doctor(model, optimizer, checks=["losses"]) as doctor:
        model(x).sum().backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            model(x)
        doctor.record_loss(val=0.9)
        doctor.record_loss(train=1.0, val=0.8)
        doctor.record_loss(train=2.0)

        model.train()
        optimizer.zero_grad()
        for value in (3.0, 4.0):
            model(x).sum().backward()
            doctor.record_loss(train=value)
        optimizer.step()
        for _ in range(2):
            optimizer.zero_grad()
            model(x).sum().backward()
            optimizer.step()
        doctor.record_loss(train=5.0)

        losses = doctor.monitors["losses"]
        assert list(losses.train) == [(0, 1.0), (0, 2.0), (1, 3.0), (1, 4.0), (3, 5.0)]
        assert losses.val == [(1, 0.9), (1, 0.8)]


def test_loss_sampling_is_independent_and_skips_conversion():
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    with Doctor(model, optimizer, every=2, checks=["gradients", "losses"],
                options={"losses": {"every": 3}}) as doctor:
        for i in range(5):
            optimizer.zero_grad()
            model(torch.ones(1, 1)).sum().backward()
            optimizer.step()
            # A multi-element tensor would raise if converted to a scalar.
            doctor.record_loss(train=i if i % 3 == 0 else torch.ones(2), val=i)

        assert [r["step"] for r in doctor.monitors["gradients"].history] == [0, 2, 4]
        assert list(doctor.monitors["losses"].train) == [(0, 0), (3, 3)]
        assert doctor.monitors["losses"].val == [(i + 1, i) for i in range(5)]


def test_loss_context_after_failed_and_skipped_updates():
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)

    def fail():
        raise RuntimeError("failed update")

    with Doctor(model, optimizer, checks=["losses"]) as doctor:
        optimizer.step()
        with pytest.raises(RuntimeError, match="failed update"):
            optimizer.step(fail)
        doctor.record_loss(train=1.0)
        optimizer.step()
        # Simulate a scaler skipping optimizer.step() after backward.
        model(torch.ones(1, 1)).sum().backward()
        doctor.record_loss(train=2.0)
        assert doctor.clock.step == 2
        optimizer.zero_grad()
        model(torch.ones(1, 1)).sum().backward()
        optimizer.step()
        doctor.record_loss(train=3.0)
        assert list(doctor.monitors["losses"].train) == [(1, 1.0), (2, 2.0), (2, 3.0)]


def test_loss_forward_hook_lifetime_and_manual_steps():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    with Doctor(model, checks=["losses"]) as manual:
        assert not model._forward_pre_hooks
        manual.step()
        manual.record_loss(train=1.0)
        assert list(manual.monitors["losses"].train) == [(1, 1.0)]
    with Doctor(model, optimizer, checks=["gradients"]):
        assert not model._forward_pre_hooks

    doctor = Doctor(model, optimizer, checks=["losses"])
    with doctor:
        doctor.attach()
        assert len(model._forward_pre_hooks) == 1
        optimizer.step()
    assert not model._forward_pre_hooks
    with doctor:
        doctor.record_loss(train=1.0)
        optimizer.step()
        doctor.step()
        doctor.record_loss(train=2.0)
        assert list(doctor.monitors["losses"].train) == [(1, 1.0), (3, 2.0)]
    assert not model._forward_pre_hooks


@pytest.mark.parametrize("method", ["deepcopy", "serialization"])
def test_loss_hook_copies_are_independent(method):
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters())
    x = torch.ones(2, 4)
    with Doctor(model, optimizer, checks=["losses"]) as doctor:
        model(x).sum().backward()
        optimizer.step()
        if method == "deepcopy":
            memo = {}
            replica = copy.deepcopy(model, memo)
            assert id(doctor) not in memo
            assert id(optimizer) not in memo
            del memo
        else:
            # Whole-model saving must not traverse the Doctor's configuration.
            doctor.options["unpicklable"] = lambda: None
            buffer = io.BytesIO()
            torch.save(model, buffer)
            buffer.seek(0)
            replica = torch.load(buffer, weights_only=False)

        output = replica(x)
        doctor.record_loss(train=1.0)
        assert list(doctor.monitors["losses"].train) == [(0, 1.0)]

    assert not model._forward_pre_hooks
    refs = weakref.ref(doctor), weakref.ref(optimizer)
    del doctor, optimizer
    gc.collect()
    assert all(ref() is None for ref in refs)
    torch.testing.assert_close(output, model(x))
    torch.testing.assert_close(replica(x), model(x))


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


def test_forward_pre_hook_failure_rolls_back_and_allows_retry(monkeypatch):
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    doctor = Doctor(model, optimizer, checks=["activations", "losses"])

    def unsupported(hook):
        assert len(optimizer._optimizer_step_pre_hooks) == 1
        assert len(optimizer._optimizer_step_post_hooks) == 1
        raise RuntimeError("unsupported model")

    with monkeypatch.context() as patch:
        patch.setattr(model, "register_forward_pre_hook", unsupported)
        with pytest.raises(RuntimeError, match="forward pre-hook.*losses") as error:
            doctor.attach()
        assert str(error.value.__cause__) == "unsupported model"

    assert not optimizer._optimizer_step_pre_hooks
    assert not optimizer._optimizer_step_post_hooks
    assert not model._forward_pre_hooks
    assert not model[1]._forward_hooks
    assert not doctor._attached and not doctor._optimizer_handles
    assert doctor._forward_handle is None
    with doctor:
        optimizer.step()
        doctor.record_loss(train=1.0)
        assert doctor.clock.step == 1
        assert list(doctor.monitors["losses"].train) == [(0, 1.0)]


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
