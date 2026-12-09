"""Regression coverage for precision, device boundaries and interrupted steps."""

import math

import pytest
import torch
from torch import nn

from torchdoctor import Doctor, GradientMonitor, NumericsMonitor, UpdateMonitor
from torchdoctor.core import to_cpu_list


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
def test_gradient_statistics_match_reference(device, dtype):
    model = nn.Linear(2, 2, bias=False, device=device, dtype=dtype)
    values = [[1, -2], [3, -4]]
    if dtype.is_complex:
        values = [[1 + 2j, -2 + 3j], [3 - 4j, -4 - 5j]]
    model.weight.grad = torch.tensor(values, device=device, dtype=dtype)
    monitor = GradientMonitor(model)
    monitor.collect()
    record = monitor.history[-1]
    expected = torch.linalg.vector_norm(model.weight.grad).item()
    assert record["global_norm"] == pytest.approx(expected)
    assert record["params"]["weight"]["absmax"] == pytest.approx(model.weight.grad.abs().max().item())
    assert record["nonfinite"] == []


@pytest.mark.parametrize("device", DEVICES)
def test_large_finite_gradient_does_not_raise_python_overflow(device):
    model = nn.Linear(1, 1, bias=False, dtype=torch.float64, device=device)
    model.weight.grad = torch.full_like(model.weight, 1e200)
    monitor = GradientMonitor(model)
    monitor.collect()
    assert monitor.history[-1]["global_norm"] == pytest.approx(1e200)
    assert "exploding_gradient" in {f.code for f in monitor.findings()}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_complex_nonfinite_gradient_is_reported(device, value):
    model = nn.Linear(1, 1, bias=False, dtype=torch.complex128, device=device)
    model.weight.grad = torch.full_like(model.weight, complex(1, value))
    monitor = GradientMonitor(model)
    monitor.collect()
    assert monitor.history[-1]["nonfinite"] == ["weight"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("initial,delta", [(1.0, 1e-10), (1e40, 1e35)])
def test_update_ratio_preserves_float64_precision(device, initial, delta):
    model = nn.Linear(2, 2, bias=False, dtype=torch.float64, device=device)
    with torch.no_grad():
        model.weight.fill_(initial)
    model.weight.grad = torch.ones_like(model.weight)
    monitor = UpdateMonitor(model)
    monitor.before_optimizer_step()
    with torch.no_grad():
        model.weight.add_(delta)
    monitor.after_optimizer_step()
    actual_delta = float(model.weight.detach()[0, 0]) - initial
    assert monitor.history[-1]["ratios"]["weight"] == pytest.approx(
        abs(actual_delta) * 2 / (abs(initial) * 2 + 1e-12), rel=1e-5, abs=1e-15
    )


def test_scalar_transfer_preserves_large_integer_and_boolean_types():
    values = to_cpu_list([torch.tensor(2**60 + 1), torch.tensor(0.5), torch.tensor(True)])
    assert values[0] == 2**60 + 1
    assert type(values[0]) is int
    assert values[1] == 0.5
    assert values[2] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_gradient_collection_across_cpu_and_cuda():
    model = nn.ModuleDict({"host": nn.Linear(2, 2), "gpu": nn.Linear(2, 2).cuda()})
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    monitor = GradientMonitor(model)
    monitor.collect()
    record = monitor.history[-1]
    assert list(record["params"]) == [name for name, _ in model.named_parameters()]
    assert record["global_norm"] == pytest.approx(math.sqrt(12))
    assert record["nonfinite"] == []


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires two CUDA GPUs")
def test_gradient_collection_across_two_gpus():
    model = nn.ModuleList([nn.Linear(2, 2).to("cuda:0"), nn.Linear(2, 2).to("cuda:1")])
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    monitor = GradientMonitor(model)
    monitor.collect()
    assert monitor.history[-1]["global_norm"] == pytest.approx(math.sqrt(12))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_numerics_nested_mixed_device_output():
    class MixedOutput(nn.Module):
        def forward(self, x):
            return {"cpu": x, "gpu": x.cuda() * float("inf")}

    with NumericsMonitor(nn.Sequential(MixedOutput())) as monitor:
        monitor.model(torch.ones(2))
        assert monitor.findings()[0].evidence["input_finite"] is True


def test_numerics_checks_standalone_leaf_model():
    with NumericsMonitor(nn.Identity()) as monitor:
        monitor.model(torch.tensor([float("nan")]))
        assert monitor.findings()[0].evidence["input_finite"] is False


def test_remove_releases_pending_numerics_inputs():
    monitor = NumericsMonitor(nn.Sequential(nn.Identity()))
    monitor.attach()
    monitor.model(torch.ones(2))
    assert monitor._pending
    monitor.remove()
    assert monitor._pending == []
    monitor.attach()
    assert monitor.findings() == []
    monitor.remove()


def test_remove_releases_interrupted_update_snapshot():
    model = nn.Linear(2, 2)
    model.weight.grad = torch.ones_like(model.weight)
    monitor = UpdateMonitor(model)
    monitor.before_optimizer_step()
    assert monitor._snapshot
    monitor.remove()
    assert monitor._snapshot is None


def test_failed_update_collection_releases_snapshot(monkeypatch):
    model = nn.Linear(2, 2)
    model.weight.grad = torch.ones_like(model.weight)
    monitor = UpdateMonitor(model)
    monitor.before_optimizer_step()

    def fail(*args, **kwargs):
        raise RuntimeError("simulated reduction error")

    monkeypatch.setattr(torch.linalg, "vector_norm", fail)
    with pytest.raises(RuntimeError, match="simulated reduction error"):
        monitor.after_optimizer_step()
    assert monitor._snapshot is None


@pytest.mark.parametrize("device", DEVICES)
def test_monitoring_preserves_training_results(device):
    torch.manual_seed(123)
    reference = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)).to(device)
    monitored = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)).to(device)
    monitored.load_state_dict(reference.state_dict())
    optimizers = [torch.optim.Adam(model.parameters()) for model in (reference, monitored)]
    inputs = torch.randn(8, 4, device=device)
    with Doctor(monitored, optimizers[1], every=1) as doctor:
        for _ in range(3):
            for model, optimizer in zip((reference, monitored), optimizers):
                optimizer.zero_grad(set_to_none=True)
                model(inputs).square().mean().backward()
                optimizer.step()
        assert doctor.clock.step == 3
        assert len(doctor.monitors["gradients"].history) == 3
    for actual, expected in zip(monitored.parameters(), reference.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_real_nonfinite_gradient_is_reported(device, value):
    model = nn.Linear(2, 2, bias=False, device=device)
    model.weight.grad = torch.ones_like(model.weight)
    model.weight.grad[0, 0] = value
    monitor = GradientMonitor(model)
    monitor.collect()
    assert monitor.history[-1]["nonfinite"] == ["weight"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_gradient_reductions_use_float32(device, dtype):
    model = nn.Linear(2, 2, bias=False, dtype=dtype, device=device)
    model.weight.grad = torch.full_like(model.weight, 40000)
    monitor = GradientMonitor(model)
    monitor.collect()
    expected = torch.linalg.vector_norm(model.weight.grad.float()).item()
    assert monitor.history[-1]["global_norm"] == pytest.approx(expected)
    assert monitor.history[-1]["nonfinite"] == []


def test_sparse_and_missing_gradients_are_skipped():
    model = nn.Sequential(nn.Embedding(10, 4, sparse=True), nn.Linear(4, 2))
    model[0](torch.tensor([1, 3])).sum().backward()
    monitor = GradientMonitor(model)
    monitor.collect()
    assert not monitor.history


def test_update_parameter_relocated_between_hooks_is_skipped():
    model = nn.Linear(2, 2, bias=False)
    model.weight.grad = torch.ones_like(model.weight)
    monitor = UpdateMonitor(model)
    monitor.before_optimizer_step()
    model.double()
    monitor.after_optimizer_step()
    assert not monitor.history
    assert monitor._snapshot is None
