import pytest
import torch
import torch.nn as nn

from torchdoctor import ActivationMonitor


# ---------------- helpers ----------------
def make_mlp(bias, activation=nn.ReLU):
    """Linear (weights zero) + activation. Each channel's output is a constant: its bias."""
    layer = nn.Linear(4, len(bias))
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.copy_(torch.tensor(bias))
    return nn.Sequential(layer, activation())


def run(model, mon, shape=(8, 4), n=3):
    model.train()
    for _ in range(n):
        model(torch.randn(*shape))
        mon.step()


def watched(mon):
    return {name for name, records in mon.history.items() if records}


def total_records(mon):
    return sum(len(records) for records in mon.history.values())


# ---------------- recording basics ----------------
def test_one_record_per_watched_layer_per_pass():
    model = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 3), nn.ReLU())
    mon = ActivationMonitor(model)
    mon.attach()
    model(torch.randn(8, 4))
    assert watched(mon) == {"1", "3"}
    assert len(mon.history["1"]) == 1 and len(mon.history["3"]) == 1


def test_record_contents():
    model = make_mlp([-1.0, 1.0, 1.0])          # ReLU output per row: [0, 1, 1]
    mon = ActivationMonitor(model)
    mon.attach()
    model(torch.randn(8, 4))
    rec = mon.history["1"][0]
    assert set(rec) == {"step", "zero_rate", "mean", "finite"}
    assert rec["step"] == 0
    assert rec["zero_rate"] == pytest.approx(1 / 3)
    assert rec["mean"] == pytest.approx(2 / 3)
    assert rec["finite"] is True


def test_eval_passes_are_ignored():
    model = make_mlp([-1.0, 1.0, 1.0])
    mon = ActivationMonitor(model)
    mon.attach()
    model.eval()
    model(torch.randn(8, 4))
    assert total_records(mon) == 0
    model.train()
    model(torch.randn(8, 4))
    assert total_records(mon) == 1


# ---------------- cleanup ----------------
def test_remove_stops_recording():
    model = make_mlp([1.0, 1.0, 1.0])
    mon = ActivationMonitor(model)
    mon.attach()
    model(torch.randn(8, 4))
    mon.remove()
    model(torch.randn(8, 4))
    assert len(mon.history["1"]) == 1


def test_remove_leaves_no_hooks_on_modules():
    model = make_mlp([1.0, 1.0, 1.0])
    mon = ActivationMonitor(model)
    mon.attach()
    mon.remove()
    # internal check: relies on PyTorch's private _forward_hooks attribute
    assert all(len(m._forward_hooks) == 0 for m in model.modules())


def test_remove_is_idempotent():
    model = make_mlp([1.0, 1.0, 1.0])
    mon = ActivationMonitor(model)
    mon.remove()                                 # before attach
    mon.attach()
    mon.remove()
    mon.remove()                                 # twice


def test_attach_is_idempotent():
    model = make_mlp([1.0, 1.0, 1.0])
    mon = ActivationMonitor(model)
    mon.attach()
    mon.attach()
    model(torch.randn(8, 4))
    assert len(mon.history["1"]) == 1            # not 2


def test_context_manager_removes_hooks_on_exit():
    model = make_mlp([1.0, 1.0, 1.0])
    with ActivationMonitor(model) as mon:
        model(torch.randn(8, 4))
    model(torch.randn(8, 4))
    assert len(mon.history["1"]) == 1


def test_context_manager_removes_hooks_on_exception():
    model = make_mlp([1.0, 1.0, 1.0])
    with pytest.raises(RuntimeError):
        with ActivationMonitor(model):
            raise RuntimeError("boom")
    assert all(len(m._forward_hooks) == 0 for m in model.modules())


# ---------------- independence ----------------
def test_two_monitors_have_independent_state():
    model = make_mlp([1.0, 1.0, 1.0])
    a = ActivationMonitor(model)
    b = ActivationMonitor(model, every=2)
    a.attach()
    b.attach()
    for _ in range(4):
        model(torch.randn(8, 4))
        a.step()
        b.step()
    assert len(a.history["1"]) == 4
    assert len(b.history["1"]) == 2              # steps 0 and 2


def test_removing_one_monitor_keeps_the_other_working():
    model = make_mlp([1.0, 1.0, 1.0])
    a = ActivationMonitor(model)
    b = ActivationMonitor(model)
    a.attach()
    b.attach()
    model(torch.randn(8, 4))
    a.remove()
    model(torch.randn(8, 4))
    assert len(a.history["1"]) == 1
    assert len(b.history["1"]) == 2


# ---------------- safety ----------------
def test_monitor_does_not_change_model_output():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    x = torch.randn(5, 4)
    expected = model(x)
    with ActivationMonitor(model):
        observed = model(x)
    assert torch.equal(expected, observed)


def test_training_still_works_with_monitor_attached():
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with ActivationMonitor(model) as mon:
        for _ in range(3):
            opt.zero_grad()
            loss = model(torch.randn(8, 4)).pow(2).mean()
            loss.backward()
            opt.step()
            mon.step()
    assert all(p.grad is not None for p in model.parameters())


def test_history_contains_no_tensors():
    model = make_mlp([-1.0, 1.0, 1.0])
    mon = ActivationMonitor(model)
    mon.attach()
    run(model, mon, n=2)
    for records in mon.history.values():
        for rec in records:
            assert not any(isinstance(v, torch.Tensor) for v in rec.values())


def test_non_tensor_output_is_skipped():
    class LSTMNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(4, 3, batch_first=True)

        def forward(self, x):
            return self.lstm(x)[0]

    model = LSTMNet()
    mon = ActivationMonitor(model, layer_types=(nn.LSTM,))
    mon.attach()
    model(torch.randn(2, 5, 4))                  # LSTM returns a tuple: must not crash
    assert total_records(mon) == 0


# ---------------- scope and limits ----------------
def test_functional_relu_is_not_observed():
    class FunctionalNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 3)

        def forward(self, x):
            return torch.relu(self.fc(x))

    model = FunctionalNet()
    mon = ActivationMonitor(model)
    mon.attach()
    model(torch.randn(8, 4))
    assert total_records(mon) == 0               # documented limitation


def test_layer_types_restricts_watched_layers():
    model = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 3), nn.GELU())
    mon = ActivationMonitor(model, layer_types=(nn.GELU,))
    mon.attach()
    model(torch.randn(8, 4))
    assert watched(mon) == {"3"}


# ---------------- sampling and memory ----------------
def test_every_n_steps_samples_correctly():
    model = make_mlp([1.0, 1.0, 1.0])
    mon = ActivationMonitor(model, every=3)
    mon.attach()
    run(model, mon, n=9)
    assert [r["step"] for r in mon.history["1"]] == [0, 3, 6]


def test_max_history_bounds_memory_but_counts_everything():
    model = make_mlp([1.0, 1.0, 1.0])
    mon = ActivationMonitor(model, max_history=5)
    mon.attach()
    run(model, mon, n=20)
    assert [r["step"] for r in mon.history["1"]] == list(range(15, 20))
    assert mon.observations["1"] == 20


# ---------------- diagnostics ----------------
def test_nan_is_flagged():
    model = make_mlp([1.0, 1.0, 1.0])
    mon = ActivationMonitor(model)
    mon.attach()
    model(torch.full((2, 4), float("nan")))
    assert mon.history["1"][0]["finite"] is False


def test_dead_channel_is_detected():
    model = make_mlp([-1.0, 1.0, 1.0])
    mon = ActivationMonitor(model)
    mon.attach()
    run(model, mon, n=3)
    assert mon.inactive_channels(min_observations=3) == {"1": [0]}


def test_healthy_model_has_no_inactive_channels():
    model = make_mlp([1.0, 1.0, 1.0])
    mon = ActivationMonitor(model)
    mon.attach()
    run(model, mon, n=3)
    assert mon.inactive_channels(min_observations=3) == {"1": []}


def test_inactive_channels_needs_min_observations():
    model = make_mlp([-1.0, 1.0, 1.0])
    mon = ActivationMonitor(model)
    mon.attach()
    run(model, mon, n=2)
    assert "1" not in mon.inactive_channels(min_observations=3)


def test_channel_active_even_once_is_not_inactive():
    model = make_mlp([-1.0, 1.0, 1.0])
    mon = ActivationMonitor(model)
    mon.attach()
    run(model, mon, n=2)
    with torch.no_grad():
        model[0].bias.copy_(torch.tensor([1.0, 1.0, 1.0]))   # channel 0 comes alive
    run(model, mon, n=1)
    assert mon.inactive_channels(min_observations=3) == {"1": []}


def test_conv_channels_are_detected_in_4d_outputs():
    conv = nn.Conv2d(1, 3, 3)
    with torch.no_grad():
        conv.weight.zero_()
        conv.bias.copy_(torch.tensor([-100.0, 1.0, 1.0]))
    model = nn.Sequential(conv, nn.ReLU())
    mon = ActivationMonitor(model)
    mon.attach()
    run(model, mon, shape=(4, 1, 8, 8), n=3)
    assert mon.inactive_channels(min_observations=3) == {"1": [0]}


def test_gelu_uses_near_zero_threshold():
    model = make_mlp([-10.0, 1.0, 1.0], activation=nn.GELU)   # GELU(-10) is about -7.6e-23
    mon = ActivationMonitor(model)
    mon.attach()
    run(model, mon, n=3)
    assert mon.inactive_channels(min_observations=3) == {"1": [0]}


def test_leaky_relu_respects_zero_tol():
    # LeakyReLU(-1) = -0.01, which is not "inactive" at the default tolerance
    strict = make_mlp([-1.0, 1.0, 1.0], activation=nn.LeakyReLU)
    mon_strict = ActivationMonitor(strict)
    mon_strict.attach()
    run(strict, mon_strict, n=3)
    assert mon_strict.inactive_channels(min_observations=3) == {"1": []}

    loose = make_mlp([-1.0, 1.0, 1.0], activation=nn.LeakyReLU)
    mon_loose = ActivationMonitor(loose, zero_tol=0.05)
    mon_loose.attach()
    run(loose, mon_loose, n=3)
    assert mon_loose.inactive_channels(min_observations=3) == {"1": [0]}