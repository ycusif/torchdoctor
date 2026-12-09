"""Exercise the benchmark CLI, result schema and hook cleanup."""

import json

import pytest
import torch

from benchmarks import benchmark_overhead as benchmark


@pytest.mark.parametrize("arguments", [
    ["--width", "1"], ["--steps", "0"], ["--warmup", "-1"],
    ["--repeats", "0"], ["--threads", "0"], ["--device", "invalid"],
    ["--device", "meta"], ["--modes", "gradients"],
    ["--modes", "baseline", "baseline"],
])
def test_invalid_arguments_fail_before_training(arguments):
    with pytest.raises(SystemExit) as error:
        benchmark.main(arguments)
    assert error.value.code == 2


def test_summary_uses_median_and_preserves_raw_samples():
    result = benchmark.summarize({"baseline": [1, 3, 2], "gradients": [2, 4, 3]}, 100)
    assert result["baseline"]["median_ms_per_step"] == 20
    assert result["gradients"]["overhead_percent"] == 50
    assert result["gradients"]["min_ms_per_step"] == 20
    assert result["gradients"]["max_ms_per_step"] == 40
    assert result["gradients"]["seconds"] == [2, 4, 3]


def test_cpu_cli_writes_reproducible_metadata_and_real_timings(tmp_path):
    output = tmp_path / "nested" / "results.json"
    threads = torch.get_num_threads()
    try:
        benchmark.main([
            "--device", "cpu", "--width", "8", "--steps", "2",
            "--warmup", "0", "--repeats", "1", "--seed", "7",
            "--modes", "baseline", "combined-1", "--json", str(output),
        ])
    finally:
        torch.set_num_threads(threads)
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["config"]["seed"] == 7
    assert payload["config"]["threads"] == 1
    assert payload["environment"]["device"] == "cpu"
    assert payload["environment"]["source_sha256"]["torchdoctor/gradients.py"]
    for result in payload["results"].values():
        assert len(result["seconds"]) == 1
        assert result["median_ms_per_step"] > 0


def test_training_error_removes_benchmark_hooks(monkeypatch):
    doctors = []
    original = benchmark.Doctor

    def make_doctor(*args, **kwargs):
        doctor = original(*args, **kwargs)
        doctors.append(doctor)
        return doctor

    def fail(*args, **kwargs):
        raise RuntimeError("training failed")

    monkeypatch.setattr(benchmark, "Doctor", make_doctor)
    monkeypatch.setattr(benchmark, "train_step", fail)
    with pytest.raises(RuntimeError, match="training failed"):
        benchmark.benchmark_once(torch.device("cpu"), "combined-1", 8, 1, 0)
    assert len(doctors) == 1
    assert doctors[0]._attached is False
    assert doctors[0]._optimizer_handles == []
    assert all(not monitor.handles for monitor in doctors[0].monitors.values())
