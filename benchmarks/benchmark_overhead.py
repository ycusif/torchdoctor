
"""Measure TorchDoctor training overhead against an unmonitored baseline."""

import argparse
import statistics
import time

import torch
import torch.nn as nn

from torchdoctor import Doctor


class BenchmarkModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.network(x)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_step(model, optimizer, criterion, inputs, targets, doctor=None):
    optimizer.zero_grad(set_to_none=True)

    predictions = model(inputs)
    loss = criterion(predictions, targets)

    loss.backward()
    optimizer.step()

    if doctor is not None:
        doctor.record_loss(train=loss)


def benchmark_once(device, mode, steps, warmup):
    torch.manual_seed(42)

    model = BenchmarkModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    inputs = torch.randn(128, 256, device=device)
    targets = torch.randint(0, 10, (128,), device=device)

    doctor = None

    if mode != "baseline":
        interval = 1 if mode == "every-1" else 10

        options = {
            name: {"every": interval}
            for name in (
                "activations",
                "gradients",
                "updates",
                "losses",
                "numerics",
            )
        }

        doctor = Doctor(
            model,
            optimizer,
            every=interval,
            options=options,
        )
        doctor.attach()

    try:
        for _ in range(warmup):
            train_step(
                model, optimizer, criterion, inputs, targets, doctor
            )

        synchronize(device)
        start = time.perf_counter()

        for _ in range(steps):
            train_step(
                model, optimizer, criterion, inputs, targets, doctor
            )

        synchronize(device)
        return time.perf_counter() - start

    finally:
        if doctor is not None:
            doctor.remove()


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark TorchDoctor monitoring overhead."
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    if args.steps < 1 or args.warmup < 0 or args.repeats < 1:
        parser.error(
            "steps and repeats must be positive; warmup cannot be negative"
        )

    try:
        device = torch.device(args.device)
    except (RuntimeError, ValueError):
        parser.error(f"invalid device: {args.device}")

    if device.type not in ("cpu", "cuda"):
        parser.error("only CPU and CUDA devices are supported")

    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")

    if device.type == "cuda" and device.index is not None:
        if device.index >= torch.cuda.device_count():
            parser.error(f"CUDA device {device.index} does not exist")

    modes = ("baseline", "every-1", "every-10")
    results = {}

    print(f"Device: {device}")
    print(f"Steps per run: {args.steps}")
    print(f"Warmup steps: {args.warmup}")
    print(f"Repeats: {args.repeats}\n")

    for mode in modes:
        timings = []

        for _ in range(args.repeats):
            elapsed = benchmark_once(
                device, mode, args.steps, args.warmup
            )
            timings.append(elapsed)

        median_time = statistics.median(timings)

        results[mode] = {
            "seconds": median_time,
            "steps_per_second": args.steps / median_time,
        }

    baseline = results["baseline"]["seconds"]

    print(f"{'Mode':<15} {'Time (s)':>12} {'Steps/s':>12} {'Overhead':>12}")
    print("-" * 55)

    for mode in modes:
        result = results[mode]
        overhead = (result["seconds"] / baseline - 1) * 100

        print(
            f"{mode:<15} "
            f"{result['seconds']:>12.3f} "
            f"{result['steps_per_second']:>12.2f} "
            f"{overhead:>11.1f}%"
        )


if __name__ == "__main__":
    main()
