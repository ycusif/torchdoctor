
"""Measure TorchDoctor gradient and update monitoring overhead."""

import argparse
import statistics
import time

import torch
import torch.nn as nn

from torchdoctor import Doctor


class BenchmarkModel(nn.Module):
    def __init__(self, width=512):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(256, width),
            nn.ReLU(),
            nn.Linear(width, width // 2),
            nn.ReLU(),
            nn.Linear(width // 2, 10),
        )

    def forward(self, x):
        return self.network(x)


MODES = {
    "baseline": (None, 1),
    "gradients": (["gradients"], 1),
    "updates": (["updates"], 1),
    "combined-1": (["gradients", "updates"], 1),
    "combined-10": (["gradients", "updates"], 10),
}


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_step(model, optimizer, criterion, inputs, targets):
    optimizer.zero_grad(set_to_none=True)

    predictions = model(inputs)
    loss = criterion(predictions, targets)

    loss.backward()
    optimizer.step()


def benchmark_once(device, mode, width, steps, warmup):
    torch.manual_seed(42)

    model = BenchmarkModel(width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    inputs = torch.randn(128, 256, device=device)
    targets = torch.randint(0, 10, (128,), device=device)

    checks, interval = MODES[mode]

    doctor = None

    if checks is not None:
        doctor = Doctor(
            model,
            optimizer,
            every=interval,
            checks=checks,
        )
        doctor.attach()

    try:
        for _ in range(warmup):
            train_step(
                model, optimizer, criterion, inputs, targets
            )

        synchronize(device)

        start = time.perf_counter()

        for _ in range(steps):
            train_step(
                model, optimizer, criterion, inputs, targets
            )

        synchronize(device)

        elapsed = time.perf_counter() - start

        return elapsed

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

    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=5)

    args = parser.parse_args()

    if args.width < 2:
        parser.error("width must be at least 2")

    if args.steps < 1 or args.warmup < 0 or args.repeats < 1:
        parser.error("invalid benchmark parameters")

    try:
        device = torch.device(args.device)
    except (RuntimeError, ValueError):
        parser.error(f"invalid device: {args.device}")

    if device.type not in ("cpu", "cuda"):
        parser.error("only CPU and CUDA are supported")

    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    if device.type == "cuda":
        if device.index is not None:
            if device.index >= torch.cuda.device_count():
                parser.error("CUDA device does not exist")

        print(f"GPU: {torch.cuda.get_device_name(device)}")
    else:
        print(f"Device: {device}")

    print(f"Model width: {args.width}")
    print(f"Steps: {args.steps}")
    print(f"Warmup: {args.warmup}")
    print(f"Repeats: {args.repeats}")
    print()

    timings = {mode: [] for mode in MODES}

    # Rotate execution order between repeats to reduce ordering bias.
    modes = list(MODES)

    for repeat in range(args.repeats):
        shift = repeat % len(modes)
        ordered_modes = modes[shift:] + modes[:shift]

        for mode in ordered_modes:
            elapsed = benchmark_once(
                device=device,
                mode=mode,
                width=args.width,
                steps=args.steps,
                warmup=args.warmup,
            )

            timings[mode].append(elapsed)

    results = {
        mode: statistics.median(values)
        for mode, values in timings.items()
    }

    baseline = results["baseline"]

    print()
    print(
        f"{'Mode':<16}"
        f"{'ms/step':>12}"
        f"{'Added ms':>12}"
        f"{'Overhead':>12}"
    )

    print("-" * 52)

    for mode in modes:
        elapsed = results[mode]

        ms_per_step = elapsed / args.steps * 1000
        added_ms = (elapsed - baseline) / args.steps * 1000
        overhead = (elapsed / baseline - 1) * 100

        print(
            f"{mode:<16}"
            f"{ms_per_step:>12.3f}"
            f"{added_ms:>12.3f}"
            f"{overhead:>11.1f}%"
        )

    print("\nIndividual repeat timings (seconds):")

    for mode in modes:
        values = ", ".join(f"{v:.3f}" for v in timings[mode])
        print(f"{mode:<16} {values}")


if __name__ == "__main__":
    main()
