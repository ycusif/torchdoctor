
"""Measure training hook overhead with repeatable CPU/CUDA workloads."""

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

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
    "all-10": (["activations", "gradients", "updates", "losses", "numerics"], 10),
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


def benchmark_once(device, mode, width, steps, warmup, seed=42):
    torch.manual_seed(seed)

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


def summarize(timings, steps):
    """Keep raw repeats alongside median and range; no timing thresholds."""
    baseline = statistics.median(timings["baseline"])
    return {
        mode: {
            "seconds": values,
            "median_ms_per_step": statistics.median(values) / steps * 1000,
            "min_ms_per_step": min(values) / steps * 1000,
            "max_ms_per_step": max(values) / steps * 1000,
            "overhead_percent": (statistics.median(values) / baseline - 1) * 100,
        }
        for mode, values in timings.items()
    }


def metadata(device):
    root = Path(__file__).resolve().parents[1]

    def git(*args):
        try:
            return subprocess.check_output(
                ["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL,
                timeout=10,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    return {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "git_revision": git("rev-parse", "HEAD"),
        "git_status": git("status", "--short", "--untracked-files=no"),
        "source_sha256": {
            str(path.relative_to(root)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((root / "torchdoctor").glob("*.py"))
        },
    }


def main(argv=None):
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

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1,
                        help="PyTorch intra-op CPU threads (default: 1).")
    parser.add_argument("--json", type=Path, dest="json_path",
                        help="Write raw repeats, summaries and environment metadata.")
    parser.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    args = parser.parse_args(argv)

    if args.threads < 1:
        parser.error("threads must be at least 1")
    if "baseline" not in args.modes or len(set(args.modes)) != len(args.modes):
        parser.error("modes must include baseline and contain no duplicates")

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

    torch.set_num_threads(args.threads)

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
    print(f"Seed: {args.seed}; CPU threads: {args.threads}")
    print()

    timings = {mode: [] for mode in args.modes}

    # Rotate execution order between repeats to reduce ordering bias.
    modes = list(args.modes)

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
                seed=args.seed,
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

    if args.json_path is not None:
        payload = {
            "schema_version": 1,
            "environment": metadata(device),
            "config": {
                "width": args.width, "batch_size": 128, "steps": args.steps,
                "warmup": args.warmup, "repeats": args.repeats,
                "seed": args.seed, "threads": args.threads, "modes": modes,
            },
            "results": summarize(timings, args.steps),
        }
        args.json_path.parent.mkdir(parents=True, exist_ok=True)
        args.json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"\nJSON written to {args.json_path}")


if __name__ == "__main__":
    main()
