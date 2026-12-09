# Reproducible monitoring benchmarks

Run from the repository root after installing the project (`python -m pip install -e .`).
The harness builds the same seeded MLP and Adam optimizer for each mode, with a
fixed batch of 128 inputs (256 features, 10 output classes). Each repeat creates
a fresh model and optimizer. Warmup runs use that mode's monitors but are excluded
from the timer. CUDA is synchronized immediately before and after timing.

```bash
python -m benchmarks.benchmark_overhead --device cpu --width 512 --steps 100 --warmup 20 --repeats 5 --threads 1 --seed 42 --json benchmarks/results/local_cpu.json
python -m benchmarks.benchmark_overhead --device cuda --width 512 --steps 100 --warmup 20 --repeats 5 --threads 1 --seed 42 --json benchmarks/results/local_cuda_512.json
python -m benchmarks.benchmark_overhead --device cuda --width 4096 --steps 100 --warmup 20 --repeats 5 --threads 1 --seed 42 --json benchmarks/results/local_cuda_4096.json
```

Use `--device cuda:0` to choose a GPU. Invalid device selections and nonpositive
step/repeat/thread counts fail before training. `--warmup 0` is supported for smoke
tests. `--modes baseline gradients` restricts execution; baseline is required and
duplicate modes are rejected. Prefer longer runs for performance conclusions.

## Measurement boundaries

- `baseline`: training without Doctor.
- `gradients` and `updates`: the named monitor, sampled every step.
- `combined-1` / `combined-10`: gradient and update checks every one / ten steps.
- `all-10`: all monitors attached, activations/gradients/updates every ten steps,
  numerics every step. No explicit loss recording is performed in this harness;
  the loss monitor has no automatic hooks.

Timings include zeroing gradients, forward, loss, backward, optimizer step and
monitor hooks. They exclude model construction, report generation, data loading,
explicit loss recording, and monitor removal. This is synthetic float32 training,
not a benchmark of a full data pipeline, AMP, or distributed training.

Execution order rotates between repeats. The summary reports the median elapsed
time divided by step count; overhead compares that median to the baseline median
from the same run. JSON preserves every repeat, min/max, seed, thread settings,
Python/PyTorch/CUDA versions, hardware/OS information, Git revision and tracked
working-tree status, and SHA-256 hashes of package source files. A dirty revision
alone does not identify the measured implementation; inspect the source hashes.
Source hashes are hashes of file bytes and may differ with line-ending conversion.
The CPU thread count defaults to one; this is explicit in every result.

## Recorded measurements: December 9, 2026

Windows, Python 3.12.10, PyTorch 2.11.0+cu128; CUDA runs used one NVIDIA GeForce
RTX 4060 Laptop GPU. Each case used 100 timed steps, 20 warmup steps, five repeats,
seed 42, and one intra-op CPU thread. The six JSON files in `results/` contain
actual local measurements. `before_*` uses the package at Git revision `5ce3ee3`
with the new benchmark harness; `after_*` uses the changed package identified by
its source hashes. Neither set modifies or relies on the pre-existing untracked
`bench_512.txt` / `bench_4096.txt` files.

| Device / width | Mode | Before ms/step | After ms/step | Change |
|---|---|---:|---:|---:|
| cpu_512 | baseline | 6.074 | 6.980 | +14.9% |
| cpu_512 | gradients | 8.250 | 7.149 | -13.3% |
| cpu_512 | updates | 6.988 | 7.187 | +2.9% |
| cpu_512 | combined-1 | 8.769 | 7.842 | -10.6% |
| cpu_512 | combined-10 | 6.522 | 6.998 | +7.3% |
| cpu_512 | all-10 | 8.739 | 8.670 | -0.8% |
| cuda_512 | baseline | 2.546 | 2.242 | -11.9% |
| cuda_512 | gradients | 4.339 | 3.492 | -19.5% |
| cuda_512 | updates | 3.166 | 3.218 | +1.6% |
| cuda_512 | combined-1 | 5.476 | 4.131 | -24.6% |
| cuda_512 | combined-10 | 2.981 | 2.304 | -22.7% |
| cuda_512 | all-10 | 4.405 | 4.341 | -1.5% |
| cuda_4096 | baseline | 4.081 | 4.090 | +0.2% |
| cuda_4096 | gradients | 6.089 | 5.049 | -17.1% |
| cuda_4096 | updates | 6.323 | 6.442 | +1.9% |
| cuda_4096 | combined-1 | 8.572 | 7.274 | -15.1% |
| cuda_4096 | combined-10 | 4.554 | 4.394 | -3.5% |
| cuda_4096 | all-10 | 7.322 | 7.677 | +4.8% |

Negative change means a lower measured median, not a guarantee of speedup.
The CUDA width-4096 gradient mode fell from 6.089 to 5.049 ms/step; combined checks
every step fell from 8.572 to 7.274 ms/step, with nearly unchanged baseline timing.
The same case's update-only and all-monitor modes were 1.9% and 4.8% slower in
these samples. Their repeat ranges overlap; these runs do not establish whether
those differences are noise or a repeatable regression. No across-the-board
performance improvement is claimed.

CPU and small-model CUDA baselines varied substantially between runs. Laptop
power limits, background work, thermal state and clocks were not controlled.
Use the raw ranges and rerun on your workload; particularly small overhead
estimates should not be treated as precise. Fixed seeds reproduce inputs and
initialization, not wall-clock time or cross-version numerical results. These
benchmarks do not enable deterministic algorithms or claim multi-GPU validation.
