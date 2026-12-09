# Verification report — December 9, 2026

## Starting state and environment

- Confirmed workspace: `C:\Users\Lenovo\Downloads\torchdoctor`.
- PowerShell worked. The project interpreter was `.venv\Scripts\python.exe`;
  the bare `python` command resolved to a Windows application alias.
- Fetched `origin`; local `main` and `origin/main` were identical at
  `5ce3ee3a6afcef0fb1c9cea5e94cf0434394553a` (zero commits ahead/behind).
- Existing untracked `bench_512.txt` and `bench_4096.txt` were preserved and were
  not used as evidence or added to the improvement commit.
- Windows 11; Python 3.12.10; PyTorch 2.11.0+cu128; one NVIDIA GeForce RTX 4060
  Laptop GPU. No second GPU was available.

## Changes and regression review

1. Scalar transfers group by device and dtype and restore original ordering.
   This handles mixed CPU/CUDA data without cross-device stacking, reduces
   transfers, and avoids losing large integer precision through float promotion.
2. Gradient collection batches norm/absolute-maximum transfers. For real tensors,
   the absolute maximum also supplies the non-finite check, removing a full tensor
   scan and boolean allocation. Complex gradients retain both components and use
   an explicit finiteness check. Low precision real gradients reduce in float32;
   float64 stays float64. Global norm aggregation uses `math.hypot` to avoid
   Python overflow when squaring a large finite norm.
3. Update ratios preserve float64 precision. Snapshots are released before
   reduction so failures do not leave them on the monitor; removal also clears
   interrupted snapshots. Device/dtype/shape changes between hooks are skipped.
4. Numerical checks now handle mixed-device nested output flags consistently,
   include standalone leaf models as `<root>`, and discard pending detached input
   references on removal. Completed findings remain available after removal.
5. The benchmark CLI supports explicit seed/thread control, mode selection, JSON
   raw samples, medians/ranges, hardware/software metadata and package hashes.
   An all-monitor attachment mode supplements the existing modes.
6. Documentation describes sampling, memory lifetime, AMP skipped steps,
   supported measurement boundaries, testing and benchmark reproduction.
7. GitHub Actions now runs Python 3.10/3.12/3.13, requires Chromium tests to start,
   and exercises the CPU benchmark CLI. These CI environments were not installed
   locally; their results must be read from the actual GitHub run.

The regression tests cover CPU/CUDA precision, NaN/Inf (including complex
components), huge gradients, mixed-device collections, sparse/missing gradients,
low-precision reduction, interrupted-step cleanup, standalone numerical checks,
and exact preservation of trained parameters with monitoring attached. Benchmark
CLI tests cover argument validation, actual timing/JSON output, summary arithmetic
and cleanup when training fails. No performance threshold is asserted in tests.

## Tests and build results

Baseline suite, before package changes: **202 passed in 11.78 seconds**.

The first baseline attempt had 195 passes and seven setup errors caused by the
sandbox denying pytest's temporary-directory access. Rerunning with the required
filesystem/process access resolved those environmental errors; no test was hidden.
New regression tests then reproduced the identified defects before the fixes.
One test fixture initially used a reserved module name and was corrected before
confirming the mixed-device failure. A later bfloat16 test expectation was changed
to compare against a float32 reduction of the actual quantized tensor.

Final full local suite:

```text
.\.venv\Scripts\python.exe -m pytest -q -ra
255 passed, 1 skipped in 12.19s
SKIPPED: test_gradient_collection_across_two_gpus — Requires two CUDA GPUs
```

All seven browser behavior tests ran, along with CPU, single-GPU CUDA and mixed
CPU/CUDA tests. The prior full run also required browser startup explicitly via
`TORCHDOCTOR_REQUIRE_BROWSER=1`; its only failures were the bfloat16 test
expectations described above. Monitoring preserved final weights bit-for-bit
against an unmonitored three-step Adam reference on both CPU and CUDA.

```text
.\.venv\Scripts\python.exe -m pip wheel . --no-deps --no-build-isolation --wheel-dir dist
Successfully built torchdoctor
```

The first wheel attempt built successfully but could not copy into `dist` under
the sandbox. The completed rerun produced `torchdoctor-0.1.1-py3-none-any.whl`.
No package version bump or PyPI publication is included. `git diff --check` passed.

## Benchmarks

Six runs (before/after × CPU width 512, CUDA width 512, CUDA width 4096) used seed
42, batch size 128, 100 timed steps, 20 warmup steps, five repeats and one intra-op
CPU thread. Raw samples and source hashes are committed under `benchmarks/results`.
See [the benchmark guide](../benchmarks/README.md) for commands, all modes, full
results and measurement boundaries.

The larger CUDA case had a nearly unchanged baseline (4.081 → 4.090 ms/step):

| Mode | Before ms/step | After ms/step | Median change |
|---|---:|---:|---:|
| Gradients each step | 6.089 | 5.049 | -17.1% |
| Gradients + updates each step | 8.572 | 7.274 | -15.1% |
| Gradients + updates every 10 steps | 4.554 | 4.394 | -3.5% |
| Updates each step | 6.323 | 6.442 | +1.9% |
| All monitors attached | 7.322 | 7.677 | +4.8% |

The slower modes have overlapping repeat ranges. A repeatable regression or
improvement for those modes is not established by these measurements. CPU and
small CUDA baseline variation was substantial, so their changes should be treated
cautiously. No general speedup guarantee is made.

## Limitations and publication status

- **Multi-GPU support is not verified.** The two-GPU test is present but skipped.
- DDP/FSDP, compiled training, end-to-end AMP, other accelerators and all supported
  PyTorch versions were not validated in this local run.
- PyTorch's individual tensor reductions can still overflow at extreme values;
  the Python global-norm aggregation fix does not make every reduction overflow-proof.
- Numerical checks inspect floating-point outputs, not complex outputs, and
  deferred input attribution can reflect later in-place mutation.
- Sparse gradients and complex update ratios remain outside those monitors'
  measured scope. Sampling can miss problems between observations.
- Laptop thermals, power state and background workload were not controlled.
  Benchmarks exclude data loading, report rendering and explicit loss recording.
- This report records local verification before commit/push. The delivery message
  records the resulting commit, confirmed remote status and observed CI status.
