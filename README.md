# TorchDoctor

**Training diagnostics and health monitoring for PyTorch models.**

TorchDoctor is a diagnostic toolkit for identifying training problems, monitoring model behavior, and detecting dataset issues during PyTorch development.

It provides model-level monitoring, dataset analysis, and structured reports to help developers identify problems before they become harder to debug.

[![PyPI version](https://badge.fury.io/py/torchdoctor.svg)](https://pypi.org/project/torchdoctor/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-compatible-ee4c2c)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Links:** [PyPI](https://pypi.org/project/torchdoctor/) · [GitHub](https://github.com/ycusif/torchdoctor) · [Live Demo](https://torchdoctor.streamlit.app)

---

## Features

### Model diagnostics

TorchDoctor provides a unified `Doctor` interface that attaches monitoring tools to a PyTorch model and optimizer.

- **Activation monitoring:** Detect abnormal activation behavior.
- **Gradient monitoring:** Inspect gradient health.
- **Weight update monitoring:** Track optimizer-driven parameter updates.
- **Loss monitoring:** Record training and validation losses.
- **Numerical stability checks:** Detect non-finite numerical values.
- **Optimizer-step tracking:** Automatically track optimizer steps through hooks.

### Dataset diagnostics

`DatasetAnalyzer` checks dataset-level problems, including:

- Duplicate sample detection.
- Class imbalance detection.
- Invalid label detection.
- Train/validation leakage detection.

### Reporting

- Structured diagnostic findings.
- INFO, WARNING, and CRITICAL severity levels.
- Plain-text reports.
- Interactive HTML reports.
- Evidence and suggested corrective actions.

---

## Installation

Install TorchDoctor from PyPI:

```bash
pip install torchdoctor
```

PyTorch must also be installed. Follow the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/) for your environment.

## Quick Start

Attach TorchDoctor to a model and optimizer:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchdoctor import Doctor

# Create a model.
model = nn.Sequential(
    nn.Linear(10, 32),
    nn.ReLU(),
    nn.Linear(32, 2)
)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Attach diagnostic monitors.
doctor = Doctor(model, optimizer, every=10)
doctor.attach()

# Example training loop.
for step in range(100):
    x = torch.randn(32, 10)
    y = torch.randint(0, 2, (32,))

    optimizer.zero_grad()

    predictions = model(x)
    loss = F.cross_entropy(predictions, y)

    loss.backward()
    optimizer.step()

    doctor.record_loss(train=loss.detach())

# Inspect training health.
print(doctor.health())
print(doctor.report())

# Remove monitoring hooks.
doctor.remove()
```

`every` controls the monitoring frequency for activation, gradient, and weight-update checks. Loss and numerical monitoring use their own configured frequencies.

With an optimizer attached, the clock counts completed `optimizer.step()` calls.
Training losses and gradients use zero-based update numbers. Call
`doctor.record_loss(train=loss)`
either before `optimizer.step()` or afterward, before the next training-mode
`model(...)` call. Both orders now sample and label the first update as step 0,
even though the clock reads 1 after the update. Earlier versions used step 1
for that post-update loss, shifting which losses were sampled.

Each sampled call keeps a separate observation, including during gradient
accumulation. Automatic before-step attribution assumes each batch calls the
root model in training mode. TorchDoctor cannot distinguish training in
`model.eval()` mode from validation, so those forwards preserve the previous
update. In that case, record training loss immediately after `optimizer.step()`.
Calling `model.forward()` directly bypasses the hook. An extra training-mode
`model(...)` call starts the next update, so delayed losses can be misattributed.

Validation losses are always recorded at the current clock value. Overfitting
comparisons use the last five available finite training losses at each validation,
including a sampled training loss supplied in the same call.

You can also use `Doctor` as a context manager to ensure monitoring hooks are removed when the block exits:

```python
with Doctor(model, optimizer) as doctor:
    # Your training loop here.
    ...
    print(doctor.report())
```

**Note:** If no optimizer is supplied, gradient and weight-update monitoring are disabled. In that configuration, call `doctor.step()` once per training iteration to advance the diagnostic clock.

---

## Dataset Analysis

Use `DatasetAnalyzer` to inspect sample identifiers and labels.

```python
from torchdoctor import DatasetAnalyzer
from torchdoctor.report import (
    render_dataset_report,
    render_html_report,
)

samples = [
    f"image_{i:03d}"
    for i in range(100)
]

labels = ["cat"] * 90 + ["dog"] * 10

analyzer = DatasetAnalyzer(
    samples=samples,
    labels=labels,
    allowed_labels=["cat", "dog"],
)

findings = analyzer.findings()

# Print a dataset report.
print(render_dataset_report(findings))

# Generate an HTML report.
html = render_html_report(findings)

with open("dataset_report.html", "w", encoding="utf-8") as file:
    file.write(html)
```

The analyzer returns structured findings that can be inspected programmatically or passed to the reporting utilities.

---

## Reports

TorchDoctor supports both terminal and HTML reporting.

### Plain-text report

```python
print(doctor.report())
```

### HTML report

```python
from torchdoctor.report import render_html_report

html = render_html_report(doctor.findings())

with open("training_report.html", "w", encoding="utf-8") as file:
    file.write(html)
```

The HTML report provides interactive filtering, search, severity summaries, evidence, and suggested corrective actions.

---

## Interactive Demo

Try TorchDoctor without setting up a local environment:

**[Open the TorchDoctor Live Demo](https://torchdoctor.streamlit.app)**

The demo includes four diagnostic scenarios:

1. Healthy training.
2. Exploding gradients.
3. Numerical instability.
4. Dataset problems.

Each scenario demonstrates diagnostic findings and report generation.

---

## Project Structure

```text
torchdoctor/
├── torchdoctor/
│   ├── __init__.py
│   ├── activations.py
│   ├── core.py
│   ├── datasets.py
│   ├── doctor.py
│   ├── gradients.py
│   ├── losses.py
│   ├── numerics.py
│   ├── report.py
│   └── updates.py
│
├── examples/
│   ├── amp_check.py
│   ├── amp_overflow_check.py
│   ├── dataset_check.py
│   ├── hook_test.py
│   └── train_cnn.py
│
├── demo/
│   └── app.py
│
├── tests/
├── LICENSE
└── README.md
```

---

## Limitations

- TorchDoctor is a diagnostic aid, not an automatic training repair system.
- Findings should be interpreted in the context of the model, dataset, and training configuration.
- Gradient and weight-update monitoring require an optimizer to be supplied to `Doctor`.
- Dataset analysis depends on the sample identifiers and labels provided by the user.

---

## Monitoring behavior and performance

Gradient checks run immediately before `optimizer.step()`, so they see accumulated
and already-clipped gradients. Sparse gradients are skipped. Real half/bfloat16
gradients are reduced in float32; float64 and complex gradients retain their
precision. Update checks inspect floating-point weight tensors with gradients
and more than one dimension; biases and complex weights are excluded.

Scalar statistics are batched by device and dtype before transfer to the CPU.
This avoids stacking tensors on different devices and preserves float64 and
integer precision. CPU, single-CUDA-device, and mixed CPU/CUDA regression tests
are included. **Multi-GPU execution has not been verified** on the development
machine; the two-GPU test skips unless two CUDA devices are available. Distributed
training and compiled models are not validated by these tests.

`every=10` samples activations, gradients and updates every ten optimizer steps.
Numerical checks still run every step by default. To sample those too:

```python
doctor = Doctor(model, optimizer, every=10,
                options={"numerics": {"every": 10}})
```

Sampling can miss transient problems. Update snapshots temporarily consume memory
proportional to eligible weights. Numerical checks retain detached input storage
until `step()` or `findings()` resolves pending checks; `remove()` releases it.
Use the context manager to clean up after training errors. Removing a monitor
discards unfinished checks and snapshots, while completed history remains.

With AMP, when the scaler skips the `optimizer.step()` call, the clock stays
unchanged and gradient/update checks do not run. Resolve pending numerical
observations with `doctor.findings()` when inspecting such a skipped step.
Some fused optimizers still run their step hooks when overflow prevents a
parameter update. In this case, the diagnostic clock advances and sampling can
shift. This is a known limitation that the loss attribution fix does not address.

Input attribution uses detached references, so later in-place mutations can
affect reported input finiteness. Numerical output checks currently inspect
floating-point tensors, not complex outputs. Functional operations outside
leaf modules are not hooked.

## Tests and reproducible benchmarks

From the repository root, with the intended Python environment active:

```bash
python -m pip install -e ".[test]"
python -m playwright install chromium
python -m pytest -q
python -m benchmarks.benchmark_overhead --device cpu --width 512 --steps 100 --warmup 20 --repeats 5 --threads 1 --seed 42 --json benchmarks/results/local_cpu.json
```

On Windows without an activated environment, substitute
`.\.venv\Scripts\python.exe` for `python`. CUDA tests skip when CUDA is unavailable;
browser tests skip locally if Chromium cannot start. Set
`TORCHDOCTOR_REQUIRE_BROWSER=1` to require browser tests; CI does this and runs
Python 3.10, 3.12 and 3.13. Timing is not a CI pass/fail threshold.

See [the benchmark guide](benchmarks/README.md) for CUDA commands, measurement
boundaries, raw before/after results, and limitations. See
[the verification report](docs/verification-2026-12-09.md) for this change's
validation evidence.

---

## Contributing

Contributions, bug reports, and feature suggestions are welcome.

1. Fork the repository.
2. Create a branch for your changes.
3. Submit a pull request with a clear description of the changes.

Repository: https://github.com/ycusif/torchdoctor

## License

TorchDoctor is released under the [MIT License](LICENSE).
