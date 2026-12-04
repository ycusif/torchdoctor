# TorchDoctor

**Training diagnostics and health monitoring for PyTorch models.**

TorchDoctor is a diagnostic toolkit for identifying training problems and dataset issues.

## Features

### Model diagnostics
- Activation monitoring
- Gradient health checks
- Weight update monitoring
- Training and validation loss monitoring
- Numerical stability checks
- Automatic optimizer-step tracking

### Dataset diagnostics
- Duplicate sample detection
- Class imbalance detection
- Invalid label detection
- Train/validation leakage detection

### Reporting
- Structured diagnostic findings
- INFO, WARNING, and CRITICAL severity levels
- Plain-text reports
- Interactive HTML reports
- Evidence and suggested corrective actions

## Installation

```bash
pip install torchdoctor
