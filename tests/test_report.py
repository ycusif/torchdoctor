
from torchdoctor.core import Finding, Severity
from torchdoctor.report import render_dataset_report


def test_empty_dataset_report():
    report = render_dataset_report([])

    assert "Dataset health: GOOD" in report
    assert "No dataset problems detected." in report


def test_warning_dataset_report():
    finding = Finding(
        code="class_imbalance",
        severity=Severity.WARNING,
        step=0,
        message="Classes are imbalanced.",
        evidence={"imbalance_ratio": 9.0},
        suggestions=["Consider class weighting."],
    )

    report = render_dataset_report([finding])

    assert "Dataset health: WARNING" in report
    assert "[WARN] class_imbalance" in report


def test_critical_dataset_report():
    finding = Finding(
        code="data_leakage",
        severity=Severity.CRITICAL,
        step=0,
        message="Training and validation samples overlap.",
    )

    report = render_dataset_report([finding])

    assert "Dataset health: CRITICAL" in report
    assert "[CRIT] data_leakage" in report


def test_dataset_report_contains_evidence_and_suggestions():
    finding = Finding(
        code="duplicate_samples",
        severity=Severity.WARNING,
        step=0,
        message="Repeated samples detected.",
        evidence={"extra_occurrences": 3},
        suggestions=["Inspect repeated samples."],
    )

    report = render_dataset_report([finding])

    assert "extra_occurrences=3" in report
    assert "Inspect repeated samples." in report
