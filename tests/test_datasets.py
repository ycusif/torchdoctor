
import pytest

from torchdoctor.core import Severity
from torchdoctor.datasets import DatasetAnalyzer


def test_duplicate_samples_detected():
    analyzer = DatasetAnalyzer(
        samples=["img1", "img2", "img1", "img3", "img2"]
    )

    findings = analyzer.findings()

    assert len(findings) == 1
    assert findings[0].code == "duplicate_samples"
    assert findings[0].evidence["unique_duplicated_samples"] == 2
    assert findings[0].evidence["extra_occurrences"] == 2


def test_no_duplicates():
    analyzer = DatasetAnalyzer(
        samples=["img1", "img2", "img3"]
    )

    assert analyzer.findings() == []


def test_class_imbalance_detected():
    analyzer = DatasetAnalyzer(
        labels=["cat"] * 90 + ["dog"] * 10
    )

    findings = analyzer.findings()

    imbalance = next(
        f for f in findings if f.code == "class_imbalance"
    )

    assert imbalance.severity == Severity.WARNING
    assert imbalance.evidence["imbalance_ratio"] == 9.0


def test_balanced_classes():
    analyzer = DatasetAnalyzer(
        labels=["cat"] * 50 + ["dog"] * 50
    )

    assert analyzer.findings() == []


def test_invalid_labels_detected():
    analyzer = DatasetAnalyzer(
        labels=["cat", "dog", None, "bird"],
        allowed_labels=["cat", "dog"],
    )

    findings = analyzer.findings()

    invalid = next(
        f for f in findings if f.code == "invalid_labels"
    )

    assert invalid.severity == Severity.CRITICAL
    assert invalid.evidence["invalid_count"] == 2


def test_data_leakage_detected():
    analyzer = DatasetAnalyzer(
        train_samples=["img1", "img2", "img3"],
        val_samples=["img3", "img4"],
    )

    findings = analyzer.findings()

    leakage = next(
        f for f in findings if f.code == "data_leakage"
    )

    assert leakage.severity == Severity.CRITICAL
    assert leakage.evidence["overlapping_samples"] == 1


def test_no_data_leakage():
    analyzer = DatasetAnalyzer(
        train_samples=["img1", "img2"],
        val_samples=["img3", "img4"],
    )

    assert analyzer.findings() == []


def test_mismatched_sample_and_label_lengths():
    with pytest.raises(ValueError):
        DatasetAnalyzer(
            samples=["img1", "img2"],
            labels=["cat"],
        )


def test_invalid_imbalance_threshold():
    with pytest.raises(ValueError):
        DatasetAnalyzer(imbalance_threshold=1.0)

def test_single_class_dataset_detected():
    analyzer = DatasetAnalyzer(
        labels=["cat", "cat", "cat", "cat"]
    )

    findings = analyzer.findings()

    single_class = next(
        f for f in findings if f.code == "single_class_dataset"
    )

    assert single_class.severity == Severity.CRITICAL


def test_duplicate_tensors_detected():
    import torch

    first = torch.tensor([1.0, 2.0, 3.0])
    second = torch.tensor([1.0, 2.0, 3.0])
    third = torch.tensor([4.0, 5.0, 6.0])

    analyzer = DatasetAnalyzer(
        samples=[first, second, third]
    )

    findings = analyzer.findings()

    duplicate = next(
        f for f in findings if f.code == "duplicate_samples"
    )

    assert duplicate.evidence["unique_duplicated_samples"] == 1
    assert duplicate.evidence["extra_occurrences"] == 1
