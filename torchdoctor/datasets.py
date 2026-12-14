
"""Dataset diagnostics performed before model training."""

import hashlib
from collections import Counter

import torch

from .core import Finding, Severity


class DatasetAnalyzer:
    """Analyze dataset samples and labels for common data problems."""

    def __init__(
        self,
        samples=None,
        labels=None,
        allowed_labels=None,
        train_samples=None,
        val_samples=None,
        imbalance_threshold=3.0,
    ):
        self.samples = samples
        self.labels = labels
        self.allowed_labels = allowed_labels
        self.train_samples = train_samples
        self.val_samples = val_samples
        self.imbalance_threshold = imbalance_threshold

        if imbalance_threshold <= 1:
            raise ValueError("imbalance_threshold must be greater than 1.")

        self._validate_lengths()

    def _validate_lengths(self):
        if self.samples is not None and self.labels is not None:
            if len(self.samples) != len(self.labels):
                raise ValueError(
                    "samples and labels must have the same length."
                )

    @staticmethod
    def _sample_key(sample):
        """Convert a sample into a hashable value-based identifier."""

        if isinstance(sample, torch.Tensor):
            sample = sample.detach().cpu().contiguous()
            raw = sample.numpy().tobytes()

            return (
                str(sample.dtype),
                tuple(sample.shape),
                hashlib.sha256(raw).hexdigest(),
            )

        if isinstance(sample, (bytes, bytearray)):
            return hashlib.sha256(sample).hexdigest()

        if isinstance(sample, list):
            return tuple(sample)

        return sample

    def findings(self):
        """Run all available checks and return Finding objects."""
        results = []

        if self.samples is not None:
            results.extend(self._check_duplicates())

        if self.labels is not None:
            labels = self.labels
            if isinstance(labels, torch.Tensor) and labels.ndim == 1:
                # Iterating a tensor yields scalar tensors that hash by identity.
                labels = labels.tolist()
            results.extend(self._check_imbalance(labels))
            results.extend(self._check_labels(labels))

        if self.train_samples is not None and self.val_samples is not None:
            results.extend(self._check_leakage())

        return results

    def _check_duplicates(self):
        keys = [self._sample_key(sample) for sample in self.samples]
        counts = Counter(keys)

        duplicates = {
            sample: count
            for sample, count in counts.items()
            if count > 1
        }

        if not duplicates:
            return []

        duplicate_count = sum(count - 1 for count in duplicates.values())

        return [
            Finding(
                code="duplicate_samples",
                severity=Severity.WARNING,
                step=0,
                message="The dataset contains repeated samples.",
                evidence={
                    "unique_duplicated_samples": len(duplicates),
                    "extra_occurrences": duplicate_count,
                },
                suggestions=[
                    "Inspect repeated samples.",
                    "Check whether duplicates cross dataset splits.",
                ],
            )
        ]

    def _get_valid_labels(self, labels):
        """Return labels eligible for class-distribution analysis."""

        return [
            label
            for label in labels
            if label is not None
            and (
                self.allowed_labels is None
                or label in self.allowed_labels
            )
        ]

    def _check_imbalance(self, labels):
        valid_labels = self._get_valid_labels(labels)
        counts = Counter(valid_labels)

        if not counts:
            return []

        if len(counts) == 1:
            return [
                Finding(
                    code="single_class_dataset",
                    severity=Severity.CRITICAL,
                    step=0,
                    message="The dataset contains only one class.",
                    evidence={
                        "class_counts": dict(counts),
                    },
                    suggestions=[
                        "Check whether other classes were accidentally excluded.",
                        "Verify the dataset loading and filtering process.",
                    ],
                )
            ]

        largest = max(counts.values())
        smallest = min(counts.values())
        ratio = largest / smallest

        if ratio < self.imbalance_threshold:
            return []

        majority_class = max(counts, key=counts.get)
        minority_class = min(counts, key=counts.get)

        return [
            Finding(
                code="class_imbalance",
                severity=Severity.WARNING,
                step=0,
                message="Some classes are significantly more common than others.",
                evidence={
                    "class_counts": dict(counts),
                    "imbalance_ratio": round(ratio, 2),
                    "majority_class": majority_class,
                    "minority_class": minority_class,
                },
                suggestions=[
                    "Inspect the class distribution.",
                    "Consider class weighting or resampling.",
                ],
            )
        ]

    def _check_labels(self, labels):
        invalid = [
            label
            for label in labels
            if label is None
            or (
                self.allowed_labels is not None
                and label not in self.allowed_labels
            )
        ]

        if not invalid:
            return []

        return [
            Finding(
                code="invalid_labels",
                severity=Severity.CRITICAL,
                step=0,
                message="The dataset contains missing or unexpected labels.",
                evidence={
                    "invalid_count": len(invalid),
                    "invalid_values": list(dict.fromkeys(invalid)),
                },
                suggestions=[
                    "Inspect invalid labels.",
                    "Correct or remove samples with invalid labels.",
                ],
            )
        ]

    def _check_leakage(self):
        train = set(
            self._sample_key(sample) for sample in self.train_samples
        )
        validation = set(
            self._sample_key(sample) for sample in self.val_samples
        )

        overlap = train & validation

        if not overlap:
            return []

        return [
            Finding(
                code="data_leakage",
                severity=Severity.CRITICAL,
                step=0,
                message="Some sample identifiers appear in both training and validation sets.",
                evidence={
                    "overlapping_samples": len(overlap),
                },
                suggestions=[
                    "Remove overlapping samples from one split.",
                    "Recheck how the dataset was divided.",
                ],
            )
        ]
