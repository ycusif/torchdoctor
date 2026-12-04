
from pathlib import Path

from torchdoctor import DatasetAnalyzer
from torchdoctor.report import (
    render_dataset_report,
    render_html_report,
)


def main():
    # Create 100 sample identifiers.
    samples = [
        f"image_{i:03d}"
        for i in range(1, 101)
    ]

    # Deliberately repeat one sample.
    samples[99] = samples[0]

    # 90 cat samples and 10 dog samples.
    labels = ["cat"] * 90 + ["dog"] * 10

    analyzer = DatasetAnalyzer(
        samples=samples,
        labels=labels,
        allowed_labels=["cat", "dog"],
    )

    findings = analyzer.findings()

    print(render_dataset_report(findings))

    html = render_html_report(findings)

    output_path = Path("dataset_report.html")
    output_path.write_text(html, encoding="utf-8")

    print(f"\nHTML report saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
