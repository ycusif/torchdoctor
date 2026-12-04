
"""Tests for the standalone HTML diagnostics report (no browser required)."""

import re
from html.parser import HTMLParser
from types import SimpleNamespace

import pytest

from torchdoctor.core import Severity
from torchdoctor import report
from torchdoctor.report import (
    health_of,
    render_dataset_report,
    render_html_report,
)


def make_finding(
    severity=Severity.WARNING,
    code="CLASS_IMBALANCE",
    message="Class 3 has 2% of samples.",
    evidence=None,
    suggestions=None,
    **optional,
):
    """Build a finding exposing the attributes the renderers read.

    Optional attributes (layer, step, last_step, occurrences) are only set
    when passed, so tests can also exercise findings that lack them.
    """
    return SimpleNamespace(
        severity=severity,
        code=code,
        message=message,
        evidence=evidence if evidence is not None else {},
        suggestions=suggestions if suggestions is not None else [],
        **optional,
    )


class _Collector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []
        self.attrs = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attrs.append((tag, dict(attrs)))


def parse(html):
    collector = _Collector()
    collector.feed(html)
    return collector


def count_of(html, css):
    match = re.search(rf'data-count="{css}">(\d+)<', html)
    assert match, f"no {css} count rendered"
    return int(match.group(1))


def finding_codes_in_order(html):
    return re.findall(r'class="f-code">([^<]*)<', html)


# --- health states ---------------------------------------------------------


@pytest.mark.parametrize(
    "findings, expected",
    [
        ([], "GOOD"),
        ([make_finding(Severity.INFO)], "GOOD"),
        ([make_finding(Severity.WARNING)], "WARNING"),
        ([make_finding(Severity.INFO), make_finding(Severity.WARNING)], "WARNING"),
        ([make_finding(Severity.WARNING), make_finding(Severity.CRITICAL)], "CRITICAL"),
    ],
)
def test_health_state_is_rendered(findings, expected):
    html = render_html_report(findings)

    assert health_of(findings) == expected
    assert f'class="panel health {expected.lower()}"' in html
    assert f'<div class="health-value">{expected}</div>' in html


# --- counts, sorting, multiple findings -----------------------------------


def test_counts_and_distribution_match_findings():
    findings = [
        make_finding(Severity.INFO, "NOTE_ONE"),
        make_finding(Severity.CRITICAL, "BAD_ONE"),
        make_finding(Severity.WARNING, "WARN_ONE"),
        make_finding(Severity.WARNING, "WARN_TWO"),
    ]

    html = render_html_report(findings)

    assert count_of(html, "critical") == 1
    assert count_of(html, "warning") == 2
    assert count_of(html, "info") == 1
    assert html.count('<li class="finding ') == 4
    assert "Distinct checks flagged" in html
    assert '<span class="pct">25%</span>' in html
    assert '<span class="pct">50%</span>' in html
    assert 'aria-label="1 critical, 2 warning, 1 info"' in html


def test_findings_sorted_most_severe_first_and_stable():
    findings = [
        make_finding(Severity.INFO, "A_INFO"),
        make_finding(Severity.WARNING, "B_WARN_FIRST"),
        make_finding(Severity.CRITICAL, "C_CRIT"),
        make_finding(Severity.WARNING, "D_WARN_SECOND"),
    ]

    codes = finding_codes_in_order(render_html_report(findings))

    assert codes == ["C_CRIT", "B_WARN_FIRST", "D_WARN_SECOND", "A_INFO"]


def test_critical_and_warning_open_by_default_info_collapsed():
    html = render_html_report([
        make_finding(Severity.CRITICAL, "CRIT_X"),
        make_finding(Severity.INFO, "INFO_X"),
    ])

    rows = {
        row.split('class="f-code">')[1].split("<")[0]: row
        for row in html.split('<li class="finding ')[1:]
    }

    assert "<details open>" in rows["CRIT_X"]
    assert "<details>" in rows["INFO_X"]


def test_accepts_any_iterable_of_findings():
    html = render_html_report(iter([make_finding()]))
    assert html.count('<li class="finding ') == 1


# --- empty / error-free state ---------------------------------------------


def test_empty_findings_show_error_free_state():
    html = render_html_report([])

    assert "No dataset issues detected" in html
    assert "does not guarantee" in html
    assert count_of(html, "critical") == count_of(html, "warning") == 0
    assert count_of(html, "info") == 0
    assert '<li class="finding ' not in html
    assert "dist-bar" not in html.split("</style>")[1]
    assert "data-explorer" not in html.split("</style>")[1].split("<script>")[0]
    assert 'class="health-value">GOOD<' in html


def test_all_content_is_server_rendered_with_no_loading_state():
    html = render_html_report([make_finding(message="visible without JS")])
    body = html.split("</style>")[1].split("<script>")[0]

    assert "visible without JS" in body
    assert "loading" not in body.lower()
    assert "fetch(" not in html and "XMLHttpRequest" not in html


# --- search and filter hooks ----------------------------------------------


def test_rows_carry_severity_and_search_text_for_the_explorer():
    html = render_html_report([
        make_finding(
            Severity.CRITICAL,
            "TRAIN_TEST_LEAKAGE",
            "Samples overlap.",
            evidence={"duplicate_samples": 412},
            suggestions=["Deduplicate the validation split."],
        )
    ])

    assert 'data-severity="critical"' in html
    haystack = re.search(r'data-search-text="([^"]*)"', html).group(1)

    for needle in (
        "train_test_leakage",
        "train test leakage",
        "samples overlap",
        "duplicate_samples",
        "412",
        "deduplicate the validation split",
        "crit",
    ):
        assert needle in haystack


def test_toolbar_is_hidden_until_javascript_enables_it():
    html = render_html_report([make_finding()])

    assert "data-toolbar hidden" in html
    assert 'type="search"' in html
    assert 'for="finding-search"' in html
    assert 'aria-live="polite"' in html


def test_severity_filter_buttons_disable_empty_levels():
    html = render_html_report([make_finding(Severity.WARNING)])

    assert re.search(r'data-filter="critical"[^>]*disabled', html)
    assert not re.search(r'data-filter="warning"[^>]*disabled', html)


# --- evidence and suggestions ---------------------------------------------


def test_evidence_split_into_measured_and_thresholds():
    html = render_html_report([make_finding(evidence={
        "minority_share": 0.0213456,
        "n_classes": 10,
        "imbalance_threshold": 0.05,
    })])

    assert "<h3>Measured values</h3>" in html
    assert "<h3>Configured thresholds</h3>" in html
    assert "<dt>minority_share</dt><dd>0.02135</dd>" in html
    assert "<dt>n_classes</dt><dd>10</dd>" in html

    measured, thresholds = html.split("<h3>Configured thresholds</h3>")

    assert "imbalance_threshold" not in measured.split("<h3>Measured values</h3>")[1]
    assert "<dt>imbalance_threshold</dt><dd>0.05</dd>" in thresholds


def test_all_suggestions_rendered_without_truncation():
    suggestions = [f"Action {i}" for i in range(6)]
    html = render_html_report([make_finding(suggestions=suggestions)])

    assert "<h3>Recommended actions</h3>" in html

    for text in suggestions:
        assert f"<li>{text}</li>" in html


def test_missing_evidence_and_suggestions_omit_their_sections():
    for evidence, suggestions in (({}, []), (None, None)):
        finding = make_finding()
        finding.evidence, finding.suggestions = evidence, suggestions
        html = render_html_report([finding])

        assert "Measured values" not in html
        assert "Recommended actions" not in html
        assert '<div class="f-body' not in html


def test_single_section_uses_full_width_layout():
    html = render_html_report([make_finding(suggestions=["Only advice."])])
    assert 'class="f-body single"' in html


# --- optional data: location chips, stats, version -------------------------


def test_optional_attributes_absent_render_no_chips():
    html = render_html_report([make_finding()])
    assert 'class="f-chips"' not in html


def test_dataset_style_defaults_do_not_invent_location():
    html = render_html_report([
        make_finding(layer=None, step=0, last_step=0, occurrences=1)
    ])
    assert 'class="f-chips"' not in html


def test_layer_and_occurrence_chips_shown_only_when_present():
    html = render_html_report([
        make_finding(layer="encoder.0", step=10, last_step=42, occurrences=5)
    ])

    assert '<span class="chip">layer encoder.0</span>' in html
    assert '<span class="chip">steps 10–42</span>' in html
    assert '<span class="chip">seen 5x</span>' in html


def test_single_nonzero_step_is_shown():
    html = render_html_report([make_finding(step=7, last_step=7, occurrences=1)])
    assert '<span class="chip">step 7</span>' in html


def test_dataset_stats_hidden_by_default():
    html = render_html_report([make_finding()])
    assert "data-stats" not in html
    assert "Dataset statistics" not in html


def test_dataset_stats_rendered_only_when_supplied_and_not_none():
    html = report._render_html(
        [make_finding()],
        "T",
        stats={"samples": 1200, "classes": None, "ratio": 0.123456},
    )

    assert "Dataset statistics" in html
    assert "<dt>samples</dt><dd>1200</dd>" in html
    assert "<dt>ratio</dt><dd>0.1235</dd>" in html
    assert "<dt>classes</dt>" not in html

    for empty in (None, {}, {"x": None}, []):
        assert "data-stats" not in report._render_html(
            [make_finding()], "T", stats=empty
        )


def test_stats_accept_pairs_and_are_escaped():
    html = report._render_html(
        [],
        "T",
        stats=[("<b>n</b>", "<img src=x onerror=1>")],
    )

    assert "<b>n</b>" not in html
    assert "&lt;b&gt;n&lt;/b&gt;" in html
    assert "img" not in parse(html).tags


def test_version_shown_only_when_package_defines_it(monkeypatch):
    import torchdoctor

    monkeypatch.delattr(torchdoctor, "__version__", raising=False)
    assert '<span class="brand-version">' not in render_html_report([])

    monkeypatch.setattr(torchdoctor, "__version__", "1.2.3", raising=False)
    assert '<span class="brand-version">v1.2.3</span>' in render_html_report([])


# --- escaping ---------------------------------------------------------------


PAYLOAD = '<script>alert("x")</script>'


def test_untrusted_text_is_escaped_everywhere():
    finding = make_finding(
        code=f"CODE{PAYLOAD}",
        message=f"msg {PAYLOAD}",
        evidence={f"key{PAYLOAD}": f"value {PAYLOAD}"},
        suggestions=[f"do {PAYLOAD}"],
        layer=f"layer{PAYLOAD}",
    )

    html = render_html_report([finding], title=f"Title {PAYLOAD}")

    assert "<script>alert" not in html
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in html
    assert parse(html).tags.count("script") == 2


def test_attribute_injection_is_neutralised():
    html = render_html_report(
        [
            make_finding(
                code='X" onmouseover="alert(1)',
                message='" autofocus onfocus="alert(2)',
                evidence={'k" onclick="a()': 'v'},
                layer='l" onload="b()',
                step=1,
            )
        ],
        title='"><img src=x onerror=alert(1)>',
    )

    tags = parse(html)
    assert "img" not in tags.tags

    forbidden = ("onmouseover", "onerror", "onfocus", "onclick", "onload")

    for _tag, attrs in tags.attrs:
        assert not any(name in attrs for name in forbidden)


def test_search_attribute_cannot_break_out_of_its_quotes():
    html = render_html_report([make_finding(message='a" data-evil="1')])
    assert not any("data-evil" in attrs for _t, attrs in parse(html).attrs)


# --- themes, responsiveness, accessibility, standalone --------------------


def _css(html):
    return html.split("<style>")[1].split("</style>")[0]


def test_dark_is_default_and_light_theme_is_provided():
    css = _css(render_html_report([]))

    root = css.split(":root {", 1)[1].split("}", 1)[0]

    assert "color-scheme: dark" in root
    assert "--bg: #0b0d12" in root
    assert "@media (prefers-color-scheme: light)" in css
    assert ':root:not([data-theme="dark"])' in css
    assert ':root[data-theme="light"]' in css
    assert css.count("--bg: #f5f6f9") == 2


def test_every_token_exists_in_both_themes():
    assert set(report._THEMES["dark"]) == set(report._THEMES["light"])


def test_responsive_and_reduced_motion_css_present():
    html = render_html_report([make_finding()])
    css = _css(html)

    assert 'name="viewport" content="width=device-width, initial-scale=1"' in html
    assert "@media (max-width: 640px)" in css
    assert "@media (max-width: 860px)" in css
    assert "@media (prefers-reduced-motion: reduce)" in css
    assert "@media print" in css
    assert 'name="color-scheme" content="dark light"' in html


def test_semantic_structure_and_accessibility_hooks():
    html = render_html_report([make_finding(Severity.CRITICAL)])
    tags = parse(html).tags

    assert '<html lang="en">' in html

    for tag in ("header", "main", "footer", "h1", "h2", "ol", "details", "summary"):
        assert tag in tags

    assert 'href="#findings"' in html
    assert 'aria-label="Critical"' in html
    assert ">CRIT</span>" in html
    assert 'role="img"' in html


def test_report_is_standalone():
    html = render_html_report([make_finding()])

    assert html.startswith("<!DOCTYPE html>")
    assert not re.search(r"""(src|href)=["']https?://""", html)
    assert "@import" not in html and "url(http" not in html
    assert "<link" not in html


def test_custom_and_default_titles():
    assert "<title>TorchDoctor Dataset Report</title>" in render_html_report([])
    assert "<title>My run</title>" in render_html_report([], title="My run")
    assert "<h1>My run</h1>" in render_html_report([], title="My run")


def test_public_signature_is_unchanged():
    import inspect

    sig = inspect.signature(render_html_report)

    assert list(sig.parameters) == ["findings", "title"]
    assert sig.parameters["title"].default == "TorchDoctor Dataset Report"


# --- plain-text reports unchanged ------------------------------------------


def test_plain_text_dataset_report_still_works():
    text = render_dataset_report(
        [
            make_finding(
                Severity.CRITICAL,
                "LEAK",
                "Train/test overlap.",
                evidence={"overlap": 0.12345678},
                suggestions=["Deduplicate.", "Re-split.", "Re-run.", "Fourth."],
            )
        ]
    )

    assert "Dataset health: CRITICAL" in text
    assert "Findings: 1 (1 critical, 0 warnings, 0 notes)" in text
    assert "[CRIT] LEAK" in text
    assert "Evidence: overlap=0.1235" in text
    assert "  - Fourth." in text
    assert "No dataset problems detected." in render_dataset_report([])


def test_plain_text_training_report_still_works():
    finding = make_finding(
        Severity.WARNING,
        "EXPLODING_GRADIENTS",
        "Large norm.",
        evidence={"norm": 1234.5678},
        suggestions=["a", "b", "c", "d"],
        layer="fc1",
        step=10,
        last_step=20,
        occurrences=3,
    )

    text = report.render_report([finding], total_steps=100)

    assert "Training health: WARNING  (0 critical, 1 warnings, 0 notes)" in text
    assert "[WARN] EXPLODING_GRADIENTS [fc1] (steps 10-20, seen 3x)" in text
    assert "Evidence: norm=1235" in text
    assert "  - c" in text and "  - d" not in text
    assert "|" in text
    assert "No problems detected" in report.render_report([], total_steps=10)
