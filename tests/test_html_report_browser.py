
"""Optional behavioural tests for search, filtering and theming.

Skipped automatically when Playwright or a Chromium build is unavailable:
    pip install playwright && playwright install chromium
"""

import os

import pytest

pytest.importorskip("playwright.sync_api")

from playwright.sync_api import sync_playwright  # noqa: E402

from torchdoctor.core import Severity  # noqa: E402
from torchdoctor.report import render_html_report  # noqa: E402
from tests.test_html_report import make_finding  # noqa: E402


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as exc:
            if os.environ.get("TORCHDOCTOR_REQUIRE_BROWSER") == "1":
                raise
            pytest.skip(f"Chromium unavailable: {exc}")
        yield b
        b.close()


@pytest.fixture
def page(browser, tmp_path):
    html = render_html_report([
        make_finding(
            Severity.CRITICAL,
            "TRAIN_TEST_LEAKAGE",
            "Samples overlap.",
            evidence={"duplicate_samples": 412},
            suggestions=["Deduplicate validation data."],
        ),
        make_finding(Severity.WARNING, "CLASS_IMBALANCE", "Class 7 is rare."),
        make_finding(Severity.INFO, "MISSING_VALUES", "NaNs present."),
    ])

    path = tmp_path / "report.html"
    path.write_text(html, encoding="utf-8")

    pg = browser.new_page(color_scheme="dark")
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(path.as_uri())

    yield pg

    assert errors == []
    pg.close()


def visible(page):
    return page.locator("[data-finding]:visible").count()


def test_toolbar_appears_with_javascript(page):
    assert page.locator("[data-toolbar]").is_visible()
    assert (
        page.locator("[data-results]").inner_text()
        == "Showing 1–3 of 3 matching findings"
    )


def test_search_matches_evidence_and_actions(page):
    page.fill("[data-search]", "412")
    assert visible(page) == 1

    page.fill("[data-search]", "deduplicate")
    assert visible(page) == 1

    page.fill("[data-search]", "class rare")
    assert visible(page) == 1

    assert (
        page.locator("[data-results]").inner_text()
        == "Showing 1–1 of 1 matching findings"
    )


def test_no_match_state_and_escape_clears(page):
    page.fill("[data-search]", "zzzz")

    assert visible(page) == 0
    assert page.locator("[data-no-match]").is_visible()

    page.press("[data-search]", "Escape")

    assert visible(page) == 3
    assert not page.locator("[data-no-match]").is_visible()


def test_severity_filter_and_combination_with_search(page):
    page.click('[data-filter="warning"]')

    assert visible(page) == 1
    assert page.locator(
        '[data-filter="warning"]'
    ).get_attribute("aria-pressed") == "true"

    page.fill("[data-search]", "leakage")
    assert visible(page) == 0

    page.click('[data-filter="all"]')
    assert visible(page) == 1


def test_expand_and_collapse_all(page):
    page.click("[data-collapse]")
    assert page.locator("details[open]").count() == 0

    page.click("[data-expand]")
    assert page.locator("details[open]").count() == 3


def test_theme_toggle_overrides_system_preference(page):
    root = page.locator("html")

    assert root.get_attribute("data-theme") is None

    page.click("[data-theme-toggle]")
    assert root.get_attribute("data-theme") == "light"

    page.click("[data-theme-toggle]")
    assert root.get_attribute("data-theme") == "dark"


def test_slash_focuses_search(page):
    page.keyboard.press("/")
    assert page.evaluate("document.activeElement.id") == "finding-search"

