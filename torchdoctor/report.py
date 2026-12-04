"""Plain-text and HTML reports for TorchDoctor."""

from html import escape

from .core import Severity


LABELS = {
    Severity.CRITICAL: "CRIT",
    Severity.WARNING: "WARN",
    Severity.INFO: "INFO",
}

CELL = {
    None: ".",
    Severity.INFO: "i",
    Severity.WARNING: "!",
    Severity.CRITICAL: "#",
}

_THEMES = {
    "dark": {
        "bg": "#0b0d12", "surface": "#0e130f", "surface_alt": "#141c16",
        "text": "#e5eee7", "muted": "#91a095", "border": "#29362d",
        "accent": "#8bd49a", "critical": "#e47777", "critical_bg": "#2b191a",
        "warning": "#d8ad65", "warning_bg": "#2b2418", "info": "#a0aaa3",
        "info_bg": "#1b211d", "good": "#8bd49a", "good_bg": "#17271c",
    },
    "light": {
        "bg": "#f5f6f9", "surface": "#ffffff", "surface_alt": "#edf2ed",
        "text": "#172019", "muted": "#657268", "border": "#d8e1d9",
        "accent": "#287a43", "critical": "#b94e4e", "critical_bg": "#faeeee",
        "warning": "#95651f", "warning_bg": "#f8f1e4", "info": "#68756c",
        "info_bg": "#eef1ee", "good": "#287a43", "good_bg": "#eaf4ec",
    },
}


def _as_list(findings):
    """Materialize an iterable once so generators remain safe to use."""
    return list(findings)


def health_of(findings):
    """Determine overall health from the most severe finding."""
    worst = max(
        (finding.severity for finding in _as_list(findings)),
        default=None,
    )
    if worst == Severity.CRITICAL:
        return "CRITICAL"
    if worst == Severity.WARNING:
        return "WARNING"
    return "GOOD"


def timeline(findings, total_steps, width=50):
    """Generate a character-based training health timeline."""
    findings = _as_list(findings)
    if width < 1:
        raise ValueError("width must be at least 1")

    total = max(total_steps, 1)
    cells = [None] * width
    for finding in findings:
        first = min(width - 1, max(0, int(finding.step * width / total)))
        last = min(
            width - 1,
            max(0, int(max(finding.last_step, finding.step) * width / total)),
        )
        for index in range(first, last + 1):
            if cells[index] is None or finding.severity > cells[index]:
                cells[index] = finding.severity
    return "".join(CELL[cell] for cell in cells)


def _fmt(value):
    """Format values for readable reports."""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def render_report(findings, total_steps, width=50):
    """Render the plain-text training diagnostics report."""
    findings = _as_list(findings)
    counts = {
        severity: sum(1 for finding in findings if finding.severity == severity)
        for severity in Severity
    }
    lines = [
        "TorchDoctor report",
        "=" * 18,
        f"Steps observed: {total_steps}",
        f"Training health: {health_of(findings)}  "
        f"({counts[Severity.CRITICAL]} critical, "
        f"{counts[Severity.WARNING]} warnings, "
        f"{counts[Severity.INFO]} notes)",
        "",
        "Timeline  (. ok   i note   ! warning   # critical)",
        "|" + timeline(findings, total_steps, width) + "|",
        f" 0{' ' * max(0, width - len(str(total_steps)))}{total_steps}",
        "",
    ]
    if not findings:
        lines.extend([
            "No problems detected by the enabled checks.",
            "(This does not prove training is perfect, "
            "only that these checks passed.)",
        ])
        return "\n".join(lines)

    lines.extend(["Findings", "--------"])
    for finding in findings:
        where = f" [{finding.layer}]" if finding.layer else ""
        if finding.occurrences == 1:
            seen = f"step {finding.step}"
        else:
            seen = (
                f"steps {finding.step}-{finding.last_step}, "
                f"seen {finding.occurrences}x"
            )
        lines.append(f"[{LABELS[finding.severity]}] {finding.code}{where} ({seen})")
        lines.append(f"  {finding.message}")
        if finding.evidence:
            evidence = ", ".join(
                f"{key}={_fmt(value)}" for key, value in finding.evidence.items()
            )
            lines.append(f"  Evidence: {evidence}")
        for suggestion in finding.suggestions[:3]:
            lines.append(f"  - {suggestion}")
        lines.append("")
    return "\n".join(lines).rstrip()


def render_dataset_report(findings):
    """Render a plain-text report for pre-training dataset diagnostics."""
    findings = _as_list(findings)
    counts = {
        severity: sum(1 for finding in findings if finding.severity == severity)
        for severity in Severity
    }
    lines = [
        "TorchDoctor dataset report",
        "==========================",
        f"Dataset health: {health_of(findings)}",
        f"Findings: {len(findings)} "
        f"({counts[Severity.CRITICAL]} critical, "
        f"{counts[Severity.WARNING]} warnings, "
        f"{counts[Severity.INFO]} notes)",
        "",
    ]
    if not findings:
        lines.extend([
            "No dataset problems detected.",
            "This does not guarantee that the dataset is error-free.",
        ])
        return "\n".join(lines)

    lines.extend(["Findings", "--------"])
    for finding in findings:
        lines.append(f"[{LABELS[finding.severity]}] {finding.code}")
        lines.append(f"  {finding.message}")
        if finding.evidence:
            evidence = ", ".join(
                f"{key}={_fmt(value)}" for key, value in finding.evidence.items()
            )
            lines.append(f"  Evidence: {evidence}")
        for suggestion in finding.suggestions:
            lines.append(f"  - {suggestion}")
        lines.append("")
    return "\n".join(lines).rstrip()


def _humanize_code(code):
    return str(code).replace("_", " ").replace("-", " ").lower()


def _search_text(finding):
    parts = [
        str(finding.code), _humanize_code(finding.code),
        str(finding.message), LABELS[finding.severity], finding.severity.name,
    ]
    for key, value in (finding.evidence or {}).items():
        parts.extend((str(key), str(value)))
    parts.extend(str(item) for item in (finding.suggestions or []))
    return " ".join(parts).lower()


def _metadata_chips(finding):
    chips = []
    layer = getattr(finding, "layer", None)
    step = getattr(finding, "step", 0)
    last_step = getattr(finding, "last_step", step)
    occurrences = getattr(finding, "occurrences", 1)

    if layer:
        chips.append(f'<span class="chip">layer {escape(str(layer))}</span>')
    if step or last_step:
        if last_step and last_step != step:
            chips.append(
                f'<span class="chip">steps {escape(str(step))}'
                f'–{escape(str(last_step))}</span>'
            )
        elif step:
            chips.append(f'<span class="chip">step {escape(str(step))}</span>')
    if occurrences and occurrences > 1:
        chips.append(f'<span class="chip">seen {escape(str(occurrences))}x</span>')
    return '<div class="finding-meta">' + "".join(chips) + '</div>' if chips else ""


def _render_evidence(evidence):
    if not evidence:
        return ""
    measured, thresholds = [], []
    for key, value in evidence.items():
        item = f"<dt>{escape(str(key))}</dt><dd>{escape(_fmt(value))}</dd>"
        (thresholds if "threshold" in str(key).lower() else measured).append(item)

    sections = []
    if measured:
        sections.append(
            '<section class="detail-section"><h3>Measured values</h3>'
            '<dl class="evidence-grid">' + "".join(measured) + "</dl></section>"
        )
    if thresholds:
        sections.append(
            '<section class="detail-section"><h3>Configured thresholds</h3>'
            '<dl class="evidence-grid">' + "".join(thresholds) + "</dl></section>"
        )
    return "".join(sections)


def _render_suggestions(suggestions):
    if not suggestions:
        return ""
    items = "".join(f"<li>{escape(str(item))}</li>" for item in suggestions)
    return (
        '<section class="detail-section"><h3>Recommended actions</h3>'
        f'<ul class="suggestions">{items}</ul></section>'
    )


def _render_finding(finding, index):
    severity = finding.severity.name.lower()
    label = LABELS[finding.severity]
    code = str(finding.code)
    human_code = code.replace("_", " ").replace("-", " ").title()
    evidence = _render_evidence(finding.evidence or {})
    suggestions = _render_suggestions(finding.suggestions or [])
    body = evidence + suggestions
    body_class = "f-body single" if bool(evidence) != bool(suggestions) else "f-body"
    # Surface actionable findings immediately; informational notes stay compact.
    opened = " open" if severity in ("critical", "warning") else ""
    search_text = escape(_search_text(finding), quote=True)
    details = f'<div class="{body_class}">{body}</div>' if body else ""
    return f"""
<li class="finding {severity}" data-finding data-severity="{severity}"
    data-search-text="{search_text}">
  <details{opened}>
    <summary>
      <span class="finding-main">
        <span class="severity-mark {severity}" aria-label="{label}">{label}</span>
        <span class="finding-title-group">
          <span class="f-code">{escape(code)}</span>
          <span class="finding-human">{escape(human_code)}</span>
          <span class="finding-message">{escape(str(finding.message))}</span>
        </span>
      </span>
      <span class="finding-chevron" aria-hidden="true">⌄</span>
    </summary>
    {_metadata_chips(finding)}
    {details}
  </details>
</li>
"""


def _render_stats(stats):
    """Render optional dataset statistics supplied by the caller."""
    if stats is None:
        return ""
    pairs = stats.items() if hasattr(stats, "items") else stats
    cards = []
    for key, value in pairs:
        if value is None:
            continue
        cards.append(
            '<dl class="stat-card">'
            f'<dt>{escape(str(key))}</dt>'
            f'<dd>{escape(_fmt(value))}</dd>'
            '</dl>'
        )
    if not cards:
        return ""
    return (
        '<section class="stats-section" data-stats>'
        '<div class="section-heading"><h2>Dataset statistics</h2></div>'
        '<div class="stats-grid">' + "".join(cards) + '</div></section>'
    )


def _render_html(findings, title, stats=None):
    """Internal HTML renderer with optional dataset statistics."""
    findings = _as_list(findings)
    counts = {
        severity: sum(1 for item in findings if item.severity == severity)
        for severity in Severity
    }
    total = len(findings)
    health = health_of(findings)
    health_class = health.lower()
    ordered = sorted(enumerate(findings), key=lambda pair: pair[1].severity, reverse=True)
    findings_html = "".join(
        _render_finding(item, index)
        for index, (original_index, item) in enumerate(ordered, start=1)
    )

    if total:
        segments = []
        for severity, css_name in (
            (Severity.CRITICAL, "critical"),
            (Severity.WARNING, "warning"),
            (Severity.INFO, "info"),
        ):
            count = counts[severity]
            if count:
                segments.append(
                    f'<span class="dist-segment {css_name}" '
                    f'style="width:{count / total * 100:.4f}%" '
                    f'aria-label="{count} {css_name}"></span>'
                )
        distinct = len({str(item.code) for item in findings})
        distribution_html = (
            '<section class="distribution-section">'
            '<div class="section-heading"><h2>Severity distribution</h2>'
            f'<span class="section-meta">Distinct checks flagged: {distinct}</span></div>'
            '<div class="dist-bar" role="img" aria-label="'
            f'{counts[Severity.CRITICAL]} critical, {counts[Severity.WARNING]} warning, '
            f'{counts[Severity.INFO]} info">' + "".join(segments) + '</div>'
            '<div class="dist-legend">'
            f'<span><i class="legend-dot critical"></i>Critical {counts[Severity.CRITICAL]} '
            f'<span class="pct">{round(counts[Severity.CRITICAL] / total * 100)}%</span></span>'
            f'<span><i class="legend-dot warning"></i>Warning {counts[Severity.WARNING]} '
            f'<span class="pct">{round(counts[Severity.WARNING] / total * 100)}%</span></span>'
            f'<span><i class="legend-dot info"></i>Info {counts[Severity.INFO]} '
            f'<span class="pct">{round(counts[Severity.INFO] / total * 100)}%</span></span>'
            '</div></section>'
        )
        explorer_html = f"""
<section class="explorer" data-explorer id="findings">
  <div class="section-heading">
    <div><span class="eyebrow">DIAGNOSTICS</span><h2>Findings</h2></div>
    <span class="section-meta">{total} total</span>
  </div>
  <div class="toolbar" data-toolbar hidden>
    <label class="search-wrap" for="finding-search">
      <span class="sr-only">Search findings</span>
      <span class="search-icon" aria-hidden="true">⌕</span>
      <input id="finding-search" type="search" placeholder="Search findings..."
             autocomplete="off" data-search>
      <kbd>/</kbd>
    </label>
    <div class="filter-group" role="group" aria-label="Filter by severity">
      <button type="button" class="filter-button active" data-filter="all"
              aria-pressed="true">All</button>
      <button type="button" class="filter-button" data-filter="critical"
              aria-label="Critical" aria-pressed="false"
              {"disabled" if not counts[Severity.CRITICAL] else ""}>
        CRIT <span>{counts[Severity.CRITICAL]}</span>
      </button>
      <button type="button" class="filter-button" data-filter="warning"
              aria-pressed="false"
              {"disabled" if not counts[Severity.WARNING] else ""}>
        WARN <span>{counts[Severity.WARNING]}</span>
      </button>
      <button type="button" class="filter-button" data-filter="info"
              aria-pressed="false"
              {"disabled" if not counts[Severity.INFO] else ""}>
        INFO <span>{counts[Severity.INFO]}</span>
      </button>
    </div>
    <div class="toolbar-actions">
      <button type="button" class="text-button" data-expand>Expand all</button>
      <button type="button" class="text-button" data-collapse>Collapse all</button>
    </div>
  </div>
  <p class="results-status" data-results aria-live="polite">Showing {min(total, 25)} of {total} findings</p>
  <div class="pagination" data-pagination>
    <label class="page-size-label">Rows per page
      <select data-page-size aria-label="Findings per page">
        <option value="25" selected>25</option>
        <option value="50">50</option>
        <option value="100">100</option>
        <option value="all">All</option>
      </select>
    </label>
    <div class="page-controls">
      <button type="button" class="page-button" data-prev disabled>Previous</button>
      <span class="page-indicator" data-page-indicator>Page 1 of {max(1, (total + 24) // 25)}</span>
      <button type="button" class="page-button" data-next {"disabled" if total <= 25 else ""}>Next</button>
    </div>
  </div>
  <div class="no-match" data-no-match hidden>
    <strong>No matching findings</strong>
    <span>Try a different search term or severity filter.</span>
  </div>
  <ol class="finding-list" data-finding-list>{findings_html}</ol>
</section>
"""
    else:
        distribution_html = ""
        explorer_html = """
<section class="empty-state" id="findings">
  <div class="empty-symbol" aria-hidden="true">✓</div>
  <h2>No dataset issues detected</h2>
  <p>No enabled checks reported problems. This does not guarantee
     that the dataset is error-free.</p>
</section>
"""

    stats_html = _render_stats(stats)
    version = ""
    try:
        from . import __version__
        version = f'<span class="brand-version">v{escape(str(__version__))}</span>'
    except (ImportError, AttributeError):
        pass

    def theme_vars(theme):
        return "\n".join(f"    --{key.replace('_', '-')}: {value};"
                         for key, value in theme.items())

    dark_vars = theme_vars(_THEMES["dark"])
    light_vars = theme_vars(_THEMES["light"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark light">
<title>{escape(str(title))}</title>
<script>
(function() {{
  try {{
    const saved = localStorage.getItem("torchdoctor-theme");
    if (saved === "light" || saved === "dark") document.documentElement.dataset.theme = saved;
  }} catch (_) {{}}
}})();
</script>
<style>
:root {{
{dark_vars}
 color-scheme: dark;
}}
@media (prefers-color-scheme: light) {{
 :root:not([data-theme="dark"]) {{
{light_vars}
  color-scheme: light;
 }}
}}
:root[data-theme="light"] {{
{light_vars}
 color-scheme: light;
}}
* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; }}
body {{
 margin: 0; background: var(--bg); color: var(--text);
 font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
 font-size: 15px; line-height: 1.65;
 transition: background .2s ease, color .2s ease;
}}
button, input {{ font: inherit; }}
button {{ cursor: pointer; }}
button:disabled {{ cursor: not-allowed; opacity: .38; }}
.sr-only {{ position:absolute; width:1px; height:1px; padding:0; margin:-1px;
 overflow:hidden; clip:rect(0,0,0,0); white-space:nowrap; border:0; }}
.skip-link {{ position:absolute; top:-60px; left:16px; z-index:10; padding:10px 14px;
 background:var(--accent); color:white; border-radius:8px; }}
.skip-link:focus {{ top:12px; }}
.page {{ width:min(1120px, calc(100% - 48px)); margin:0 auto; padding:30px 0 58px; }}
.topbar {{ display:flex; justify-content:space-between; align-items:center;
 padding-bottom:22px; border-bottom:1px solid var(--border); }}
.brand {{ display:flex; align-items:center; gap:11px; font-weight:800; font-size:16px; }}
.brand-mark {{ display:grid; place-items:center; width:36px; height:36px; border-radius:11px;
 color:white; background:var(--accent); font-weight:900; }}
.brand-version {{ color:var(--muted); font-size:11px; font-weight:500; }}
.header-right {{ display:flex; align-items:center; gap:15px; }}
.report-label,.eyebrow {{ color:var(--muted); font-size:10px; font-weight:800;
 letter-spacing:1.3px; text-transform:uppercase; }}
.theme-toggle {{ width:37px; height:37px; display:grid; place-items:center;
 border:1px solid var(--border); border-radius:10px; background:var(--surface);
 color:var(--text); font-size:17px; }}
.theme-toggle:hover {{ border-color:var(--accent); }}
.intro {{ padding:38px 0 23px; }}
.eyebrow {{ color:var(--accent); }}
h1 {{ margin:8px 0 7px; font-size:clamp(28px,4vw,39px); line-height:1.16; letter-spacing:-1.4px; }}
.subtitle {{ margin:0; color:var(--muted); font-size:14px; }}
.overview {{ display:grid; grid-template-columns:minmax(0,1.4fr) repeat(3,minmax(0,.65fr));
 gap:12px; margin:10px 0 26px; }}
.panel,.stat-card {{ min-width:0; padding:19px; border:1px solid var(--border);
 border-radius:13px; background:var(--surface); }}
.panel.health {{ display:flex; align-items:center; justify-content:space-between; gap:14px;
 border-left:3px solid var(--good); }}
.panel.health.warning {{ border-left-color:var(--warning); }}
.panel.health.critical {{ border-left-color:var(--critical); }}
.health-label,.stat-label {{ color:var(--muted); font-size:11px; font-weight:700; }}
.health-value {{ margin-top:3px; font-size:24px; font-weight:850; letter-spacing:-.7px; }}
.panel.health.good .health-value {{ color:var(--good); }}
.panel.health.warning .health-value {{ color:var(--warning); }}
.panel.health.critical .health-value {{ color:var(--critical); }}
.health-note {{ max-width:155px; color:var(--muted); font-size:11px; text-align:right; }}
.stat-value {{ display:block; margin-top:5px; font-size:27px; line-height:1.2;
 font-weight:850; font-variant-numeric:tabular-nums; }}
.stat-card dt {{ margin:0; color:var(--muted); font-size:11px; font-weight:700; }}
.stat-card dd {{ display:block; margin:5px 0 0; font-size:27px; line-height:1.2; font-weight:850; font-variant-numeric:tabular-nums; }}
.pct {{ color:var(--text); font-variant-numeric:tabular-nums; }}
.stat-card.critical .stat-value {{ color:var(--critical); }}
.stat-card.warning .stat-value {{ color:var(--warning); }}
.stat-card.info .stat-value {{ color:var(--info); }}
.stats-section,.distribution-section {{ margin:26px 0; }}
.stats-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; }}
.section-heading {{ display:flex; justify-content:space-between; align-items:end; gap:12px; margin-bottom:13px; }}
.section-heading h2 {{ margin:2px 0 0; font-size:19px; letter-spacing:-.5px; }}
.section-meta {{ color:var(--muted); font-size:11px; }}
.dist-bar {{ display:flex; overflow:hidden; width:100%; height:9px; border-radius:20px; background:var(--surface-alt); }}
.dist-segment {{ min-width:2px; }}
.dist-segment.critical {{ background:var(--critical); }}
.dist-segment.warning {{ background:var(--warning); }}
.dist-segment.info {{ background:var(--info); }}
.dist-legend {{ display:flex; flex-wrap:wrap; gap:17px; margin-top:10px; color:var(--muted); font-size:11px; }}
.dist-legend span {{ display:flex; align-items:center; gap:6px; }}
.legend-dot {{ display:inline-block; width:7px; height:7px; border-radius:50%; }}
.legend-dot.critical {{ background:var(--critical); }}
.legend-dot.warning {{ background:var(--warning); }}
.legend-dot.info {{ background:var(--info); }}
.explorer {{ margin-top:34px; }}
.toolbar {{ display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin:16px 0 12px; }}
.toolbar[hidden],[hidden] {{ display:none !important; }}
.search-wrap {{ display:flex; align-items:center; gap:8px; flex:1 1 220px; min-width:180px;
 height:39px; padding:0 11px; border:1px solid var(--border); border-radius:9px;
 background:var(--surface); color:var(--muted); }}
.search-wrap:focus-within {{ border-color:var(--accent); }}
.search-icon {{ font-size:18px; }}
.search-wrap input {{ width:100%; min-width:0; border:0; outline:0; background:transparent;
 color:var(--text); font-size:12px; }}
.search-wrap input::placeholder {{ color:var(--muted); }}
kbd {{ padding:1px 5px; border:1px solid var(--border); border-radius:4px; font-size:10px; }}
.filter-group {{ display:flex; flex-wrap:wrap; gap:4px; padding:3px; border:1px solid var(--border);
 border-radius:9px; background:var(--surface); }}
.filter-button {{ padding:5px 9px; border:0; border-radius:6px; background:transparent;
 color:var(--muted); font-size:10px; font-weight:800; }}
.filter-button span {{ margin-left:3px; opacity:.7; }}
.filter-button.active {{ background:var(--surface-alt); color:var(--text); }}
.toolbar-actions {{ display:flex; gap:10px; }}
.text-button {{ padding:5px 2px; border:0; background:transparent; color:var(--accent);
 font-size:11px; font-weight:700; }}
.results-status {{ margin:0 0 9px; color:var(--muted); font-size:12px; }}
.pagination {{ display:flex; align-items:center; justify-content:space-between; gap:12px;
 margin:0 0 12px; padding:9px 11px; border:1px solid var(--border);
 border-radius:9px; background:var(--surface); }}
.page-size-label,.page-controls {{ display:flex; align-items:center; gap:8px; color:var(--muted); font-size:12px; }}
.page-size-label select {{ padding:5px 8px; border:1px solid var(--border); border-radius:6px;
 background:var(--surface-alt); color:var(--text); }}
.page-controls {{ gap:10px; }}
.page-button {{ padding:6px 10px; border:1px solid var(--border); border-radius:6px;
 background:var(--surface-alt); color:var(--text); font-size:12px; }}
.page-button:disabled {{ opacity:.4; cursor:not-allowed; }}
.page-indicator {{ min-width:84px; text-align:center; font-variant-numeric:tabular-nums; }}
.finding-list {{ display:grid; gap:9px; margin:0; padding:0; list-style:none; }}
.finding {{ min-width:0; overflow:hidden; border:1px solid var(--border);
 border-radius:11px; background:var(--surface); }}
.finding[hidden] {{ display:none; }}
.finding summary {{ display:flex; align-items:center; justify-content:space-between; gap:14px;
 padding:15px 16px; cursor:pointer; list-style:none; }}
.finding summary::-webkit-details-marker {{ display:none; }}
.finding summary:hover {{ background:var(--surface-alt); }}
.finding-main {{ display:flex; align-items:flex-start; gap:11px; min-width:0; }}
.severity-mark {{ flex:0 0 auto; min-width:42px; padding:3px 5px; border-radius:5px;
 text-align:center; font-size:9px; font-weight:900; letter-spacing:.4px; }}
.severity-mark.critical {{ color:var(--critical); background:var(--critical-bg); }}
.severity-mark.warning {{ color:var(--warning); background:var(--warning-bg); }}
.severity-mark.info {{ color:var(--info); background:var(--info-bg); }}
.finding-title-group {{ display:grid; min-width:0; gap:2px; }}
.f-code {{ font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:12px;
 font-weight:800; overflow-wrap:anywhere; }}
.finding-human {{ color:var(--muted); font-size:12px; }}
.finding-message {{ color:var(--text); font-size:13px; line-height:1.55; overflow-wrap:anywhere; }}
.finding-chevron {{ flex:0 0 auto; color:var(--muted); transition:transform .15s ease; }}
.finding details[open] .finding-chevron {{ transform:rotate(180deg); }}
.finding-meta {{ display:flex; flex-wrap:wrap; gap:6px; padding:0 16px 12px 69px; }}
.chip {{ padding:3px 8px; border:1px solid var(--border); border-radius:5px;
 color:var(--text); font-size:11px; font-variant-numeric:tabular-nums; }}
.f-body {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:17px;
 padding:14px 16px 17px 69px; border-top:1px solid var(--border); background:var(--surface-alt); }}
.f-body.single {{ grid-template-columns:1fr; }}
.detail-section {{ min-width:0; }}
.detail-section h3 {{ margin:0 0 9px; color:var(--text); font-size:12px;
 font-weight:850; letter-spacing:.5px; text-transform:uppercase; }}
.evidence-grid {{ display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr);
 gap:6px 10px; margin:0; }}
.evidence-grid dt {{ min-width:0; padding:9px 10px; border:1px solid var(--border);
 border-radius:7px; background:var(--surface); color:var(--text); font-size:12px;
 line-height:1.45; overflow-wrap:anywhere; }}
.evidence-grid dd {{ min-width:0; display:flex; align-items:center; justify-content:flex-end;
 margin:0; padding:9px 10px; border:1px solid var(--border); border-radius:7px;
 background:var(--surface); color:var(--text); font-family:ui-monospace,SFMono-Regular,Consolas,monospace;
 font-size:12px; line-height:1.45; font-weight:700; overflow-wrap:anywhere; word-break:break-word; text-align:right; }}
.suggestions {{ margin:0; padding-left:19px; color:var(--text); font-size:13px; line-height:1.6; }}
.suggestions li {{ margin:0 0 7px; padding-left:3px; }}
.no-match {{ padding:28px; border:1px dashed var(--border); border-radius:10px;
 color:var(--muted); text-align:center; }}
.no-match strong,.no-match span {{ display:block; }}
.no-match strong {{ color:var(--text); }}
.no-match span {{ margin-top:4px; font-size:11px; }}
.empty-state {{ margin:35px 0; padding:46px 20px; border:1px solid var(--border);
 border-radius:13px; background:var(--surface); text-align:center; }}
.empty-symbol {{ display:grid; place-items:center; width:42px; height:42px; margin:0 auto 12px;
 border-radius:50%; background:var(--good-bg); color:var(--good); font-size:22px; }}
.empty-state h2 {{ margin:0 0 5px; font-size:17px; }}
.empty-state p {{ max-width:430px; margin:0 auto; color:var(--muted); font-size:12px; }}
footer {{ display:flex; justify-content:space-between; gap:12px; margin-top:44px;
 padding-top:17px; border-top:1px solid var(--border); color:var(--muted); font-size:10px; }}
button:focus-visible,input:focus-visible,summary:focus-visible {{ outline:2px solid var(--accent); outline-offset:3px; }}
@media (max-width: 860px) {{
 .overview {{ grid-template-columns:repeat(3,minmax(0,1fr)); }}
 .panel.health {{ grid-column:1/-1; }}
 .toolbar-actions {{ margin-left:auto; }}
}}
@media (max-width: 640px) {{
 .page {{ width:calc(100% - 30px); padding-top:20px; }}
 .report-label {{ display:none; }}
 .intro {{ padding-top:28px; }}
 .overview {{ gap:7px; }}
 .panel,.stat-card {{ padding:13px; }}
 .stat-value {{ font-size:23px; }}
 .health-note {{ max-width:125px; }}
 .toolbar {{ align-items:stretch; }}
 .search-wrap {{ flex-basis:100%; }}
 .filter-group {{ flex:1; justify-content:space-between; }}
 .toolbar-actions {{ margin-left:0; }}
 .pagination {{ align-items:flex-start; flex-direction:column; }}
 .page-controls {{ width:100%; justify-content:space-between; }}
 .f-body,.f-body.single {{ grid-template-columns:1fr; padding-left:16px; }}
 .finding-meta {{ padding-left:16px; }}
 .finding summary {{ padding:13px; }}
 .finding-main {{ gap:8px; }}
 footer {{ flex-direction:column; }}
}}
@media (prefers-reduced-motion: reduce) {{
 *,*::before,*::after {{ scroll-behavior:auto !important; transition-duration:.01ms !important; animation-duration:.01ms !important; }}
}}
@media print {{
 :root {{ color-scheme:light; --bg:#fff; --surface:#fff; --surface-alt:#f5f5f5;
 --text:#111; --muted:#555; --border:#ddd; }}
 body {{ background:#fff; color:#111; }}
 .page {{ width:100%; padding:0; }}
 .theme-toggle,.toolbar,.results-status,.skip-link {{ display:none !important; }}
 .finding {{ break-inside:avoid; }}
 .finding details > * {{ display:block !important; }}
 .finding details:not([open]) > *:not(summary) {{ display:block !important; }}
 .f-body {{ display:grid !important; }}
}}
</style>
</head>
<body>
<a class="skip-link" href="#findings">Skip to findings</a>
<div class="page">
<header class="topbar">
  <div class="brand"><span class="brand-mark" aria-hidden="true">T</span>
    <span>TorchDoctor</span>{version}</div>
  <div class="header-right"><span class="report-label">Diagnostics report</span>
    <button class="theme-toggle" type="button" data-theme-toggle
            aria-label="Toggle color theme" title="Toggle color theme">◐</button></div>
</header>
<main>
  <section class="intro">
    <div class="eyebrow">MODEL QUALITY · DIAGNOSTICS</div>
    <h1>{escape(str(title))}</h1>
    <p class="subtitle">A structured view of detected issues and diagnostic evidence.</p>
  </section>
  <section class="overview" aria-label="Health overview">
    <div class="panel health {health_class}">
      <div><div class="health-label">Overall health</div>
        <div class="health-value">{health}</div></div>
      <div class="health-note">{total} diagnostic finding(s) detected</div>
    </div>
    <div class="stat-card critical"><div class="stat-label">Critical</div>
      <strong class="stat-value" data-count="critical">{counts[Severity.CRITICAL]}</strong></div>
    <div class="stat-card warning"><div class="stat-label">Warnings</div>
      <strong class="stat-value" data-count="warning">{counts[Severity.WARNING]}</strong></div>
    <div class="stat-card info"><div class="stat-label">Informational</div>
      <strong class="stat-value" data-count="info">{counts[Severity.INFO]}</strong></div>
  </section>
  {stats_html}
  {distribution_html}
  {explorer_html}
</main>
<footer><span>Generated by TorchDoctor</span>
  <span>Automated diagnostics · Findings depend on enabled checks</span></footer>
</div>
<script>
(function() {{
 "use strict";
 const root = document.documentElement;
 const toggle = document.querySelector("[data-theme-toggle]");
 if (toggle) {{
   toggle.addEventListener("click", function() {{
     const next = root.dataset.theme === "light" ? "dark" : "light";
     root.dataset.theme = next;
     try {{ localStorage.setItem("torchdoctor-theme", next); }} catch (_) {{}}
   }});
 }}
 const toolbar = document.querySelector("[data-toolbar]");
 const search = document.querySelector("[data-search]");
 const results = document.querySelector("[data-results]");
 const noMatch = document.querySelector("[data-no-match]");
 const list = document.querySelector("[data-finding-list]");
 const pageSizeSelect = document.querySelector("[data-page-size]");
 const pageIndicator = document.querySelector("[data-page-indicator]");
 const previousButton = document.querySelector("[data-prev]");
 const nextButton = document.querySelector("[data-next]");
 if (!toolbar || !search || !list) return;

 const items = Array.from(list.querySelectorAll("[data-finding]"));
 const filters = Array.from(document.querySelectorAll("[data-filter]"));
 const expandButton = document.querySelector("[data-expand]");
 const collapseButton = document.querySelector("[data-collapse]");
 let activeFilter = "all";
 let currentPage = 1;
 let pageSize = 25;
 toolbar.hidden = false;

 function applyFilters() {{
   const terms = search.value.trim().toLowerCase().split(/\\s+/).filter(Boolean);
   const matching = items.filter(function(item) {{
     const severityMatches = activeFilter === "all" || item.dataset.severity === activeFilter;
     const haystack = item.dataset.searchText || "";
     const searchMatches = terms.every(function(term) {{ return haystack.includes(term); }});
     return severityMatches && searchMatches;
   }});
   const pageCount = pageSize === Infinity ? 1 : Math.max(1, Math.ceil(matching.length / pageSize));
   currentPage = Math.min(currentPage, pageCount);
   const start = pageSize === Infinity ? 0 : (currentPage - 1) * pageSize;
   const end = pageSize === Infinity ? matching.length : Math.min(start + pageSize, matching.length);
   const visibleItems = new Set(matching.slice(start, end));
   items.forEach(function(item) {{ item.hidden = !visibleItems.has(item); }});
   if (results) results.textContent = matching.length
     ? "Showing " + (start + 1) + "–" + end + " of " + matching.length + " matching findings"
     : "Showing 0 of 0 matching findings";
   if (noMatch) noMatch.hidden = matching.length !== 0;
   if (pageIndicator) pageIndicator.textContent = "Page " + currentPage + " of " + pageCount;
   if (previousButton) previousButton.disabled = currentPage <= 1;
   if (nextButton) nextButton.disabled = currentPage >= pageCount;
 }}
 search.addEventListener("input", function() {{ currentPage = 1; applyFilters(); }});
 if (pageSizeSelect) pageSizeSelect.addEventListener("change", function() {{
   pageSize = pageSizeSelect.value === "all" ? Infinity : Number(pageSizeSelect.value);
   currentPage = 1;
   applyFilters();
 }});
 if (previousButton) previousButton.addEventListener("click", function() {{
   currentPage = Math.max(1, currentPage - 1);
   applyFilters();
 }});
 if (nextButton) nextButton.addEventListener("click", function() {{
   currentPage += 1;
   applyFilters();
 }});
 filters.forEach(function(button) {{
   button.addEventListener("click", function() {{
     if (button.disabled) return;
     activeFilter = button.dataset.filter;
     currentPage = 1;
     filters.forEach(function(filter) {{
       const active = filter === button;
       filter.classList.toggle("active", active);
       filter.setAttribute("aria-pressed", String(active));
     }});
     applyFilters();
   }});
 }});
 if (expandButton) expandButton.addEventListener("click", function() {{
   items.forEach(function(item) {{
     if (!item.hidden) {{
       const details = item.querySelector("details");
       if (details) details.open = true;
     }}
   }});
 }});
 if (collapseButton) collapseButton.addEventListener("click", function() {{
   items.forEach(function(item) {{
     const details = item.querySelector("details");
     if (details) details.open = false;
   }});
 }});
 document.addEventListener("keydown", function(event) {{
   const target = event.target;
   const typing = target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable);
   if (event.key === "/" && !typing) {{ event.preventDefault(); search.focus(); }}
   if (event.key === "Escape" && target === search) {{
     search.value = ""; applyFilters(); search.blur();
   }}
 }});
 applyFilters();
}})();
</script>
</body>
</html>
"""


def render_html_report(findings, title="TorchDoctor Dataset Report"):
    """Generate a standalone HTML diagnostics dashboard."""
    return _render_html(_as_list(findings), title)
