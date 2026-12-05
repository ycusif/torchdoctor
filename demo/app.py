from __future__ import annotations

import html
import random

import streamlit as st
import torch
import torch.nn as nn

from torchdoctor import Doctor, DatasetAnalyzer
from torchdoctor.report import render_html_report


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="TorchDoctor | PyTorch Diagnostics",
    page_icon="T",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# THEME
# One tinted neutral background, one accent, hairline borders at
# 6-10% white. Spacing from 4/8/12/16/24/32/48/64/96. Radius 12 for
# cards, 8 for controls, 4 for tags. One ease-out, interaction only.
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500&display=swap');

    :root {
        --bg: #0b0f0d;
        --surface: #111613;
        --surface-alt: #171d19;
        --text: #e5eee7;
        --muted: #91a095;
        --border: rgba(255, 255, 255, 0.08);
        --accent: #8bd49a;
        --on-accent: #0b0f0d;
        --critical: #e47777;
        --warning: #d8ad65;
        --info: #a0aaa3;
        --good: #8bd49a;
        --good-bg: #17271c;
        --ease: cubic-bezier(0.22, 1, 0.36, 1);
    }

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }

    .stApp {
        background: var(--bg);
        color: var(--text);
    }

    /* Keep the Streamlit header visible.
       It contains the sidebar expand/collapse control. */
    [data-testid="stHeader"] {
        background: transparent !important;
        visibility: visible !important;
        display: flex !important;
    }

    /* Keep the toolbar visible. */
    [data-testid="stToolbar"] {
        visibility: visible !important;
        display: flex !important;
        opacity: 1 !important;
    }

    #MainMenu, footer {
        visibility: hidden;
    }

    .stAppViewBlockContainer {
        padding-top: 32px !important;
        padding-bottom: 32px !important;
    }

    [data-testid="stSidebar"] {
        background: var(--surface);
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] * {
        color: var(--text);
    }

    h1, h2, h3, h4 {
        color: var(--text);
        font-weight: 500 !important;
        letter-spacing: -0.01em;
    }

    p, label, span {
        color: var(--text);
    }

    .muted {
        color: var(--muted) !important;
    }

    .hero {
        padding: 32px 0 32px 0;
        border-bottom: 1px solid var(--border);
        margin-bottom: 32px;
    }

    .hero-brand {
        font-size: clamp(2.5rem, 5vw, 4rem);
        font-weight: 500;
        line-height: 1.1;
        letter-spacing: -0.03em;
        margin: 0;
        color: var(--text);
    }

    .hero-brand span {
        color: var(--text);
    }

    .hero-tagline {
        color: var(--text);
        font-size: clamp(1.25rem, 2.5vw, 1.75rem);
        font-weight: 400;
        letter-spacing: -0.015em;
        margin-top: 16px;
    }

    .hero-description {
        color: var(--muted);
        max-width: 640px;
        font-size: 1rem;
        line-height: 1.6;
        margin-top: 16px;
    }

    .panel {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 16px;
    }

    .panel-title {
        font-size: 0.875rem;
        color: var(--muted);
        margin-bottom: 8px;
    }

    .metric-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 16px 24px;
        min-height: 104px;
    }

    .metric-label {
        color: var(--muted);
        font-size: 0.875rem;
        margin-bottom: 8px;
    }

    .metric-value {
        color: var(--text);
        font-size: 1.75rem;
        font-weight: 500;
        font-family: 'IBM Plex Mono', monospace;
    }

    .brand {
        font-size: 1.5rem;
        font-weight: 500;
        letter-spacing: -0.02em;
    }

    .brand-mark {
        color: var(--accent);
    }

    .brand-caption {
        color: var(--muted);
        font-size: 0.875rem;
        margin-top: 4px;
    }

    .sidebar-heading {
        font-size: 0.875rem;
        font-weight: 500;
        margin-bottom: 8px;
    }

    .finding-header {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.875rem;
        font-weight: 500;
        margin-bottom: 12px;
    }

    .finding-message {
        color: var(--text);
        font-size: 1rem;
        line-height: 1.5;
        margin-bottom: 8px;
    }

    .finding-meta {
        color: var(--muted);
        font-size: 0.875rem;
        font-family: 'IBM Plex Mono', monospace;
        margin-top: 12px;
    }

    .status-good {
        background: var(--good-bg);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 16px;
    }

    .status-good-title {
        color: var(--good);
        font-size: 1.125rem;
        font-weight: 500;
        margin-bottom: 8px;
    }

    .status-good-text {
        color: var(--muted);
        font-size: 0.875rem;
        line-height: 1.6;
    }

    .moment-caption {
        color: var(--muted);
        font-size: 0.875rem;
        margin: 8px 0 16px 0;
    }

    .stButton > button {
        background: var(--accent) !important;
        color: var(--on-accent) !important;
        border: 1px solid var(--accent) !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
        min-height: 48px;
        transition: background 150ms var(--ease), border-color 150ms var(--ease);
    }

    .stButton > button p,
    .stButton > button span,
    .stButton > button div {
        color: var(--on-accent) !important;
        font-weight: 500 !important;
    }

    .stButton > button:hover {
        background: #a4e2b0 !important;
        border-color: #a4e2b0 !important;
    }

    .stButton > button:focus {
        box-shadow: 0 0 0 2px var(--bg), 0 0 0 4px var(--accent) !important;
    }

    .stSelectbox > div > div {
        background: var(--surface);
        border-color: var(--border);
        border-radius: 8px;
    }

    div[data-testid="stDownloadButton"] button {
        background: transparent;
        color: var(--text);
        border: 1px solid var(--border);
        border-radius: 8px;
        min-height: 48px;
        transition: border-color 150ms var(--ease);
    }

    div[data-testid="stDownloadButton"] button p {
        color: var(--text);
    }

    div[data-testid="stDownloadButton"] button:hover {
        border-color: var(--accent);
    }

    [data-testid="stExpander"] {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
    }

    [data-testid="stExpander"] summary {
        color: var(--text);
    }

    code, pre {
        font-family: 'IBM Plex Mono', monospace !important;
    }

    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--border);
        padding: 16px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] {
        color: var(--muted);
    }

    [data-testid="stMetricValue"] {
        color: var(--text);
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--surface);
        border-color: var(--border);
        border-radius: 12px;
    }

    [data-testid="stAlert"] {
        border-radius: 12px;
    }

    hr {
        border: 0 !important;
        border-top: 1px solid var(--border) !important;
        background: none !important;
        opacity: 1 !important;
    }

    [data-testid="stSidebar"] a {
        color: var(--accent) !important;
        text-decoration: none;
    }

    [data-testid="stSidebar"] a:hover {
        text-decoration: underline;
    }

    .stSelectbox div[data-baseweb="select"] * {
        color: var(--text) !important;
        -webkit-text-fill-color: var(--text) !important;
    }

    /* Streamlit draws bordered containers and expanders with its own
       theme border; force the hairline. */
    [data-testid="stVerticalBlock"],
    [data-testid="stExpander"] details,
    [data-testid="stExpanderDetails"] {
        border-color: var(--border) !important;
    }

    .footer {
        color: var(--muted);
        font-size: 0.875rem;
        border-top: 1px solid var(--border);
        padding-top: 24px;
        margin-top: 48px;
        line-height: 1.75;
    }

    .footer a {
        color: var(--accent);
        text-decoration: none;
    }

    .footer a:hover {
        text-decoration: underline;
    }

    @media (prefers-reduced-motion: reduce) {
        * { transition-duration: 0.01ms !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DIAGNOSTIC SCENARIOS
# ============================================================

SCENARIOS = {
    "Healthy training": (
        "A small model trains normally with finite losses and gradients."
    ),
    "Exploding gradients": (
        "A deliberately unstable optimization setup produces unusually "
        "large gradients and parameter updates."
    ),
    "Numerical instability": (
        "A model layer produces non-finite values during its forward pass."
    ),
    "Dataset problems": (
        "A sample dataset contains duplicates, class imbalance, and "
        "invalid labels."
    ),
}


def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)


# ============================================================
# SCENARIO 1: HEALTHY TRAINING
# ============================================================

def run_healthy():
    set_seed()

    model = nn.Sequential(
        nn.Linear(8, 32),
        nn.ReLU(),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 2),
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    doctor = Doctor(
        model,
        optimizer,
        every=1,
        options={"gradients": {"explode_norm": 1e4}},
    )

    doctor.attach()

    losses = []
    model.train()

    try:
        for _ in range(8):
            x = torch.randn(32, 8)
            y = torch.randint(0, 2, (32,))

            optimizer.zero_grad()
            output = model(x)
            loss = nn.functional.cross_entropy(output, y)

            loss.backward()
            optimizer.step()

            loss_value = float(loss.detach())
            doctor.record_loss(train=loss_value)
            losses.append(loss_value)

        findings = doctor.findings()

    finally:
        doctor.remove()

    return {
        "findings": findings,
        "steps": len(losses),
        "losses": losses,
        "device": "CPU",
    }


# ============================================================
# SCENARIO 2: EXPLODING GRADIENTS
# ============================================================

def run_exploding():
    set_seed()

    model = nn.Linear(8, 2)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=1.0,
    )

    doctor = Doctor(
        model,
        optimizer,
        every=1,
        options={"gradients": {"explode_norm": 10.0}},
    )

    doctor.attach()
    model.train()

    try:
        x = torch.randn(32, 8)
        y = torch.randn(32, 2)

        optimizer.zero_grad()
        output = model(x)
        loss = nn.functional.mse_loss(output, y) * 1000

        loss.backward()
        optimizer.step()

        loss_value = float(loss.detach())
        doctor.record_loss(train=loss_value)

        findings = doctor.findings()

    finally:
        doctor.remove()

    return {
        "findings": findings,
        "steps": 1,
        "losses": [loss_value],
        "device": "CPU",
    }


# ============================================================
# SCENARIO 3: NUMERICAL INSTABILITY
# ============================================================

class OverflowLayer(nn.Module):
    """Produces Inf from finite inputs to demonstrate layer detection."""

    def forward(self, x):
        return x * 1e38 * 1e10


def run_numerics():
    model = nn.Sequential(
        nn.Linear(4, 4),
        OverflowLayer(),
        nn.ReLU(),
    )

    doctor = Doctor(model, every=1)
    doctor.attach()
    model.train()

    try:
        x = torch.ones(8, 4)

        with torch.no_grad():
            model(x)

        doctor.step()
        findings = doctor.findings()

    finally:
        doctor.remove()

    return {
        "findings": findings,
        "steps": 1,
        "losses": [],
        "device": "CPU",
    }


# ============================================================
# SCENARIO 4: DATASET PROBLEMS
# ============================================================

def run_dataset():
    samples = [f"image_{i:03d}" for i in range(100)]
    samples[-1] = samples[0]

    labels = ["cat"] * 90 + ["dog"] * 9 + ["unknown"]

    analyzer = DatasetAnalyzer(
        samples=samples,
        labels=labels,
        allowed_labels=["cat", "dog"],
    )

    findings = analyzer.findings()

    return {
        "findings": findings,
        "steps": 0,
        "losses": [],
        "device": "CPU",
    }


# ============================================================
# SCENARIO EXECUTION
# ============================================================

def execute_scenario(name: str):
    scenarios = {
        "Healthy training": run_healthy,
        "Exploding gradients": run_exploding,
        "Numerical instability": run_numerics,
        "Dataset problems": run_dataset,
    }

    if name not in scenarios:
        raise ValueError(f"Unknown scenario: {name}")

    return scenarios[name]()


@st.cache_resource(show_spinner=False)
def preview_result():
    """Real output of the exploding-gradients scenario, shown before
    the first click so the page opens on an actual finding."""
    return run_exploding()


# ============================================================
# RESULT HELPERS
# ============================================================

def severity_name(severity):
    value = getattr(severity, "value", severity)

    if isinstance(value, str):
        normalized = value.strip().lower()

        if normalized in {"critical", "crit", "error"}:
            return "CRITICAL"

        if normalized in {"warning", "warn"}:
            return "WARNING"

        return "INFO"

    if value == 3:
        return "CRITICAL"

    if value == 2:
        return "WARNING"

    return "INFO"


def severity_color(severity):
    colors = {
        "CRITICAL": "#e47777",
        "WARNING": "#d8ad65",
        "INFO": "#a0aaa3",
    }

    return colors[severity_name(severity)]


def format_loss(value):
    try:
        value = float(value)

        if not torch.isfinite(torch.tensor(value)):
            return "Non-finite"

        return f"{value:.6f}"

    except (TypeError, ValueError):
        return "Unavailable"


# ============================================================
# FINDING RENDERER
# ============================================================

def render_findings(findings):
    if not findings:
        st.markdown(
            """
            <div class="status-good">
                <div class="panel-title">Diagnostic status</div>
                <div class="status-good-title">No issues detected</div>
                <div class="status-good-text">
                    TorchDoctor completed the diagnostic run without
                    identifying any findings. The monitored checks
                    did not report problems in this scenario.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    for finding in findings:
        level = severity_name(finding.severity)
        color = severity_color(finding.severity)

        code = html.escape(str(finding.code))
        message = html.escape(str(finding.message))

        with st.container(border=True):
            st.markdown(
                f"""
                <div class="finding-header" style="color:{color};">
                    {level} / {code}
                </div>
                <div class="finding-message">
                    {message}
                </div>
                """,
                unsafe_allow_html=True,
            )

            layer = getattr(finding, "layer", None)

            if layer:
                st.caption(f"Layer: {layer}")

            step = getattr(finding, "step", None)
            occurrences = getattr(finding, "occurrences", None)

            metadata = []

            if step is not None:
                metadata.append(f"Step: {step}")

            if occurrences is not None:
                metadata.append(f"Occurrences: {occurrences}")

            if metadata:
                st.markdown(
                    f'<div class="finding-meta">'
                    f'{html.escape("  |  ".join(metadata))}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            evidence = getattr(finding, "evidence", None) or {}

            if evidence:
                with st.expander(
                    "View technical evidence",
                    expanded=False,
                ):
                    st.json(evidence, expanded=False)

            suggestions = getattr(finding, "suggestions", None) or []

            if suggestions:
                st.markdown("**Recommended actions**")

                for suggestion in suggestions:
                    st.markdown(f"- {suggestion}")


# ============================================================
# METRICS
# ============================================================

def render_metrics(findings, steps):
    critical = sum(
        1 for finding in findings
        if severity_name(finding.severity) == "CRITICAL"
    )

    warnings = sum(
        1 for finding in findings
        if severity_name(finding.severity) == "WARNING"
    )

    columns = st.columns(4)

    values = [
        ("Total findings", len(findings)),
        ("Critical", critical),
        ("Warnings", warnings),
        ("Training steps", steps),
    ]

    for column, (label, value) in zip(columns, values):
        with column:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">
                        {html.escape(label)}
                    </div>
                    <div class="metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ============================================================
# LOSS PRESENTATION
# ============================================================

def render_loss_history(losses):
    if not losses:
        return

    st.markdown("#### Loss history")

    if len(losses) == 1:
        loss_value = format_loss(losses[0])

        st.markdown(
            f"""
            <div class="panel">
                <div class="panel-title">Recorded training loss</div>
                <div class="metric-value">{loss_value}</div>
                <p class="muted">
                    One training step was recorded. A trend chart
                    requires multiple observations.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    valid_losses = []

    for value in losses:
        try:
            numeric_value = float(value)

            if torch.isfinite(torch.tensor(numeric_value)):
                valid_losses.append(numeric_value)
            else:
                valid_losses.append(None)

        except (TypeError, ValueError):
            valid_losses.append(None)

    if all(value is None for value in valid_losses):
        st.warning("No finite loss values are available to plot.")
        return

    st.line_chart(
        {"Training loss": valid_losses},
        height=224,
        use_container_width=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        st.caption(f"Initial loss: {format_loss(losses[0])}")

    with col2:
        st.caption(f"Final loss: {format_loss(losses[-1])}")


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <span class="brand-mark">T</span> TorchDoctor
        </div>
        <div class="brand-caption">
            PyTorch training diagnostics
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown(
        '<div class="sidebar-heading">Demo environment</div>',
        unsafe_allow_html=True,
    )
    st.caption(f"PyTorch {torch.__version__}")
    st.caption("Execution device: CPU")
    st.caption("Execution: App server")

    st.divider()

    st.markdown(
        '<div class="sidebar-heading">Project links</div>',
        unsafe_allow_html=True,
    )
    st.markdown("[GitHub](https://github.com/ycusif/torchdoctor)")
    st.markdown("[PyPI](https://pypi.org/project/torchdoctor/)")

    st.divider()
    st.caption("Version 0.1.1")


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <h1 class="hero-brand">TorchDoctor</h1>
        <div class="hero-tagline">
            Find the step where your training went wrong.
        </div>
        <div class="hero-description">
            TorchDoctor helps diagnose PyTorch training problems. Monitor
            gradients, activations and optimization behavior, and analyze
            dataset quality. Explore example scenarios to inspect findings,
            technical evidence and recommended actions.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SCENARIO SELECTOR
# ============================================================

left, right = st.columns([1.35, 1])

with left:
    st.markdown("### Diagnostic scenario")

    selected_scenario = st.selectbox(
        "Choose a scenario",
        options=list(SCENARIOS.keys()),
        label_visibility="collapsed",
    )

    st.markdown(
        f'<p class="muted">{html.escape(SCENARIOS[selected_scenario])}</p>',
        unsafe_allow_html=True,
    )

with right:
    st.markdown("### Execution")

    st.markdown(
        """
        <div class="panel">
            <div class="panel-title">Environment</div>
            <b>CPU execution</b>
            <p class="muted">
                Scenarios execute in the Streamlit app process using CPU
                resources. No external training service is required.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


run_clicked = st.button(
    "Run diagnostics",
    type="primary",
    use_container_width=True,
)


# ============================================================
# EXECUTE SELECTED SCENARIO
# ============================================================

if run_clicked:
    try:
        with st.spinner("Running diagnostic scenario..."):
            result = execute_scenario(selected_scenario)

        st.session_state["diagnostic_result"] = result
        st.session_state["diagnostic_scenario"] = selected_scenario

    except Exception as exc:
        st.session_state.pop("diagnostic_result", None)
        st.session_state.pop("diagnostic_scenario", None)

        st.error(f"Diagnostic execution failed: {exc}")


# ============================================================
# DISPLAY RESULTS
# ============================================================

result = st.session_state.get("diagnostic_result")

if result is not None:
    st.divider()

    st.markdown("### Diagnostic results")

    scenario_name = st.session_state.get(
        "diagnostic_scenario",
        "Unknown",
    )

    st.caption(f"Scenario: {scenario_name}")

    findings = result["findings"]

    render_metrics(findings, result["steps"])

    st.markdown("#### Findings")
    render_findings(findings)

    render_loss_history(result["losses"])

    st.divider()

    st.markdown("### HTML diagnostic report")

    st.markdown(
        '<p class="muted">'
        'Generate a standalone report containing the findings '
        'from this diagnostic run.'
        '</p>',
        unsafe_allow_html=True,
    )

    try:
        report_html = render_html_report(
            findings,
            title=f"TorchDoctor - {scenario_name}",
        )

        st.download_button(
            label="Download HTML report",
            data=report_html,
            file_name="torchdoctor_report.html",
            mime="text/html",
            use_container_width=True,
        )

        with st.expander("Preview HTML report"):
            st.components.v1.html(
                report_html,
                height=700,
                scrolling=True,
            )

    except Exception as exc:
        st.error(f"Could not generate the HTML report: {exc}")


# ============================================================
# EMPTY STATE: ONE REAL FINDING
# ============================================================

else:
    st.divider()

    st.markdown("### What a finding looks like")
    st.markdown(
        '<p class="moment-caption">'
        'Live output from the Exploding gradients scenario. '
        'Run it above to see the full report.'
        '</p>',
        unsafe_allow_html=True,
    )

    try:
        preview = preview_result()
        top = [
            f for f in preview["findings"]
            if severity_name(f.severity) == "CRITICAL"
        ][:1] or preview["findings"][:1]
        if top:
            render_findings(top)
        else:
            st.caption("The preview run reported no findings.")
    except Exception as exc:
        st.caption(f"Preview unavailable: {exc}")


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        <strong>TorchDoctor</strong>
        <br>
        Open-source diagnostics for PyTorch training workflows.
        <br><br>
        <a href="https://github.com/ycusif/torchdoctor">GitHub</a>
        &nbsp; · &nbsp;
        <a href="https://pypi.org/project/torchdoctor/">PyPI</a>
    </div>
    """,
    unsafe_allow_html=True,
)