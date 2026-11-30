"""
FlowSight — Streamlit Web Application
-------------------------------------
From raw messy tables to governed, insight-rich, model-ready data flows.
Automated cleaning, PII governance, visual exploration, and leak-free AutoML.
"""

from __future__ import annotations

import html
import importlib.util
import inspect
import io
import json
import pickle
import re
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from autodata import FlowSightEngine, generate_sample_dataset


# ---------------------------------------------------------------------------
# Page Config & Compatibility Helpers
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="FlowSight — Data Flow, Privacy & AutoML Studio",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

HAS_OPENPYXL = importlib.util.find_spec("openpyxl") is not None
_USE_WIDTH_STRETCH = "width" in inspect.signature(st.button).parameters
STRETCH: dict[str, Any] = (
    {"width": "stretch"} if _USE_WIDTH_STRETCH else {"use_container_width": True}
)


def alt_field(col_name: str) -> str:
    """Escape special Vega-Lite field path characters (dots, brackets, colons)."""
    return re.sub(r"([.\[\]:])", r"\\\1", str(col_name))


def esc(text: Any) -> str:
    """HTML-escape dynamic strings before embedding in styled markup."""
    return html.escape(str(text), quote=True)


# ---------------------------------------------------------------------------
# FlowSight Design System (CSS)
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }
    /* Hero Banner */
    .hero-banner {
        background: radial-gradient(circle at 88% 18%, rgba(14, 165, 233, 0.22), transparent 45%),
                    linear-gradient(135deg, #0B1120 0%, #162033 58%, #0C4A6E 100%);
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 18px;
        padding: 1.35rem 1.65rem;
        margin-bottom: 1rem;
        box-shadow: 0 12px 32px rgba(2, 6, 23, 0.42);
    }
    .hero-top {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: flex-start;
        gap: 1rem;
    }
    .hero-kicker {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #38BDF8;
        margin-bottom: 0.2rem;
    }
    .hero-title {
        font-size: 1.9rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0 0 0.25rem 0;
        line-height: 1.15;
    }
    .hero-subtitle {
        color: #CBD5E1;
        font-size: 0.94rem;
        margin: 0;
    }
    /* 4-Stage Flow Stepper */
    .flow-stepper {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        align-items: center;
    }
    .flow-step {
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid rgba(148, 163, 184, 0.28);
        background: rgba(15, 23, 42, 0.55);
        color: #94A3B8;
    }
    .flow-step-done {
        border-color: rgba(52, 211, 153, 0.45);
        background: rgba(16, 185, 129, 0.16);
        color: #A7F3D0;
    }
    .flow-step-active {
        border-color: rgba(56, 189, 248, 0.55);
        background: rgba(14, 165, 233, 0.22);
        color: #E0F2FE;
    }
    /* Status Pills */
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.9rem;
    }
    .status-pill {
        display: inline-block;
        padding: 0.24rem 0.72rem;
        border-radius: 999px;
        font-size: 0.77rem;
        font-weight: 600;
        background: rgba(37, 99, 235, 0.18);
        border: 1px solid rgba(96, 165, 250, 0.36);
        color: #BFDBFE;
    }
    .status-pill-cyan {
        background: rgba(14, 165, 233, 0.18);
        border-color: rgba(56, 189, 248, 0.42);
        color: #BAE6FD;
    }
    .status-pill-green {
        background: rgba(16, 185, 129, 0.18);
        border-color: rgba(52, 211, 153, 0.4);
        color: #A7F3D0;
    }
    .status-pill-amber {
        background: rgba(245, 158, 11, 0.18);
        border-color: rgba(251, 191, 36, 0.4);
        color: #FDE68A;
    }
    /* Glass Feature & Health Cards */
    .fs-card {
        background: rgba(30, 41, 59, 0.58);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 14px;
        padding: 1rem 1.1rem;
        height: 100%;
    }
    .fs-card-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 0.35rem;
    }
    .fs-card-body {
        font-size: 0.86rem;
        color: #CBD5E1;
        line-height: 1.45;
        margin: 0;
    }
    .fs-meta-tag {
        display: inline-block;
        margin-top: 0.55rem;
        padding: 0.16rem 0.52rem;
        border-radius: 6px;
        font-size: 0.72rem;
        font-weight: 600;
        background: rgba(56, 189, 248, 0.14);
        color: #7DD3FC;
    }
    .fs-health-card {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.75rem 0.9rem;
    }
    .fs-health-label {
        font-size: 0.76rem;
        color: #94A3B8;
        font-weight: 600;
        display: flex;
        justify-content: space-between;
        margin-bottom: 0.4rem;
    }
    .fs-health-track {
        width: 100%;
        height: 7px;
        border-radius: 999px;
        background: rgba(51, 65, 85, 0.85);
        overflow: hidden;
    }
    .fs-health-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #0EA5E9, #34D399);
    }
    .fs-callout {
        background: rgba(14, 165, 233, 0.1);
        border-left: 4px solid #38BDF8;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.9rem;
        color: #E2E8F0;
        font-size: 0.9rem;
    }
    .fs-winner-banner {
        background: linear-gradient(90deg, rgba(16, 185, 129, 0.16), rgba(14, 165, 233, 0.14));
        border: 1px solid rgba(52, 211, 153, 0.38);
        border-radius: 12px;
        padding: 0.85rem 1.1rem;
        margin: 0.6rem 0 0.9rem 0;
        color: #ECFDF5;
        font-size: 0.95rem;
    }
    /* Metric & Tab Styling */
    div[data-testid="stMetric"] {
        background-color: rgba(30, 41, 59, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.2);
        padding: 0.82rem 1rem;
        border-radius: 12px;
    }
    div[data-baseweb="tab-list"] {
        gap: 0.4rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.18);
        padding-bottom: 0.35rem;
    }
    button[data-baseweb="tab"] {
        border-radius: 10px !important;
        padding: 0.45rem 0.9rem !important;
        font-weight: 600 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: rgba(14, 165, 233, 0.16) !important;
        color: #7DD3FC !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session State & Data Helpers
# ---------------------------------------------------------------------------

def init_state() -> None:
    defaults: dict[str, Any] = {
        "tool": FlowSightEngine(),
        "raw_df": None,
        "df": None,
        "dataset_name": None,
        "file_signature": None,
        "cleaning_report": None,
        "pii_findings": None,
        "report": None,
        "model_result": None,
        "health_before": None,
        "batch_predictions": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def set_active_dataset(df: pd.DataFrame, name: str, signature: Any) -> None:
    tool = FlowSightEngine()
    st.session_state.tool = tool
    st.session_state.raw_df = df.copy()
    st.session_state.df = df.copy()
    st.session_state.dataset_name = name
    st.session_state.file_signature = signature
    st.session_state.cleaning_report = None
    st.session_state.pii_findings = tool.security.detect_pii(df)
    st.session_state.report = tool.analyzer.analyze(df)
    st.session_state.health_before = st.session_state.report["health"]
    st.session_state.model_result = None
    st.session_state.batch_predictions = None


def clear_active_dataset() -> None:
    for key in (
        "raw_df",
        "df",
        "dataset_name",
        "file_signature",
        "cleaning_report",
        "pii_findings",
        "report",
        "model_result",
        "health_before",
        "batch_predictions",
    ):
        st.session_state[key] = None
    st.session_state.tool = FlowSightEngine()


def handle_uploaded_file(uploaded_file: Any) -> None:
    if uploaded_file is None:
        return
    sig = (uploaded_file.name, uploaded_file.size)
    if st.session_state.file_signature != sig:
        try:
            loaded_df = st.session_state.tool.load_file(uploaded_file, uploaded_file.name)
            set_active_dataset(loaded_df, uploaded_file.name, sig)
            st.toast(f"Loaded {uploaded_file.name} ({len(loaded_df):,} rows)", icon="✅")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not read file: {exc}")


def run_cleaning_pipeline(
    df: pd.DataFrame,
    tool: FlowSightEngine,
    *,
    anonymize: bool,
    mask_strategy: str,
    selected_pii_cols: list[str] | None,
    drop_duplicates: bool,
    missing_numeric: str,
    missing_categorical: str,
    handle_outliers: bool,
    iqr_factor: float,
    parse_types: bool,
    normalize_case: str,
) -> None:
    """Execute cleaning, PII masking, and re-profiling in one cohesive step."""
    cleaned = tool.cleaner.clean(
        df,
        drop_duplicates=drop_duplicates,
        missing_numeric=missing_numeric,
        missing_categorical=missing_categorical,
        cap_outliers=handle_outliers,
        iqr_factor=iqr_factor,
        parse_types=parse_types,
        normalize_case=normalize_case,
    )
    detected = tool.security.detect_pii(cleaned)
    target_mask_cols = [
        c for c in (selected_pii_cols if selected_pii_cols is not None else list(detected.keys()))
        if c in detected
    ]
    if anonymize and target_mask_cols:
        cleaned = tool.security.mask_pii(
            cleaned,
            pii_report=detected,
            strategy=mask_strategy,
            columns=target_mask_cols,
        )
        st.session_state.pii_findings = {
            k: v for k, v in detected.items() if k not in target_mask_cols
        }
    else:
        st.session_state.pii_findings = detected

    st.session_state.df = cleaned
    st.session_state.cleaning_report = tool.cleaner.cleaning_report
    st.session_state.report = tool.analyzer.analyze(cleaned)
    st.session_state.model_result = None
    st.session_state.batch_predictions = None


def to_excel_bytes(df: pd.DataFrame) -> bytes:
    if not HAS_OPENPYXL:
        raise RuntimeError("openpyxl is required for Excel (.xlsx) export.")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="FlowSight_Data")
    return buf.getvalue()


init_state()


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

PRESET_DEFAULTS: dict[str, dict[str, Any]] = {
    "Balanced": {
        "anonymize": True,
        "mask_strategy": "partial",
        "drop_duplicates": True,
        "parse_types": True,
        "normalize_case": "title",
        "handle_outliers": True,
        "iqr_factor": 1.5,
        "missing_numeric": "median",
        "missing_categorical": "mode",
    },
    "Strict Privacy": {
        "anonymize": True,
        "mask_strategy": "hash",
        "drop_duplicates": True,
        "parse_types": True,
        "normalize_case": "title",
        "handle_outliers": True,
        "iqr_factor": 1.5,
        "missing_numeric": "median",
        "missing_categorical": "unknown",
    },
    "Minimal Touch": {
        "anonymize": True,
        "mask_strategy": "partial",
        "drop_duplicates": True,
        "parse_types": True,
        "normalize_case": "none",
        "handle_outliers": False,
        "iqr_factor": 2.0,
        "missing_numeric": "none",
        "missing_categorical": "none",
    },
}

with st.sidebar:
    st.markdown("## 🌊 FlowSight")
    st.caption("In-Memory Data Flow · Privacy · AutoML")

    if st.session_state.df is not None:
        cur_df = st.session_state.df
        st.info(
            f"**{st.session_state.dataset_name}**\n\n"
            f"{len(cur_df):,} rows × {len(cur_df.columns)} columns"
        )
        if st.button("↩️ Switch / Clear Dataset", **STRETCH):
            clear_active_dataset()
            st.rerun()

    st.divider()
    st.subheader("📁 Data Source")
    sidebar_uploaded = st.file_uploader(
        "Upload CSV, Excel, or JSON",
        type=["csv", "xlsx", "xls", "json"],
        key="sidebar_uploader",
        help="Processed strictly in-memory. Never written to disk.",
    )
    handle_uploaded_file(sidebar_uploaded)

    st.caption("Quick Demo Datasets:")
    d1, d2 = st.columns(2)
    with d1:
        if st.button("🛒 E-Com", **STRETCH):
            set_active_dataset(
                generate_sample_dataset("ecommerce_messy"),
                "ecommerce_messy_demo.csv",
                ("demo", "ecommerce_messy"),
            )
            st.rerun()
    with d2:
        if st.button("📉 Churn", **STRETCH):
            set_active_dataset(
                generate_sample_dataset("saas_churn"),
                "saas_churn_demo.csv",
                ("demo", "saas_churn"),
            )
            st.rerun()
    if st.button("🏬 Retail Revenue (Regression)", **STRETCH):
        set_active_dataset(
            generate_sample_dataset("retail_revenue"),
            "retail_revenue_demo.csv",
            ("demo", "retail_revenue"),
        )
        st.rerun()

    st.divider()
    st.subheader("🧹 Pipeline Profile")
    preset_name = st.selectbox(
        "Cleaning & privacy preset",
        options=list(PRESET_DEFAULTS.keys()),
        index=0,
        help="Quickly configure cleaning and PII protection rules.",
    )
    preset = PRESET_DEFAULTS[preset_name]

    anonymize = st.checkbox("🔒 Auto-mask detected PII", value=preset["anonymize"])
    mask_strategy = st.selectbox(
        "Masking strategy",
        options=["partial", "hash", "redact"],
        index=["partial", "hash", "redact"].index(preset["mask_strategy"]),
        format_func=lambda s: {
            "partial": "Partial Mask (j***@domain.com)",
            "hash": "Pseudonymize (SHA-256 hash)",
            "redact": "Full Redact ([REDACTED])",
        }[s],
        disabled=not anonymize,
    )

    with st.expander("⚙️ Fine-Tune Pipeline", expanded=False):
        drop_duplicates = st.checkbox("Remove duplicate rows", value=preset["drop_duplicates"])
        parse_types = st.checkbox("Auto-parse currencies & dates", value=preset["parse_types"])
        normalize_case = st.selectbox(
            "Category text casing",
            options=["none", "title", "lower"],
            index=["none", "title", "lower"].index(preset["normalize_case"]),
            format_func=lambda s: {
                "none": "Keep original casing",
                "title": "Title Case (low-cardinality text)",
                "lower": "lowercase (low-cardinality text)",
            }[s],
        )
        handle_outliers = st.checkbox("Cap numeric outliers (IQR)", value=preset["handle_outliers"])
        iqr_factor = st.slider(
            "IQR outlier sensitivity",
            min_value=1.0,
            max_value=3.0,
            value=float(preset["iqr_factor"]),
            step=0.25,
            disabled=not handle_outliers,
        )
        missing_numeric = st.selectbox(
            "Numeric missing values",
            options=["median", "mean", "zero", "none"],
            index=["median", "mean", "zero", "none"].index(preset["missing_numeric"]),
        )
        missing_categorical = st.selectbox(
            "Categorical missing values",
            options=["mode", "unknown", "none"],
            index=["mode", "unknown", "none"].index(preset["missing_categorical"]),
        )

    st.divider()
    with st.expander("🔐 Security Audit Log", expanded=False):
        logs = st.session_state.tool.security.audit_log
        if logs:
            for entry in reversed(logs[-10:]):
                st.caption(f"**{entry['action']}** · {entry['timestamp']}\n{entry['details']}")
        else:
            st.caption("No events recorded yet.")


# ---------------------------------------------------------------------------
# Landing View (Empty State)
# ---------------------------------------------------------------------------

df: pd.DataFrame | None = st.session_state.df
tool: FlowSightEngine = st.session_state.tool

if df is None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-top">
                <div>
                    <div class="hero-kicker">FlowSight Studio</div>
                    <div class="hero-title">🌊 FlowSight</div>
                    <p class="hero-subtitle">
                        Turn raw, messy spreadsheets into governed, insight-rich, model-ready data flows —
                        all strictly in-memory with zero disk persistence.
                    </p>
                </div>
                <div class="flow-stepper">
                    <span class="flow-step flow-step-active">1. Ingest</span>
                    <span class="flow-step">2. Clean & Govern</span>
                    <span class="flow-step">3. Explore</span>
                    <span class="flow-step">4. Model & Score</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        '<div class="fs-card"><div class="fs-card-title">🧹 1. Auto-Clean</div>'
        '<p class="fs-card-body">Standardize messy text, parse currencies & dates, deduplicate rows, impute nulls, and cap IQR outliers.</p></div>',
        unsafe_allow_html=True,
    )
    c2.markdown(
        '<div class="fs-card"><div class="fs-card-title">🔒 2. PII Governance</div>'
        '<p class="fs-card-body">Detect emails, phones, SSNs & cards automatically; preview and mask selectively or encrypt exports with Fernet.</p></div>',
        unsafe_allow_html=True,
    )
    c3.markdown(
        '<div class="fs-card"><div class="fs-card-title">📊 3. Visual Insights</div>'
        '<p class="fs-card-body">Instant 0–100 Data Health Score, anomaly flags, distribution explorers, and segmented target driver scans.</p></div>',
        unsafe_allow_html=True,
    )
    c4.markdown(
        '<div class="fs-card"><div class="fs-card-title">🤖 4. Leak-Free AutoML</div>'
        '<p class="fs-card-body">Benchmark ML models with K-fold CV, inspect ROC/residual diagnostics, and score single rows or batch CSVs.</p></div>',
        unsafe_allow_html=True,
    )

    st.markdown("### 📤 Upload Your Dataset")
    landing_uploaded = st.file_uploader(
        "Drop a CSV, Excel (.xlsx/.xls), or JSON file to begin",
        type=["csv", "xlsx", "xls", "json"],
        key="landing_uploader",
    )
    handle_uploaded_file(landing_uploaded)

    st.markdown("### ⚡ Or Explore a Guided Demo Dataset")
    q1, q2, q3 = st.columns(3)
    with q1:
        st.markdown(
            '<div class="fs-card"><div class="fs-card-title">🛒 Messy E-Commerce</div>'
            '<p class="fs-card-body">Contains customer emails, phone numbers, <code>$</code> currency strings, mixed casing, nulls, duplicates, and outliers.</p>'
            '<span class="fs-meta-tag">410 rows · PII + Cleaning Showcase</span></div>',
            unsafe_allow_html=True,
        )
        st.write("")
        if st.button("Launch E-Commerce Demo", type="primary", key="landing_ecom", **STRETCH):
            set_active_dataset(
                generate_sample_dataset("ecommerce_messy"),
                "ecommerce_messy_demo.csv",
                ("demo", "ecommerce_messy"),
            )
            st.rerun()

    with q2:
        st.markdown(
            '<div class="fs-card"><div class="fs-card-title">📉 SaaS Customer Churn</div>'
            '<p class="fs-card-body">Subscription accounts with tenure, monthly spend, support tickets, active scores, and binary churn outcome.</p>'
            '<span class="fs-meta-tag">500 rows · Binary Classification</span></div>',
            unsafe_allow_html=True,
        )
        st.write("")
        if st.button("Launch SaaS Churn Demo", key="landing_churn", **STRETCH):
            set_active_dataset(
                generate_sample_dataset("saas_churn"),
                "saas_churn_demo.csv",
                ("demo", "saas_churn"),
            )
            st.rerun()

    with q3:
        st.markdown(
            '<div class="fs-card"><div class="fs-card-title">🏬 Retail Store Revenue</div>'
            '<p class="fs-card-body">Multi-region store metrics with dates, ad spend, foot traffic, discounts, and daily revenue in USD.</p>'
            '<span class="fs-meta-tag">450 rows · Regression Forecasting</span></div>',
            unsafe_allow_html=True,
        )
        st.write("")
        if st.button("Launch Retail Revenue Demo", key="landing_retail", **STRETCH):
            set_active_dataset(
                generate_sample_dataset("retail_revenue"),
                "retail_revenue_demo.csv",
                ("demo", "retail_revenue"),
            )
            st.rerun()
    st.stop()


# ---------------------------------------------------------------------------
# Active Workspace Header & Flow Stepper
# ---------------------------------------------------------------------------

report = st.session_state.report or tool.analyzer.analyze(df)
health = report["health"]
pii_findings = st.session_state.pii_findings or {}
clean_done = st.session_state.cleaning_report is not None
model_done = st.session_state.model_result is not None

health_pill_cls = "status-pill-green" if health["score"] >= 80 else "status-pill-amber"
pii_pill_cls = "status-pill-amber" if pii_findings else "status-pill-green"
pii_text = f"PII Flagged: {len(pii_findings)} col(s)" if pii_findings else "PII Governed ✅"

step2_cls = "flow-step-done" if (clean_done and not pii_findings) else "flow-step-active"
step3_cls = "flow-step-done" if report.get("target") else "flow-step-active"
step4_cls = "flow-step-done" if model_done else "flow-step"

st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-top">
            <div>
                <div class="hero-kicker">FlowSight Active Flow</div>
                <div class="hero-title">🌊 FlowSight Studio</div>
                <p class="hero-subtitle">Active dataset: <strong>{esc(st.session_state.dataset_name)}</strong></p>
            </div>
            <div class="flow-stepper">
                <span class="flow-step flow-step-done">✓ 1. Ingest</span>
                <span class="flow-step {step2_cls}">{'✓ ' if clean_done and not pii_findings else ''}2. Clean & Govern</span>
                <span class="flow-step {step3_cls}">3. Explore</span>
                <span class="flow-step {step4_cls}">{'✓ ' if model_done else ''}4. Model & Export</span>
            </div>
        </div>
        <div class="badge-row">
            <span class="status-pill status-pill-cyan">{len(df):,} rows × {len(df.columns)} cols</span>
            <span class="status-pill {health_pill_cls}">Health: {health['score']}/100 (Grade {health['grade']})</span>
            <span class="status-pill {pii_pill_cls}">{pii_text}</span>
            <span class="status-pill">{'Cleaned ✅' if clean_done else 'Raw Data'}</span>
            <span class="status-pill">{'Model Ready 🤖' if model_done else 'No Model Yet'}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Main Workspace Tabs
# ---------------------------------------------------------------------------

tab_overview, tab_clean, tab_explore, tab_model, tab_export = st.tabs(
    [
        "👀 Overview & Quality",
        "🧹 Clean & Secure",
        "📊 Explore & Insights",
        "🤖 AutoML Studio",
        "💾 Export & Audit",
    ]
)


# ===== TAB 1: OVERVIEW & QUALITY =====
with tab_overview:
    summary = report["summary"]

    # Actionable contextual prompt for raw/PII datasets
    if not clean_done and (pii_findings or summary["missing_cells"] > 0 or summary["duplicates"] > 0):
        action_l, action_r = st.columns([3.0, 1.2])
        with action_l:
            st.markdown(
                f"""
                <div class="fs-callout">
                    <strong>Recommended Next Step:</strong> Detected <strong>{len(pii_findings)}</strong> PII column(s),
                    <strong>{summary['missing_cells']:,}</strong> missing cells, and
                    <strong>{summary['duplicates']:,}</strong> duplicate rows.
                    Run the <strong>{esc(preset_name)}</strong> pipeline now or customize options in <em>Clean &amp; Secure</em>.
                </div>
                """,
                unsafe_allow_html=True,
            )
        with action_r:
            if st.button("⚡ Quick Clean & Mask", type="primary", key="quick_clean_btn", **STRETCH):
                with st.spinner("Running FlowSight pipeline..."):
                    run_cleaning_pipeline(
                        df,
                        tool,
                        anonymize=anonymize,
                        mask_strategy=mask_strategy,
                        selected_pii_cols=None,
                        drop_duplicates=drop_duplicates,
                        missing_numeric=missing_numeric,
                        missing_categorical=missing_categorical,
                        handle_outliers=handle_outliers,
                        iqr_factor=iqr_factor,
                        parse_types=parse_types,
                        normalize_case=normalize_case,
                    )
                st.toast("Dataset cleaned and PII protected!", icon="✅")
                st.rerun()

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Rows", f"{summary['rows']:,}")
    m2.metric("Columns", f"{summary['columns']}")
    m3.metric("Missing Cells", f"{summary['missing_cells']:,}", f"{summary['missing_pct']}%", delta_color="inverse")
    m4.metric("Duplicates", f"{summary['duplicates']:,}")
    m5.metric("Health Score", f"{health['score']}/100", f"Grade {health['grade']}")

    # Visual 4-Pillar Data Health Cards
    st.markdown("#### 🏥 Data Health Pillars")
    hp1, hp2, hp3, hp4 = st.columns(4)
    pillars = [
        (hp1, "Completeness", health["completeness"], 40.0),
        (hp2, "Uniqueness", health["uniqueness"], 20.0),
        (hp3, "Schema Health", health["schema"], 20.0),
        (hp4, "Stability", health["stability"], 20.0),
    ]
    for col_box, label, val, max_pts in pillars:
        pct = max(0.0, min(100.0, (float(val) / max_pts) * 100.0))
        col_box.markdown(
            f"""
            <div class="fs-health-card">
                <div class="fs-health-label">
                    <span>{label}</span>
                    <span>{val}/{int(max_pts)}</span>
                </div>
                <div class="fs-health-track">
                    <div class="fs-health-fill" style="width: {pct:.1f}%;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    left_col, right_col = st.columns([1.45, 1.0])
    with left_col:
        st.subheader("🧬 Column Schema & Quality Profile")
        profile_df = pd.DataFrame(report["profile"])
        roles_available = ["All"] + sorted(profile_df["Role"].unique().tolist())
        role_filter = st.radio(
            "Filter by inferred role",
            options=roles_available,
            horizontal=True,
            key="overview_role_filter",
        )
        filtered_profile = (
            profile_df if role_filter == "All" else profile_df[profile_df["Role"] == role_filter]
        )
        st.dataframe(
            filtered_profile,
            **STRETCH,
            hide_index=True,
            column_config={
                "Completeness %": st.column_config.ProgressColumn(
                    "Completeness %",
                    min_value=0,
                    max_value=100,
                    format="%.1f%%",
                ),
            },
        )

    with right_col:
        st.subheader("🕳️ Missing Values by Column")
        miss_series = df.isna().sum()
        miss_df = miss_series[miss_series > 0].reset_index()
        miss_df.columns = ["Column", "Missing"]
        if miss_df.empty:
            st.success("✅ Zero missing values across all columns!")
        else:
            chart = (
                alt.Chart(miss_df)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#F59E0B")
                .encode(
                    x=alt.X("Missing:Q", title="Missing Count"),
                    y=alt.Y("Column:N", sort="-x", title=None),
                    tooltip=["Column", "Missing"],
                )
                .properties(height=max(180, len(miss_df) * 28))
            )
            st.altair_chart(chart, **STRETCH)

    st.subheader("🔎 Interactive Data Preview")
    f1, f2, f3 = st.columns([1.6, 1.4, 0.8])
    with f1:
        search_text = st.text_input("Filter rows containing text", placeholder="Type a keyword to search across columns...")
    with f2:
        selected_preview_cols = st.multiselect(
            "Visible columns (all if empty)",
            options=df.columns.tolist(),
            default=[],
        )
    with f3:
        preview_limit = st.selectbox("Rows to show", [50, 100, 250, 500], index=1)

    preview_df = df[selected_preview_cols] if selected_preview_cols else df
    if search_text.strip():
        mask = preview_df.astype(str).apply(
            lambda col: col.str.contains(search_text.strip(), case=False, na=False, regex=False)
        ).any(axis=1)
        preview_df = preview_df[mask]
        st.caption(f"Showing {min(len(preview_df), preview_limit):,} of {len(preview_df):,} matching row(s)")

    st.dataframe(preview_df.head(preview_limit), **STRETCH)


# ===== TAB 2: CLEAN & SECURE =====
with tab_clean:
    st.subheader("Automated Cleaning & PII Governance")

    pii_desc = f"Mask ({mask_strategy})" if anonymize else "PII Masking Off"
    outlier_desc = f"Cap Outliers ({iqr_factor}x IQR)" if handle_outliers else "Keep Outliers"
    st.markdown(
        f"""
        <div class="fs-callout">
            <strong>Active Pipeline ({esc(preset_name)}):</strong>
            {'Deduplicate' if drop_duplicates else 'Keep Duplicates'} ·
            {'Parse Currencies & Dates' if parse_types else 'Raw Types'} ·
            Impute (num: <code>{esc(missing_numeric)}</code>, cat: <code>{esc(missing_categorical)}</code>) ·
            {esc(outlier_desc)} · {esc(pii_desc)}
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_pii_cols: list[str] = []
    if pii_findings:
        selected_pii_cols = st.multiselect(
            "Select PII columns to mask when Auto-mask is enabled",
            options=list(pii_findings.keys()),
            default=list(pii_findings.keys()),
            disabled=not anonymize,
        )

    btn_col1, btn_col2, _ = st.columns([1.3, 1.0, 1.9])
    with btn_col1:
        run_clean = st.button("🧹 Run Auto-Clean & Security Scan", type="primary", **STRETCH)
    with btn_col2:
        reset_raw = st.button("↩️ Reset to Original Data", **STRETCH)

    if reset_raw and st.session_state.raw_df is not None:
        raw = st.session_state.raw_df.copy()
        st.session_state.df = raw
        st.session_state.cleaning_report = None
        st.session_state.pii_findings = tool.security.detect_pii(raw)
        st.session_state.report = tool.analyzer.analyze(raw)
        st.session_state.model_result = None
        st.session_state.batch_predictions = None
        st.toast("Restored original uploaded dataset.", icon="↩️")
        st.rerun()

    if run_clean:
        with st.status("Running FlowSight pipeline...", expanded=True) as status:
            st.write("1. Standardizing text, parsing currencies/dates, imputing nulls & capping outliers...")
            st.write("2. Scanning PII patterns and applying selected masking strategy...")
            run_cleaning_pipeline(
                df,
                tool,
                anonymize=anonymize,
                mask_strategy=mask_strategy,
                selected_pii_cols=selected_pii_cols,
                drop_duplicates=drop_duplicates,
                missing_numeric=missing_numeric,
                missing_categorical=missing_categorical,
                handle_outliers=handle_outliers,
                iqr_factor=iqr_factor,
                parse_types=parse_types,
                normalize_case=normalize_case,
            )
            st.write("3. Refreshing Data Health Score and analytical profile...")
            status.update(label="Cleaning & security scan complete!", state="complete", expanded=False)
        st.rerun()

    # PII Governance Panel
    st.markdown("#### 🔒 PII Detection & Live Masking Preview")
    if pii_findings:
        pii_rows = [
            {
                "Column": col,
                "Detected Type": meta["type"],
                "Confidence": meta["confidence"].upper(),
                "Sample Matches": f"{meta['matches']}/{meta['sample_checked']}",
                "Reason": meta["reason"],
            }
            for col, meta in pii_findings.items()
        ]
        st.warning(f"Detected {len(pii_rows)} potential PII column(s). Review the live preview below and run Auto-Clean to protect them.")
        p_left, p_right = st.columns([1.0, 1.2])
        with p_left:
            st.dataframe(pd.DataFrame(pii_rows), **STRETCH, hide_index=True)
        with p_right:
            if selected_pii_cols:
                preview_mask_df = tool.security.preview_masking(
                    df,
                    pii_findings,
                    strategy=mask_strategy,
                    columns=selected_pii_cols,
                    rows=5,
                )
                st.dataframe(preview_mask_df, **STRETCH, hide_index=True)
            else:
                st.info("Select at least one PII column above to preview masking.")
    else:
        st.success("✅ No unmasked PII detected in the active dataset.")

    # Cleaning Summary
    if st.session_state.cleaning_report:
        cr = st.session_state.cleaning_report
        st.markdown("#### ✨ Cleaning Impact Summary")
        before_health = st.session_state.health_before or health
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Rows", f"{cr['final_shape']['rows']:,}", f"-{cr['duplicates_removed']:,} dupes")
        c2.metric("Missing Cells", f"{cr['missing_after']:,}", f"{cr['missing_after'] - cr['missing_before']:+,}", delta_color="inverse")
        c3.metric("Types Parsed", f"{len(cr['converted_types'])}")
        c4.metric("Outliers Capped", f"{cr['total_outliers_capped']:,}")
        c5.metric("Health Score", f"{health['score']}/100", f"{round(health['score'] - before_health['score'], 1):+.1f}")

        det1, det2 = st.columns(2)
        with det1:
            st.markdown("**Type Conversions & Dropped Columns**")
            if cr["converted_types"]:
                conv_df = pd.DataFrame(
                    [{"Column": k, "Inferred Type": v} for k, v in cr["converted_types"].items()]
                )
                st.dataframe(conv_df, **STRETCH, hide_index=True)
            else:
                st.caption("No type conversions applied.")
            if cr["dropped_high_missing_columns"]:
                st.caption(f"Dropped high-missing columns: {', '.join(cr['dropped_high_missing_columns'])}")
        with det2:
            st.markdown("**Imputations & Outlier Capping**")
            imp_rows = [
                {"Column": k, "Values Imputed": v, "Outliers Capped": cr["outliers_capped_by_column"].get(k, 0)}
                for k, v in cr["imputed_columns"].items()
            ]
            for k, v in cr["outliers_capped_by_column"].items():
                if k not in cr["imputed_columns"]:
                    imp_rows.append({"Column": k, "Values Imputed": 0, "Outliers Capped": v})
            if imp_rows:
                st.dataframe(pd.DataFrame(imp_rows), **STRETCH, hide_index=True)
            else:
                st.caption("No imputations or outlier caps needed.")


# ===== TAB 3: EXPLORE & INSIGHTS =====
with tab_explore:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if not pd.api.types.is_bool_dtype(df[c])]
    all_cols = df.columns.tolist()

    explore_view = st.radio(
        "Explore view",
        options=["✨ Insights & Target Drivers", "📊 Distributions & Relationships", "🔗 Correlations & Summary"],
        horizontal=True,
        label_visibility="collapsed",
        key="explore_subview",
    )

    if explore_view == "✨ Insights & Target Drivers":
        top_left, top_right = st.columns([1.25, 1.0])
        with top_right:
            st.subheader("🎯 Target Driver Scan")
            target_options = ["None"] + numeric_cols
            current_target = report.get("target")
            default_idx = target_options.index(current_target) if current_target in target_options else 0
            target_col = st.selectbox(
                "Select numeric target (optional)",
                options=target_options,
                index=default_idx,
                key="explore_target",
            )
            selected_target = None if target_col == "None" else target_col
            if selected_target != current_target:
                report = tool.analyzer.analyze(df, target=selected_target)
                st.session_state.report = report

        with top_left:
            st.subheader("🔍 Automated Insights")
            for item in report["insights"]:
                st.markdown(f"- {item}")
            if report["quality_flags"]:
                with st.expander(f"⚠️ {len(report['quality_flags'])} Quality Note(s)", expanded=False):
                    for flag in report["quality_flags"]:
                        st.markdown(f"- {flag}")

        active_target = report.get("target")
        if report.get("target_drivers") and active_target:
            st.divider()
            st.subheader(f"🎯 Top Numeric Drivers for `{active_target}`")
            drv_df = pd.DataFrame(report["target_drivers"])
            drv_chart = (
                alt.Chart(drv_df)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    x=alt.X("correlation:Q", scale=alt.Scale(domain=[-1, 1]), title="Pearson Correlation"),
                    y=alt.Y("feature:N", sort="-x", title=None),
                    color=alt.condition(
                        alt.datum.correlation > 0,
                        alt.value("#10B981"),
                        alt.value("#EF4444"),
                    ),
                    tooltip=["feature", "correlation"],
                )
                .properties(height=max(180, len(drv_df) * 28))
            )
            st.altair_chart(drv_chart, **STRETCH)

        cat_breakdowns = report.get("target_category_breakdown") or {}
        if cat_breakdowns and active_target:
            st.subheader(f"🧩 Segment Breakdown for `{active_target}`")
            seg_col = st.selectbox("Group by category", options=list(cat_breakdowns.keys()), key="seg_breakdown_col")
            seg_df = cat_breakdowns[seg_col].copy()
            seg_df[seg_col] = seg_df[seg_col].astype(str)
            s_left, s_right = st.columns([1.2, 1.0])
            with s_left:
                f_seg = alt_field(seg_col)
                seg_chart = (
                    alt.Chart(seg_df)
                    .mark_bar(color="#0EA5E9", cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                    .encode(
                        x=alt.X("mean:Q", title=f"Mean {active_target}"),
                        y=alt.Y(f"{f_seg}:N", sort="-x", title=None),
                        tooltip=[f_seg, "count", alt.Tooltip("mean:Q", format=".2f"), alt.Tooltip("median:Q", format=".2f")],
                    )
                    .properties(height=max(180, len(seg_df) * 28))
                )
                st.altair_chart(seg_chart, **STRETCH)
            with s_right:
                st.dataframe(seg_df.round(2), **STRETCH, hide_index=True)

    elif explore_view == "📊 Distributions & Relationships":
        exp1, exp2 = st.columns(2)
        with exp1:
            st.subheader("📊 Distribution Explorer")
            dist_col = st.selectbox("Column to inspect", options=all_cols, key="dist_col")
            if dist_col:
                s = df[dist_col].dropna()
                f_dist = alt_field(dist_col)
                if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                    hist_df = pd.DataFrame({dist_col: s})
                    hist = (
                        alt.Chart(hist_df)
                        .mark_bar(color="#0EA5E9", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                        .encode(
                            x=alt.X(f"{f_dist}:Q", bin=alt.Bin(maxbins=25), title=dist_col),
                            y=alt.Y("count()", title="Count"),
                            tooltip=[alt.Tooltip(f"{f_dist}:Q", bin=alt.Bin(maxbins=25)), "count()"],
                        )
                        .properties(height=300)
                    )
                    st.altair_chart(hist, **STRETCH)
                    st.caption(
                        f"Min: {s.min():,.2f} | Median: {s.median():,.2f} | Mean: {s.mean():,.2f} | Max: {s.max():,.2f}"
                    )
                else:
                    vc = s.astype(str).value_counts().head(12).reset_index()
                    vc.columns = [dist_col, "Count"]
                    bar = (
                        alt.Chart(vc)
                        .mark_bar(color="#10B981", cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                        .encode(
                            x=alt.X("Count:Q"),
                            y=alt.Y(f"{f_dist}:N", sort="-x", title=None),
                            tooltip=[f_dist, "Count"],
                        )
                        .properties(height=300)
                    )
                    st.altair_chart(bar, **STRETCH)

        with exp2:
            st.subheader("🔀 Relationship Explorer")
            if len(all_cols) >= 2:
                rx_col, ry_col, rcolor_col = st.columns(3)
                with rx_col:
                    x_axis = st.selectbox("X Axis", options=all_cols, index=0, key="rel_x")
                with ry_col:
                    default_y = min(1, len(numeric_cols) - 1) if numeric_cols else 0
                    y_options = numeric_cols if numeric_cols else all_cols
                    y_axis = st.selectbox("Y Axis", options=y_options, index=default_y, key="rel_y")
                with rcolor_col:
                    cat_options = ["None"] + [c for c in all_cols if df[c].nunique(dropna=True) <= 12]
                    color_by = st.selectbox("Color", options=cat_options, key="rel_color")

                plot_cols = list(dict.fromkeys([c for c in (x_axis, y_axis, color_by) if c != "None"]))
                plot_df = df[plot_cols].dropna().head(1500)
                if x_axis == y_axis:
                    st.info("Choose two different columns for X and Y to explore their relationship.")
                elif not plot_df.empty:
                    fx = alt_field(x_axis)
                    fy = alt_field(y_axis)
                    x_is_num = pd.api.types.is_numeric_dtype(df[x_axis]) and not pd.api.types.is_bool_dtype(df[x_axis])
                    y_is_num = pd.api.types.is_numeric_dtype(df[y_axis]) and not pd.api.types.is_bool_dtype(df[y_axis])
                    color_enc = alt.Color(f"{alt_field(color_by)}:N") if color_by != "None" else alt.value("#38BDF8")

                    if x_is_num and y_is_num:
                        show_trend = st.checkbox("Show linear trendline", value=True, key="rel_trend")
                        scatter = (
                            alt.Chart(plot_df)
                            .mark_circle(size=55, opacity=0.7)
                            .encode(
                                x=alt.X(f"{fx}:Q"),
                                y=alt.Y(f"{fy}:Q"),
                                color=color_enc,
                                tooltip=[alt_field(c) for c in plot_df.columns],
                            )
                            .properties(height=300)
                        )
                        if show_trend:
                            trend = (
                                alt.Chart(plot_df)
                                .transform_regression(x_axis, y_axis)
                                .mark_line(color="#F59E0B", strokeWidth=2.2)
                                .encode(x=alt.X(f"{fx}:Q"), y=alt.Y(f"{fy}:Q"))
                            )
                            rel_chart = (scatter + trend).interactive()
                        else:
                            rel_chart = scatter.interactive()
                    elif y_is_num:
                        agg_df = (
                            plot_df.groupby(x_axis, as_index=False)[y_axis]
                            .mean()
                            .sort_values(y_axis, ascending=False)
                            .head(15)
                        )
                        rel_chart = (
                            alt.Chart(agg_df)
                            .mark_bar(color="#8B5CF6", cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                            .encode(
                                x=alt.X(f"{fy}:Q", title=f"Mean {y_axis}"),
                                y=alt.Y(f"{fx}:N", sort="-x"),
                                tooltip=[fx, alt.Tooltip(f"{fy}:Q", format=".2f")],
                            )
                            .properties(height=300)
                        )
                    else:
                        ct_df = plot_df.groupby([x_axis, y_axis]).size().reset_index(name="Count").head(50)
                        rel_chart = (
                            alt.Chart(ct_df)
                            .mark_rect()
                            .encode(
                                x=alt.X(f"{fx}:N"),
                                y=alt.Y(f"{fy}:N"),
                                color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues")),
                                tooltip=[fx, fy, "Count"],
                            )
                            .properties(height=300)
                        )
                    st.altair_chart(rel_chart, **STRETCH)

    else:
        corr_mat = report.get("correlations")
        if corr_mat is not None and len(corr_mat.columns) >= 2:
            st.subheader("🔗 Correlation Heatmap")
            corr_long = (
                corr_mat.round(2)
                .reset_index()
                .melt(id_vars="index", var_name="Feature B", value_name="Correlation")
                .rename(columns={"index": "Feature A"})
            )
            base = alt.Chart(corr_long).encode(
                x=alt.X("Feature B:N", title=None),
                y=alt.Y("Feature A:N", title=None),
            )
            heatmap = base.mark_rect().encode(
                color=alt.Color("Correlation:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1])),
                tooltip=["Feature A", "Feature B", "Correlation"],
            )
            labels = base.mark_text(fontSize=11).encode(
                text=alt.Text("Correlation:Q", format=".2f"),
                color=alt.condition(
                    "abs(datum.Correlation) > 0.5",
                    alt.value("white"),
                    alt.value("#CBD5E1"),
                ),
            )
            st.altair_chart(
                (heatmap + labels).properties(height=max(280, len(corr_mat.columns) * 36)),
                **STRETCH,
            )
        else:
            st.info("Need at least 2 numeric columns to compute a correlation heatmap.")

        st.subheader("📈 Numeric Summary Statistics")
        if numeric_cols:
            st.dataframe(df[numeric_cols].describe().T.round(2), **STRETCH)
        else:
            st.info("No numeric columns available for summary statistics.")


# ===== TAB 4: AUTOML STUDIO =====
with tab_model:
    st.subheader("🤖 AutoML Model Studio")
    m_cfg1, m_cfg2, m_cfg3, m_cfg4 = st.columns([1.3, 0.8, 0.8, 1.3])
    with m_cfg1:
        ml_target = st.selectbox("🎯 Target column", options=["Select..."] + all_cols)
    with m_cfg2:
        test_split = st.slider("Test split %", min_value=10, max_value=40, value=20, step=5) / 100.0
    with m_cfg3:
        cv_folds = st.selectbox("CV folds", options=[5, 3, 0], index=0, format_func=lambda f: "Off" if f == 0 else f"{f}-Fold")
    with m_cfg4:
        exclude_candidates = [c for c in all_cols if c != ml_target]
        exclude_cols = st.multiselect("Exclude columns", options=exclude_candidates)

    if ml_target != "Select...":
        inferred = tool.modeler._infer_task(df[ml_target].dropna())
        st.caption(f"Detected problem type: **{inferred.title()}** · Leak-free `ColumnTransformer` preprocessing + cross-validation")

        if st.button("🚀 Train & Compare Models", type="primary"):
            with st.spinner("Training & benchmarking models..."):
                try:
                    res = tool.modeler.build(
                        df,
                        target=ml_target,
                        test_size=test_split,
                        exclude_cols=exclude_cols,
                        cv_folds=cv_folds,
                    )
                    st.session_state.model_result = res
                    st.session_state.batch_predictions = None
                    st.toast(f"Best model: {res['best_model_name']}", icon="🏆")
                except Exception as exc:
                    st.error(f"Training failed: {exc}")

    res = st.session_state.model_result
    if res:
        st.markdown(
            f"""
            <div class="fs-winner-banner">
                🏆 <strong>Winning Pipeline:</strong> {esc(res['best_model_name'])} ·
                <strong>{esc(res['primary_metric_name'])} = {res['primary_metric_value']:.4f}</strong> ·
                Task: <strong>{esc(res['task'].title())}</strong> predicting <code>{esc(res['target'])}</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Best Model", res["best_model_name"])
        k2.metric(res["primary_metric_name"], f"{res['primary_metric_value']:.4f}")
        k3.metric("Train / Test Rows", f"{res['train_rows']:,} / {res['test_rows']:,}")
        k4.metric("Usable Features", f"{res['feature_count']}")

        if res["dropped_auto"]:
            st.caption(f"Auto-handled columns: {', '.join(res['dropped_auto'])}")

        lb_col, imp_col = st.columns(2)
        with lb_col:
            st.markdown("#### 🏆 Model Leaderboard")
            lb_df = pd.DataFrame(res["leaderboard"])
            metric_col = res["primary_metric_name"]
            st.dataframe(
                lb_df,
                **STRETCH,
                hide_index=True,
                column_config={
                    metric_col: st.column_config.ProgressColumn(
                        metric_col,
                        min_value=0.0,
                        max_value=1.0,
                        format="%.4f",
                    ),
                },
            )

        with imp_col:
            st.markdown("#### ⚡ Top Feature Drivers")
            if res["feature_importance"]:
                imp_df = pd.DataFrame(res["feature_importance"])
                imp_chart = (
                    alt.Chart(imp_df)
                    .mark_bar(color="#0EA5E9", cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                    .encode(
                        x=alt.X("importance:Q", title="Relative Importance"),
                        y=alt.Y("feature:N", sort="-x", title=None),
                        tooltip=["feature", alt.Tooltip("importance:Q", format=".3f")],
                    )
                    .properties(height=max(200, len(imp_df) * 24))
                )
                st.altair_chart(imp_chart, **STRETCH)
            else:
                st.info("Feature importance not available for this estimator.")

        # Evaluation diagnostics
        st.markdown("#### 📐 Test Set Diagnostics")
        ev = res["evaluation"]
        if res["task"] == "classification":
            cm = np.array(ev["confusion_matrix"])
            classes = ev["class_names"]
            cm_rows = [
                {"Actual": classes[i], "Predicted": classes[j], "Count": int(cm[i, j])}
                for i in range(len(classes))
                for j in range(len(classes))
            ]
            cm_df = pd.DataFrame(cm_rows)
            cm_base = alt.Chart(cm_df).encode(
                x=alt.X("Predicted:N"),
                y=alt.Y("Actual:N"),
            )
            cm_heat = cm_base.mark_rect().encode(
                color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues")),
                tooltip=["Actual", "Predicted", "Count"],
            )
            cm_text = cm_base.mark_text(fontSize=13, fontWeight="bold").encode(
                text="Count:Q",
                color=alt.value("#F8FAFC"),
            )

            if ev.get("roc_curve"):
                diag_l, diag_r = st.columns(2)
                with diag_l:
                    st.altair_chart((cm_heat + cm_text).properties(title="Confusion Matrix", height=280), **STRETCH)
                with diag_r:
                    roc = ev["roc_curve"]
                    roc_df = pd.DataFrame({"FPR": roc["fpr"], "TPR": roc["tpr"]})
                    roc_line = (
                        alt.Chart(roc_df)
                        .mark_line(color="#38BDF8", strokeWidth=2.5)
                        .encode(
                            x=alt.X("FPR:Q", title="False Positive Rate", scale=alt.Scale(domain=[0, 1])),
                            y=alt.Y("TPR:Q", title="True Positive Rate", scale=alt.Scale(domain=[0, 1])),
                            tooltip=["FPR", "TPR"],
                        )
                    )
                    diag_ref = (
                        alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
                        .mark_line(strokeDash=[5, 5], color="#64748B")
                        .encode(x="x:Q", y="y:Q")
                    )
                    st.altair_chart(
                        (roc_line + diag_ref).properties(title=f"ROC Curve (AUC = {roc['auc']:.4f})", height=280),
                        **STRETCH,
                    )
            else:
                st.altair_chart((cm_heat + cm_text).properties(title="Confusion Matrix", height=280), **STRETCH)

            if ev.get("per_class"):
                with st.expander("📋 Per-Class Precision, Recall & F1", expanded=False):
                    st.dataframe(pd.DataFrame(ev["per_class"]), **STRETCH, hide_index=True)
        else:
            eval_df = pd.DataFrame(
                {
                    "Actual": ev["actual"],
                    "Predicted": ev["predicted"],
                    "Residual": ev["residuals"],
                }
            )
            diag1, diag2 = st.columns(2)
            with diag1:
                min_val = float(min(eval_df["Actual"].min(), eval_df["Predicted"].min()))
                max_val = float(max(eval_df["Actual"].max(), eval_df["Predicted"].max()))
                scatter = (
                    alt.Chart(eval_df)
                    .mark_circle(size=55, opacity=0.75, color="#38BDF8")
                    .encode(
                        x=alt.X("Actual:Q"),
                        y=alt.Y("Predicted:Q"),
                        tooltip=["Actual", "Predicted", "Residual"],
                    )
                )
                ideal_line = (
                    alt.Chart(pd.DataFrame({"x": [min_val, max_val], "y": [min_val, max_val]}))
                    .mark_line(strokeDash=[5, 5], color="#F59E0B")
                    .encode(x="x:Q", y="y:Q")
                )
                st.altair_chart(
                    (scatter + ideal_line).properties(title="Actual vs Predicted (Dashed = Ideal)", height=260),
                    **STRETCH,
                )
            with diag2:
                res_hist = (
                    alt.Chart(eval_df)
                    .mark_bar(color="#10B981")
                    .encode(
                        x=alt.X("Residual:Q", bin=alt.Bin(maxbins=20)),
                        y=alt.Y("count()", title="Count"),
                    )
                    .properties(title="Residual Distribution", height=260)
                )
                st.altair_chart(res_hist, **STRETCH)

        # Prediction Playground
        st.markdown("#### 🔮 Prediction Playground")
        pred_mode = st.radio(
            "Prediction mode",
            options=["Single What-If Scenario", "Batch CSV Scoring"],
            horizontal=True,
            label_visibility="collapsed",
            key="ml_pred_mode",
        )

        if pred_mode == "Single What-If Scenario":
            if len(res["feature_meta"]) > 12:
                st.caption("Showing top 12 feature controls; remaining features default to training medians/modes.")
            with st.form("what_if_form"):
                input_vals: dict[str, Any] = {}
                cols_grid = st.columns(3)
                for idx, meta in enumerate(res["feature_meta"][:12]):
                    col_widget = cols_grid[idx % 3]
                    fname = meta["name"]
                    if meta["kind"] == "numeric":
                        input_vals[fname] = col_widget.number_input(
                            fname,
                            value=float(meta["default"]),
                        )
                    else:
                        input_vals[fname] = col_widget.selectbox(
                            fname,
                            options=meta["options"],
                            index=0,
                        )
                for meta in res["feature_meta"][12:]:
                    input_vals[meta["name"]] = meta["default"]

                submitted = st.form_submit_button("Predict Outcome", type="primary")
                if submitted:
                    pred_out = tool.modeler.predict_single(input_vals)
                    msg = f"Predicted **{res['target']}**: `{pred_out['prediction']}`"
                    if pred_out["confidence"] is not None:
                        msg += f" (confidence: **{pred_out['confidence'] * 100:.1f}%**)"
                    st.success(msg)

                    probs = pred_out.get("probabilities") or {}
                    if probs:
                        prob_df = pd.DataFrame(
                            [{"Class": k, "Probability": v} for k, v in probs.items()]
                        )
                        prob_chart = (
                            alt.Chart(prob_df)
                            .mark_bar(color="#0EA5E9", cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                            .encode(
                                x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                                y=alt.Y("Class:N", sort="-x", title=None),
                                tooltip=["Class", alt.Tooltip("Probability:Q", format=".1%")],
                            )
                            .properties(height=max(110, len(prob_df) * 34), title="Class Probabilities")
                        )
                        st.altair_chart(prob_chart, **STRETCH)

        else:
            tpl_cols = [c for c in df.columns if c != res["target"]]
            tpl_csv = df[tpl_cols].head(5).to_csv(index=False).encode("utf-8")
            t_col1, t_col2 = st.columns([2.2, 1.0])
            with t_col1:
                st.caption(
                    f"Upload a CSV containing the model's input schema (`{', '.join(res['feature_columns'][:6])}`"
                    f"{'...' if len(res['feature_columns']) > 6 else ''})."
                )
            with t_col2:
                st.download_button(
                    "📄 Download Sample Template CSV",
                    data=tpl_csv,
                    file_name="flowsight_scoring_template.csv",
                    mime="text/csv",
                    **STRETCH,
                )

            batch_file = st.file_uploader("Upload CSV to score", type=["csv"], key="batch_csv_uploader")
            if batch_file is not None:
                try:
                    batch_in = tool.load_file(batch_file, batch_file.name)
                    scored_df = tool.modeler.predict_batch(batch_in)
                    st.session_state.batch_predictions = scored_df
                    st.success(f"Scored {len(scored_df):,} rows successfully!")
                except Exception as exc:
                    st.error(f"Batch scoring failed: {exc}")

            if st.session_state.batch_predictions is not None:
                scored_out = st.session_state.batch_predictions
                st.dataframe(scored_out.head(50), **STRETCH)
                st.download_button(
                    "⬇️ Download Batch Predictions (CSV)",
                    data=scored_out.to_csv(index=False).encode("utf-8"),
                    file_name="flowsight_batch_predictions.csv",
                    mime="text/csv",
                )


# ===== TAB 5: EXPORT & AUDIT =====
with tab_export:
    st.subheader("💾 Export Data, Reports & Trained Models")
    encrypt_enabled = st.checkbox("🔐 Encrypt exported files (Fernet AES-128-CBC + HMAC)", value=False)
    passphrase = ""
    session_key: bytes | None = None

    if encrypt_enabled:
        st.markdown(
            '<div class="fs-callout">🔐 <strong>Encrypted Export Mode Active:</strong> All dataset, report, and model downloads are wrapped as <code>.enc</code> payloads.</div>',
            unsafe_allow_html=True,
        )
        enc_c1, enc_c2 = st.columns([2.2, 1.0])
        with enc_c1:
            passphrase = st.text_input(
                "Optional encryption passphrase (leave blank to use a session key)",
                type="password",
            )
        if not passphrase:
            from cryptography.fernet import Fernet

            if "export_fernet_key" not in st.session_state:
                st.session_state.export_fernet_key = Fernet.generate_key()
            with enc_c2:
                st.write("")
                st.write("")
                if st.button("🔄 Rotate Session Key", **STRETCH):
                    st.session_state.export_fernet_key = Fernet.generate_key()
                    st.toast("Generated a fresh export key.", icon="🔑")
            session_key = st.session_state.export_fernet_key
            st.download_button(
                "🔑 Download Shared Decryption Key (flowsight_export.key)",
                data=session_key,
                file_name="flowsight_export.key",
                mime="application/octet-stream",
            )

    def prepare_payload(raw_bytes: bytes, base_filename: str) -> tuple[bytes, str]:
        if not encrypt_enabled:
            return raw_bytes, base_filename
        enc_bytes, _ = tool.security.encrypt_bytes(
            raw_bytes,
            passphrase=passphrase or None,
            key=session_key,
        )
        return enc_bytes, f"{base_filename}.enc"

    ex1, ex2, ex3 = st.columns(3)

    with ex1:
        st.markdown("#### 📄 Cleaned Dataset")
        csv_bytes, csv_name = prepare_payload(
            df.to_csv(index=False).encode("utf-8"),
            "flowsight_cleaned.csv",
        )
        st.download_button(
            "⬇️ Download CSV",
            data=csv_bytes,
            file_name=csv_name,
            mime="application/octet-stream" if encrypt_enabled else "text/csv",
            **STRETCH,
        )

        if HAS_OPENPYXL:
            xlsx_raw = to_excel_bytes(df)
            xlsx_bytes, xlsx_name = prepare_payload(xlsx_raw, "flowsight_cleaned.xlsx")
            st.download_button(
                "⬇️ Download Excel (.xlsx)",
                data=xlsx_bytes,
                file_name=xlsx_name,
                mime=(
                    "application/octet-stream"
                    if encrypt_enabled
                    else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                ),
                **STRETCH,
            )
        else:
            st.caption("Install `openpyxl` to enable `.xlsx` export.")

    with ex2:
        st.markdown("#### 📊 Analysis & Audit")
        serializable_report = {
            k: v
            for k, v in report.items()
            if k not in ("correlations", "target_category_breakdown")
        }
        if report.get("correlations") is not None:
            serializable_report["correlations"] = report["correlations"].round(4).to_dict()
        if st.session_state.cleaning_report:
            serializable_report["cleaning_report"] = st.session_state.cleaning_report

        rep_raw = json.dumps(serializable_report, indent=2, default=str).encode("utf-8")
        rep_bytes, rep_name = prepare_payload(rep_raw, "flowsight_report.json")
        st.download_button(
            "⬇️ Download Analysis Report",
            data=rep_bytes,
            file_name=rep_name,
            mime="application/octet-stream" if encrypt_enabled else "application/json",
            **STRETCH,
        )

        audit_raw = json.dumps(tool.security.audit_log, indent=2).encode("utf-8")
        st.download_button(
            "⬇️ Download Audit Log (JSON)",
            data=audit_raw,
            file_name="flowsight_audit_log.json",
            mime="application/json",
            **STRETCH,
        )

    with ex3:
        st.markdown("#### 🤖 Trained Model")
        if tool.modeler.best_pipeline is not None and st.session_state.model_result is not None:
            bundle = {
                "pipeline": tool.modeler.best_pipeline,
                "metadata": {
                    k: v
                    for k, v in st.session_state.model_result.items()
                    if k != "evaluation"
                },
            }
            mdl_raw = pickle.dumps(bundle)
            mdl_bytes, mdl_name = prepare_payload(mdl_raw, "flowsight_model.pkl")
            st.download_button(
                "⬇️ Download Model (.pkl)",
                data=mdl_bytes,
                file_name=mdl_name,
                mime="application/octet-stream",
                **STRETCH,
            )
        else:
            st.info("Train a model in the **AutoML Studio** tab to export it here.")

    st.divider()
    with st.expander("🔓 Decrypt an Encrypted FlowSight File (.enc)", expanded=False):
        dec_c1, dec_c2 = st.columns(2)
        with dec_c1:
            enc_upload = st.file_uploader("Upload `.enc` file", key="decrypt_enc_file")
        with dec_c2:
            dec_pass = st.text_input("Passphrase (if encrypted with passphrase)", type="password", key="decrypt_pass")
            key_upload = st.file_uploader("Or upload `.key` file", key="decrypt_key_file")

        if enc_upload is not None and (dec_pass or key_upload is not None):
            try:
                key_bytes = key_upload.getvalue().strip() if key_upload is not None else None
                plain_bytes = tool.security.decrypt_bytes(
                    enc_upload.getvalue(),
                    passphrase=dec_pass or None,
                    key=key_bytes,
                )
                out_name = enc_upload.name[:-4] if enc_upload.name.endswith(".enc") else f"{enc_upload.name}.decrypted"
                st.success(f"Decrypted `{enc_upload.name}` ({len(plain_bytes):,} bytes).")
                st.download_button("⬇️ Download Decrypted File", data=plain_bytes, file_name=out_name)
            except Exception as exc:
                st.error(f"Decryption failed: {exc}")

    with st.expander("📜 Full Session Audit Trail", expanded=False):
        if tool.security.audit_log:
            audit_df = pd.DataFrame(tool.security.audit_log)
            audit_query = st.text_input("Filter audit events", placeholder="e.g. pii_mask, model_train", key="audit_filter")
            if audit_query.strip():
                mask = audit_df.astype(str).apply(
                    lambda c: c.str.contains(audit_query.strip(), case=False, na=False, regex=False)
                ).any(axis=1)
                audit_df = audit_df[mask]
            st.dataframe(audit_df, **STRETCH, hide_index=True)


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.divider()
st.caption("🌊 FlowSight · All processing happens strictly in-memory. Uploaded files are never written to disk.")
