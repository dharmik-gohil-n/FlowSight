"""
FlowSight — Streamlit Web Application
-------------------------------------
In-memory automated data cleaning, quality scoring, PII governance,
schema & drift monitoring, HTML reporting, and leak-free AutoML.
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
import streamlit.components.v1 as components

from autodata import AutoDataTool, generate_sample_dataset


st.set_page_config(
    page_title="FlowSight",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

HAS_OPENPYXL = importlib.util.find_spec("openpyxl") is not None
STRETCH: dict[str, Any] = (
    {"width": "stretch"} if "width" in inspect.signature(st.button).parameters else {"use_container_width": True}
)

PRESETS: dict[str, dict[str, Any]] = {
    "Balanced": {"anonymize": True, "mask_strategy": "partial", "drop_duplicates": True, "parse_types": True, "normalize_case": "title", "handle_outliers": True, "iqr_factor": 1.5, "missing_numeric": "median", "missing_categorical": "mode"},
    "Strict Privacy": {"anonymize": True, "mask_strategy": "hash", "drop_duplicates": True, "parse_types": True, "normalize_case": "title", "handle_outliers": True, "iqr_factor": 1.5, "missing_numeric": "median", "missing_categorical": "unknown"},
    "Minimal Touch": {"anonymize": True, "mask_strategy": "partial", "drop_duplicates": True, "parse_types": True, "normalize_case": "none", "handle_outliers": False, "iqr_factor": 2.0, "missing_numeric": "none", "missing_categorical": "none"},
}

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2.2rem; max-width: 1400px; }
    .hero-banner {
        background: radial-gradient(circle at 88% 18%, rgba(14,165,233,0.22), transparent 45%),
                    linear-gradient(135deg, #0B1120 0%, #162033 58%, #0C4A6E 100%);
        border: 1px solid rgba(56,189,248,0.28); border-radius: 16px;
        padding: 1.25rem 1.55rem; margin-bottom: 1rem;
    }
    .hero-top { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 1rem; }
    .hero-kicker { font-size: 0.72rem; font-weight: 700; letter-spacing: 0.14em; text-transform: uppercase; color: #38BDF8; }
    .hero-title { font-size: 1.85rem; font-weight: 800; color: #F8FAFC; margin: 0.1rem 0 0.25rem; }
    .hero-subtitle { color: #CBD5E1; font-size: 0.94rem; margin: 0; }
    .flow-stepper { display: flex; flex-wrap: wrap; gap: 0.4rem; align-items: center; }
    .flow-step { padding: 0.25rem 0.7rem; border-radius: 999px; font-size: 0.75rem; font-weight: 600; border: 1px solid rgba(148,163,184,0.28); background: rgba(15,23,42,0.55); color: #94A3B8; }
    .flow-step-done { border-color: rgba(52,211,153,0.45); background: rgba(16,185,129,0.16); color: #A7F3D0; }
    .flow-step-active { border-color: rgba(56,189,248,0.55); background: rgba(14,165,233,0.22); color: #E0F2FE; }
    .fs-card { background: rgba(30,41,59,0.58); border: 1px solid rgba(148,163,184,0.2); border-radius: 14px; padding: 0.95rem 1.05rem; height: 100%; }
    .fs-card-title { font-size: 0.96rem; font-weight: 700; color: #F8FAFC; margin-bottom: 0.3rem; }
    .fs-card-body { font-size: 0.85rem; color: #CBD5E1; margin: 0; }
    .fs-callout { background: rgba(14,165,233,0.1); border-left: 4px solid #38BDF8; border-radius: 10px; padding: 0.75rem 1rem; margin-bottom: 0.9rem; color: #E2E8F0; font-size: 0.9rem; }
    .fs-gauge { border-radius: 14px; padding: 1rem 1.15rem; text-align: center; border: 1px solid rgba(148,163,184,0.25); background: rgba(15,23,42,0.7); }
    .fs-health-card { background: rgba(15,23,42,0.65); border: 1px solid rgba(148,163,184,0.18); border-radius: 12px; padding: 0.7rem 0.85rem; }
    .fs-health-label { font-size: 0.76rem; color: #94A3B8; font-weight: 600; display: flex; justify-content: space-between; margin-bottom: 0.35rem; }
    .fs-health-track { width: 100%; height: 7px; border-radius: 999px; background: rgba(51,65,85,0.85); overflow: hidden; }
    .fs-health-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #0EA5E9, #34D399); }
    div[data-testid="stMetric"] { background-color: rgba(30,41,59,0.65); border: 1px solid rgba(148,163,184,0.2); padding: 0.8rem 1rem; border-radius: 12px; }
</style>
"""


def alt_field(col_name: str) -> str:
    """Escape Vega-Lite field path characters like dots and brackets."""
    return re.sub(r"([.\[\]:])", r"\\\1", str(col_name))


def esc(text: Any) -> str:
    """HTML-escape text for safe inline rendering."""
    return html.escape(str(text), quote=True)


def init_state() -> None:
    """Initialize Streamlit session_state keys once."""
    defaults: dict[str, Any] = {
        "tool": AutoDataTool(), "raw_df": None, "df": None, "dataset_name": None,
        "file_signature": None, "cleaning_report": None, "pii_findings": None,
        "report": None, "model_result": None, "health_before": None,
        "batch_predictions": None, "schema_report": None, "drift_report": None,
        "bundle_entries": None, "bundle_manifest": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def set_active_dataset(df: pd.DataFrame, name: str, signature: Any, preserve_bundle: bool = False) -> None:
    """Store a newly loaded dataset in session_state and compute initial profile."""
    tool = st.session_state.tool if preserve_bundle else AutoDataTool()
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
    st.session_state.schema_report = None
    st.session_state.drift_report = None
    if not preserve_bundle:
        st.session_state.bundle_entries = None
        st.session_state.bundle_manifest = None


def clear_active_dataset() -> None:
    """Clear active dataset state to return to onboarding screen."""
    for key in ("raw_df", "df", "dataset_name", "file_signature", "cleaning_report", "pii_findings", "report", "model_result", "health_before", "batch_predictions", "schema_report", "drift_report", "bundle_entries", "bundle_manifest"):
        st.session_state[key] = None
    st.session_state.tool = AutoDataTool()


def _activate_bundle(entries: list[dict[str, Any]], sig: Any, label: str) -> None:
    """Activate loaded bundle entries, setting first valid table and manifest."""
    tool: AutoDataTool = st.session_state.tool
    valid = [e for e in entries if e.get("df") is not None]
    if not valid:
        errs = "; ".join(f"{e['name']}: {e['error']}" for e in entries[:3]) or "No CSV/Excel/JSON/Parquet files found."
        st.error(f"No valid tables loaded ({errs})")
        return
    manifest = tool.inspect_bundle(entries)
    first = valid[0]
    first_label = first["name"] if len(valid) == 1 else f"{first['name']} ({label})"
    set_active_dataset(first["df"], first_label, sig, preserve_bundle=True)
    st.session_state.bundle_entries = entries
    st.session_state.bundle_manifest = manifest
    st.toast(f"Loaded {len(valid)} table(s) across {len(entries)} scanned file(s)", icon="✅")
    st.rerun()


def handle_uploads(uploaded_files: Any) -> None:
    """Load one or more uploaded data files or ZIP archives in-memory."""
    if not uploaded_files:
        return
    files = uploaded_files if isinstance(uploaded_files, list) else [uploaded_files]
    sig = ("upload", tuple((f.name, f.size) for f in files))
    if st.session_state.file_signature == sig:
        return
    try:
        entries = st.session_state.tool.load_bundle(files)
        _activate_bundle(entries, sig, f"{len(files)} upload(s)")
    except Exception as exc:
        st.error(f"Could not read upload(s): {exc}")


def handle_folder_scan(folder_path: str) -> None:
    """Recursively scan a local folder for CSV, Excel, JSON, Parquet, and ZIP files."""
    clean_path = folder_path.strip()
    if not clean_path:
        st.warning("Enter a folder path to scan.")
        return
    try:
        entries = st.session_state.tool.load_bundle([clean_path])
        _activate_bundle(entries, ("folder", clean_path, len(entries)), clean_path)
    except Exception as exc:
        st.error(f"Folder scan failed: {exc}")


def execute_clean_pipeline(df: pd.DataFrame, tool: AutoDataTool, cfg: dict[str, Any], pii_cols: list[str] | None) -> None:
    """Execute cleaning, PII masking, and re-analysis in session state."""
    cleaned = tool.cleaner.clean(
        df, drop_duplicates=cfg["drop_duplicates"], missing_numeric=cfg["missing_numeric"],
        missing_categorical=cfg["missing_categorical"], cap_outliers=cfg["handle_outliers"],
        iqr_factor=cfg["iqr_factor"], parse_types=cfg["parse_types"], normalize_case=cfg["normalize_case"],
    )
    detected = tool.security.detect_pii(cleaned)
    targets = [c for c in (pii_cols if pii_cols is not None else list(detected.keys())) if c in detected]
    if cfg["anonymize"] and targets:
        cleaned = tool.security.mask_pii(cleaned, pii_report=detected, strategy=cfg["mask_strategy"], columns=targets)
        st.session_state.pii_findings = {k: v for k, v in detected.items() if k not in targets}
    else:
        st.session_state.pii_findings = detected
    st.session_state.df = cleaned
    st.session_state.cleaning_report = tool.cleaner.cleaning_report
    st.session_state.report = tool.analyzer.analyze(cleaned)
    st.session_state.model_result = None
    st.session_state.batch_predictions = None


def render_sidebar() -> dict[str, Any]:
    """Render sidebar controls and return active pipeline configuration dict."""
    with st.sidebar:
        st.markdown("## 🌊 FlowSight")
        st.caption("In-Memory Data Flow · Privacy · AutoML")
        if st.session_state.df is not None:
            cur = st.session_state.df
            st.info(f"**{st.session_state.dataset_name}**\n\n{len(cur):,} rows × {len(cur.columns)} cols")
            if st.button("↩️ Switch / Clear Dataset", **STRETCH):
                clear_active_dataset()
                st.rerun()
        st.divider()
        st.subheader("📁 Data Source")
        handle_uploads(st.file_uploader("Upload CSV, Excel, JSON, Parquet, or ZIP(s)", type=["csv", "xlsx", "xls", "json", "parquet", "zip"], accept_multiple_files=True, key="sidebar_uploader"))
        with st.expander("📂 Scan Local Folder", expanded=False):
            folder_in = st.text_input("Folder path", placeholder="e.g. D:\\data\\exports", key="sidebar_folder_path")
            if st.button("🔍 Scan Folder", key="sidebar_scan_btn", **STRETCH):
                handle_folder_scan(folder_in)
        _render_sidebar_demos()
        st.divider()
        cfg = _render_sidebar_pipeline_controls()
        _render_sidebar_audit()
        return cfg


def _render_sidebar_demos() -> None:
    """Render sidebar quick-demo launch buttons."""
    st.caption("Quick Demo Datasets:")
    d1, d2 = st.columns(2)
    if d1.button("🛒 E-Com", **STRETCH):
        set_active_dataset(generate_sample_dataset("ecommerce_messy"), "ecommerce_messy_demo.csv", ("demo", "ecommerce_messy"))
        st.rerun()
    if d2.button("📉 Churn", **STRETCH):
        set_active_dataset(generate_sample_dataset("saas_churn"), "saas_churn_demo.csv", ("demo", "saas_churn"))
        st.rerun()
    if st.button("🏬 Retail Revenue (Regression)", **STRETCH):
        set_active_dataset(generate_sample_dataset("retail_revenue"), "retail_revenue_demo.csv", ("demo", "retail_revenue"))
        st.rerun()


def _render_sidebar_pipeline_controls() -> dict[str, Any]:
    """Render cleaning preset and fine-tune controls in sidebar."""
    st.subheader("🧹 Pipeline Profile")
    preset_name = st.selectbox("Preset", options=list(PRESETS.keys()), index=0)
    p = PRESETS[preset_name]
    anonymize = st.checkbox("🔒 Auto-mask detected PII", value=p["anonymize"])
    mask_strategy = st.selectbox("Masking strategy", options=["partial", "hash", "redact"], index=["partial", "hash", "redact"].index(p["mask_strategy"]), disabled=not anonymize)
    with st.expander("⚙️ Fine-Tune Pipeline", expanded=False):
        drop_dupes = st.checkbox("Remove duplicate rows", value=p["drop_duplicates"])
        parse_types = st.checkbox("Auto-parse currencies & dates", value=p["parse_types"])
        norm_case = st.selectbox("Category casing", options=["none", "title", "lower"], index=["none", "title", "lower"].index(p["normalize_case"]))
        outliers = st.checkbox("Cap numeric outliers (IQR)", value=p["handle_outliers"])
        iqr = st.slider("IQR sensitivity", 1.0, 3.0, float(p["iqr_factor"]), 0.25, disabled=not outliers)
        miss_num = st.selectbox("Numeric missing", options=["median", "mean", "zero", "none"], index=["median", "mean", "zero", "none"].index(p["missing_numeric"]))
        miss_cat = st.selectbox("Categorical missing", options=["mode", "unknown", "none"], index=["mode", "unknown", "none"].index(p["missing_categorical"]))
    return {
        "preset_name": preset_name, "anonymize": anonymize, "mask_strategy": mask_strategy,
        "drop_duplicates": drop_dupes, "parse_types": parse_types, "normalize_case": norm_case,
        "handle_outliers": outliers, "iqr_factor": iqr, "missing_numeric": miss_num, "missing_categorical": miss_cat,
    }


def _render_sidebar_audit() -> None:
    """Render compact session audit log in sidebar."""
    st.divider()
    with st.expander("🔐 Security Audit Log", expanded=False):
        logs = st.session_state.tool.security.audit_log
        for entry in reversed(logs[-8:]):
            st.caption(f"**{entry['action']}** · {entry['timestamp']}\n{entry['details']}")


def render_landing() -> None:
    """Render onboarding landing page when no dataset is active."""
    st.markdown(
        '<div class="hero-banner"><div class="hero-top"><div><div class="hero-kicker">FlowSight Studio</div>'
        '<div class="hero-title">🌊 FlowSight</div><p class="hero-subtitle">Turn raw spreadsheets into governed, insight-rich, model-ready data flows — strictly in-memory.</p></div>'
        '<div class="flow-stepper"><span class="flow-step flow-step-active">1. Ingest</span><span class="flow-step">2. Clean</span><span class="flow-step">3. Analyze</span><span class="flow-step">4. Model & Export</span></div></div></div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(4)
    cards = [
        ("🧹 1. Auto-Clean", "Standardize text, infer currencies & dates, deduplicate, impute, and cap IQR outliers."),
        ("🔒 2. PII & Privacy", "Detect emails, phones, SSNs & cards; mask selectively, check k-anonymity & encrypt exports."),
        ("📊 3. Analyze & Validate", "Quality grade (A–F), insights, correlation heatmap, schema validation & PSI drift detection."),
        ("🤖 4. Model & Report", "Benchmark AutoML models with 5-fold CV, tune hyperparameters & export standalone HTML reports."),
    ]
    for c, (title, body) in zip(cols, cards):
        c.markdown(f'<div class="fs-card"><div class="fs-card-title">{title}</div><p class="fs-card-body">{body}</p></div>', unsafe_allow_html=True)
    st.markdown("### 📤 Upload Files, ZIP Archives, or Scan a Folder")
    u_col, f_col = st.columns([1.6, 1.0])
    with u_col:
        handle_uploads(st.file_uploader("Drop one or more CSV, Excel, JSON, Parquet, or ZIP files", type=["csv", "xlsx", "xls", "json", "parquet", "zip"], accept_multiple_files=True, key="landing_uploader"))
    with f_col:
        land_folder = st.text_input("Or scan a local folder recursively", placeholder="e.g. D:\\data\\monthly_reports", key="landing_folder_path")
        if st.button("📂 Scan Folder", key="landing_scan_btn", **STRETCH):
            handle_folder_scan(land_folder)
    st.markdown("### ⚡ Or Launch a Demo Dataset")
    d1, d2, d3 = st.columns(3)
    if d1.button("🛒 Messy E-Commerce (PII & Outliers)", type="primary", key="land_ecom", **STRETCH):
        set_active_dataset(generate_sample_dataset("ecommerce_messy"), "ecommerce_messy_demo.csv", ("demo", "ecommerce_messy"))
        st.rerun()
    if d2.button("📉 SaaS Customer Churn (Classification)", key="land_churn", **STRETCH):
        set_active_dataset(generate_sample_dataset("saas_churn"), "saas_churn_demo.csv", ("demo", "saas_churn"))
        st.rerun()
    if d3.button("🏬 Retail Store Revenue (Regression)", key="land_retail", **STRETCH):
        set_active_dataset(generate_sample_dataset("retail_revenue"), "retail_revenue_demo.csv", ("demo", "retail_revenue"))
        st.rerun()


def render_active_header(df: pd.DataFrame, report: dict[str, Any], pii: dict[str, Any]) -> None:
    """Render active FlowSight banner, flow stepper, and top KPI metrics row."""
    clean_done = st.session_state.cleaning_report is not None
    model_done = st.session_state.model_result is not None
    s2 = "flow-step-done" if (clean_done and not pii) else "flow-step-active"
    s3 = "flow-step-done" if report.get("target") else "flow-step-active"
    s4 = "flow-step-done" if model_done else "flow-step"
    st.markdown(
        f'<div class="hero-banner"><div class="hero-top"><div><div class="hero-kicker">FlowSight Active Flow</div>'
        f'<div class="hero-title">🌊 FlowSight Studio</div><p class="hero-subtitle">Dataset: <strong>{esc(st.session_state.dataset_name)}</strong></p></div>'
        f'<div class="flow-stepper"><span class="flow-step flow-step-done">✓ 1. Ingest</span><span class="flow-step {s2}">2. Clean</span>'
        f'<span class="flow-step {s3}">3. Analyze</span><span class="flow-step {s4}">4. Model & Export</span></div></div></div>',
        unsafe_allow_html=True,
    )
    summary, health = report["summary"], report["health"]
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Rows", f"{summary['rows']:,}")
    m2.metric("Columns", f"{summary['columns']}")
    m3.metric("Missing Cells", f"{summary['missing_cells']:,}", f"{summary['missing_pct']}%", delta_color="inverse")
    m4.metric("Duplicates", f"{summary['duplicates']:,}")
    m5.metric("Quality Score", f"{health['score']}/100", f"Grade {health['grade']}")


def _render_quality_gauge(health: dict[str, Any]) -> None:
    """Render colored A-F quality gauge and four 25-point dimension progress bars."""
    grade = str(health.get("grade", "F"))
    color = "#10B981" if grade in ("A", "B") else ("#F59E0B" if grade == "C" else "#EF4444")
    g_col, bars_col = st.columns([1.0, 2.6])
    g_col.markdown(
        f'<div class="fs-gauge" style="border-color:{color};"><div style="font-size:0.78rem;color:#94A3B8;font-weight:700;">QUALITY GRADE</div>'
        f'<div style="font-size:2.6rem;font-weight:900;color:{color};line-height:1.1;">{esc(grade)}</div>'
        f'<div style="font-size:0.95rem;color:#E2E8F0;font-weight:600;">{health["score"]}/100</div></div>',
        unsafe_allow_html=True,
    )
    with bars_col:
        dims = [("Completeness", health.get("completeness", 0)), ("Uniqueness", health.get("uniqueness", 0)), ("Validity", health.get("validity", 0)), ("Consistency", health.get("consistency", 0))]
        c1, c2 = st.columns(2)
        for idx, (label, val) in enumerate(dims):
            pct = max(0.0, min(100.0, (float(val) / 25.0) * 100.0))
            (c1 if idx % 2 == 0 else c2).markdown(
                f'<div class="fs-health-card" style="margin-bottom:0.5rem;"><div class="fs-health-label"><span>{label}</span><span>{val}/25</span></div>'
                f'<div class="fs-health-track"><div class="fs-health-fill" style="width:{pct:.1f}%;"></div></div></div>',
                unsafe_allow_html=True,
            )


def _render_pii_and_privacy_panel(df: pd.DataFrame, tool: AutoDataTool, pii: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    """Render PII warnings, live masking preview, and PrivacyEnhancer controls."""
    selected: list[str] = []
    st.markdown("#### 🔒 PII Detection & Protection")
    if pii:
        selected = st.multiselect("Select PII columns to mask", options=list(pii.keys()), default=list(pii.keys()), disabled=not cfg["anonymize"])
        pii_rows = [{"Column": c, "Type": m["type"], "Confidence": m["confidence"].upper(), "Matches": f"{m['matches']}/{m['sample_checked']}"} for c, m in pii.items()]
        st.warning(f"Detected {len(pii_rows)} potential PII column(s). Enable **Auto-mask detected PII** and run Auto-Clean.")
        l_col, r_col = st.columns([1.0, 1.2])
        l_col.dataframe(pd.DataFrame(pii_rows), **STRETCH, hide_index=True)
        if selected:
            r_col.dataframe(tool.security.preview_masking(df, pii, strategy=cfg["mask_strategy"], columns=selected, rows=5), **STRETCH, hide_index=True)
    else:
        st.success("✅ No unmasked PII detected in the active dataset.")
    with st.expander("🛡️ Privacy Enhancer (k-Anonymity & SHA-256 Fingerprint)", expanded=False):
        qis = st.multiselect("Quasi-identifier columns", options=df.columns.tolist(), key="qi_cols")
        k_val = st.slider("k threshold", 2, 20, 5, key="k_val")
        if qis:
            k_res = tool.privacy.check_k_anonymity(df, qis, k=k_val)
            st.write(f"**Satisfies k={k_val}:** {'Yes ✅' if k_res['satisfies_k'] else 'No ⚠️'} · Min group size: `{k_res['min_group_size']}` · Violating rows: `{k_res['violating_rows']}`")
        st.caption(f"Dataset SHA-256 Fingerprint: `{tool.privacy.fingerprint(df)[:24]}...`")
    return selected


def _render_sql_and_features_panel(df: pd.DataFrame, tool: AutoDataTool) -> None:
    """Render Feature Engineering transforms and read-only SQLite SQL sandbox."""
    with st.expander("🧪 Feature Engineering & In-Memory SQL Workbench", expanded=False):
        num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if not pd.api.types.is_bool_dtype(df[c])]
        f_col, s_col = st.columns(2)
        with f_col:
            st.markdown("**Create Engineered Feature**")
            if num_cols:
                op = st.selectbox("Transform", ["log1p", "zscore", "quantile_bin", "ratio", "diff"], key="fe_op")
                col_a = st.selectbox("Column A", num_cols, key="fe_a")
                col_b = st.selectbox("Column B", num_cols, key="fe_b") if op in ("ratio", "diff") else None
                new_name = st.text_input("New column name", value=f"{col_a}_{op}", key="fe_name")
                if st.button("➕ Apply Feature Transform", key="fe_apply", **STRETCH):
                    updated = tool.workbench.apply_transform(df, op=op, col_a=col_a, col_b=col_b, new_col=new_name)
                    st.session_state.df = updated
                    st.session_state.report = tool.analyzer.analyze(updated)
                    st.rerun()
        with s_col:
            st.markdown("**Read-Only SQL Query (`table = data`)**")
            sql_q = st.text_area("SQL SELECT", value="SELECT * FROM data LIMIT 20", height=95, key="sql_query")
            if st.button("▶️ Run SQL Query", key="sql_run", **STRETCH):
                try:
                    res_df = tool.workbench.run_sql(df, sql_q)
                    st.dataframe(res_df.head(50), **STRETCH)
                except Exception as exc:
                    st.error(f"SQL error: {exc}")


def render_clean_tab(df: pd.DataFrame, tool: AutoDataTool, report: dict[str, Any], pii: dict[str, Any], cfg: dict[str, Any]) -> None:
    """Render Clean & Govern tab with quality gauge, PII controls, and data preview."""
    _render_quality_gauge(report["health"])
    st.write("")
    selected_pii = _render_pii_and_privacy_panel(df, tool, pii, cfg)
    b1, b2, _ = st.columns([1.3, 1.0, 1.9])
    if b1.button("🧹 Run Auto-Clean & Security Scan", type="primary", **STRETCH):
        with st.spinner("Running FlowSight clean & privacy pipeline..."):
            execute_clean_pipeline(df, tool, cfg, selected_pii)
        st.toast("Cleaning & security scan complete!", icon="✅")
        st.rerun()
    if b2.button("↩️ Reset to Original Data", **STRETCH) and st.session_state.raw_df is not None:
        set_active_dataset(st.session_state.raw_df.copy(), st.session_state.dataset_name, st.session_state.file_signature)
        st.rerun()
    if st.session_state.cleaning_report:
        cr = st.session_state.cleaning_report
        st.caption(f"Last clean: removed **{cr['duplicates_removed']}** dupes · parsed **{len(cr['converted_types'])}** types · capped **{cr['total_outliers_capped']}** outliers")
    _render_sql_and_features_panel(df, tool)
    st.subheader("🔎 Data Preview")
    q = st.text_input("Filter rows containing text", placeholder="Search across columns...", key="preview_search")
    prev = df if not q.strip() else df[df.astype(str).apply(lambda c: c.str.contains(q.strip(), case=False, na=False, regex=False)).any(axis=1)]
    st.dataframe(prev.head(100), **STRETCH)


def _render_explore_charts(df: pd.DataFrame, numeric_cols: list[str], all_cols: list[str]) -> None:
    """Render interactive distribution and relationship Altair charts."""
    if not all_cols or df.empty:
        st.info("No rows or columns available to plot.")
        return
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("📊 Distribution Explorer")
        d_col = st.selectbox("Column", options=all_cols, key="dist_col")
        s = df[d_col].dropna()
        fd = alt_field(d_col)
        if s.empty:
            st.info("Selected column contains only missing values.")
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            chart = alt.Chart(pd.DataFrame({d_col: s})).mark_bar(color="#0EA5E9").encode(
                x=alt.X(f"{fd}:Q", bin=alt.Bin(maxbins=25), title=d_col), y=alt.Y("count()", title="Count")
            ).properties(height=280)
            st.altair_chart(chart, **STRETCH)
        else:
            vc = s.astype(str).value_counts().head(12).reset_index()
            vc.columns = [d_col, "Count"]
            st.altair_chart(alt.Chart(vc).mark_bar(color="#10B981").encode(x="Count:Q", y=alt.Y(f"{fd}:N", sort="-x", title=None)).properties(height=280), **STRETCH)
    with c2:
        st.subheader("🔀 Relationship Explorer")
        if len(all_cols) >= 2:
            x_ax = st.selectbox("X Axis", options=all_cols, index=0, key="rel_x")
            y_opts = numeric_cols if numeric_cols else all_cols
            y_ax = st.selectbox("Y Axis", options=y_opts, index=min(1, len(y_opts) - 1), key="rel_y")
            if x_ax != y_ax:
                pdf = df[[x_ax, y_ax]].dropna().head(1200)
                fx, fy = alt_field(x_ax), alt_field(y_ax)
                x_num = pd.api.types.is_numeric_dtype(df[x_ax]) and not pd.api.types.is_bool_dtype(df[x_ax])
                y_num = pd.api.types.is_numeric_dtype(df[y_ax]) and not pd.api.types.is_bool_dtype(df[y_ax])
                if x_num and y_num:
                    st.altair_chart(alt.Chart(pdf).mark_circle(size=50, opacity=0.7, color="#38BDF8").encode(x=f"{fx}:Q", y=f"{fy}:Q", tooltip=[fx, fy]).properties(height=280).interactive(), **STRETCH)
                elif y_num:
                    agg = pdf.groupby(x_ax, as_index=False)[y_ax].mean().sort_values(y_ax, ascending=False).head(15)
                    st.altair_chart(alt.Chart(agg).mark_bar(color="#8B5CF6").encode(x=f"{fy}:Q", y=alt.Y(f"{fx}:N", sort="-x")).properties(height=280), **STRETCH)
                else:
                    ct = pdf.groupby([x_ax, y_ax]).size().reset_index(name="Count").head(50)
                    st.altair_chart(alt.Chart(ct).mark_rect().encode(x=f"{fx}:N", y=f"{fy}:N", color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues")), tooltip=[fx, fy, "Count"]).properties(height=280), **STRETCH)


def _render_corr_heatmap(corr_mat: pd.DataFrame) -> None:
    """Render correlation heatmap via Altair without requiring matplotlib."""
    st.subheader("🔗 Correlation Heatmap")
    corr_long = corr_mat.round(2).reset_index().melt(id_vars="index", var_name="Feature B", value_name="Correlation").rename(columns={"index": "Feature A"}).dropna()
    base = alt.Chart(corr_long).encode(x=alt.X("Feature B:N", title=None), y=alt.Y("Feature A:N", title=None))
    heat = base.mark_rect().encode(color=alt.Color("Correlation:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1])), tooltip=["Feature A", "Feature B", "Correlation"])
    txt = base.mark_text(fontSize=11).encode(text=alt.Text("Correlation:Q", format=".2f"), color=alt.condition("abs(datum.Correlation) > 0.5", alt.value("white"), alt.value("#CBD5E1")))
    st.altair_chart((heat + txt).properties(height=max(260, len(corr_mat.columns) * 34)), **STRETCH)


def _render_schema_and_drift(df: pd.DataFrame, tool: AutoDataTool) -> None:
    """Render SchemaValidator rule checker and PSI DriftDetector view."""
    s_col, d_col = st.columns(2)
    with s_col:
        st.subheader("📐 Schema Validator")
        val_col = st.selectbox("Column to validate", options=df.columns.tolist(), key="schema_col")
        exp_dtype = st.selectbox("Expected type", options=["numeric", "string", "boolean", "datetime"], key="schema_dtype")
        nullable = st.checkbox("Allow nulls", value=True, key="schema_null")
        if st.button("Validate Column Rule", **STRETCH):
            st.session_state.schema_report = tool.schema_validator.validate(df, {val_col: {"dtype": exp_dtype, "nullable": nullable}})
        if st.session_state.schema_report:
            sr = st.session_state.schema_report
            st.success("Schema passed ✅") if sr["valid"] else st.error(f"Found {len(sr['violations'])} violation(s): {sr['violations'][0]['message']}")
    with d_col:
        st.subheader("🌊 Drift Detector (PSI)")
        ref_df = st.session_state.raw_df
        if ref_df is not None and st.button("Compare Active vs Original Raw Data", **STRETCH):
            st.session_state.drift_report = tool.drift_detector.detect(ref_df, df)
        if st.session_state.drift_report:
            dr = st.session_state.drift_report
            st.caption(f"Max PSI: **{dr['max_psi']:.4f}** · Drifted columns: **{len(dr['drifted_columns'])}**")
            st.dataframe(pd.DataFrame(dr["columns"]), **STRETCH, hide_index=True)


def _render_hypothesis_panel(df: pd.DataFrame, tool: AutoDataTool) -> None:
    """Render statistical A/B and group significance testing UI."""
    st.subheader("🧪 Statistical Hypothesis Testing (A/B & Segments)")
    cat_cols = [c for c in df.columns if 2 <= df[c].nunique(dropna=True) <= 20]
    if not cat_cols or len(df.columns) < 2:
        st.info("Need a grouping column (2–20 distinct values) and a target column.")
        return
    c1, c2 = st.columns(2)
    grp_col = c1.selectbox("Grouping / Segment column", cat_cols, key="hyp_group")
    tgt_col = c2.selectbox("Target metric / outcome", [c for c in df.columns if c != grp_col], key="hyp_target")
    if st.button("Run Significance Test", type="primary", key="hyp_run"):
        try:
            res = tool.hypothesis.compare_groups(df, grp_col, tgt_col)
            badge = "Statistically Significant ✅ (p < 0.05)" if res["significant"] else "Not Significant (p ≥ 0.05)"
            st.success(f"**{res['test_type']}** · {badge}")
            st.json({k: v for k, v in res.items() if k != "contingency"})
        except Exception as exc:
            st.error(f"Hypothesis test failed: {exc}")


def _render_unsupervised_panel(df: pd.DataFrame, tool: AutoDataTool) -> None:
    """Render Isolation Forest anomaly detection and K-Means PCA clustering UI."""
    a_col, c_col = st.columns(2)
    with a_col:
        st.subheader("🚨 Multivariate Anomalies (Isolation Forest)")
        contam = st.slider("Expected outlier rate", 0.01, 0.20, 0.05, 0.01, key="iso_contam")
        if st.button("Detect Anomalies", key="iso_btn", **STRETCH):
            ares = tool.unsupervised.detect_anomalies(df, contamination=contam)
            st.caption(f"Flagged **{ares['anomaly_count']}** anomalies ({ares['anomaly_pct']}%)")
            st.dataframe(ares["anomalies"].head(20), **STRETCH)
    with c_col:
        st.subheader("🧩 Customer / Row Segmentation (K-Means)")
        k_val = st.slider("Number of clusters (K)", 2, 8, 4, key="km_k")
        if st.button("Run K-Means Clustering", key="km_btn", **STRETCH):
            kres = tool.unsupervised.segment_clusters(df, n_clusters=k_val)
            st.caption(f"Silhouette Score: **{kres['silhouette']:.4f}**")
            st.altair_chart(alt.Chart(kres["pca_df"]).mark_circle(size=55, opacity=0.75).encode(x="PC1:Q", y="PC2:Q", color="Cluster:N", tooltip=["Cluster", "PC1", "PC2"]).properties(height=240), **STRETCH)
            st.dataframe(kres["summary"], **STRETCH, hide_index=True)


def _render_insights_subview(df: pd.DataFrame, tool: AutoDataTool, report: dict[str, Any], num_cols: list[str]) -> None:
    """Render insights, target driver scan, VIF check, time-series trend, and correlations."""
    l_col, r_col = st.columns([1.3, 1.0])
    with r_col:
        t_opts = ["None"] + num_cols
        cur = report.get("target")
        sel = st.selectbox("Numeric target for driver scan", t_opts, index=t_opts.index(cur) if cur in t_opts else 0, key="ana_target")
        tgt = None if sel == "None" else sel
        if tgt != cur:
            report = tool.analyzer.analyze(df, target=tgt)
            st.session_state.report = report
    with l_col:
        st.subheader("🔍 Automated Insights")
        for item in report["insights"]:
            st.markdown(f"- {item}")
        if report["quality_flags"]:
            with st.expander(f"⚠️ {len(report['quality_flags'])} Quality Note(s)", expanded=False):
                for fl in report["quality_flags"]:
                    st.markdown(f"- {fl}")
    dt_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    if dt_cols and num_cols:
        with st.expander("📈 Time-Series Rolling Trend", expanded=False):
            ts_df = tool.analyzer.time_series_summary(df, dt_cols[0], num_cols[0])
            if not ts_df.empty:
                st.altair_chart(alt.Chart(ts_df).mark_line(color="#38BDF8").encode(x="Date:T", y="RollingMean:Q", tooltip=["Date", "Value", "RollingMean"]).properties(height=220), **STRETCH)
    if len(num_cols) >= 2:
        with st.expander("🧮 Multicollinearity Check (VIF)", expanded=False):
            vif_rows = tool.leakage_guard.compute_vif(df, num_cols)
            if vif_rows:
                st.dataframe(pd.DataFrame(vif_rows), **STRETCH, hide_index=True)
    if report.get("correlations") is not None and len(report["correlations"].columns) >= 2:
        _render_corr_heatmap(report["correlations"])
    if num_cols:
        st.subheader("📈 Summary Statistics")
        st.dataframe(df[num_cols].describe().T.round(2), **STRETCH)


def render_analyze_tab(df: pd.DataFrame, tool: AutoDataTool, report: dict[str, Any]) -> None:
    """Render Analyze tab with insights, charts, hypothesis tests, clustering, and drift."""
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if not pd.api.types.is_bool_dtype(df[c])]
    views = ["✨ Insights & Correlations", "📊 Distributions & Relationships", "🧪 Hypothesis Tests", "🔍 Unsupervised Lab", "📐 Schema & Drift"]
    view = st.radio("Analyze View", views, horizontal=True, label_visibility="collapsed")
    if view == "✨ Insights & Correlations":
        _render_insights_subview(df, tool, report, num_cols)
    elif view == "📊 Distributions & Relationships":
        _render_explore_charts(df, num_cols, df.columns.tolist())
    elif view == "🧪 Hypothesis Tests":
        _render_hypothesis_panel(df, tool)
    elif view == "🔍 Unsupervised Lab":
        _render_unsupervised_panel(df, tool)
    else:
        _render_schema_and_drift(df, tool)


def _render_threshold_optimizer(ev: dict[str, Any]) -> None:
    """Render binary classification threshold slider and Precision/Recall curve."""
    if not ev.get("threshold_curve") or not ev.get("test_probs"):
        return
    with st.expander("🎚️ Decision Threshold Optimizer & PR Curve", expanded=False):
        opt_th = float(ev.get("optimal_threshold", 0.5))
        th = st.slider("Classification cutoff threshold", 0.1, 0.9, opt_th, 0.05, key="clf_threshold")
        probs = np.array(ev["test_probs"])
        y_true = np.array(ev["test_y"])
        preds_th = (probs >= th).astype(int)
        tp = int(((preds_th == 1) & (y_true == 1)).sum())
        fp = int(((preds_th == 1) & (y_true == 0)).sum())
        fn = int(((preds_th == 0) & (y_true == 1)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1_v = (2 * prec * rec / max(prec + rec, 1e-9))
        st.caption(f"At threshold **{th:.2f}** (F1-optimal={opt_th:.2f}): Precision={prec:.3f} · Recall={rec:.3f} · F1={f1_v:.3f}")
        pr = ev["pr_curve"]
        st.altair_chart(alt.Chart(pd.DataFrame({"Recall": pr["recall"], "Precision": pr["precision"]})).mark_line(color="#10B981", strokeWidth=2.5).encode(x="Recall:Q", y="Precision:Q").properties(title=f"Precision-Recall Curve (PR AUC={pr['pr_auc']:.4f})", height=220), **STRETCH)


def _render_model_diagnostics(res: dict[str, Any]) -> None:
    """Render confusion matrix, ROC/PR curves, or regression residual plots."""
    ev = res["evaluation"]
    if res["task"] == "classification":
        cm, classes = np.array(ev["confusion_matrix"]), ev["class_names"]
        cm_df = pd.DataFrame([{"Actual": classes[i], "Predicted": classes[j], "Count": int(cm[i, j])} for i in range(len(classes)) for j in range(len(classes))])
        base = alt.Chart(cm_df).encode(x="Predicted:N", y="Actual:N")
        cm_chart = (base.mark_rect().encode(color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues"))) + base.mark_text(fontWeight="bold").encode(text="Count:Q", color=alt.value("#F8FAFC"))).properties(title="Confusion Matrix", height=250)
        if ev.get("roc_curve"):
            c1, c2 = st.columns(2)
            c1.altair_chart(cm_chart, **STRETCH)
            roc = ev["roc_curve"]
            c2.altair_chart(alt.Chart(pd.DataFrame({"FPR": roc["fpr"], "TPR": roc["tpr"]})).mark_line(color="#38BDF8", strokeWidth=2.5).encode(x="FPR:Q", y="TPR:Q").properties(title=f"ROC Curve (AUC={roc['auc']:.4f})", height=250), **STRETCH)
        else:
            st.altair_chart(cm_chart, **STRETCH)
        _render_threshold_optimizer(ev)
    else:
        ev_df = pd.DataFrame({"Actual": ev["actual"], "Predicted": ev["predicted"], "Residual": ev["residuals"]})
        c1, c2 = st.columns(2)
        c1.altair_chart(alt.Chart(ev_df).mark_circle(size=55, opacity=0.75, color="#38BDF8").encode(x="Actual:Q", y="Predicted:Q").properties(title="Actual vs Predicted", height=250), **STRETCH)
        c2.altair_chart(alt.Chart(ev_df).mark_bar(color="#10B981").encode(x=alt.X("Residual:Q", bin=alt.Bin(maxbins=20)), y="count()").properties(title="Residuals", height=250), **STRETCH)


def _render_prediction_playground(df: pd.DataFrame, tool: AutoDataTool, res: dict[str, Any]) -> None:
    """Render What-If predictor (with local feature contributions) and batch CSV scoring."""
    st.markdown("#### 🔮 Prediction Playground")
    mode = st.radio("Mode", ["Single What-If", "Batch CSV Scoring"], horizontal=True, label_visibility="collapsed", key="ml_mode")
    if mode == "Single What-If":
        with st.form("what_if_form"):
            inputs: dict[str, Any] = {}
            grid = st.columns(3)
            for idx, m in enumerate(res["feature_meta"][:12]):
                w = grid[idx % 3]
                inputs[m["name"]] = w.number_input(m["name"], value=float(m["default"])) if m["kind"] == "numeric" else w.selectbox(m["name"], options=m["options"])
            for m in res["feature_meta"][12:]:
                inputs[m["name"]] = m["default"]
            if st.form_submit_button("Predict Outcome", type="primary"):
                out = tool.modeler.predict(inputs)
                conf = f" (confidence: **{out['confidence'] * 100:.1f}%**)" if out["confidence"] is not None else ""
                st.success(f"Predicted **{res['target']}**: `{out['prediction']}`{conf}")
                contribs = tool.modeler.explain_single(inputs)
                if contribs:
                    st.altair_chart(alt.Chart(pd.DataFrame(contribs)).mark_bar().encode(x=alt.X("contribution:Q", title="Delta vs Baseline"), y=alt.Y("feature:N", sort="-x", title=None), color=alt.condition(alt.datum.contribution >= 0, alt.value("#10B981"), alt.value("#EF4444"))).properties(height=180, title="Local Feature Contributions"), **STRETCH)
    else:
        b_file = st.file_uploader("Upload CSV to score", type=["csv"], key="batch_csv_up")
        if b_file is not None:
            try:
                st.session_state.batch_predictions = tool.modeler.predict(tool.load_file(b_file, b_file.name))
                st.success(f"Scored {len(st.session_state.batch_predictions):,} rows!")
            except Exception as exc:
                st.error(f"Batch scoring failed: {exc}")
        if st.session_state.batch_predictions is not None:
            st.dataframe(st.session_state.batch_predictions.head(30), **STRETCH)
            st.download_button("⬇️ Download Predictions CSV", st.session_state.batch_predictions.to_csv(index=False).encode("utf-8"), "flowsight_predictions.csv", "text/csv")


def render_model_tab(df: pd.DataFrame, tool: AutoDataTool) -> None:
    """Render AutoML Model Studio with leakage guard, chronological split, and imbalance options."""
    all_cols = df.columns.tolist()
    dt_cols = ["None (Random Split)"] + [c for c in all_cols if pd.api.types.is_datetime64_any_dtype(df[c])]
    c1, c2, c3, c4 = st.columns([1.2, 0.8, 1.0, 1.2])
    target = c1.selectbox("🎯 Target column", ["Select..."] + all_cols)
    split = c2.slider("Test %", 10, 40, 20, 5) / 100.0
    time_pick = c3.selectbox("Split strategy", dt_cols, key="ml_time_col")
    excl = c4.multiselect("Exclude", [c for c in all_cols if c != target])
    o1, o2, _ = st.columns([1.0, 1.2, 2.0])
    tune = o1.checkbox("Tune (CV)", value=False, help="Run RandomizedSearchCV tuning.")
    balance = o2.checkbox("Balance classes", value=False, help="Apply balanced class weights for imbalanced targets.")
    time_col = None if time_pick == "None (Random Split)" else time_pick
    if target != "Select...":
        leak_flags = tool.leakage_guard.check_leakage(df[[c for c in all_cols if c not in excl]], target)
        if leak_flags:
            st.warning(f"⚠️ Potential target leakage detected: {', '.join(f['Column'] + ' (' + f['Signal'] + ')' for f in leak_flags)}")
        if st.button("🚀 Train & Compare Models", type="primary"):
            with st.spinner("Training & cross-validating models..."):
                try:
                    st.session_state.model_result = tool.modeler.build(df, target=target, test_size=split, exclude_cols=excl, tune=tune, time_col=time_col, balance_classes=balance)
                    st.toast(f"Best: {st.session_state.model_result['best_model_name']}", icon="🏆")
                except Exception as exc:
                    st.error(f"Training failed: {exc}")
    _render_model_results(df, tool)


def _render_model_results(df: pd.DataFrame, tool: AutoDataTool) -> None:
    """Render trained model leaderboard, permutation/feature importances, and diagnostics."""
    res = st.session_state.model_result
    if not res:
        return
    st.success(f"🏆 Best Model: **{res['best_model_name']}** ({res['primary_metric_name']} = **{res['primary_metric_value']:.4f}** · Split: `{res.get('split_strategy', 'random')}`)")
    l_col, r_col = st.columns(2)
    l_col.dataframe(pd.DataFrame(res["leaderboard"]), **STRETCH, hide_index=True)
    imp_mode = r_col.radio("Importance", ["Model Importance", "Permutation Importance"], horizontal=True, label_visibility="collapsed", key="imp_view")
    if imp_mode == "Permutation Importance" and res.get("permutation_importance"):
        r_col.altair_chart(alt.Chart(pd.DataFrame(res["permutation_importance"])).mark_bar(color="#8B5CF6").encode(x="importance_mean:Q", y=alt.Y("feature:N", sort="-x", title=None)).properties(height=210), **STRETCH)
    elif res["feature_importance"]:
        r_col.altair_chart(alt.Chart(pd.DataFrame(res["feature_importance"])).mark_bar(color="#0EA5E9").encode(x="importance:Q", y=alt.Y("feature:N", sort="-x", title=None)).properties(height=210), **STRETCH)
    _render_model_diagnostics(res)
    _render_prediction_playground(df, tool, res)


def render_export_tab(df: pd.DataFrame, tool: AutoDataTool, report: dict[str, Any], cfg: dict[str, Any] | None = None) -> None:
    """Render Export & Audit tab with CSV/JSON/HTML/Model/Python script downloads."""
    encrypt_on = st.checkbox("🔐 Encrypt exported files (Fernet)", value=False)
    passphrase = st.text_input("Optional passphrase (uses session key if blank)", type="password") if encrypt_on else ""
    if encrypt_on and not passphrase:
        st.download_button("🔑 Download Session Key (secret.key)", tool.security.key, "secret.key", "application/octet-stream")

    def prep(raw: bytes, fname: str) -> tuple[bytes, str]:
        """Optionally encrypt export bytes with active passphrase or session key."""
        return (tool.security.encrypt_bytes(raw, passphrase=passphrase or None, key=tool.security.key)[0], f"{fname}.enc") if encrypt_on else (raw, fname)

    e1, e2, e3 = st.columns(3)
    with e1:
        st.markdown("#### 📄 Dataset")
        b, n = prep(df.to_csv(index=False).encode("utf-8"), "flowsight_cleaned.csv")
        st.download_button("⬇️ Download CSV", b, n, "application/octet-stream" if encrypt_on else "text/csv", **STRETCH)
        if HAS_OPENPYXL:
            xb, xn = prep(tool.transfer.to_bytes(df, fmt="xlsx"), "flowsight_cleaned.xlsx")
            st.download_button("⬇️ Download Excel (.xlsx)", xb, xn, "application/octet-stream", **STRETCH)
    with e2:
        st.markdown("#### 📊 Reports")
        rep_json = json.dumps({k: v for k, v in report.items() if k not in ("correlations", "target_category_breakdown")}, indent=2, default=str).encode("utf-8")
        rb, rn = prep(rep_json, "flowsight_report.json")
        st.download_button("⬇️ Download JSON Report", rb, rn, "application/octet-stream" if encrypt_on else "application/json", **STRETCH)
        html_str = tool.reporter.generate_html(df, report, quality_report=report["health"], pii_findings=st.session_state.pii_findings, model_result=st.session_state.model_result, dataset_name=st.session_state.dataset_name or "FlowSight")
        hb, hn = prep(html_str.encode("utf-8"), "flowsight_report.html")
        st.download_button("⬇️ Download HTML Report", hb, hn, "application/octet-stream" if encrypt_on else "text/html", **STRETCH)
    with e3:
        st.markdown("#### 🤖 Model & Code")
        m_res = st.session_state.model_result
        if tool.modeler.best_pipeline is not None and m_res is not None:
            mb, mn = prep(pickle.dumps({"pipeline": tool.modeler.best_pipeline, "metadata": {k: v for k, v in m_res.items() if k != "evaluation"}}), "flowsight_model.pkl")
            st.download_button("⬇️ Download Model (.pkl)", mb, mn, "application/octet-stream", **STRETCH)
        py_script = tool.reporter.generate_pipeline_script(st.session_state.dataset_name or "dataset.csv", target=m_res["target"] if m_res else None, cleaning_cfg=cfg)
        st.download_button("🐍 Download Pipeline (.py)", py_script.encode("utf-8"), "flowsight_pipeline.py", "text/x-python", **STRETCH)
        st.download_button("⬇️ Audit Log (JSON)", json.dumps(tool.security.audit_log, indent=2).encode("utf-8"), "flowsight_audit.json", "application/json", **STRETCH)
    with st.expander("🌐 Preview Standalone HTML Report", expanded=False):
        st.iframe(html_str, height=480) if hasattr(st, "iframe") else components.html(html_str, height=480, scrolling=True)
    with st.expander("🐍 Preview Reproducible Python Script", expanded=False):
        st.code(py_script, language="python")


def render_bundle_panel(tool: AutoDataTool) -> None:
    """Render multi-file / ZIP / folder quality manifest and table switcher."""
    entries: list[dict[str, Any]] | None = st.session_state.bundle_entries
    manifest: pd.DataFrame | None = st.session_state.bundle_manifest
    if not entries or manifest is None or len(entries) <= 1:
        return
    valid = [e for e in entries if e.get("df") is not None]
    with st.expander(f"📦 Multi-File / ZIP / Folder Check ({len(valid)}/{len(entries)} valid tables)", expanded=True):
        st.dataframe(manifest, **STRETCH, hide_index=True)
        if not valid:
            return
        labels = [f"{e['folder']}/{e['name']} ({len(e['df']):,} rows)" for e in valid]
        c1, c2, c3 = st.columns([2.0, 1.0, 1.2])
        choice = c1.selectbox("Inspect specific file", options=range(len(valid)), format_func=lambda i: labels[i], key="bundle_pick")
        if c2.button("Load Selected File", **STRETCH):
            picked = valid[choice]
            set_active_dataset(picked["df"], picked["name"], st.session_state.file_signature, preserve_bundle=True)
            st.rerun()
        if len(valid) > 1 and c3.button("🔗 Combine All Tables", type="primary", **STRETCH):
            combined = tool.transfer.combine_tables(valid, add_source_col=True)
            set_active_dataset(combined, f"Combined ({len(valid)} tables)", st.session_state.file_signature, preserve_bundle=True)
            st.rerun()


def main() -> None:
    """Main Streamlit entry point for FlowSight."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_state()
    cfg = render_sidebar()
    df: pd.DataFrame | None = st.session_state.df
    tool: AutoDataTool = st.session_state.tool
    if df is None:
        render_landing()
        return
    report = st.session_state.report or tool.analyzer.analyze(df)
    pii = st.session_state.pii_findings or {}
    render_active_header(df, report, pii)
    render_bundle_panel(tool)
    t_clean, t_analyze, t_model, t_export = st.tabs(["🧹 Clean", "📊 Analyze", "🤖 Model", "💾 Export"])
    with t_clean:
        render_clean_tab(df, tool, report, pii, cfg)
    with t_analyze:
        render_analyze_tab(df, tool, report)
    with t_model:
        render_model_tab(df, tool)
    with t_export:
        render_export_tab(df, tool, report, cfg)
    st.divider()
    st.caption("🌊 FlowSight · All processing happens strictly in-memory. Uploaded files are never written to disk.")


if __name__ == "__main__":
    main()
