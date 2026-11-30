# 🌊 FlowSight

**FlowSight** is an in-memory data preparation, PII governance, exploratory analytics, and leak-free AutoML studio built with Python, Streamlit, scikit-learn, and Altair.

> **Zero disk persistence:** Uploaded files and derived datasets are processed strictly in-memory, with built-in PII masking, Fernet-encrypted exports, and a downloadable session audit trail.

---

## ✨ Key Capabilities

### 1. 🧹 Automated Data Cleaning (`DataCleaner`)
- **Text & Null Standardization:** Strips outer whitespace, collapses extra internal spaces, replaces common null tokens (`NA`, `N/A`, `null`, `none`, `-`, `?`, etc.), and optionally normalizes low-cardinality category casing (`Title Case` or `lowercase`).
- **Smart Type Inference:** Automatically detects and converts currency/percentage strings (`$1,240.50`, `14.5%`), boolean flags (`yes`/`no`, `true`/`false`), and mixed-format date/timestamp columns.
- **Deduplication, Imputation & Outlier Capping:** Drops exact duplicate rows, removes high-missingness columns, imputes numeric (`median`, `mean`, `zero`) and categorical (`mode`, `unknown`) gaps, and winsorizes numeric outliers via configurable IQR sensitivity.

### 2. 🔒 Privacy & PII Governance (`SecurityManager`)
- **Multi-Signal PII Detection:** Scans string columns using regex patterns (`email`, `phone`, `ssn`, `credit_card`, `ip_address`) combined with column-name heuristics (`name`, `address`, etc.).
- **Selective Masking & Live Preview:** Choose which flagged columns to mask using `partial` (`s***@example.com`), `hash` (salted SHA-256 pseudonymization), or `redact` (`[REDACTED:TYPE]`), with a side-by-side before/after preview.
- **Encrypted Exports & Decryption Utility:** Encrypt downloaded CSV, Excel, JSON reports, and `.pkl` models using Fernet (AES-128-CBC + HMAC) via a user passphrase (PBKDF2-HMAC-SHA256) or a rotatable session `.key`, and decrypt `.enc` files directly inside the app.
- **Session Audit Log:** Tracks file loads, PII scans, masking operations, cleaning runs, model training, batch scoring, and exports with UTC timestamps.

### 3. 📊 Visual Exploration & Data Health (`DataAnalyzer`)
- **0–100 Data Health Score (Grade A–F):** Weighted across Completeness (40), Uniqueness (20), Schema Health (20), and Stability (20).
- **Automated Insights & Anomaly Notes:** Surfaces missingness, duplicate counts, strong pairwise correlations, datetime coverage, zero-inflation, and unexpected negative metric values.
- **Interactive Visuals:** Distribution explorer, scatter/bar/heatmap relationship explorer (with optional regression trendline), correlation heatmap, target numeric driver scan, and categorical segment breakdowns.

### 4. 🤖 Leak-Free AutoML & Batch Scoring (`AutoModeler`)
- **End-to-End `ColumnTransformer` Pipelines:** Prevents train/test leakage with separate numeric (median imputation + scaling) and categorical (mode imputation + one-hot encoding) pipelines, plus automatic calendar expansion (`year`, `month`, `dayofweek`) for datetime columns.
- **Model Leaderboard & Cross-Validation:** Automatically infers classification vs. regression and benchmarks Logistic/Ridge Regression, Random Forest, Gradient Boosting (and XGBoost when installed) with K-fold cross-validation.
- **Diagnostics & Inference:** Confusion matrices, per-class precision/recall/F1, binary ROC curves, actual-vs-predicted plots, residual histograms, **Live What-If Single Predictions**, and **Batch CSV Scoring**.

---

## 🗂️ Project Structure

```text
autodata-tool/
├── app.py                  # FlowSight Streamlit UI (5-tab interactive studio)
├── autodata.py             # Core engine: SecurityManager, DataCleaner, DataAnalyzer, AutoModeler, FlowSightEngine
├── requirements.txt        # Python dependencies
├── .streamlit/
│   └── config.toml         # Dark theme & upload limits
├── tests/
│   └── test_flowsight.py   # Unit tests & Streamlit AppTest UI smoke test
└── README.md
```

---

## 🚀 Quick Start

### 1. Create & activate a virtual environment
```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch FlowSight
```bash
streamlit run app.py
```

No dataset handy? Click **E-Com**, **Churn**, or **Retail Revenue** in the sidebar or quick-start screen to explore built-in demo datasets immediately.

---

## 🧪 Running Tests

```bash
python -m unittest tests/test_flowsight.py -v
```

---

## ☁️ Deploying to Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect your repository (`dharmik-gohil-n/FlowSight`).
3. Set the main file path to `app.py` and deploy.
