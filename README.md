# 🌊 FlowSight — Automated Data Analysis & Privacy Platform

**FlowSight** is a production-ready, in-memory automated data analysis web application built with Python, Streamlit, scikit-learn, SciPy, and cryptography. It automates data cleaning, quality scoring, PII governance, schema validation, drift detection, exploratory analytics, leak-free AutoML, and standalone HTML reporting — with zero server-side disk persistence of uploaded data.

---

## ✨ Core Architecture (`autodata.py`)

| Class | Responsibility |
| --- | --- |
| `SecurityManager` | Key resolution (`FLOWSIGHT_ENCRYPTION_KEY` env / `st.secrets`), Fernet + PBKDF2-HMAC encryption, regex/heuristic PII detection (`email`, `phone`, `ssn`, `credit_card`, `ip_address`), SHA-256/partial/redact masking, audit logging |
| `DataCleaner` | Column deduplication, text/null standardization, currency/boolean/datetime type inference, deduplication, median/mode imputation, idempotent IQR outlier capping |
| `DataQualityScorer` | 0–100 score + letter grade (`A`–`F`) across Completeness, Uniqueness, Validity, and Consistency |
| `SchemaValidator` | Rule-based validation (`dtype`, `min`, `max`, `regex`, `nullable`) with per-column violation details |
| `DataAnalyzer` | Column profiling, summary statistics, Pearson correlation matrix with strong-pair detection (`\|r\| ≥ 0.7`), time-series rolling trends, automated insights, and target driver scans |
| `DriftDetector` | Population Stability Index (`PSI`) across numeric and categorical features (`none`, `moderate`, `significant`) |
| `PrivacyEnhancer` | k-anonymity verification across quasi-identifiers, Laplace differential-privacy noise injection, and SHA-256 dataset fingerprinting |
| `DataTransfer` | Auto-format load/export for CSV, Excel (`.xlsx`), JSON, Parquet, multi-ZIP archives, recursive folder scanning, encrypted `.enc` files, and SQLAlchemy (`read_sql` / `write_sql`) |
| `ModelBuilder` | Auto-detects classification vs. regression; benchmarks RandomForest, GradientBoosting, and Logistic/Ridge Regression with 5-fold CV, chronological time splits, class balancing, `RandomizedSearchCV` tuning, PR-AUC & threshold optimization, permutation importance, local `explain_single()` drivers, and `predict()` |
| `ReportGenerator` | Self-contained styled HTML5 report generator + reproducible Python pipeline script generator (`.py`) |
| `LeakageAndCollinearityGuard` | Target leakage detector (`\|r\| ≥ 0.95` / pure group determinants) and per-feature Variance Inflation Factor (`VIF`) check |
| `HypothesisTester` | Welch's t-test, Mann-Whitney U, Cohen's d, Chi-Square, and Cramér's V significance testing |
| `UnsupervisedLab` | Isolation Forest multivariate anomaly detection and K-Means clustering with silhouette scoring & 2D PCA |
| `FeatureAndSQLWorkbench` | In-memory read-only SQLite SQL sandbox (`SELECT` / `WITH`) and feature engineering (`log1p`, `zscore`, `ratio`, `diff`, `quantile_bin`) |
| `FlowSightEngine` | High-level orchestrator (`load`, `load_bundle`, `inspect_bundle`, `clean`, `analyze`, `model`, `export`, `full_pipeline`) with `AutoDataTool` alias |

---

## 🗂️ Project Structure

```text
autodata-tool/
├── app.py                        # 4-tab Streamlit studio (Clean | Analyze | Model | Export)
├── autodata.py                   # Core 11-class engine + CLI demo (`python autodata.py`)
├── requirements.txt              # Pinned Python dependencies
├── .gitignore                    # Excludes secrets, *.enc, secret.key, audit_log.txt
├── .streamlit/
│   ├── config.toml               # Theme & server upload config
│   └── secrets.toml.example      # Template for FLOWSIGHT_ENCRYPTION_KEY
├── tests/
│   └── test_flowsight.py         # Acceptance & unit test suite (unittest / pytest)
└── README.md
```

---

## 📸 Screenshots

> _Placeholder:_ Add screenshots of the **Clean**, **Analyze**, **Model**, and **Export** tabs here after deployment.
>
> - `docs/clean_tab.png` — Colored Quality Gauge (`A`–`F`), dimension bars, and PII masking preview
> - `docs/analyze_tab.png` — Insights, correlation gradient heatmap, and PSI drift check
> - `docs/model_tab.png` — AutoML leaderboard, ROC curve, and What-If predictions

---

## 🚀 Local Setup

### 1. Create & activate a virtual environment
```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

### 2. Install pinned dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure optional encryption key
Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` (never commit real secrets) or set `FLOWSIGHT_ENCRYPTION_KEY`:
```bash
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

### 4. Run CLI demo & Web UI
```bash
# Run end-to-end CLI demo on generated messy data
python autodata.py

# Launch Streamlit web studio
streamlit run app.py
```

---

## 🧪 Acceptance Tests

```bash
python -m unittest tests/test_flowsight.py -v
# or with pytest
pytest tests/test_flowsight.py -v
```

---

## ☁️ Deployment

### Option A: Streamlit Community Cloud (Free Tier, 1 GB RAM)
1. Push this repository to GitHub (`dharmik-gohil-n/FlowSight`).
2. Visit [share.streamlit.io](https://share.streamlit.io) and select the repository and `main` branch.
3. Set the main file path to `app.py`.
4. Under **Advanced settings → Secrets**, add:
   ```toml
   FLOWSIGHT_ENCRYPTION_KEY = "your-generated-fernet-key"
   ```
5. Click **Deploy**. FlowSight processes files strictly in-memory within the 1 GB container budget (200 MB max upload size configured in `.streamlit/config.toml`).

### Option B: Hugging Face Spaces
1. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces) and choose **Streamlit** as the SDK.
2. Push or mirror the repository files (`app.py`, `autodata.py`, `requirements.txt`, `.streamlit/config.toml`).
3. In **Space Settings → Variables and secrets**, add a secret named `FLOWSIGHT_ENCRYPTION_KEY` with your Fernet key.
4. The Space builds automatically from `requirements.txt` and serves `app.py`.
