"""
FlowSight Core Engine
---------------------
Automated data cleaning, PII governance, exploratory profiling,
and leak-free AutoML with full in-memory processing and audit logging.
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import io
import os
import re
import secrets
from typing import Any

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier, XGBRegressor  # type: ignore
    _HAS_XGBOOST = True
except Exception:
    _HAS_XGBOOST = False


# ---------------------------------------------------------------------------
# Security & PII Governance
# ---------------------------------------------------------------------------

class SecurityManager:
    """Handles PII detection, masking strategies, encryption, and audit logs."""

    PII_PATTERNS: dict[str, re.Pattern[str]] = {
        "email": re.compile(
            r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$"
        ),
        "phone": re.compile(
            r"^(?:\+?\d{1,3}[\s.\-]?)?(?:\(?\d{3}\)?[\s.\-]?)\d{3}[\s.\-]?\d{4}$"
        ),
        "ssn": re.compile(r"^\d{3}-\d{2}-\d{4}$"),
        "credit_card": re.compile(r"^(?:\d{4}[\s\-]?){3}\d{4}$"),
        "ip_address": re.compile(
            r"^(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)$"
        ),
    }

    PII_COLUMN_HINTS: dict[str, tuple[str, ...]] = {
        "email": ("email", "e-mail", "mail"),
        "phone": ("phone", "mobile", "cell", "tel", "contact_no"),
        "ssn": ("ssn", "social_security", "tax_id", "national_id"),
        "credit_card": ("credit_card", "card_number", "cc_num", "iban"),
        "ip_address": ("ip_addr", "ip_address", "client_ip"),
        "name": ("full_name", "first_name", "last_name", "customer_name", "user_name"),
        "address": ("street", "home_address", "mailing_address", "zip_code", "postal"),
    }

    def __init__(self, key: bytes | str | None = None) -> None:
        self.audit_log: list[dict[str, Any]] = []
        self._salt = secrets.token_hex(8)
        self._default_passphrase: str | None = None
        if key is None:
            self.key: bytes = Fernet.generate_key()
        else:
            raw_key = key.encode("utf-8") if isinstance(key, str) else key
            try:
                Fernet(raw_key)
                self.key = raw_key
            except Exception:
                self._default_passphrase = key.decode("utf-8") if isinstance(key, bytes) else str(key)
                self.key = Fernet.generate_key()
        self.log_event("session_init", "Initialized SecurityManager in-memory")

    def log_event(self, action: str, details: str) -> None:
        """Append a timestamped audit entry."""
        self.audit_log.append(
            {
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "action": action,
                "details": details,
            }
        )

    def _hint_type_for_column(self, col_name: str) -> str | None:
        lower = col_name.lower().strip()
        for pii_type, hints in self.PII_COLUMN_HINTS.items():
            if any(hint in lower for hint in hints):
                return pii_type
        return None

    def detect_pii(
        self, df: pd.DataFrame, sample_size: int = 500
    ) -> dict[str, dict[str, Any]]:
        """Detect columns likely containing Personally Identifiable Information."""
        findings: dict[str, dict[str, Any]] = {}

        for col in df.columns:
            series = df[col].dropna()
            if series.empty:
                continue

            # Only scan string/object-like columns or hinted columns
            hint_type = self._hint_type_for_column(str(col))
            if not (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])):
                if hint_type is None:
                    continue

            sample = series.astype(str).str.strip().head(sample_size)
            checked = len(sample)
            if checked == 0:
                continue

            best_type: str | None = None
            best_matches = 0
            for pii_type, pattern in self.PII_PATTERNS.items():
                matches = int(sample.apply(lambda v: bool(pattern.match(v))).sum())
                if matches > best_matches:
                    best_matches = matches
                    best_type = pii_type

            match_rate = best_matches / checked
            if best_type and (match_rate >= 0.15 or (hint_type == best_type and best_matches >= 1)):
                findings[str(col)] = {
                    "type": best_type,
                    "matches": best_matches,
                    "sample_checked": checked,
                    "confidence": "high" if match_rate >= 0.5 else "medium",
                    "reason": "Pattern match" + (" + column name" if hint_type else ""),
                }
            elif hint_type in self.PII_COLUMN_HINTS:
                findings[str(col)] = {
                    "type": hint_type,
                    "matches": checked,
                    "sample_checked": checked,
                    "confidence": "medium",
                    "reason": "Column name heuristic",
                }

        self.log_event(
            "pii_scan",
            f"Scanned {len(df.columns)} columns; detected {len(findings)} PII column(s)",
        )
        return findings

    def _mask_value(self, value: Any, pii_type: str, strategy: str) -> Any:
        if pd.isna(value):
            return value
        text = str(value).strip()
        if not text:
            return value

        if strategy == "redact":
            return f"[REDACTED:{pii_type.upper()}]"

        if strategy == "hash":
            digest = hashlib.sha256(f"{self._salt}:{text}".encode("utf-8")).hexdigest()
            return f"anon_{digest[:12]}"

        # Default: partial mask
        if pii_type == "email" and "@" in text:
            local, domain = text.split("@", 1)
            prefix = local[:1] if local else "*"
            return f"{prefix}***@{domain}"
        if pii_type in ("phone", "ssn", "credit_card"):
            digits = re.sub(r"\D", "", text)
            tail = digits[-4:] if len(digits) >= 4 else "****"
            return f"***-{tail}"
        if pii_type == "ip_address" and "." in text:
            first_octet = text.split(".", 1)[0]
            return f"{first_octet}.*.*.*"
        if len(text) <= 2:
            return "*" * len(text)
        return f"{text[0]}{'*' * min(len(text) - 1, 6)}"

    def mask_pii(
        self,
        df: pd.DataFrame,
        pii_report: dict[str, dict[str, Any]] | None = None,
        strategy: str = "partial",
        columns: list[str] | None = None,
    ) -> pd.DataFrame:
        """Return a copy of df with detected or specified PII columns masked."""
        out = df.copy()
        findings = pii_report if pii_report is not None else self.detect_pii(out)
        target_cols = columns if columns is not None else list(findings.keys())

        masked_cols: list[str] = []
        for col in target_cols:
            if col not in out.columns:
                continue
            pii_type = findings.get(col, {}).get("type", "pii")
            out[col] = out[col].apply(lambda v: self._mask_value(v, pii_type, strategy))
            masked_cols.append(col)

        self.log_event(
            "pii_mask",
            f"Masked {len(masked_cols)} column(s) using '{strategy}' strategy: {masked_cols}",
        )
        return out

    def preview_masking(
        self,
        df: pd.DataFrame,
        pii_report: dict[str, dict[str, Any]],
        strategy: str = "partial",
        columns: list[str] | None = None,
        rows: int = 5,
    ) -> pd.DataFrame:
        """Return a small side-by-side preview of PII values before and after masking."""
        target_cols = [c for c in (columns or list(pii_report.keys())) if c in df.columns]
        if not target_cols:
            return pd.DataFrame()
        sample = df[target_cols].dropna(how="all").head(rows)
        preview_data: dict[str, Any] = {}
        for col in target_cols:
            pii_type = pii_report.get(col, {}).get("type", "pii")
            preview_data[f"{col} (original)"] = sample[col].values
            preview_data[f"{col} (masked)"] = [
                self._mask_value(v, pii_type, strategy) for v in sample[col].values
            ]
        return pd.DataFrame(preview_data)

    @staticmethod
    def _derive_fernet_key(passphrase: str, salt: bytes) -> bytes:
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=200_000,
        )
        return base64.urlsafe_b64encode(kdf.derive(passphrase.encode("utf-8")))

    def encrypt_bytes(
        self,
        data: bytes,
        passphrase: str | None = None,
        key: bytes | None = None,
    ) -> tuple[bytes, bytes | None]:
        """
        Encrypt raw bytes using Fernet.
        If passphrase is provided, returns (b'FSENC1' + salt + token, None).
        Otherwise uses the provided key or session key and returns (token, key_bytes).
        """
        effective_passphrase = passphrase if passphrase is not None else (
            self._default_passphrase if key is None else None
        )
        if effective_passphrase:
            salt = os.urandom(16)
            derived = self._derive_fernet_key(effective_passphrase, salt)
            token = Fernet(derived).encrypt(data)
            self.log_event("encrypt_export", "Encrypted export with user passphrase (PBKDF2-HMAC)")
            return b"FSENC1" + salt + token, None

        active_key = key or self.key or Fernet.generate_key()
        token = Fernet(active_key).encrypt(data)
        self.log_event("encrypt_export", "Encrypted export with Fernet key")
        return token, active_key

    def decrypt_bytes(
        self,
        payload: bytes,
        passphrase: str | None = None,
        key: bytes | None = None,
    ) -> bytes:
        """Decrypt bytes produced by encrypt_bytes."""
        if payload.startswith((b"FSENC1", b"ADENC1")):
            effective_passphrase = passphrase or self._default_passphrase
            if not effective_passphrase:
                raise ValueError("Passphrase required to decrypt this payload.")
            salt = payload[6:22]
            token = payload[22:]
            derived = self._derive_fernet_key(effective_passphrase, salt)
            return Fernet(derived).decrypt(token)
        active_key = key or self.key
        if not active_key:
            raise ValueError("Fernet key required to decrypt this payload.")
        return Fernet(active_key).decrypt(payload)


# ---------------------------------------------------------------------------
# Data Cleaning Engine
# ---------------------------------------------------------------------------

class DataCleaner:
    """Automated data cleaning: type coercion, deduplication, imputation, outlier capping."""

    NULL_TOKENS = {"", "na", "n/a", "null", "none", "nan", "-", "--", "unknown", "?"}
    CURRENCY_RE = re.compile(r"^[$€£¥]?\s*-?[\d,]+(?:\.\d+)?\s*%?$")

    def __init__(self, security: SecurityManager | None = None) -> None:
        self.security = security
        self.cleaning_report: dict[str, Any] = {}

    @staticmethod
    def _dedupe_columns(columns: list[Any]) -> list[str]:
        seen: dict[str, int] = {}
        cleaned: list[str] = []
        for idx, raw in enumerate(columns):
            base = str(raw).strip() or f"column_{idx + 1}"
            count = seen.get(base, 0) + 1
            seen[base] = count
            cleaned.append(base if count == 1 else f"{base}_{count}")
        return cleaned

    def _standardize_strings(
        self, df: pd.DataFrame, normalize_case: str = "none"
    ) -> tuple[pd.DataFrame, int]:
        out = df.copy()
        standardized = 0
        for col in out.select_dtypes(include=["object", "string"]).columns:
            series = out[col].astype("string")
            trimmed = series.str.strip().str.replace(r"\s+", " ", regex=True)
            null_mask = trimmed.str.lower().isin(self.NULL_TOKENS)
            cleaned = trimmed.mask(null_mask, pd.NA)

            if normalize_case in ("title", "lower"):
                non_na = cleaned.dropna()
                if (
                    not non_na.empty
                    and non_na.nunique() <= 30
                    and not non_na.head(50).str.contains(r"@|https?://", regex=True).any()
                ):
                    cleaned = cleaned.str.title() if normalize_case == "title" else cleaned.str.lower()

            if not cleaned.equals(series):
                standardized += 1
            out[col] = cleaned.astype(object).where(cleaned.notna(), np.nan)
        return out, standardized

    def _infer_and_convert_types(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
        out = df.copy()
        converted: dict[str, str] = {}

        for col in out.select_dtypes(include=["object", "string"]).columns:
            non_null = out[col].dropna().astype(str).str.strip()
            if non_null.empty:
                continue

            sample = non_null.head(250)

            # 1. Boolean detection
            lower_vals = set(sample.str.lower().unique())
            if lower_vals.issubset({"true", "false", "yes", "no"}) and len(lower_vals) <= 2:
                mapping = {"true": True, "yes": True, "false": False, "no": False}
                mapped = out[col].astype(str).str.strip().str.lower().map(mapping)
                if mapped.notna().sum() == out[col].notna().sum():
                    out[col] = mapped.astype("boolean")
                    converted[str(col)] = "boolean"
                    continue

            # 2. Numeric / currency / percentage detection
            currency_hits = sample.apply(lambda v: bool(self.CURRENCY_RE.match(v))).mean()
            if currency_hits >= 0.8:
                stripped = (
                    out[col]
                    .astype(str)
                    .str.replace(r"[$€£¥,\s%]", "", regex=True)
                    .replace({"nan": np.nan, "None": np.nan, "<NA>": np.nan})
                )
                numeric = pd.to_numeric(stripped, errors="coerce")
                if numeric.notna().sum() / max(len(non_null), 1) >= 0.8:
                    out[col] = numeric
                    converted[str(col)] = "numeric"
                    continue

            # 3. Datetime detection (avoid pure numbers or IDs)
            if sample.str.contains(r"[-/:]", regex=True).mean() >= 0.8:
                parsed = pd.to_datetime(out[col], errors="coerce", format="mixed")
                if parsed.notna().sum() / max(len(non_null), 1) >= 0.8:
                    out[col] = parsed
                    converted[str(col)] = "datetime"

        return out, converted

    def clean(
        self,
        df: pd.DataFrame,
        drop_duplicates: bool = True,
        missing_numeric: str = "median",
        missing_categorical: str = "mode",
        cap_outliers: bool = True,
        iqr_factor: float = 1.5,
        parse_types: bool = True,
        trim_strings: bool = True,
        normalize_case: str = "none",
        drop_high_missing_threshold: float = 0.95,
    ) -> pd.DataFrame:
        """Run full automated cleaning pipeline and populate cleaning_report."""
        out = df.copy()
        initial_shape = out.shape
        initial_missing = int(out.isna().sum().sum())
        initial_memory_kb = float(out.memory_usage(deep=True).sum() / 1024)

        # Clean & deduplicate column names
        out.columns = self._dedupe_columns(list(out.columns))

        standardized_cols = 0
        if trim_strings:
            out, standardized_cols = self._standardize_strings(out, normalize_case=normalize_case)

        converted_types: dict[str, str] = {}
        if parse_types:
            out, converted_types = self._infer_and_convert_types(out)

        # Drop columns with extreme missingness
        dropped_columns: list[str] = []
        if 0 < drop_high_missing_threshold < 1.0:
            missing_ratios = out.isna().mean()
            to_drop = missing_ratios[missing_ratios > drop_high_missing_threshold].index.tolist()
            if to_drop:
                out = out.drop(columns=to_drop)
                dropped_columns = [str(c) for c in to_drop]

        # Drop exact duplicates
        duplicates_removed = 0
        if drop_duplicates:
            before_rows = len(out)
            out = out.drop_duplicates().reset_index(drop=True)
            duplicates_removed = before_rows - len(out)

        # Impute missing values
        imputed_counts: dict[str, int] = {}
        for col in out.columns:
            missing_n = int(out[col].isna().sum())
            if missing_n == 0:
                continue

            if pd.api.types.is_numeric_dtype(out[col]) and not pd.api.types.is_bool_dtype(out[col]):
                if missing_numeric == "none":
                    continue
                if missing_numeric == "mean":
                    fill_val = out[col].mean()
                elif missing_numeric == "zero":
                    fill_val = 0
                else:
                    fill_val = out[col].median()
                if pd.notna(fill_val):
                    out[col] = out[col].fillna(fill_val)
                    imputed_counts[str(col)] = missing_n
            elif pd.api.types.is_object_dtype(out[col]) or pd.api.types.is_string_dtype(out[col]) or isinstance(out[col].dtype, pd.CategoricalDtype):
                if missing_categorical == "none":
                    continue
                if missing_categorical == "unknown":
                    fill_val = "Unknown"
                else:
                    modes = out[col].mode(dropna=True)
                    fill_val = modes.iloc[0] if not modes.empty else "Unknown"
                out[col] = out[col].fillna(fill_val)
                imputed_counts[str(col)] = missing_n

        # Outlier capping (IQR winsorization)
        outliers_capped: dict[str, int] = {}
        if cap_outliers:
            for col in out.select_dtypes(include=[np.number]).columns:
                if pd.api.types.is_bool_dtype(out[col]):
                    continue
                series = out[col].dropna()
                if series.nunique() <= 5:
                    continue
                q1 = float(series.quantile(0.25))
                q3 = float(series.quantile(0.75))
                iqr = q3 - q1
                if iqr <= 0:
                    continue
                lower = q1 - iqr_factor * iqr
                upper = q3 + iqr_factor * iqr
                n_out = int(((out[col] < lower) | (out[col] > upper)).sum())
                if n_out > 0:
                    # Cast float if bounds are fractional on int column
                    if pd.api.types.is_integer_dtype(out[col]) and (
                        not float(lower).is_integer() or not float(upper).is_integer()
                    ):
                        out[col] = out[col].astype(float)
                    out[col] = out[col].clip(lower=lower, upper=upper)
                    outliers_capped[str(col)] = n_out

        final_missing = int(out.isna().sum().sum())
        final_memory_kb = float(out.memory_usage(deep=True).sum() / 1024)

        self.cleaning_report = {
            "initial_shape": {"rows": initial_shape[0], "columns": initial_shape[1]},
            "final_shape": {"rows": out.shape[0], "columns": out.shape[1]},
            "standardized_text_columns": standardized_cols,
            "converted_types": converted_types,
            "dropped_high_missing_columns": dropped_columns,
            "duplicates_removed": duplicates_removed,
            "missing_before": initial_missing,
            "missing_after": final_missing,
            "imputed_columns": imputed_counts,
            "outliers_capped_by_column": outliers_capped,
            "total_outliers_capped": int(sum(outliers_capped.values())),
            "memory_kb_before": round(initial_memory_kb, 1),
            "memory_kb_after": round(final_memory_kb, 1),
        }

        if self.security:
            self.security.log_event(
                "data_clean",
                (
                    f"Cleaned dataset {initial_shape} -> {out.shape}; "
                    f"duplicates removed={duplicates_removed}, "
                    f"missing {initial_missing}->{final_missing}, "
                    f"outliers capped={sum(outliers_capped.values())}"
                ),
            )

        return out


# ---------------------------------------------------------------------------
# Exploratory Data Analyzer & Quality Scorer
# ---------------------------------------------------------------------------

class DataAnalyzer:
    """Computes dataset health scores, column profiles, correlations, and insights."""

    def __init__(self, security: SecurityManager | None = None) -> None:
        self.security = security

    @staticmethod
    def infer_role(series: pd.Series) -> str:
        if pd.api.types.is_bool_dtype(series):
            return "boolean"
        if pd.api.types.is_datetime64_any_dtype(series):
            return "datetime"
        if pd.api.types.is_numeric_dtype(series):
            return "numeric"
        n_unique = series.nunique(dropna=True)
        n_non_null = max(int(series.notna().sum()), 1)
        if n_unique / n_non_null > 0.9 and n_unique > 30:
            return "id / high-card text"
        return "categorical"

    def profile_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build a structured per-column quality and statistical profile."""
        rows: list[dict[str, Any]] = []
        total_rows = max(len(df), 1)

        for col in df.columns:
            s = df[col]
            missing = int(s.isna().sum())
            non_null_pct = round(100.0 * (total_rows - missing) / total_rows, 1)
            unique = int(s.nunique(dropna=True))
            role = self.infer_role(s)

            if role == "numeric":
                mean_val = s.mean()
                median_val = s.median()
                skew_val = s.skew() if unique > 2 else 0.0
                summary_str = (
                    f"μ={mean_val:,.2f} | med={median_val:,.2f}"
                    if pd.notna(mean_val)
                    else "-"
                )
                skew_out = round(float(skew_val), 2) if pd.notna(skew_val) else 0.0
            elif role == "datetime":
                non_na = s.dropna()
                summary_str = (
                    f"{non_na.min().strftime('%Y-%m-%d')} → {non_na.max().strftime('%Y-%m-%d')}"
                    if not non_na.empty
                    else "-"
                )
                skew_out = None
            else:
                modes = s.dropna().astype(str).mode()
                top_val = modes.iloc[0][:28] if not modes.empty else "-"
                summary_str = f"top: {top_val}"
                skew_out = None

            rows.append(
                {
                    "Column": str(col),
                    "Role": role,
                    "Dtype": str(s.dtype),
                    "Completeness %": non_null_pct,
                    "Missing": missing,
                    "Unique": unique,
                    "Summary": summary_str,
                    "Skew": skew_out,
                }
            )

        return pd.DataFrame(rows)

    def compute_health_score(self, df: pd.DataFrame) -> dict[str, Any]:
        """Compute a 0–100 Data Health Score across 4 dimensions."""
        if df.empty:
            return {"score": 0, "grade": "F", "completeness": 0, "uniqueness": 0, "schema": 0, "stability": 0}

        total_cells = max(df.shape[0] * df.shape[1], 1)
        completeness_ratio = 1.0 - (df.isna().sum().sum() / total_cells)
        completeness_pts = round(40.0 * completeness_ratio, 1)

        dup_ratio = df.duplicated().sum() / max(len(df), 1)
        uniqueness_pts = round(20.0 * max(0.0, 1.0 - dup_ratio * 2.0), 1)

        constant_cols = sum(1 for c in df.columns if df[c].nunique(dropna=True) <= 1)
        col_health_ratio = 1.0 - (constant_cols / max(len(df.columns), 1))
        schema_pts = round(20.0 * col_health_ratio, 1)

        num_df = df.select_dtypes(include=[np.number])
        if num_df.empty:
            stability_pts = 20.0
        else:
            high_skew = 0
            checked = 0
            for c in num_df.columns:
                if pd.api.types.is_bool_dtype(num_df[c]) or num_df[c].nunique() <= 5:
                    continue
                checked += 1
                sk = abs(float(num_df[c].skew())) if pd.notna(num_df[c].skew()) else 0.0
                if sk > 2.0:
                    high_skew += 1
            stability_ratio = 1.0 - (high_skew / max(checked, 1)) * 0.6
            stability_pts = round(20.0 * max(0.0, stability_ratio), 1)

        total = round(min(100.0, completeness_pts + uniqueness_pts + schema_pts + stability_pts), 1)
        if total >= 90:
            grade = "A"
        elif total >= 80:
            grade = "B"
        elif total >= 70:
            grade = "C"
        elif total >= 60:
            grade = "D"
        else:
            grade = "F"

        return {
            "score": total,
            "grade": grade,
            "completeness": completeness_pts,
            "uniqueness": uniqueness_pts,
            "schema": schema_pts,
            "stability": stability_pts,
        }

    def analyze(self, df: pd.DataFrame, target: str | None = None) -> dict[str, Any]:
        """Generate full exploratory report, correlations, quality flags, and insights."""
        profile_df = self.profile_columns(df)
        health = self.compute_health_score(df)

        total_missing = int(df.isna().sum().sum())
        missing_pct = round(100.0 * total_missing / max(df.shape[0] * df.shape[1], 1), 2)
        duplicates = int(df.duplicated().sum())

        numeric_df = df.select_dtypes(include=[np.number]).copy()
        for bcol in list(numeric_df.columns):
            if pd.api.types.is_bool_dtype(numeric_df[bcol]):
                numeric_df[bcol] = numeric_df[bcol].astype(int)

        corr_matrix: pd.DataFrame | None = None
        strong_pairs: list[dict[str, Any]] = []
        if numeric_df.shape[1] >= 2:
            corr_matrix = numeric_df.corr(numeric_only=True)
            cols = list(corr_matrix.columns)
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    r = corr_matrix.iloc[i, j]
                    if pd.notna(r) and abs(float(r)) >= 0.7:
                        strong_pairs.append(
                            {
                                "feature_a": str(cols[i]),
                                "feature_b": str(cols[j]),
                                "correlation": round(float(r), 3),
                            }
                        )
            strong_pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)

        # Quality flags
        quality_flags: list[str] = []
        if duplicates > 0:
            quality_flags.append(f"{duplicates:,} duplicate row(s) detected.")
        if missing_pct > 5:
            quality_flags.append(f"Overall missingness is {missing_pct}% ({total_missing:,} cells).")

        for _, row in profile_df.iterrows():
            col_name = row["Column"]
            if row["Unique"] <= 1:
                quality_flags.append(f"`{col_name}` is constant (<=1 unique value).")
            elif row["Skew"] is not None and abs(row["Skew"]) > 2.0:
                quality_flags.append(
                    f"`{col_name}` is heavily skewed (skew={row['Skew']})."
                )
            elif row["Role"] == "id / high-card text":
                quality_flags.append(
                    f"`{col_name}` looks like a unique ID or free-text column ({row['Unique']:,} unique values)."
                )

            if row["Role"] == "numeric" and col_name in df.columns:
                col_num = pd.to_numeric(df[col_name], errors="coerce").dropna()
                if len(col_num) >= 20:
                    zero_rate = float((col_num == 0).mean())
                    if zero_rate >= 0.6 and col_num.nunique() > 2:
                        quality_flags.append(
                            f"`{col_name}` is zero-inflated ({zero_rate * 100:.0f}% zeros)."
                        )
                    if (col_num < 0).any() and any(
                        kw in col_name.lower() for kw in ("price", "amount", "total", "revenue", "spend", "age", "count")
                    ):
                        quality_flags.append(
                            f"`{col_name}` contains negative values despite its metric name."
                        )

        # Insights generation
        insights: list[str] = [
            (
                f"Dataset contains **{len(df):,} rows × {len(df.columns)} columns** "
                f"with a Data Health Score of **{health['score']}/100 (Grade {health['grade']})**."
            ),
            (
                f"Missing data: **{total_missing:,} cells ({missing_pct}%)** | "
                f"Duplicate rows: **{duplicates:,}**."
            ),
        ]

        dt_cols = [r["Column"] for _, r in profile_df.iterrows() if r["Role"] == "datetime"]
        if dt_cols:
            first_dt = df[dt_cols[0]].dropna()
            if not first_dt.empty:
                insights.append(
                    f"Time coverage (`{dt_cols[0]}`): **{first_dt.min().strftime('%Y-%m-%d')}** to "
                    f"**{first_dt.max().strftime('%Y-%m-%d')}**."
                )

        if strong_pairs:
            top_pair = strong_pairs[0]
            insights.append(
                f"Strongest numeric relationship: **`{top_pair['feature_a']}`** vs "
                f"**`{top_pair['feature_b']}`** ($r = {top_pair['correlation']:+.2f}$)."
            )

        target_drivers: list[dict[str, Any]] = []
        target_category_breakdown: dict[str, pd.DataFrame] = {}

        if target and target in df.columns:
            if pd.api.types.is_numeric_dtype(df[target]) and corr_matrix is not None and target in corr_matrix.columns:
                target_corrs = corr_matrix[target].drop(labels=[target]).dropna()
                sorted_corrs = target_corrs.reindex(
                    target_corrs.abs().sort_values(ascending=False).index
                )
                for feat, val in sorted_corrs.head(10).items():
                    target_drivers.append({"feature": str(feat), "correlation": round(float(val), 3)})
                if target_drivers:
                    top_d = target_drivers[0]
                    insights.append(
                        f"Top numeric driver for **`{target}`**: **`{top_d['feature']}`** "
                        f"($r = {top_d['correlation']:+.2f}$)."
                    )

                # Categorical breakdown against numeric target
                cat_cols = [
                    c for c in df.select_dtypes(include=["object", "string", "category", "bool"]).columns
                    if 2 <= df[c].nunique(dropna=True) <= 12
                ]
                for c in cat_cols[:4]:
                    grp = (
                        df.groupby(c, dropna=False)[target]
                        .agg(["count", "mean", "median"])
                        .reset_index()
                        .sort_values("mean", ascending=False)
                    )
                    target_category_breakdown[str(c)] = grp

        if self.security:
            self.security.log_event(
                "data_analysis",
                f"Profiled {len(df)} rows, health_score={health['score']}, target={target}",
            )

        return {
            "target": target,
            "health": health,
            "summary": {
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
                "missing_cells": total_missing,
                "missing_pct": missing_pct,
                "duplicates": duplicates,
                "numeric_columns": int(numeric_df.shape[1]),
                "categorical_columns": int(len(df.columns) - numeric_df.shape[1]),
            },
            "profile": profile_df.to_dict(orient="records"),
            "correlations": corr_matrix,
            "strong_correlations": strong_pairs,
            "target_drivers": target_drivers,
            "target_category_breakdown": target_category_breakdown,
            "quality_flags": quality_flags,
            "insights": insights,
        }


# ---------------------------------------------------------------------------
# AutoML Modeler
# ---------------------------------------------------------------------------

class AutoModeler:
    """Leak-free scikit-learn AutoML pipeline builder and evaluator."""

    def __init__(self, security: SecurityManager | None = None) -> None:
        self.security = security
        self.best_pipeline: Pipeline | None = None
        self.last_result: dict[str, Any] | None = None

    @staticmethod
    def _infer_task(y: pd.Series) -> str:
        if (
            pd.api.types.is_bool_dtype(y)
            or pd.api.types.is_object_dtype(y)
            or pd.api.types.is_string_dtype(y)
            or isinstance(y.dtype, pd.CategoricalDtype)
        ):
            return "classification"
        n_unique = int(y.nunique(dropna=True))
        if pd.api.types.is_integer_dtype(y) and n_unique <= 15:
            return "classification"
        if n_unique <= 10 and np.all(np.isclose(y.dropna() % 1, 0)):
            return "classification"
        return "regression"

    @staticmethod
    def _prepare_features(df: pd.DataFrame, target: str, exclude_cols: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
        excluded = set(exclude_cols or [])
        excluded.add(target)
        dropped_auto: list[str] = []

        X = df.drop(columns=[c for c in excluded if c in df.columns]).copy()

        # Expand datetime columns into numeric calendar signals
        for col in list(X.columns):
            if pd.api.types.is_datetime64_any_dtype(X[col]):
                X[f"{col}_year"] = X[col].dt.year
                X[f"{col}_month"] = X[col].dt.month
                X[f"{col}_dayofweek"] = X[col].dt.dayofweek
                X = X.drop(columns=[col])
                dropped_auto.append(f"{col} (expanded to year/month/dayofweek)")

        # Drop constant or high-cardinality ID columns
        n_rows = max(len(X), 1)
        for col in list(X.columns):
            n_uniq = X[col].nunique(dropna=True)
            if n_uniq <= 1:
                X = X.drop(columns=[col])
                dropped_auto.append(f"{col} (constant)")
            elif (
                (pd.api.types.is_object_dtype(X[col]) or pd.api.types.is_string_dtype(X[col]))
                and n_uniq / n_rows >= 0.92
                and n_uniq > 25
            ):
                X = X.drop(columns=[col])
                dropped_auto.append(f"{col} (high-cardinality ID/text)")

        return X, dropped_auto

    @staticmethod
    def _extract_feature_importance(pipeline: Pipeline, top_n: int = 15) -> list[dict[str, Any]]:
        prep: ColumnTransformer = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["model"]

        try:
            feature_names = prep.get_feature_names_out()
        except Exception:
            feature_names = np.array([f"feature_{i}" for i in range(100)])

        importances: np.ndarray | None = None
        if hasattr(model, "feature_importances_"):
            importances = np.asarray(model.feature_importances_, dtype=float)
        elif hasattr(model, "coef_"):
            coef = np.asarray(model.coef_, dtype=float)
            importances = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)

        if importances is None or len(importances) != len(feature_names):
            return []

        clean_names = [
            str(name).replace("num__", "").replace("cat__", "")
            for name in feature_names
        ]
        pairs = sorted(
            zip(clean_names, importances),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        total = sum(float(v) for _, v in pairs) or 1.0
        return [
            {"feature": name, "importance": round(float(val) / total, 4)}
            for name, val in pairs[:top_n]
        ]

    @staticmethod
    def _normalize_frame_dtypes(
        df_x: pd.DataFrame, numeric_features: list[str], categorical_features: list[str]
    ) -> pd.DataFrame:
        out = df_x.copy()
        for col in numeric_features:
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
        for col in categorical_features:
            if col in out.columns:
                out[col] = out[col].astype(object).where(out[col].notna(), np.nan)
        return out

    def build(
        self,
        df: pd.DataFrame,
        target: str,
        test_size: float = 0.2,
        exclude_cols: list[str] | None = None,
        cv_folds: int = 5,
        random_state: int = 42,
    ) -> dict[str, Any]:
        """Train and benchmark multiple models, returning leaderboard and diagnostics."""
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found.")

        work_df = df.dropna(subset=[target]).copy()
        if len(work_df) < 20:
            raise ValueError("Need at least 20 non-null target rows to train models.")

        y_raw = work_df[target]
        if y_raw.nunique(dropna=True) < 2:
            raise ValueError(f"Target '{target}' needs at least 2 distinct values.")

        task = self._infer_task(y_raw)
        excluded_set = set(exclude_cols or []) | {target}
        datetime_source_columns = [
            str(c)
            for c in work_df.columns
            if c not in excluded_set and pd.api.types.is_datetime64_any_dtype(work_df[c])
        ]
        X, dropped_auto = self._prepare_features(work_df, target, exclude_cols)
        if X.shape[1] == 0:
            raise ValueError("No usable feature columns remained after excluding target/IDs.")

        label_encoder: LabelEncoder | None = None
        class_names: list[str] = []
        if task == "classification":
            label_encoder = LabelEncoder()
            y = label_encoder.fit_transform(y_raw.astype(str))
            class_names = [str(c) for c in label_encoder.classes_]
            class_counts = np.bincount(y)
            stratify_arg = y if np.min(class_counts) >= 2 else None
        else:
            y = pd.to_numeric(y_raw, errors="coerce").to_numpy()
            valid_mask = ~np.isnan(y)
            X = X.loc[valid_mask]
            y = y[valid_mask]
            if len(X) < 20:
                raise ValueError("Need at least 20 valid numeric target rows to train models.")
            stratify_arg = None

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify_arg
        )

        numeric_features = [
            c for c in X.columns
            if pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])
        ]
        categorical_features = [c for c in X.columns if c not in numeric_features]

        X_train = self._normalize_frame_dtypes(X_train, numeric_features, categorical_features)
        X_test = self._normalize_frame_dtypes(X_test, numeric_features, categorical_features)

        transformers = []
        if numeric_features:
            transformers.append(
                (
                    "num",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    numeric_features,
                )
            )
        if categorical_features:
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                            (
                                "encoder",
                                OneHotEncoder(
                                    handle_unknown="ignore",
                                    max_categories=20,
                                    sparse_output=False,
                                ),
                            ),
                        ]
                    ),
                    categorical_features,
                )
            )

        preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

        if task == "classification":
            candidates: dict[str, Any] = {
                "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
                "Random Forest": RandomForestClassifier(
                    n_estimators=120, random_state=random_state, n_jobs=-1
                ),
                "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
            }
            if _HAS_XGBOOST:
                candidates["XGBoost"] = XGBClassifier(
                    n_estimators=120,
                    max_depth=4,
                    learning_rate=0.08,
                    eval_metric="logloss",
                    random_state=random_state,
                    n_jobs=-1,
                )
        else:
            candidates = {
                "Ridge Regression": Ridge(random_state=random_state),
                "Random Forest": RandomForestRegressor(
                    n_estimators=120, random_state=random_state, n_jobs=-1
                ),
                "Gradient Boosting": GradientBoostingRegressor(random_state=random_state),
            }
            if _HAS_XGBOOST:
                candidates["XGBoost"] = XGBRegressor(
                    n_estimators=120,
                    max_depth=4,
                    learning_rate=0.08,
                    random_state=random_state,
                    n_jobs=-1,
                )

        # Configure optional K-fold cross-validation on training split
        cv_splitter = None
        if cv_folds >= 2 and len(X_train) >= 20:
            if task == "classification":
                min_cls = int(np.min(np.bincount(y_train)))
                n_splits = min(cv_folds, min_cls, max(2, len(X_train) // 10))
                if n_splits >= 2:
                    cv_splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            else:
                n_splits = min(cv_folds, max(2, len(X_train) // 10))
                if n_splits >= 2:
                    cv_splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

        leaderboard: list[dict[str, Any]] = []
        best_score = -float("inf")
        best_name = ""
        best_pipe: Pipeline | None = None
        best_preds: np.ndarray | None = None

        for name, estimator in candidates.items():
            pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])

            cv_mean: float | None = None
            cv_std: float | None = None
            if cv_splitter is not None:
                try:
                    scoring = "f1_weighted" if task == "classification" else "r2"
                    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv_splitter, scoring=scoring)
                    cv_mean = round(float(np.mean(cv_scores)), 4)
                    cv_std = round(float(np.std(cv_scores)), 4)
                except Exception:
                    cv_mean = None
                    cv_std = None

            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)

            if task == "classification":
                acc = float(accuracy_score(y_test, preds))
                f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))
                roc_auc = None
                if len(class_names) == 2 and hasattr(pipe, "predict_proba"):
                    try:
                        probs = pipe.predict_proba(X_test)[:, 1]
                        roc_auc = round(float(roc_auc_score(y_test, probs)), 4)
                    except Exception:
                        roc_auc = None
                primary = f1
                leaderboard.append(
                    {
                        "Model": name,
                        "F1 (Weighted)": round(f1, 4),
                        "Accuracy": round(acc, 4),
                        "ROC AUC": roc_auc,
                        "CV Mean": cv_mean,
                        "CV Std": cv_std,
                    }
                )
            else:
                r2 = float(r2_score(y_test, preds))
                rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
                mae = float(mean_absolute_error(y_test, preds))
                primary = r2
                leaderboard.append(
                    {
                        "Model": name,
                        "R2": round(r2, 4),
                        "RMSE": round(rmse, 4),
                        "MAE": round(mae, 4),
                        "CV Mean": cv_mean,
                        "CV Std": cv_std,
                    }
                )

            if primary > best_score:
                best_score = primary
                best_name = name
                best_pipe = pipe
                best_preds = preds

        sort_col = "F1 (Weighted)" if task == "classification" else "R2"
        leaderboard.sort(key=lambda r: r[sort_col], reverse=True)

        assert best_pipe is not None and best_preds is not None
        self.best_pipeline = best_pipe

        eval_payload: dict[str, Any] = {}
        if task == "classification":
            all_labels = list(range(len(class_names)))
            cm = confusion_matrix(y_test, best_preds, labels=all_labels)
            eval_payload["confusion_matrix"] = cm.tolist()
            eval_payload["class_names"] = class_names
            cls_rep = classification_report(
                y_test,
                best_preds,
                labels=all_labels,
                target_names=class_names,
                output_dict=True,
                zero_division=0,
            )
            eval_payload["per_class"] = [
                {
                    "Class": cname,
                    "Precision": round(float(cls_rep[cname]["precision"]), 4),
                    "Recall": round(float(cls_rep[cname]["recall"]), 4),
                    "F1": round(float(cls_rep[cname]["f1-score"]), 4),
                    "Support": int(cls_rep[cname]["support"]),
                }
                for cname in class_names
                if cname in cls_rep
            ]
            if len(class_names) == 2 and hasattr(best_pipe, "predict_proba") and len(np.unique(y_test)) == 2:
                try:
                    probs = best_pipe.predict_proba(X_test)[:, 1]
                    fpr, tpr, _ = roc_curve(y_test, probs)
                    eval_payload["roc_curve"] = {
                        "fpr": [round(float(v), 4) for v in fpr],
                        "tpr": [round(float(v), 4) for v in tpr],
                        "auc": round(float(roc_auc_score(y_test, probs)), 4),
                    }
                except Exception:
                    pass
        else:
            eval_payload["actual"] = [round(float(v), 4) for v in y_test[:250]]
            eval_payload["predicted"] = [round(float(v), 4) for v in best_preds[:250]]
            eval_payload["residuals"] = [
                round(float(a - p), 4) for a, p in zip(y_test[:250], best_preds[:250])
            ]

        feature_defaults: dict[str, Any] = {}
        feature_meta: list[dict[str, Any]] = []
        for col in X.columns:
            if col in numeric_features:
                med = float(X[col].median()) if pd.notna(X[col].median()) else 0.0
                feature_defaults[str(col)] = round(med, 3)
                feature_meta.append(
                    {
                        "name": str(col),
                        "kind": "numeric",
                        "min": float(X[col].min()),
                        "max": float(X[col].max()),
                        "default": med,
                    }
                )
            else:
                opts = X[col].dropna().astype(str).value_counts().head(25).index.tolist()
                default_opt = opts[0] if opts else ""
                feature_defaults[str(col)] = default_opt
                feature_meta.append(
                    {
                        "name": str(col),
                        "kind": "categorical",
                        "options": opts or [""],
                        "default": default_opt,
                    }
                )

        result = {
            "task": task,
            "target": target,
            "best_model_name": best_name,
            "primary_metric_name": sort_col,
            "primary_metric_value": round(best_score, 4),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "feature_count": int(X.shape[1]),
            "feature_columns": [str(c) for c in X.columns],
            "numeric_features": [str(c) for c in numeric_features],
            "categorical_features": [str(c) for c in categorical_features],
            "datetime_source_columns": datetime_source_columns,
            "dropped_auto": dropped_auto,
            "leaderboard": leaderboard,
            "feature_importance": self._extract_feature_importance(best_pipe),
            "evaluation": eval_payload,
            "label_classes": class_names,
            "feature_meta": feature_meta,
        }
        self.last_result = result

        if self.security:
            self.security.log_event(
                "model_train",
                f"Trained {task} models on '{target}'; best={best_name} ({sort_col}={best_score:.4f})",
            )

        return result

    def predict_single(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Score a single user-supplied feature dictionary with the trained pipeline."""
        if self.best_pipeline is None or self.last_result is None:
            raise ValueError("No trained model available.")

        row_df = pd.DataFrame([inputs])[self.last_result["feature_columns"]]
        row_df = self._normalize_frame_dtypes(
            row_df,
            self.last_result.get("numeric_features", []),
            self.last_result.get("categorical_features", []),
        )
        pred_raw = self.best_pipeline.predict(row_df)[0]

        if self.last_result["task"] == "classification":
            classes = self.last_result["label_classes"]
            label = classes[int(pred_raw)] if int(pred_raw) < len(classes) else str(pred_raw)
            confidence = None
            probabilities: dict[str, float] = {}
            if hasattr(self.best_pipeline, "predict_proba"):
                probs = self.best_pipeline.predict_proba(row_df)[0]
                confidence = round(float(np.max(probs)), 4)
                probabilities = {
                    classes[i] if i < len(classes) else str(i): round(float(p), 4)
                    for i, p in enumerate(probs)
                }
            return {"prediction": label, "confidence": confidence, "probabilities": probabilities}

        return {"prediction": round(float(pred_raw), 4), "confidence": None, "probabilities": {}}

    def predict_batch(self, df_new: pd.DataFrame) -> pd.DataFrame:
        """Score an entire DataFrame using the trained pipeline."""
        if self.best_pipeline is None or self.last_result is None:
            raise ValueError("No trained model available.")

        work = df_new.copy()
        for dt_col in self.last_result.get("datetime_source_columns", []):
            if dt_col in work.columns:
                parsed = pd.to_datetime(work[dt_col], errors="coerce")
                work[f"{dt_col}_year"] = parsed.dt.year
                work[f"{dt_col}_month"] = parsed.dt.month
                work[f"{dt_col}_dayofweek"] = parsed.dt.dayofweek

        required = self.last_result["feature_columns"]
        missing = [c for c in required if c not in work.columns]
        if missing:
            raise ValueError(f"Missing required feature columns for scoring: {', '.join(missing)}")

        features_df = self._normalize_frame_dtypes(
            work[required],
            self.last_result.get("numeric_features", []),
            self.last_result.get("categorical_features", []),
        )
        preds = self.best_pipeline.predict(features_df)

        out = df_new.copy()
        target_name = self.last_result["target"]
        if self.last_result["task"] == "classification":
            classes = self.last_result["label_classes"]
            out[f"predicted_{target_name}"] = [
                classes[int(p)] if int(p) < len(classes) else str(p) for p in preds
            ]
            if hasattr(self.best_pipeline, "predict_proba"):
                probs = self.best_pipeline.predict_proba(features_df)
                out["prediction_confidence"] = np.round(np.max(probs, axis=1), 4)
        else:
            out[f"predicted_{target_name}"] = np.round(preds.astype(float), 4)

        if self.security:
            self.security.log_event(
                "batch_predict",
                f"Scored {len(out)} rows for target '{target_name}'",
            )
        return out


ModelBuilder = AutoModeler


# ---------------------------------------------------------------------------
# 4. DATA TRANSFER — Secure In-Memory & File I/O
# ---------------------------------------------------------------------------

class DataTransfer:
    """Handles CSV, Excel, JSON, and encrypted (.enc) dataset loading and export."""

    def __init__(self, security: SecurityManager | None = None) -> None:
        self.security = security or SecurityManager()

    def load(
        self,
        source: str | os.PathLike[str] | Any,
        filename: str | None = None,
        passphrase: str | None = None,
        key: bytes | None = None,
    ) -> pd.DataFrame:
        """Load a DataFrame from a file path or file-like object (supports .enc)."""
        if isinstance(source, (str, os.PathLike)):
            path_str = os.fspath(source)
            inferred_name = filename or os.path.basename(path_str)
            with open(path_str, "rb") as fh:
                raw_bytes = fh.read()
        else:
            inferred_name = filename or getattr(source, "name", "uploaded.csv")
            raw_bytes = source.getvalue() if hasattr(source, "getvalue") else source.read()

        lower = inferred_name.lower()
        if lower.endswith(".enc"):
            raw_bytes = self.security.decrypt_bytes(raw_bytes, passphrase=passphrase, key=key)
            inferred_name = inferred_name[:-4]
            lower = inferred_name.lower()

        bio = io.BytesIO(raw_bytes)

        if lower.endswith(".csv"):
            for encoding in ("utf-8", "utf-8-sig", "latin-1"):
                try:
                    bio.seek(0)
                    df = pd.read_csv(bio, encoding=encoding)
                    self.security.log_event("file_load", f"Loaded CSV '{inferred_name}' ({len(df)} rows)")
                    return df
                except UnicodeDecodeError:
                    continue
            bio.seek(0)
            df = pd.read_csv(bio, sep=None, engine="python", encoding="latin-1")
            self.security.log_event("file_load", f"Loaded CSV '{inferred_name}' with fallback parser")
            return df

        if lower.endswith((".xlsx", ".xls")):
            df = pd.read_excel(bio)
            self.security.log_event("file_load", f"Loaded Excel '{inferred_name}' ({len(df)} rows)")
            return df

        if lower.endswith(".json"):
            try:
                bio.seek(0)
                df = pd.read_json(bio)
            except ValueError:
                bio.seek(0)
                df = pd.read_json(bio, lines=True)
            self.security.log_event("file_load", f"Loaded JSON '{inferred_name}' ({len(df)} rows)")
            return df

        raise ValueError(f"Unsupported file type: {inferred_name}")

    def to_bytes(
        self,
        df: pd.DataFrame,
        fmt: str = "csv",
        encrypt: bool = False,
        passphrase: str | None = None,
        key: bytes | None = None,
    ) -> bytes:
        """Serialize a DataFrame to CSV, Excel, or JSON bytes, with optional encryption."""
        fmt_clean = fmt.lower().lstrip(".")
        if fmt_clean == "csv":
            raw = df.to_csv(index=False).encode("utf-8")
        elif fmt_clean in ("xlsx", "xls"):
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                df.to_excel(writer, index=False, sheet_name="FlowSight_Data")
            raw = buf.getvalue()
        elif fmt_clean == "json":
            raw = df.to_json(orient="records", indent=2, date_format="iso").encode("utf-8")
        else:
            raise ValueError(f"Unsupported export format: {fmt}")

        if encrypt:
            enc_bytes, _ = self.security.encrypt_bytes(raw, passphrase=passphrase, key=key)
            return enc_bytes
        return raw

    def export(
        self,
        df: pd.DataFrame,
        destination: str | os.PathLike[str],
        encrypt: bool = False,
        passphrase: str | None = None,
        key: bytes | None = None,
    ) -> str:
        """Export a DataFrame to CSV, Excel, or JSON on disk (appends .enc when encrypted)."""
        dest_str = os.fspath(destination)
        base_name = dest_str[:-4] if dest_str.lower().endswith(".enc") else dest_str
        ext = os.path.splitext(base_name)[1].lower() or ".csv"
        payload = self.to_bytes(
            df,
            fmt=ext,
            encrypt=encrypt,
            passphrase=passphrase,
            key=key,
        )
        out_path = dest_str if (not encrypt or dest_str.lower().endswith(".enc")) else f"{dest_str}.enc"
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_path, "wb") as fh:
            fh.write(payload)
        self.security.log_event(
            "file_export",
            f"Exported {len(df)} rows to '{out_path}' (encrypted={encrypt})",
        )
        return out_path


# ============================================================
# 6. MAIN ORCHESTRATOR — One-Line Pipeline
# ============================================================

class FlowSightEngine:
    """
    FlowSight — All-in-one automated data pipeline.

    Example:
        engine = FlowSightEngine()
        engine.load('data.csv')
        engine.clean()
        engine.analyze(target='price')
        engine.model(target='price')
        engine.export('clean_data.csv', encrypt=True)
    """

    def __init__(self, key: bytes | str | None = None) -> None:
        self.security = SecurityManager(key=key)
        self.cleaner = DataCleaner(security=self.security)
        self.analyzer = DataAnalyzer(security=self.security)
        self.transfer = DataTransfer(security=self.security)
        self.modeler = ModelBuilder(security=self.security)
        self.df: pd.DataFrame | None = None
        self.report: dict[str, Any] | None = None
        self.model_result: dict[str, Any] | None = None
        self.pii_findings: dict[str, dict[str, Any]] | None = None
        self.last_export_path: str | None = None

    def load_file(self, uploaded_file: Any, filename: str) -> pd.DataFrame:
        """Load CSV, Excel, or JSON from an uploaded file object and return the DataFrame."""
        df = self.transfer.load(uploaded_file, filename=filename)
        self.df = df
        self.report = None
        self.model_result = None
        self.pii_findings = self.security.detect_pii(df)
        return df

    def load(
        self,
        source: str | os.PathLike[str] | pd.DataFrame | Any,
        filename: str | None = None,
        passphrase: str | None = None,
        key: bytes | None = None,
    ) -> FlowSightEngine:
        """Load a dataset from a path, file-like object, or DataFrame into the pipeline."""
        if isinstance(source, pd.DataFrame):
            self.df = source.copy()
            self.security.log_event("file_load", f"Loaded in-memory DataFrame ({len(self.df)} rows)")
        else:
            self.df = self.transfer.load(
                source,
                filename=filename,
                passphrase=passphrase,
                key=key,
            )
        self.report = None
        self.model_result = None
        self.pii_findings = self.security.detect_pii(self.df)
        return self

    def clean(
        self,
        anonymize: bool = True,
        mask_strategy: str = "partial",
        columns: list[str] | None = None,
        **cleaner_kwargs: Any,
    ) -> FlowSightEngine:
        """Clean the active dataset and optionally mask detected PII columns."""
        if self.df is None:
            raise ValueError("No dataset loaded. Call load() first.")

        cleaned = self.cleaner.clean(self.df, **cleaner_kwargs)
        detected = self.security.detect_pii(cleaned)
        if anonymize and detected:
            target_cols = [c for c in (columns or list(detected.keys())) if c in detected]
            if target_cols:
                cleaned = self.security.mask_pii(
                    cleaned,
                    pii_report=detected,
                    strategy=mask_strategy,
                    columns=target_cols,
                )
                detected = {k: v for k, v in detected.items() if k not in target_cols}

        self.df = cleaned
        self.pii_findings = detected
        return self

    def analyze(self, target: str | None = None) -> FlowSightEngine:
        """Profile the active dataset and populate self.report."""
        if self.df is None:
            raise ValueError("No dataset loaded. Call load() first.")
        self.report = self.analyzer.analyze(self.df, target=target)
        return self

    def model(
        self,
        target: str,
        test_size: float = 0.2,
        exclude_cols: list[str] | None = None,
        cv_folds: int = 5,
        random_state: int = 42,
    ) -> FlowSightEngine:
        """Train and benchmark AutoML pipelines on the active dataset."""
        if self.df is None:
            raise ValueError("No dataset loaded. Call load() first.")
        self.model_result = self.modeler.build(
            self.df,
            target=target,
            test_size=test_size,
            exclude_cols=exclude_cols,
            cv_folds=cv_folds,
            random_state=random_state,
        )
        return self

    def export(
        self,
        destination: str | os.PathLike[str],
        encrypt: bool = False,
        passphrase: str | None = None,
        key: bytes | None = None,
    ) -> FlowSightEngine:
        """Export the active dataset to disk, optionally encrypted."""
        if self.df is None:
            raise ValueError("No dataset loaded. Call load() first.")
        self.last_export_path = self.transfer.export(
            self.df,
            destination=destination,
            encrypt=encrypt,
            passphrase=passphrase,
            key=key,
        )
        return self

    def full_pipeline(
        self,
        source: str | os.PathLike[str] | pd.DataFrame | Any,
        target: str | None = None,
        export_path: str | os.PathLike[str] | None = None,
        encrypt: bool = False,
        anonymize: bool = True,
        mask_strategy: str = "partial",
        **cleaner_kwargs: Any,
    ) -> dict[str, Any]:
        """Run load -> clean -> analyze -> optional model -> optional export in one call."""
        self.load(source)
        self.clean(anonymize=anonymize, mask_strategy=mask_strategy, **cleaner_kwargs)
        self.analyze(target=target)
        if target:
            self.model(target=target)
        if export_path:
            self.export(export_path, encrypt=encrypt)
        return {
            "df": self.df,
            "report": self.report,
            "cleaning_report": self.cleaner.cleaning_report,
            "pii_findings": self.pii_findings,
            "model_result": self.model_result,
            "export_path": self.last_export_path,
            "audit_log": self.security.audit_log,
        }


AutoDataTool = FlowSightEngine


def generate_sample_dataset(kind: str = "ecommerce_messy") -> pd.DataFrame:
    """Generate built-in realistic datasets for instant demos and testing."""
    rng = np.random.default_rng(42)

    if kind == "retail_revenue":
        n = 450
        store_tier = rng.choice(["Flagship", "Urban", "Suburban"], size=n, p=[0.25, 0.45, 0.30])
        region = rng.choice(["North", "South", "East", "West"], size=n)
        ad_spend = rng.uniform(500, 8000, size=n)
        foot_traffic = rng.integers(120, 1800, size=n)
        discount_pct = rng.choice([0, 5, 10, 15, 20], size=n, p=[0.30, 0.25, 0.25, 0.12, 0.08])
        tier_boost = np.where(store_tier == "Flagship", 4200, np.where(store_tier == "Urban", 2100, 900))
        revenue = (
            1800
            + tier_boost
            + 2.4 * ad_spend
            + 5.2 * foot_traffic
            - 95.0 * discount_pct
            + rng.normal(0, 850, size=n)
        ).clip(1200, None)
        dates = pd.date_range("2025-01-01", periods=n, freq="D")
        return pd.DataFrame(
            {
                "store_id": [f"STR-{100 + (i % 45)}" for i in range(n)],
                "report_date": dates,
                "store_tier": store_tier,
                "region": region,
                "ad_spend_usd": np.round(ad_spend, 2),
                "foot_traffic": foot_traffic,
                "discount_pct": discount_pct,
                "daily_revenue_usd": np.round(revenue, 2),
            }
        )

    if kind == "saas_churn":
        n = 500
        plans = rng.choice(["Starter", "Growth", "Enterprise"], size=n, p=[0.45, 0.35, 0.20])
        tenure = rng.integers(1, 48, size=n)
        monthly_spend = np.where(
            plans == "Starter",
            rng.normal(29, 6, size=n),
            np.where(plans == "Growth", rng.normal(99, 18, size=n), rng.normal(349, 55, size=n)),
        ).clip(15, 600)
        tickets = rng.poisson(lam=2.2, size=n)
        usage_score = rng.normal(68, 18, size=n).clip(5, 100)
        churn_logit = -1.1 - 0.04 * tenure + 0.35 * tickets - 0.03 * usage_score
        churn_prob = 1 / (1 + np.exp(-churn_logit))
        churned = (rng.random(n) < churn_prob).astype(int)

        return pd.DataFrame(
            {
                "account_id": [f"ACC-{1000 + i}" for i in range(n)],
                "plan_tier": plans,
                "tenure_months": tenure,
                "monthly_spend_usd": np.round(monthly_spend, 2),
                "support_tickets_90d": tickets,
                "weekly_active_score": np.round(usage_score, 1),
                "auto_renew": rng.choice([True, False], size=n, p=[0.78, 0.22]),
                "churned": churned,
            }
        )

    # Default: messy e-commerce dataset with PII, formatting quirks, nulls, outliers & duplicates
    n = 400
    channels = rng.choice(["Organic ", "Paid Search", " social", "Email", "Direct"], size=n)
    devices = rng.choice(["desktop", "mobile", "tablet"], size=n, p=[0.52, 0.40, 0.08])
    regions = rng.choice(["North America", "Europe", "APAC", "LATAM"], size=n, p=[0.45, 0.28, 0.20, 0.07])
    sessions = rng.integers(1, 25, size=n)
    cart_adds = rng.integers(0, 8, size=n)
    base_spend = 18 + sessions * 4.5 + cart_adds * 14.0 + rng.normal(0, 12, size=n)
    base_spend = np.clip(base_spend, 8, 350)

    # Inject realistic outliers
    outlier_idx = rng.choice(n, size=8, replace=False)
    base_spend[outlier_idx] *= 5.5

    dates = pd.date_range("2025-01-01", periods=n, freq="6h")
    df = pd.DataFrame(
        {
            "order_id": [f"ORD-{5000 + i}" for i in range(n)],
            "customer_email": [f"shopper{i}@example.com" for i in range(n)],
            "phone_number": [f"555-{100 + (i % 899):03d}-{1000 + (i * 7 % 8999):04d}" for i in range(n)],
            "order_date": [d.strftime("%Y-%m-%d") for d in dates],
            "channel": channels,
            "device": devices,
            "region": regions,
            "sessions_count": sessions,
            "cart_adds": cart_adds,
            "order_total": [f"${val:,.2f}" for val in base_spend],
            "converted": (cart_adds > 0).astype(int),
        }
    )

    # Inject missing tokens & duplicates
    df.loc[rng.choice(n, 24, replace=False), "region"] = np.nan
    df.loc[rng.choice(n, 15, replace=False), "channel"] = "N/A"
    df.loc[rng.choice(n, 12, replace=False), "order_total"] = "-"
    df = pd.concat([df, df.iloc[:10]], ignore_index=True)
    return df
