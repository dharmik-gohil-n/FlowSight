"""
FlowSight Core Engine
---------------------
All-in-one automated data preparation, PII governance, quality scoring,
schema validation, drift detection, privacy enhancement, HTML reporting,
and leak-free AutoML with strict in-memory processing.
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import html as html_lib
import io
import os
import re
import secrets
import sqlite3
from typing import Any
import zipfile

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

try:
    from sqlalchemy import create_engine, text as sql_text
    _HAS_SQLALCHEMY = True
except Exception:
    _HAS_SQLALCHEMY = False


# ============================================================
# 1. SECURITY MANAGER
# ============================================================

class SecurityManager:
    """Handles key resolution, Fernet encryption, PII detection/masking, and audit logs."""

    PII_PATTERNS: dict[str, re.Pattern[str]] = {
        "email": re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$"),
        "phone": re.compile(r"^(?:\+?\d{1,3}[\s.\-]?)?(?:\(?\d{3}\)?[\s.\-]?)\d{3}[\s.\-]?\d{4}$"),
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

    def __init__(
        self,
        key: bytes | str | None = None,
        log_file: str | None = None,
        secret_name: str = "FLOWSIGHT_ENCRYPTION_KEY",
    ) -> None:
        """Initialize SecurityManager with env/secrets key resolution and audit log."""
        self.audit_log: list[dict[str, Any]] = []
        self.log_file = log_file
        self._salt = secrets.token_hex(8)
        self._default_passphrase: str | None = None
        self.key = self._configure_key(key, secret_name)
        self.log_event("session_init", "Initialized SecurityManager in-memory")

    def _configure_key(self, key: bytes | str | None, secret_name: str) -> bytes:
        """Resolve an encryption key from parameter, env var, or st.secrets, else generate one."""
        candidate = key or os.environ.get(secret_name) or self._read_streamlit_secret(secret_name)
        if not candidate:
            return Fernet.generate_key()
        raw = candidate.encode("utf-8") if isinstance(candidate, str) else candidate
        try:
            Fernet(raw)
            return raw
        except Exception:
            self._default_passphrase = candidate.decode("utf-8") if isinstance(candidate, bytes) else str(candidate)
            return Fernet.generate_key()

    @staticmethod
    def _read_streamlit_secret(secret_name: str) -> str | None:
        """Safely query Streamlit secrets when running inside an active Streamlit app."""
        try:
            import streamlit as st

            if secret_name in st.secrets:
                val = str(st.secrets[secret_name]).strip()
                if val and "REPLACE_WITH" not in val:
                    return val
        except Exception:
            return None
        return None

    def log_event(self, action: str, details: str) -> None:
        """Append a timestamped audit entry in memory and optionally to log_file."""
        entry = {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "action": action,
            "details": details,
        }
        self.audit_log.append(entry)
        if self.log_file:
            with open(self.log_file, "a", encoding="utf-8") as fh:
                fh.write(f"[{entry['timestamp']}] {action}: {details}\n")

    def _hint_type_for_column(self, col_name: str) -> str | None:
        """Match column name against known PII naming hints."""
        lower = col_name.lower().strip()
        for pii_type, hints in self.PII_COLUMN_HINTS.items():
            if any(hint in lower for hint in hints):
                return pii_type
        return None

    def _inspect_column_pii(
        self, df: pd.DataFrame, col: Any, sample_size: int
    ) -> dict[str, Any] | None:
        """Evaluate a single column for regex or heuristic PII matches."""
        series = df[col].dropna()
        if series.empty:
            return None
        hint_type = self._hint_type_for_column(str(col))
        if not (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])):
            if hint_type is None:
                return None

        sample = series.astype(str).str.strip().head(sample_size)
        checked = len(sample)
        best_type, best_matches = self._best_regex_match(sample)
        match_rate = best_matches / max(checked, 1)
        if best_type and (match_rate >= 0.15 or (hint_type == best_type and best_matches >= 1)):
            return {
                "type": best_type,
                "matches": best_matches,
                "sample_checked": checked,
                "confidence": "high" if match_rate >= 0.5 else "medium",
                "reason": "Pattern match" + (" + column name" if hint_type else ""),
            }
        if hint_type in self.PII_COLUMN_HINTS:
            return {
                "type": hint_type,
                "matches": checked,
                "sample_checked": checked,
                "confidence": "medium",
                "reason": "Column name heuristic",
            }
        return None

    def _best_regex_match(self, sample: pd.Series) -> tuple[str | None, int]:
        """Return the PII pattern name with highest match count in sample."""
        best_type: str | None = None
        best_matches = 0
        for pii_type, pattern in self.PII_PATTERNS.items():
            matches = int(sample.apply(lambda v: bool(pattern.match(v))).sum())
            if matches > best_matches:
                best_matches = matches
                best_type = pii_type
        return best_type, best_matches

    def detect_pii(self, df: pd.DataFrame, sample_size: int = 500) -> dict[str, dict[str, Any]]:
        """Detect columns likely containing Personally Identifiable Information."""
        findings: dict[str, dict[str, Any]] = {}
        for col in df.columns:
            res = self._inspect_column_pii(df, col, sample_size)
            if res is not None:
                findings[str(col)] = res
        self.log_event("pii_scan", f"Scanned {len(df.columns)} columns; detected {len(findings)} PII column(s)")
        return findings

    def _mask_value(self, value: Any, pii_type: str, strategy: str) -> Any:
        """Mask a single value using partial, SHA-256 hash, or redaction strategy."""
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
        return self._partial_mask(text, pii_type)

    @staticmethod
    def _partial_mask(text: str, pii_type: str) -> str:
        """Return a format-aware partial mask preserving minimal context."""
        if pii_type == "email" and "@" in text:
            local, domain = text.split("@", 1)
            return f"{local[:1] or '*'}***@{domain}"
        if pii_type in ("phone", "ssn", "credit_card"):
            digits = re.sub(r"\D", "", text)
            return f"***-{digits[-4:] if len(digits) >= 4 else '****'}"
        if pii_type == "ip_address" and "." in text:
            return f"{text.split('.', 1)[0]}.*.*.*"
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
        self.log_event("pii_mask", f"Masked {len(masked_cols)} column(s) with '{strategy}': {masked_cols}")
        return out

    def preview_masking(
        self,
        df: pd.DataFrame,
        pii_report: dict[str, dict[str, Any]],
        strategy: str = "partial",
        columns: list[str] | None = None,
        rows: int = 5,
    ) -> pd.DataFrame:
        """Return a side-by-side sample preview of PII values before and after masking."""
        target_cols = [c for c in (columns or list(pii_report.keys())) if c in df.columns]
        if not target_cols:
            return pd.DataFrame()
        sample = df[target_cols].dropna(how="all").head(rows)
        preview_data: dict[str, Any] = {}
        for col in target_cols:
            pii_type = pii_report.get(col, {}).get("type", "pii")
            preview_data[f"{col} (original)"] = sample[col].values
            preview_data[f"{col} (masked)"] = [self._mask_value(v, pii_type, strategy) for v in sample[col].values]
        return pd.DataFrame(preview_data)

    @staticmethod
    def _derive_fernet_key(passphrase: str, salt: bytes) -> bytes:
        """Derive a 32-byte URL-safe Fernet key from a passphrase using PBKDF2-HMAC."""
        kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=200_000)
        return base64.urlsafe_b64encode(kdf.derive(passphrase.encode("utf-8")))

    def encrypt_bytes(
        self,
        data: bytes,
        passphrase: str | None = None,
        key: bytes | None = None,
    ) -> tuple[bytes, bytes | None]:
        """Encrypt raw bytes using Fernet or PBKDF2-derived passphrase key."""
        effective_pass = passphrase if passphrase is not None else (self._default_passphrase if key is None else None)
        if effective_pass:
            salt = os.urandom(16)
            token = Fernet(self._derive_fernet_key(effective_pass, salt)).encrypt(data)
            self.log_event("encrypt_export", "Encrypted export with passphrase (PBKDF2-HMAC)")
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
            effective_pass = passphrase or self._default_passphrase
            if not effective_pass:
                raise ValueError("Passphrase required to decrypt this payload.")
            derived = self._derive_fernet_key(effective_pass, payload[6:22])
            return Fernet(derived).decrypt(payload[22:])
        active_key = key or self.key
        if not active_key:
            raise ValueError("Fernet key required to decrypt this payload.")
        return Fernet(active_key).decrypt(payload)


# ============================================================
# 2. DATA CLEANER
# ============================================================

class DataCleaner:
    """Automated idempotent cleaning: type inference, dedup, imputation, IQR capping."""

    NULL_TOKENS = {"", "na", "n/a", "null", "none", "nan", "-", "--", "unknown", "?"}
    CURRENCY_RE = re.compile(r"^[$€£¥]?\s*-?[\d,]+(?:\.\d+)?\s*%?$")

    def __init__(self, security: SecurityManager | None = None) -> None:
        """Initialize DataCleaner with an optional SecurityManager."""
        self.security = security
        self.cleaning_report: dict[str, Any] = {}

    @staticmethod
    def _dedupe_columns(columns: list[Any]) -> list[str]:
        """Trim whitespace and ensure unique, non-empty column names."""
        seen: dict[str, int] = {}
        cleaned: list[str] = []
        for idx, raw in enumerate(columns):
            base = str(raw).strip() or f"column_{idx + 1}"
            count = seen.get(base, 0) + 1
            seen[base] = count
            cleaned.append(base if count == 1 else f"{base}_{count}")
        return cleaned

    def _standardize_strings(self, df: pd.DataFrame, normalize_case: str = "none") -> tuple[pd.DataFrame, int]:
        """Trim whitespace, normalize null tokens, and optionally normalize category casing."""
        out = df.copy()
        standardized = 0
        for col in out.select_dtypes(include=["object", "string"]).columns:
            series = out[col].astype("string")
            trimmed = series.str.strip().str.replace(r"\s+", " ", regex=True)
            cleaned = trimmed.mask(trimmed.str.lower().isin(self.NULL_TOKENS), pd.NA)
            if normalize_case in ("title", "lower"):
                non_na = cleaned.dropna()
                if not non_na.empty and non_na.nunique() <= 30 and not non_na.head(50).str.contains(r"@|https?://", regex=True).any():
                    cleaned = cleaned.str.title() if normalize_case == "title" else cleaned.str.lower()
            if not cleaned.equals(series):
                standardized += 1
            out[col] = cleaned.astype(object).where(cleaned.notna(), np.nan)
        return out, standardized

    @staticmethod
    def _is_protected_code_or_pii(col_name: str, sample: pd.Series) -> bool:
        """Return True if column looks like leading-zero codes or PII hints."""
        lower = col_name.lower().strip()
        pii_kw = ("zip", "postal", "phone", "mobile", "tel", "ssn", "tax_id", "card", "iban", "account_id", "order_id")
        if any(k in lower for k in pii_kw):
            return True
        if sample.str.match(r"^0\d+$").mean() >= 0.1:
            return True
        return False

    @staticmethod
    def _try_parse_column(
        series: pd.Series, currency_re: re.Pattern[str], col_name: str = ""
    ) -> tuple[pd.Series, str | None]:
        """Attempt boolean, numeric/currency/percent, or datetime conversion for one string series."""
        non_null = series.dropna().astype(str).str.strip()
        if non_null.empty:
            return series, None
        sample = non_null.head(250)
        lower_vals = set(sample.str.lower().unique())
        if lower_vals.issubset({"true", "false", "yes", "no"}) and len(lower_vals) <= 2:
            mapped = series.astype(str).str.strip().str.lower().map({"true": True, "yes": True, "false": False, "no": False})
            if mapped.notna().sum() == series.notna().sum():
                return mapped.astype("boolean"), "boolean"
        if not DataCleaner._is_protected_code_or_pii(col_name, sample) and sample.apply(lambda v: bool(currency_re.match(v))).mean() >= 0.8:
            is_pct = sample.str.endswith("%").mean() >= 0.8
            stripped = series.astype(str).str.replace(r"[$€£¥,\s%]", "", regex=True).replace({"nan": np.nan, "None": np.nan, "<NA>": np.nan})
            numeric = pd.to_numeric(stripped, errors="coerce")
            if numeric.notna().sum() / max(len(non_null), 1) >= 0.8:
                return (numeric / 100.0 if is_pct else numeric), "numeric"
        if sample.str.contains(r"[-/:]", regex=True).mean() >= 0.8:
            parsed = pd.to_datetime(series, errors="coerce", format="mixed")
            if parsed.notna().sum() / max(len(non_null), 1) >= 0.8:
                return parsed, "datetime"
        return series, None

    def _infer_and_convert_types(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
        """Infer and coerce boolean, currency/numeric, and datetime columns."""
        out = df.copy()
        converted: dict[str, str] = {}
        for col in out.select_dtypes(include=["object", "string"]).columns:
            parsed_col, dtype_label = self._try_parse_column(out[col], self.CURRENCY_RE, str(col))
            if dtype_label:
                out[col] = parsed_col
                converted[str(col)] = dtype_label
        return out, converted

    @staticmethod
    def _drop_high_missing(df: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, list[str]]:
        """Drop columns whose missing ratio exceeds threshold."""
        if not (0 < threshold < 1.0):
            return df, []
        ratios = df.isna().mean()
        to_drop = ratios[ratios > threshold].index.tolist()
        return (df.drop(columns=to_drop), [str(c) for c in to_drop]) if to_drop else (df, [])

    @staticmethod
    def _impute_missing(
        df: pd.DataFrame, missing_numeric: str, missing_categorical: str
    ) -> tuple[pd.DataFrame, dict[str, int]]:
        """Impute missing values for numeric and categorical columns."""
        out = df.copy()
        counts: dict[str, int] = {}
        for col in out.columns:
            n_miss = int(out[col].isna().sum())
            if n_miss == 0:
                continue
            if pd.api.types.is_numeric_dtype(out[col]) and not pd.api.types.is_bool_dtype(out[col]):
                if missing_numeric == "none":
                    continue
                fill_val = 0 if missing_numeric == "zero" else (out[col].mean() if missing_numeric == "mean" else out[col].median())
                if pd.notna(fill_val):
                    out[col] = out[col].fillna(fill_val)
                    counts[str(col)] = n_miss
            elif pd.api.types.is_object_dtype(out[col]) or pd.api.types.is_string_dtype(out[col]) or isinstance(out[col].dtype, pd.CategoricalDtype):
                if missing_categorical == "none":
                    continue
                modes = out[col].mode(dropna=True)
                fill_cat = "Unknown" if missing_categorical == "unknown" or modes.empty else modes.iloc[0]
                out[col] = out[col].fillna(fill_cat)
                counts[str(col)] = n_miss
        return out, counts

    @staticmethod
    def _cap_outliers_iqr(df: pd.DataFrame, iqr_factor: float) -> tuple[pd.DataFrame, dict[str, int]]:
        """Winsorize numeric columns outside [Q1 - factor*IQR, Q3 + factor*IQR]."""
        out = df.copy()
        capped: dict[str, int] = {}
        for col in out.select_dtypes(include=[np.number]).columns:
            if pd.api.types.is_bool_dtype(out[col]) or out[col].nunique(dropna=True) <= 5:
                continue
            series = out[col].dropna()
            q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
            iqr = q3 - q1
            if iqr <= 0:
                continue
            lower, upper = q1 - iqr_factor * iqr, q3 + iqr_factor * iqr
            n_out = int(((out[col] < lower) | (out[col] > upper)).sum())
            if n_out > 0:
                if pd.api.types.is_integer_dtype(out[col]) and (not float(lower).is_integer() or not float(upper).is_integer()):
                    out[col] = out[col].astype(float)
                out[col] = out[col].clip(lower=lower, upper=upper)
                capped[str(col)] = n_out
        return out, capped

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
        """Run automated idempotent cleaning pipeline and record cleaning_report."""
        out = df.copy()
        init_shape = out.shape
        init_missing = int(out.isna().sum().sum())
        init_mem = float(out.memory_usage(deep=True).sum() / 1024)
        out.columns = self._dedupe_columns(list(out.columns))
        std_cols = 0
        if trim_strings:
            out, std_cols = self._standardize_strings(out, normalize_case=normalize_case)
        conv_types: dict[str, str] = {}
        if parse_types:
            out, conv_types = self._infer_and_convert_types(out)
        out, dropped_cols = self._drop_high_missing(out, drop_high_missing_threshold)
        dupes = int(out.duplicated().sum()) if drop_duplicates else 0
        if drop_duplicates:
            out = out.drop_duplicates().reset_index(drop=True)
        out, imputed = self._impute_missing(out, missing_numeric, missing_categorical)
        capped: dict[str, int] = {}
        if cap_outliers:
            out, capped = self._cap_outliers_iqr(out, iqr_factor)
        self.cleaning_report = self._build_report(
            init_shape, out, init_missing, init_mem, std_cols, conv_types, dropped_cols, dupes, imputed, capped
        )
        if self.security:
            self.security.log_event("data_clean", f"Cleaned {init_shape} -> {out.shape}; dupes={dupes}, outliers={sum(capped.values())}")
        return out

    @staticmethod
    def _build_report(
        init_shape: tuple[int, int],
        out: pd.DataFrame,
        init_missing: int,
        init_mem: float,
        std_cols: int,
        conv_types: dict[str, str],
        dropped_cols: list[str],
        dupes: int,
        imputed: dict[str, int],
        capped: dict[str, int],
    ) -> dict[str, Any]:
        """Assemble structured cleaning metrics dictionary."""
        return {
            "initial_shape": {"rows": init_shape[0], "columns": init_shape[1]},
            "final_shape": {"rows": out.shape[0], "columns": out.shape[1]},
            "standardized_text_columns": std_cols,
            "converted_types": conv_types,
            "dropped_high_missing_columns": dropped_cols,
            "duplicates_removed": dupes,
            "missing_before": init_missing,
            "missing_after": int(out.isna().sum().sum()),
            "imputed_columns": imputed,
            "outliers_capped_by_column": capped,
            "total_outliers_capped": int(sum(capped.values())),
            "memory_kb_before": round(init_mem, 1),
            "memory_kb_after": round(float(out.memory_usage(deep=True).sum() / 1024), 1),
        }


# ============================================================
# 3. DATA QUALITY SCORER
# ============================================================

class DataQualityScorer:
    """Computes a 0-100 score and A-F grade across completeness, uniqueness, validity, consistency."""

    CURRENCY_RE = DataCleaner.CURRENCY_RE
    NULL_TOKENS = DataCleaner.NULL_TOKENS

    @staticmethod
    def _grade_for_score(score: float) -> str:
        """Map numeric 0-100 score to letter grade A-F."""
        if score >= 90:
            return "A"
        if score >= 80:
            return "B"
        if score >= 70:
            return "C"
        if score >= 60:
            return "D"
        return "F"

    def _validity_score(self, df: pd.DataFrame) -> float:
        """Score 0-25 based on constant columns, placeholder null strings, and extreme skew."""
        issues = 0.0
        n_cols = max(len(df.columns), 1)
        for col in df.columns:
            s = df[col]
            if s.nunique(dropna=True) <= 1:
                issues += 1.0
            elif pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
                tokens = s.dropna().astype(str).str.strip().str.lower()
                if not tokens.empty and tokens.isin(self.NULL_TOKENS).mean() > 0.05:
                    issues += 0.8
            elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.nunique() > 5:
                sk = abs(float(s.skew())) if pd.notna(s.skew()) else 0.0
                if sk > 2.5:
                    issues += 0.5
        return round(25.0 * max(0.0, 1.0 - issues / n_cols), 1)

    def _consistency_score(self, df: pd.DataFrame) -> float:
        """Score 0-25 based on clean column names and properly typed currency/numeric columns."""
        issues = 0.0
        n_cols = max(len(df.columns), 1)
        for col in df.columns:
            if str(col) != str(col).strip():
                issues += 0.5
            s = df[col]
            if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
                sample = s.dropna().astype(str).str.strip().head(100)
                if (
                    not sample.empty
                    and not DataCleaner._is_protected_code_or_pii(str(col), sample)
                    and sample.apply(lambda v: bool(self.CURRENCY_RE.match(v))).mean() >= 0.6
                ):
                    issues += 1.0
        return round(25.0 * max(0.0, 1.0 - issues / n_cols), 1)

    def score(self, df: pd.DataFrame) -> dict[str, Any]:
        """Evaluate dataset quality across four 25-point dimensions."""
        if df.empty or df.shape[1] == 0:
            return {"score": 0.0, "grade": "F", "completeness": 0.0, "uniqueness": 0.0, "validity": 0.0, "consistency": 0.0}
        total_cells = max(df.shape[0] * df.shape[1], 1)
        completeness = round(25.0 * (1.0 - float(df.isna().sum().sum()) / total_cells), 1)
        dup_ratio = float(df.duplicated().sum()) / max(len(df), 1)
        uniqueness = round(25.0 * max(0.0, 1.0 - dup_ratio * 2.0), 1)
        validity = self._validity_score(df)
        consistency = self._consistency_score(df)
        total = round(min(100.0, completeness + uniqueness + validity + consistency), 1)
        return {
            "score": total,
            "grade": self._grade_for_score(total),
            "completeness": completeness,
            "uniqueness": uniqueness,
            "validity": validity,
            "consistency": consistency,
        }


# ============================================================
# 4. SCHEMA VALIDATOR
# ============================================================

class SchemaValidator:
    """Rule-based schema validation supporting dtype, min/max, regex, and nullable checks."""

    @staticmethod
    def _matches_dtype(series: pd.Series, expected: str) -> bool:
        """Check whether series satisfies a logical dtype rule."""
        exp = expected.lower().strip()
        if exp == "numeric":
            return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
        if exp == "integer":
            return pd.api.types.is_integer_dtype(series)
        if exp == "float":
            return pd.api.types.is_float_dtype(series)
        if exp == "boolean":
            return pd.api.types.is_bool_dtype(series)
        if exp == "datetime":
            return pd.api.types.is_datetime64_any_dtype(series)
        if exp == "string":
            return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)
        return True

    def _validate_column(self, df: pd.DataFrame, col: str, rule: dict[str, Any]) -> list[dict[str, Any]]:
        """Validate a single column against its rule dict and return violations."""
        if col not in df.columns:
            return [{"column": col, "rule": "exists", "message": f"Missing required column '{col}'."}]
        s = df[col]
        issues: list[dict[str, Any]] = []
        if rule.get("nullable") is False and s.isna().any():
            issues.append({"column": col, "rule": "nullable", "message": f"'{col}' contains {int(s.isna().sum())} null(s)."})
        if "dtype" in rule and not self._matches_dtype(s, str(rule["dtype"])):
            issues.append({"column": col, "rule": "dtype", "message": f"'{col}' dtype '{s.dtype}' != expected '{rule['dtype']}'."})
        non_na = s.dropna()
        if ("min" in rule or "max" in rule) and pd.api.types.is_numeric_dtype(non_na):
            if "min" in rule and (non_na < rule["min"]).any():
                issues.append({"column": col, "rule": "min", "message": f"'{col}' has values below {rule['min']}."})
            if "max" in rule and (non_na > rule["max"]).any():
                issues.append({"column": col, "rule": "max", "message": f"'{col}' has values above {rule['max']}."})
        if "regex" in rule and not non_na.empty:
            pat = re.compile(str(rule["regex"]))
            bad = int((~non_na.astype(str).apply(lambda v: bool(pat.match(v)))).sum())
            if bad > 0:
                issues.append({"column": col, "rule": "regex", "message": f"'{col}' has {bad} value(s) failing pattern."})
        return issues

    def validate(self, df: pd.DataFrame, rules: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Validate df against column rules and return structured pass/fail report."""
        violations: list[dict[str, Any]] = []
        for col, rule in rules.items():
            violations.extend(self._validate_column(df, col, rule))
        failed_cols = {v["column"] for v in violations}
        return {
            "valid": len(violations) == 0,
            "total_columns_checked": len(rules),
            "passed_columns": max(0, len(rules) - len(failed_cols)),
            "violations": violations,
        }


# ============================================================
# 5. DATA ANALYZER
# ============================================================

class DataAnalyzer:
    """Computes column profiles, correlations, quality flags, and automated insights."""

    def __init__(
        self,
        security: SecurityManager | None = None,
        quality_scorer: DataQualityScorer | None = None,
    ) -> None:
        """Initialize DataAnalyzer with optional SecurityManager and DataQualityScorer."""
        self.security = security
        self.quality_scorer = quality_scorer or DataQualityScorer()

    @staticmethod
    def infer_role(series: pd.Series) -> str:
        """Classify column into boolean, datetime, numeric, categorical, or high-card ID."""
        if pd.api.types.is_bool_dtype(series):
            return "boolean"
        if pd.api.types.is_datetime64_any_dtype(series):
            return "datetime"
        if pd.api.types.is_numeric_dtype(series):
            return "numeric"
        n_unique = series.nunique(dropna=True)
        n_non_null = max(int(series.notna().sum()), 1)
        return "id / high-card text" if n_unique / n_non_null > 0.9 and n_unique > 30 else "categorical"

    def _profile_one_column(self, s: pd.Series, col: Any, total_rows: int) -> dict[str, Any]:
        """Build summary dictionary for a single DataFrame column."""
        missing = int(s.isna().sum())
        unique = int(s.nunique(dropna=True))
        role = self.infer_role(s)
        skew_out: float | None = None
        if role == "numeric":
            mean_val, med_val = s.mean(), s.median()
            summary = f"μ={mean_val:,.2f} | med={med_val:,.2f}" if pd.notna(mean_val) else "-"
            sk = s.skew() if unique > 2 else 0.0
            skew_out = round(float(sk), 2) if pd.notna(sk) else 0.0
        elif role == "datetime":
            non_na = s.dropna()
            summary = f"{non_na.min().strftime('%Y-%m-%d')} → {non_na.max().strftime('%Y-%m-%d')}" if not non_na.empty else "-"
        else:
            modes = s.dropna().astype(str).mode()
            summary = f"top: {modes.iloc[0][:28]}" if not modes.empty else "-"
        return {
            "Column": str(col),
            "Role": role,
            "Dtype": str(s.dtype),
            "Completeness %": round(100.0 * (total_rows - missing) / total_rows, 1) if total_rows > 0 else 0.0,
            "Missing": missing,
            "Unique": unique,
            "Summary": summary,
            "Skew": skew_out,
        }

    def profile_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build a structured per-column quality and statistical profile."""
        total_rows = len(df)
        return pd.DataFrame([self._profile_one_column(df[col], col, total_rows) for col in df.columns])

    def compute_health_score(self, df: pd.DataFrame) -> dict[str, Any]:
        """Delegate Data Health scoring to DataQualityScorer."""
        return self.quality_scorer.score(df)

    @staticmethod
    def _correlation_analysis(df: pd.DataFrame) -> tuple[pd.DataFrame | None, list[dict[str, Any]]]:
        """Compute Pearson correlation matrix and pairs with |r| >= 0.7."""
        num_df = df.select_dtypes(include=[np.number]).copy()
        for bcol in list(num_df.columns):
            if pd.api.types.is_bool_dtype(num_df[bcol]):
                num_df[bcol] = num_df[bcol].astype(int)
        if num_df.shape[1] < 2:
            return None, []
        corr = num_df.corr(numeric_only=True)
        cols, pairs = list(corr.columns), []
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                r = corr.iloc[i, j]
                if pd.notna(r) and abs(float(r)) >= 0.7:
                    pairs.append({"feature_a": str(cols[i]), "feature_b": str(cols[j]), "correlation": round(float(r), 3)})
        pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)
        return corr, pairs

    @staticmethod
    def _collect_quality_flags(df: pd.DataFrame, profile_df: pd.DataFrame, duplicates: int, missing_pct: float) -> list[str]:
        """Identify constant columns, extreme skew, high cardinality, and value anomalies."""
        flags: list[str] = []
        if duplicates > 0:
            flags.append(f"{duplicates:,} duplicate row(s) detected.")
        if missing_pct > 5:
            flags.append(f"Overall missingness is {missing_pct}%.")
        for _, row in profile_df.iterrows():
            col_name = row["Column"]
            if row["Unique"] <= 1:
                flags.append(f"`{col_name}` is constant (<=1 unique value).")
            elif row["Skew"] is not None and abs(row["Skew"]) > 2.0:
                flags.append(f"`{col_name}` is heavily skewed (skew={row['Skew']}).")
            elif row["Role"] == "id / high-card text":
                flags.append(f"`{col_name}` looks like a unique ID or free-text column ({row['Unique']:,} unique).")
            if row["Role"] == "numeric" and col_name in df.columns:
                col_num = pd.to_numeric(df[col_name], errors="coerce").dropna()
                if len(col_num) >= 20 and col_num.nunique() > 2 and (col_num == 0).mean() >= 0.6:
                    flags.append(f"`{col_name}` is zero-inflated ({(col_num == 0).mean() * 100:.0f}% zeros).")
                if len(col_num) >= 1 and (col_num < 0).any() and any(k in col_name.lower() for k in ("price", "amount", "total", "revenue", "spend", "age", "count")):
                    flags.append(f"`{col_name}` contains negative values despite its metric name.")
        return flags

    @staticmethod
    def _target_analysis(
        df: pd.DataFrame, target: str | None, corr_matrix: pd.DataFrame | None
    ) -> tuple[list[dict[str, Any]], dict[str, pd.DataFrame]]:
        """Extract top numeric drivers and categorical segment stats for a numeric target."""
        drivers: list[dict[str, Any]] = []
        breakdowns: dict[str, pd.DataFrame] = {}
        if not (target and target in df.columns and pd.api.types.is_numeric_dtype(df[target])):
            return drivers, breakdowns
        if corr_matrix is not None and target in corr_matrix.columns:
            t_corrs = corr_matrix[target].drop(labels=[target]).dropna()
            sorted_c = t_corrs.reindex(t_corrs.abs().sort_values(ascending=False).index)
            drivers = [{"feature": str(k), "correlation": round(float(v), 3)} for k, v in sorted_c.head(10).items()]
        cat_cols = [c for c in df.select_dtypes(include=["object", "string", "category", "bool"]).columns if 2 <= df[c].nunique(dropna=True) <= 12]
        for c in cat_cols[:4]:
            breakdowns[str(c)] = df.groupby(c, dropna=False)[target].agg(["count", "mean", "median"]).reset_index().sort_values("mean", ascending=False)
        return drivers, breakdowns

    def analyze(self, df: pd.DataFrame, target: str | None = None) -> dict[str, Any]:
        """Generate full exploratory report, correlations, quality flags, and insights."""
        profile_df = self.profile_columns(df)
        health = self.compute_health_score(df)
        total_missing = int(df.isna().sum().sum())
        missing_pct = round(100.0 * total_missing / max(df.shape[0] * df.shape[1], 1), 2)
        duplicates = int(df.duplicated().sum())
        corr_matrix, strong_pairs = self._correlation_analysis(df)
        flags = self._collect_quality_flags(df, profile_df, duplicates, missing_pct)
        drivers, breakdowns = self._target_analysis(df, target, corr_matrix)
        insights = self._build_insights(df, health, total_missing, missing_pct, duplicates, strong_pairs, drivers, target)
        num_count = int(df.select_dtypes(include=[np.number]).shape[1])
        if self.security:
            self.security.log_event("data_analysis", f"Profiled {len(df)} rows, score={health['score']}, target={target}")
        return {
            "target": target,
            "health": health,
            "summary": {
                "rows": int(len(df)), "columns": int(len(df.columns)), "missing_cells": total_missing,
                "missing_pct": missing_pct, "duplicates": duplicates,
                "numeric_columns": num_count, "categorical_columns": int(len(df.columns) - num_count),
            },
            "profile": profile_df.to_dict(orient="records"),
            "correlations": corr_matrix,
            "strong_correlations": strong_pairs,
            "target_drivers": drivers,
            "target_category_breakdown": breakdowns,
            "quality_flags": flags,
            "insights": insights,
        }

    @staticmethod
    def _build_insights(
        df: pd.DataFrame,
        health: dict[str, Any],
        total_missing: int,
        missing_pct: float,
        duplicates: int,
        strong_pairs: list[dict[str, Any]],
        drivers: list[dict[str, Any]],
        target: str | None,
    ) -> list[str]:
        """Construct human-readable bullet insights from analysis outputs."""
        insights = [
            f"Dataset contains **{len(df):,} rows × {len(df.columns)} columns** with Quality Score **{health['score']}/100 (Grade {health['grade']})**.",
            f"Missing data: **{total_missing:,} cells ({missing_pct}%)** | Duplicate rows: **{duplicates:,}**.",
        ]
        if strong_pairs:
            top = strong_pairs[0]
            insights.append(f"Strongest correlation: **`{top['feature_a']}`** vs **`{top['feature_b']}`** ($r = {top['correlation']:+.2f}$).")
        if drivers and target:
            top_d = drivers[0]
            insights.append(f"Top numeric driver for **`{target}`**: **`{top_d['feature']}`** ($r = {top_d['correlation']:+.2f}$).")
        return insights

    @staticmethod
    def time_series_summary(
        df: pd.DataFrame, date_col: str, value_col: str, freq: str = "D", rolling_window: int = 7
    ) -> pd.DataFrame:
        """Aggregate a numeric metric by date and compute a rolling mean trend."""
        if date_col not in df.columns or value_col not in df.columns:
            return pd.DataFrame()
        sub = df[[date_col, value_col]].copy()
        sub[date_col] = pd.to_datetime(sub[date_col], errors="coerce")
        sub[value_col] = pd.to_numeric(sub[value_col], errors="coerce")
        sub = sub.dropna()
        if sub.empty:
            return pd.DataFrame()
        grouped = sub.set_index(date_col)[value_col].resample(freq).mean().dropna().reset_index()
        grouped.columns = ["Date", "Value"]
        grouped["RollingMean"] = grouped["Value"].rolling(window=max(1, rolling_window), min_periods=1).mean()
        return grouped


# ============================================================
# 6. DRIFT DETECTOR
# ============================================================

class DriftDetector:
    """Computes Population Stability Index (PSI) between reference and current datasets."""

    @staticmethod
    def _psi_from_proportions(ref_pct: np.ndarray, cur_pct: np.ndarray) -> float:
        """Compute PSI given aligned probability arrays with zero smoothing."""
        eps = 1e-4
        r = np.clip(ref_pct, eps, None)
        c = np.clip(cur_pct, eps, None)
        r, c = r / r.sum(), c / c.sum()
        return float(np.sum((c - r) * np.log(c / r)))

    def compute_psi(self, reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
        """Compute Population Stability Index for one numeric or categorical column."""
        ref_s, cur_s = reference.dropna(), current.dropna()
        if ref_s.empty or cur_s.empty:
            return 0.0
        if pd.api.types.is_numeric_dtype(ref_s) and not pd.api.types.is_bool_dtype(ref_s) and ref_s.nunique() > 2:
            ref_num = pd.to_numeric(ref_s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)
            cur_num = pd.to_numeric(cur_s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)
            if ref_num.empty or cur_num.empty:
                return 0.0
            edges = np.unique(np.quantile(ref_num, np.linspace(0, 1, bins + 1)))
            if len(edges) < 2:
                return 0.0
            edges[0], edges[-1] = -np.inf, np.inf
            ref_counts = np.histogram(ref_num, bins=edges)[0]
            cur_counts = np.histogram(cur_num, bins=edges)[0]
            return round(self._psi_from_proportions(ref_counts / len(ref_num), cur_counts / len(cur_num)), 4)
        ref_vc = ref_s.astype(str).value_counts(normalize=True)
        cur_vc = cur_s.astype(str).value_counts(normalize=True)
        keys = sorted(set(ref_vc.index) | set(cur_vc.index))
        return round(self._psi_from_proportions(np.array([ref_vc.get(k, 0.0) for k in keys]), np.array([cur_vc.get(k, 0.0) for k in keys])), 4)

    def detect(
        self, reference_df: pd.DataFrame, current_df: pd.DataFrame, columns: list[str] | None = None
    ) -> dict[str, Any]:
        """Compute PSI across shared columns and classify drift severity."""
        shared = [c for c in (columns or reference_df.columns) if c in reference_df.columns and c in current_df.columns]
        results: list[dict[str, Any]] = []
        for col in shared:
            psi = self.compute_psi(reference_df[col], current_df[col])
            status = "significant" if psi >= 0.25 else ("moderate" if psi >= 0.1 else "none")
            results.append({"Column": str(col), "PSI": psi, "Status": status})
        results.sort(key=lambda r: r["PSI"], reverse=True)
        drifted = [r["Column"] for r in results if r["Status"] != "none"]
        return {
            "columns": results,
            "drifted_columns": drifted,
            "max_psi": max((r["PSI"] for r in results), default=0.0),
        }


# ============================================================
# 7. PRIVACY ENHANCER
# ============================================================

class PrivacyEnhancer:
    """Provides k-anonymity verification, Laplace noise injection, and SHA-256 fingerprinting."""

    @staticmethod
    def check_k_anonymity(df: pd.DataFrame, quasi_identifiers: list[str], k: int = 5) -> dict[str, Any]:
        """Verify whether every quasi-identifier equivalence class has at least k records."""
        valid_qis = [c for c in quasi_identifiers if c in df.columns]
        if not valid_qis or df.empty:
            return {"satisfies_k": True, "k": k, "min_group_size": len(df), "violating_rows": 0}
        group_sizes = df.groupby(valid_qis, dropna=False).size()
        min_size = int(group_sizes.min())
        violating = int(group_sizes[group_sizes < k].sum())
        return {
            "satisfies_k": min_size >= k,
            "k": k,
            "quasi_identifiers": valid_qis,
            "min_group_size": min_size,
            "violating_rows": violating,
        }

    @staticmethod
    def add_laplace_noise(
        df: pd.DataFrame,
        columns: list[str],
        epsilon: float = 1.0,
        sensitivity: float | None = None,
        random_state: int = 42,
    ) -> pd.DataFrame:
        """Apply calibrated Laplace differential-privacy noise to numeric columns."""
        if epsilon <= 0:
            raise ValueError("epsilon must be positive.")
        out = df.copy()
        rng = np.random.default_rng(random_state)
        for col in columns:
            if col not in out.columns or not pd.api.types.is_numeric_dtype(out[col]):
                continue
            s = pd.to_numeric(out[col], errors="coerce")
            col_sens = sensitivity if sensitivity is not None else max(float(s.std(ddof=0) or 1.0), 1e-6)
            scale = col_sens / epsilon
            noise = scipy_stats.laplace.rvs(loc=0.0, scale=scale, size=len(out), random_state=rng)
            out[col] = s + noise
        return out

    @staticmethod
    def fingerprint(df: pd.DataFrame) -> str:
        """Compute a deterministic SHA-256 fingerprint of schema and data contents."""
        hasher = hashlib.sha256()
        hasher.update("|".join(f"{c}:{df[c].dtype}" for c in df.columns).encode("utf-8"))
        row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy()
        hasher.update(row_hashes.tobytes())
        return hasher.hexdigest()


# ============================================================
# 8. DATA TRANSFER
# ============================================================

class DataTransfer:
    """Handles CSV, Excel, JSON, Parquet, SQLAlchemy, and encrypted (.enc) I/O."""

    SUPPORTED_EXTS = (".csv", ".xlsx", ".xls", ".json", ".parquet")

    def __init__(self, security: SecurityManager | None = None) -> None:
        """Initialize DataTransfer with an optional SecurityManager."""
        self.security = security or SecurityManager()

    @classmethod
    def _is_supported_entry(cls, path_name: str) -> bool:
        """Return True if path_name is a non-hidden supported data file."""
        norm = path_name.replace("\\", "/")
        base = norm.rsplit("/", 1)[-1]
        if "/__MACOSX/" in f"/{norm}" or base.startswith((".", "~$")):
            return False
        lower = base.lower()
        if lower.endswith(".enc"):
            lower = lower[:-4]
        return lower.endswith(cls.SUPPORTED_EXTS)

    def _safe_load_entry(
        self, raw_bytes: bytes, entry_path: str, archive_name: str, passphrase: str | None, key: bytes | None
    ) -> dict[str, Any]:
        """Load one extracted file safely, capturing errors without aborting the batch."""
        norm = entry_path.replace("\\", "/")
        folder, fname = (norm.rsplit("/", 1) if "/" in norm else ("", norm))
        ext = os.path.splitext(fname[:-4] if fname.lower().endswith(".enc") else fname)[1].lower().lstrip(".")
        try:
            df = self.load(io.BytesIO(raw_bytes), filename=fname, passphrase=passphrase, key=key)
            return {"name": fname, "folder": folder or "(root)", "archive": archive_name, "format": ext, "df": df, "error": None}
        except Exception as exc:
            return {"name": fname, "folder": folder or "(root)", "archive": archive_name, "format": ext, "df": None, "error": str(exc)}

    def load_zip(
        self,
        source: str | os.PathLike[str] | Any,
        archive_name: str | None = None,
        passphrase: str | None = None,
        key: bytes | None = None,
        _depth: int = 0,
    ) -> list[dict[str, Any]]:
        """Recursively extract and load CSV/Excel/JSON/Parquet files from a ZIP in-memory."""
        raw_bytes, resolved = self._read_source_bytes(source, archive_name)
        entries: list[dict[str, Any]] = []
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                inner = info.filename
                if inner.lower().endswith(".zip") and _depth < 3:
                    entries.extend(self.load_zip(io.BytesIO(zf.read(info)), archive_name=f"{resolved}/{inner}", passphrase=passphrase, key=key, _depth=_depth + 1))
                elif self._is_supported_entry(inner):
                    entries.append(self._safe_load_entry(zf.read(info), inner, resolved, passphrase, key))
        self.security.log_event("zip_load", f"Scanned ZIP '{resolved}'; extracted {len(entries)} file(s)")
        return entries

    def load_folder(
        self, folder_path: str | os.PathLike[str], passphrase: str | None = None, key: bytes | None = None
    ) -> list[dict[str, Any]]:
        """Recursively scan a local folder for data files and ZIP archives."""
        root_dir = os.fspath(folder_path)
        if not os.path.isdir(root_dir):
            raise ValueError(f"Folder not found: {root_dir}")
        entries: list[dict[str, Any]] = []
        for cur_root, _, files in os.walk(root_dir):
            rel_dir = os.path.relpath(cur_root, root_dir)
            for fname in sorted(files):
                fpath = os.path.join(cur_root, fname)
                if fname.lower().endswith(".zip"):
                    entries.extend(self.load_zip(fpath, archive_name=fname, passphrase=passphrase, key=key))
                elif self._is_supported_entry(fname):
                    with open(fpath, "rb") as fh:
                        rel_path = fname if rel_dir == "." else f"{rel_dir}/{fname}"
                        entries.append(self._safe_load_entry(fh.read(), rel_path, "(folder)", passphrase, key))
        self.security.log_event("folder_load", f"Scanned folder '{root_dir}'; found {len(entries)} file(s)")
        return entries

    def load_many(
        self, sources: list[Any], passphrase: str | None = None, key: bytes | None = None
    ) -> list[dict[str, Any]]:
        """Load any mix of uploaded files, file paths, ZIP archives, and folder paths."""
        entries: list[dict[str, Any]] = []
        for src in sources:
            if isinstance(src, (str, os.PathLike)) and os.path.isdir(src):
                entries.extend(self.load_folder(src, passphrase=passphrase, key=key))
            else:
                raw, name = self._read_source_bytes(src, None)
                if name.lower().endswith(".zip"):
                    entries.extend(self.load_zip(io.BytesIO(raw), archive_name=name, passphrase=passphrase, key=key))
                elif self._is_supported_entry(name):
                    entries.append(self._safe_load_entry(raw, name, "(upload)", passphrase, key))
        return entries

    @staticmethod
    def combine_tables(entries: list[dict[str, Any]], add_source_col: bool = True) -> pd.DataFrame:
        """Concatenate valid loaded tables vertically with optional provenance columns."""
        frames: list[pd.DataFrame] = []
        for item in entries:
            if item.get("df") is None:
                continue
            part = item["df"].copy()
            if add_source_col:
                part["_source_file"] = item["name"]
                part["_source_folder"] = item["folder"]
            frames.append(part)
        if not frames:
            raise ValueError("No valid tables available to combine.")
        return pd.concat(frames, ignore_index=True)

    @staticmethod
    def _read_source_bytes(source: str | os.PathLike[str] | Any, filename: str | None) -> tuple[bytes, str]:
        """Read raw bytes and resolve filename from a file path or file-like object."""
        if isinstance(source, (str, os.PathLike)):
            path_str = os.fspath(source)
            with open(path_str, "rb") as fh:
                return fh.read(), filename or os.path.basename(path_str)
        name = filename or getattr(source, "name", "uploaded.csv")
        raw = source.getvalue() if hasattr(source, "getvalue") else source.read()
        return raw, name

    @staticmethod
    def _parse_bytes(raw_bytes: bytes, lower_name: str) -> pd.DataFrame:
        """Parse CSV, Excel, JSON, or Parquet bytes into a DataFrame."""
        bio = io.BytesIO(raw_bytes)
        if lower_name.endswith(".csv"):
            for enc in ("utf-8", "utf-8-sig", "latin-1"):
                try:
                    bio.seek(0)
                    return pd.read_csv(bio, encoding=enc)
                except UnicodeDecodeError:
                    continue
            bio.seek(0)
            return pd.read_csv(bio, sep=None, engine="python", encoding="latin-1")
        if lower_name.endswith((".xlsx", ".xls")):
            return pd.read_excel(bio)
        if lower_name.endswith(".json"):
            try:
                bio.seek(0)
                return pd.read_json(bio)
            except ValueError:
                bio.seek(0)
                return pd.read_json(bio, lines=True)
        if lower_name.endswith(".parquet"):
            return pd.read_parquet(bio)
        raise ValueError(f"Unsupported file type: {lower_name}")

    def load(
        self,
        source: str | os.PathLike[str] | Any,
        filename: str | None = None,
        passphrase: str | None = None,
        key: bytes | None = None,
    ) -> pd.DataFrame:
        """Load a DataFrame from path or file-like object, decrypting .enc if needed."""
        raw_bytes, resolved_name = self._read_source_bytes(source, filename)
        lower = resolved_name.lower()
        if lower.endswith(".enc"):
            raw_bytes = self.security.decrypt_bytes(raw_bytes, passphrase=passphrase, key=key)
            resolved_name = resolved_name[:-4]
            lower = resolved_name.lower()
        df = self._parse_bytes(raw_bytes, lower)
        self.security.log_event("file_load", f"Loaded '{resolved_name}' ({len(df)} rows)")
        return df

    def to_bytes(
        self,
        df: pd.DataFrame,
        fmt: str = "csv",
        encrypt: bool = False,
        passphrase: str | None = None,
        key: bytes | None = None,
    ) -> bytes:
        """Serialize DataFrame to CSV, Excel, JSON, or Parquet bytes with optional encryption."""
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
        elif fmt_clean == "parquet":
            buf = io.BytesIO()
            df.to_parquet(buf, index=False)
            raw = buf.getvalue()
        else:
            raise ValueError(f"Unsupported export format: {fmt}")
        return self.security.encrypt_bytes(raw, passphrase=passphrase, key=key)[0] if encrypt else raw

    def export(
        self,
        df: pd.DataFrame,
        destination: str | os.PathLike[str],
        encrypt: bool = False,
        passphrase: str | None = None,
        key: bytes | None = None,
    ) -> str:
        """Write DataFrame to disk in inferred format, appending .enc when encrypted."""
        dest_str = os.fspath(destination)
        base = dest_str[:-4] if dest_str.lower().endswith(".enc") else dest_str
        ext = os.path.splitext(base)[1].lower() or ".csv"
        payload = self.to_bytes(df, fmt=ext, encrypt=encrypt, passphrase=passphrase, key=key)
        out_path = dest_str if (not encrypt or dest_str.lower().endswith(".enc")) else f"{dest_str}.enc"
        if os.path.dirname(out_path):
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "wb") as fh:
            fh.write(payload)
        self.security.log_event("file_export", f"Exported {len(df)} rows to '{out_path}' (encrypted={encrypt})")
        return out_path

    save = export

    def read_sql(self, connection_uri: str, query_or_table: str) -> pd.DataFrame:
        """Read a SQL table or SELECT query via SQLAlchemy."""
        if not _HAS_SQLALCHEMY:
            raise ImportError("sqlalchemy is required for SQL operations.")
        engine = create_engine(connection_uri)
        try:
            with engine.connect() as conn:
                is_query = query_or_table.strip().lower().startswith("select ")
                df = pd.read_sql_query(sql_text(query_or_table), conn) if is_query else pd.read_sql_table(query_or_table, conn)
        finally:
            engine.dispose()
        self.security.log_event("sql_read", f"Loaded {len(df)} rows via SQLAlchemy")
        return df

    def write_sql(self, df: pd.DataFrame, connection_uri: str, table_name: str, if_exists: str = "replace") -> int:
        """Write a DataFrame to a SQL table via SQLAlchemy."""
        if not _HAS_SQLALCHEMY:
            raise ImportError("sqlalchemy is required for SQL operations.")
        engine = create_engine(connection_uri)
        try:
            with engine.begin() as conn:
                df.to_sql(table_name, conn, if_exists=if_exists, index=False)
        finally:
            engine.dispose()
        self.security.log_event("sql_write", f"Wrote {len(df)} rows to table '{table_name}'")
        return len(df)


# ============================================================
# 9. MODEL BUILDER (AutoML)
# ============================================================

class ModelBuilder:
    """Leak-free scikit-learn AutoML pipeline builder with CV, tuning, and inference."""

    def __init__(self, security: SecurityManager | None = None) -> None:
        """Initialize ModelBuilder with an optional SecurityManager."""
        self.security = security
        self.best_pipeline: Pipeline | None = None
        self.last_result: dict[str, Any] | None = None

    @staticmethod
    def _infer_task(y: pd.Series) -> str:
        """Infer classification vs regression from target series dtype and cardinality."""
        if pd.api.types.is_bool_dtype(y) or pd.api.types.is_object_dtype(y) or pd.api.types.is_string_dtype(y) or isinstance(y.dtype, pd.CategoricalDtype):
            return "classification"
        n_unique = int(y.nunique(dropna=True))
        if (pd.api.types.is_integer_dtype(y) and n_unique <= 15) or (n_unique <= 10 and np.all(np.isclose(y.dropna() % 1, 0))):
            return "classification"
        return "regression"

    @staticmethod
    def _prepare_features(df: pd.DataFrame, target: str, exclude_cols: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
        """Expand datetime columns and drop constant or high-cardinality ID columns."""
        excluded = set(exclude_cols or []) | {target}
        dropped: list[str] = []
        X = df.drop(columns=[c for c in excluded if c in df.columns]).copy()
        for col in list(X.columns):
            if pd.api.types.is_datetime64_any_dtype(X[col]):
                X[f"{col}_year"], X[f"{col}_month"], X[f"{col}_dayofweek"] = X[col].dt.year, X[col].dt.month, X[col].dt.dayofweek
                X = X.drop(columns=[col])
                dropped.append(f"{col} (expanded to year/month/dayofweek)")
        n_rows = max(len(X), 1)
        for col in list(X.columns):
            n_uniq = X[col].nunique(dropna=True)
            if n_uniq <= 1:
                X = X.drop(columns=[col])
                dropped.append(f"{col} (constant)")
            elif (pd.api.types.is_object_dtype(X[col]) or pd.api.types.is_string_dtype(X[col])) and n_uniq / n_rows >= 0.92 and n_uniq > 25:
                X = X.drop(columns=[col])
                dropped.append(f"{col} (high-cardinality ID/text)")
        return X, dropped

    @staticmethod
    def _normalize_frame_dtypes(
        df_x: pd.DataFrame, numeric_features: list[str], categorical_features: list[str]
    ) -> pd.DataFrame:
        """Convert nullable extension dtypes to sklearn-compatible float64/object."""
        out = df_x.copy()
        for col in numeric_features:
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
        for col in categorical_features:
            if col in out.columns:
                out[col] = out[col].astype(object).where(out[col].notna(), np.nan)
        return out

    @staticmethod
    def _build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
        """Create leak-free ColumnTransformer for numeric and categorical features."""
        transformers = []
        if numeric_features:
            transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scaler", StandardScaler())]), numeric_features))
        if categorical_features:
            transformers.append(("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)), ("encoder", OneHotEncoder(handle_unknown="ignore", max_categories=20, sparse_output=False))]), categorical_features))
        return ColumnTransformer(transformers=transformers, remainder="drop")

    @staticmethod
    def _candidate_models(
        task: str, random_state: int, balance_classes: bool = False
    ) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
        """Return candidate estimators and RandomizedSearchCV parameter grids."""
        cw = "balanced" if balance_classes else None
        if task == "classification":
            return {
                "Logistic Regression": (LogisticRegression(max_iter=1000, class_weight=cw, random_state=random_state), {"model__C": [0.1, 1.0, 5.0, 10.0]}),
                "Random Forest": (RandomForestClassifier(n_estimators=120, class_weight=cw, random_state=random_state, n_jobs=1), {"model__max_depth": [None, 6, 12], "model__min_samples_split": [2, 5, 10]}),
                "Gradient Boosting": (GradientBoostingClassifier(random_state=random_state), {"model__n_estimators": [80, 120, 160], "model__learning_rate": [0.05, 0.1]}),
            }
        return {
            "Ridge Regression": (Ridge(random_state=random_state), {"model__alpha": [0.1, 1.0, 10.0, 50.0]}),
            "Random Forest": (RandomForestRegressor(n_estimators=120, random_state=random_state, n_jobs=1), {"model__max_depth": [None, 6, 12], "model__min_samples_split": [2, 5, 10]}),
            "Gradient Boosting": (GradientBoostingRegressor(random_state=random_state), {"model__n_estimators": [80, 120, 160], "model__learning_rate": [0.05, 0.1]}),
        }

    @staticmethod
    def _split_train_test(
        work_df: pd.DataFrame,
        X: pd.DataFrame,
        y: np.ndarray,
        test_size: float,
        stratify_arg: np.ndarray | None,
        time_col: str | None,
        random_state: int,
    ) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, str]:
        """Split dataset chronologically by time_col or via stratified random split."""
        if time_col and time_col in work_df.columns:
            dt_series = pd.to_datetime(work_df.loc[X.index, time_col], errors="coerce")
            order = dt_series.argsort(kind="mergesort").to_numpy()
            split_idx = max(10, min(len(order) - 5, int(round(len(order) * (1.0 - test_size)))))
            tr_idx, te_idx = order[:split_idx], order[split_idx:]
            return X.iloc[tr_idx], X.iloc[te_idx], y[tr_idx], y[te_idx], f"chronological ({time_col})"
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify_arg)
        return X_tr, X_te, y_tr, y_te, "random_stratified" if stratify_arg is not None else "random"

    @staticmethod
    def _make_cv_splitter(task: str, y_train: np.ndarray, cv_folds: int, random_state: int) -> Any:
        """Create StratifiedKFold or KFold splitter bounded by training data size."""
        if cv_folds < 2 or len(y_train) < 20:
            return None
        if task == "classification":
            n_splits = min(cv_folds, int(np.min(np.bincount(y_train))), max(2, len(y_train) // 10))
            return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state) if n_splits >= 2 else None
        n_splits = min(cv_folds, max(2, len(y_train) // 10))
        return KFold(n_splits=n_splits, shuffle=True, random_state=random_state) if n_splits >= 2 else None

    @staticmethod
    def _fit_and_score_candidate(
        name: str,
        pipe: Pipeline,
        param_grid: dict[str, list[Any]],
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_test: pd.DataFrame,
        y_test: np.ndarray,
        task: str,
        class_names: list[str],
        cv_splitter: Any,
        tune: bool,
        random_state: int,
    ) -> tuple[Pipeline, np.ndarray, dict[str, Any], float]:
        """Fit (optionally tuning via RandomizedSearchCV) and score a single candidate."""
        scoring = "f1_weighted" if task == "classification" else "r2"
        cv_mean, cv_std = None, None
        if tune and cv_splitter is not None and param_grid:
            search = RandomizedSearchCV(pipe, param_grid, n_iter=min(4, sum(len(v) for v in param_grid.values())), cv=cv_splitter, scoring=scoring, random_state=random_state, n_jobs=1)
            search.fit(X_train, y_train)
            fitted = search.best_estimator_
            cv_mean = round(float(search.best_score_), 4)
        else:
            if cv_splitter is not None:
                scores = cross_val_score(pipe, X_train, y_train, cv=cv_splitter, scoring=scoring)
                cv_mean, cv_std = round(float(np.mean(scores)), 4), round(float(np.std(scores)), 4)
            fitted = pipe.fit(X_train, y_train)
        preds = fitted.predict(X_test)
        row, primary = ModelBuilder._compute_metrics(name, fitted, X_test, y_test, preds, task, class_names, cv_mean, cv_std)
        return fitted, preds, row, primary

    @staticmethod
    def _compute_metrics(
        name: str,
        pipe: Pipeline,
        X_test: pd.DataFrame,
        y_test: np.ndarray,
        preds: np.ndarray,
        task: str,
        class_names: list[str],
        cv_mean: float | None,
        cv_std: float | None,
    ) -> tuple[dict[str, Any], float]:
        """Calculate classification (including PR AUC) or regression metrics."""
        if task == "classification":
            acc = float(accuracy_score(y_test, preds))
            f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))
            roc_auc, pr_auc = None, None
            if len(class_names) == 2 and hasattr(pipe, "predict_proba") and len(np.unique(y_test)) == 2:
                try:
                    probs = pipe.predict_proba(X_test)[:, 1]
                    roc_auc = round(float(roc_auc_score(y_test, probs)), 4)
                    pr_auc = round(float(average_precision_score(y_test, probs)), 4)
                except Exception:
                    roc_auc, pr_auc = None, None
            return {"Model": name, "F1 (Weighted)": round(f1, 4), "Accuracy": round(acc, 4), "ROC AUC": roc_auc, "PR AUC": pr_auc, "CV Mean": cv_mean, "CV Std": cv_std}, f1
        r2 = float(r2_score(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        return {"Model": name, "R2": round(r2, 4), "RMSE": round(rmse, 4), "MAE": round(mae, 4), "CV Mean": cv_mean, "CV Std": cv_std}, r2

    @staticmethod
    def _binary_threshold_analysis(y_test: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
        """Compute ROC curve, PR curve, and threshold optimization table for binary tasks."""
        fpr, tpr, _ = roc_curve(y_test, probs)
        prec, rec, _ = precision_recall_curve(y_test, probs)
        thresh_rows: list[dict[str, Any]] = []
        best_th, best_f1 = 0.5, -1.0
        for th in np.round(np.linspace(0.1, 0.9, 17), 2):
            p_th = (probs >= th).astype(int)
            f1_val = float(f1_score(y_test, p_th, zero_division=0))
            thresh_rows.append({"Threshold": float(th), "Precision": round(float(precision_score(y_test, p_th, zero_division=0)), 4), "Recall": round(float(recall_score(y_test, p_th, zero_division=0)), 4), "F1": round(f1_val, 4)})
            if f1_val > best_f1:
                best_f1, best_th = f1_val, float(th)
        return {
            "roc_curve": {"fpr": [round(float(v), 4) for v in fpr], "tpr": [round(float(v), 4) for v in tpr], "auc": round(float(roc_auc_score(y_test, probs)), 4)},
            "pr_curve": {"precision": [round(float(v), 4) for v in prec], "recall": [round(float(v), 4) for v in rec], "pr_auc": round(float(average_precision_score(y_test, probs)), 4)},
            "threshold_curve": thresh_rows, "optimal_threshold": best_th, "test_probs": [round(float(v), 4) for v in probs], "test_y": [int(v) for v in y_test],
        }

    @staticmethod
    def _build_evaluation_payload(
        task: str, best_pipe: Pipeline, X_test: pd.DataFrame, y_test: np.ndarray, best_preds: np.ndarray, class_names: list[str]
    ) -> dict[str, Any]:
        """Build confusion matrix, ROC/PR/threshold curves, or residual diagnostics payload."""
        if task == "classification":
            labels = list(range(len(class_names)))
            rep = classification_report(y_test, best_preds, labels=labels, target_names=class_names, output_dict=True, zero_division=0)
            payload: dict[str, Any] = {
                "confusion_matrix": confusion_matrix(y_test, best_preds, labels=labels).tolist(),
                "class_names": class_names,
                "per_class": [{"Class": c, "Precision": round(float(rep[c]["precision"]), 4), "Recall": round(float(rep[c]["recall"]), 4), "F1": round(float(rep[c]["f1-score"]), 4), "Support": int(rep[c]["support"])} for c in class_names if c in rep],
            }
            if len(class_names) == 2 and hasattr(best_pipe, "predict_proba") and len(np.unique(y_test)) == 2:
                payload.update(ModelBuilder._binary_threshold_analysis(y_test, best_pipe.predict_proba(X_test)[:, 1]))
            return payload
        return {"actual": [round(float(v), 4) for v in y_test[:250]], "predicted": [round(float(v), 4) for v in best_preds[:250]], "residuals": [round(float(a - p), 4) for a, p in zip(y_test[:250], best_preds[:250])]}

    @staticmethod
    def _extract_feature_importance(pipeline: Pipeline, top_n: int = 15) -> list[dict[str, Any]]:
        """Extract normalized top feature importances from tree or linear estimators."""
        prep: ColumnTransformer = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["model"]
        names = prep.get_feature_names_out() if hasattr(prep, "get_feature_names_out") else np.array([])
        imps = np.asarray(model.feature_importances_, dtype=float) if hasattr(model, "feature_importances_") else (
            (lambda c: np.mean(np.abs(c), axis=0) if c.ndim > 1 else np.abs(c))(np.asarray(model.coef_, dtype=float)) if hasattr(model, "coef_") else None
        )
        if imps is None or len(imps) != len(names):
            return []
        clean = [str(n).replace("num__", "").replace("cat__", "") for n in names]
        pairs = sorted(zip(clean, imps), key=lambda x: float(x[1]), reverse=True)
        total = sum(float(v) for _, v in pairs) or 1.0
        return [{"feature": n, "importance": round(float(v) / total, 4)} for n, v in pairs[:top_n]]

    @staticmethod
    def _build_feature_meta(X: pd.DataFrame, numeric_features: list[str]) -> list[dict[str, Any]]:
        """Build per-feature UI metadata (range, options, default) for What-If inference."""
        meta: list[dict[str, Any]] = []
        for col in X.columns:
            if col in numeric_features:
                med = float(X[col].median()) if pd.notna(X[col].median()) else 0.0
                meta.append({"name": str(col), "kind": "numeric", "min": float(X[col].min()), "max": float(X[col].max()), "default": med})
            else:
                opts = X[col].dropna().astype(str).value_counts().head(25).index.tolist()
                meta.append({"name": str(col), "kind": "categorical", "options": opts or [""], "default": opts[0] if opts else ""})
        return meta

    def _prepare_target(self, work_df: pd.DataFrame, target: str, X: pd.DataFrame, task: str) -> tuple[pd.DataFrame, np.ndarray, list[str], np.ndarray | None]:
        """Encode target vector and filter invalid numeric rows if regression."""
        y_raw = work_df[target]
        if task == "classification":
            le = LabelEncoder()
            y = le.fit_transform(y_raw.astype(str))
            classes = [str(c) for c in le.classes_]
            return X, y, classes, (y if np.min(np.bincount(y)) >= 2 else None)
        y_num = pd.to_numeric(y_raw, errors="coerce").to_numpy()
        mask = ~np.isnan(y_num)
        if int(mask.sum()) < 20:
            raise ValueError("Need at least 20 valid numeric target rows to train models.")
        return X.loc[mask], y_num[mask], [], None

    @staticmethod
    def compute_permutation_importance(
        pipeline: Pipeline, X_test: pd.DataFrame, y_test: np.ndarray, task: str, random_state: int = 42, top_n: int = 12
    ) -> list[dict[str, Any]]:
        """Compute model-agnostic permutation importance on the held-out test split."""
        if X_test.empty or X_test.shape[1] == 0:
            return []
        scoring = "f1_weighted" if task == "classification" else "r2"
        try:
            perm = permutation_importance(pipeline, X_test, y_test, n_repeats=5, random_state=random_state, scoring=scoring, n_jobs=1)
        except Exception:
            return []
        rows = [{"feature": str(col), "importance_mean": round(float(m), 4), "importance_std": round(float(s), 4)} for col, m, s in zip(X_test.columns, perm.importances_mean, perm.importances_std)]
        rows.sort(key=lambda r: r["importance_mean"], reverse=True)
        return rows[:top_n]

    def _assemble_result(
        self,
        task: str, target: str, best_name: str, sort_col: str, best_score: float,
        X: pd.DataFrame, X_train: pd.DataFrame, X_test: pd.DataFrame, y_test: np.ndarray,
        best_pipe: Pipeline, best_preds: np.ndarray, num_cols: list[str], cat_cols: list[str],
        dt_sources: list[str], dropped_auto: list[str], leaderboard: list[dict[str, Any]],
        class_names: list[str], split_strategy: str, perm_imp: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Package trained model leaderboard, evaluation diagnostics, and metadata."""
        return {
            "task": task, "target": target, "best_model_name": best_name, "primary_metric_name": sort_col,
            "primary_metric_value": round(best_score, 4), "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
            "split_strategy": split_strategy, "feature_count": int(X.shape[1]), "feature_columns": [str(c) for c in X.columns],
            "numeric_features": [str(c) for c in num_cols], "categorical_features": [str(c) for c in cat_cols],
            "datetime_source_columns": dt_sources, "dropped_auto": dropped_auto, "leaderboard": leaderboard,
            "feature_importance": self._extract_feature_importance(best_pipe),
            "permutation_importance": perm_imp,
            "evaluation": self._build_evaluation_payload(task, best_pipe, X_test, y_test, best_preds, class_names),
            "label_classes": class_names, "feature_meta": self._build_feature_meta(X, num_cols),
        }

    def build(
        self,
        df: pd.DataFrame,
        target: str,
        test_size: float = 0.2,
        exclude_cols: list[str] | None = None,
        cv_folds: int = 5,
        tune: bool = False,
        time_col: str | None = None,
        balance_classes: bool = False,
        random_state: int = 42,
    ) -> dict[str, Any]:
        """Train and benchmark candidate models, returning leaderboard and diagnostics."""
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found.")
        work_df = df.dropna(subset=[target]).copy()
        if len(work_df) < 20 or work_df[target].nunique(dropna=True) < 2:
            raise ValueError(f"Need >= 20 non-null rows and >= 2 distinct values for '{target}'.")
        task = self._infer_task(work_df[target])
        dt_sources = [str(c) for c in work_df.columns if c not in (set(exclude_cols or []) | {target}) and pd.api.types.is_datetime64_any_dtype(work_df[c])]
        X, dropped_auto = self._prepare_features(work_df, target, exclude_cols)
        if X.shape[1] == 0:
            raise ValueError("No usable feature columns remained.")
        X, y, class_names, stratify_arg = self._prepare_target(work_df, target, X, task)
        X_train, X_test, y_train, y_test, split_strategy = self._split_train_test(work_df, X, y, test_size, stratify_arg, time_col, random_state)
        if task == "classification" and len(np.unique(y_train)) < 2:
            raise ValueError("Training split contains fewer than 2 target classes; add more samples per class.")
        num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])]
        cat_cols = [c for c in X.columns if c not in num_cols]
        X_train, X_test = self._normalize_frame_dtypes(X_train, num_cols, cat_cols), self._normalize_frame_dtypes(X_test, num_cols, cat_cols)
        preprocessor, cv_splitter = self._build_preprocessor(num_cols, cat_cols), self._make_cv_splitter(task, y_train, cv_folds, random_state)
        leaderboard, best_score, best_name, best_pipe, best_preds = [], -float("inf"), "", None, None
        for name, (est, grid) in self._candidate_models(task, random_state, balance_classes=balance_classes).items():
            fitted, preds, row, primary = self._fit_and_score_candidate(name, Pipeline([("preprocessor", preprocessor), ("model", est)]), grid, X_train, y_train, X_test, y_test, task, class_names, cv_splitter, tune, random_state)
            leaderboard.append(row)
            if primary > best_score:
                best_score, best_name, best_pipe, best_preds = primary, name, fitted, preds
        sort_col = "F1 (Weighted)" if task == "classification" else "R2"
        leaderboard.sort(key=lambda r: r[sort_col], reverse=True)
        assert best_pipe is not None and best_preds is not None
        self.best_pipeline = best_pipe
        perm_imp = self.compute_permutation_importance(best_pipe, X_test, y_test, task, random_state)
        self.last_result = self._assemble_result(task, target, best_name, sort_col, best_score, X, X_train, X_test, y_test, best_pipe, best_preds, num_cols, cat_cols, dt_sources, dropped_auto, leaderboard, class_names, split_strategy, perm_imp)
        if self.security:
            self.security.log_event("model_train", f"Trained {task} on '{target}'; best={best_name} ({sort_col}={best_score:.4f})")
        return self.last_result

    def explain_single(self, inputs: dict[str, Any], top_n: int = 8) -> list[dict[str, Any]]:
        """Estimate local feature contributions by comparing against training baseline defaults."""
        if self.best_pipeline is None or self.last_result is None:
            return []
        baseline = {m["name"]: m["default"] for m in self.last_result["feature_meta"]}
        base_score = self._scalar_score(inputs)
        rows: list[dict[str, Any]] = []
        for col, base_val in baseline.items():
            if col not in inputs:
                continue
            perturbed = dict(inputs)
            perturbed[col] = base_val
            delta = base_score - self._scalar_score(perturbed)
            rows.append({"feature": col, "contribution": round(float(delta), 4), "value": str(inputs[col])})
        rows.sort(key=lambda r: abs(r["contribution"]), reverse=True)
        return rows[:top_n]

    def _scalar_score(self, inputs: dict[str, Any]) -> float:
        """Return scalar probability (class 1) or numeric prediction for local explanation."""
        row_df = self._normalize_frame_dtypes(
            pd.DataFrame([inputs])[self.last_result["feature_columns"]],
            self.last_result.get("numeric_features", []),
            self.last_result.get("categorical_features", []),
        )
        if self.last_result["task"] == "classification" and hasattr(self.best_pipeline, "predict_proba"):
            probs = self.best_pipeline.predict_proba(row_df)[0]
            return float(probs[1] if len(probs) == 2 else np.max(probs))
        return float(self.best_pipeline.predict(row_df)[0])

    def predict(self, data: dict[str, Any] | pd.DataFrame) -> dict[str, Any] | pd.DataFrame:
        """Predict from either a single feature dictionary or a batch DataFrame."""
        return self.predict_single(data) if isinstance(data, dict) else self.predict_batch(data)

    def predict_single(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Score a single user-supplied feature dictionary with confidence scores."""
        if self.best_pipeline is None or self.last_result is None:
            raise ValueError("No trained model available.")
        row_df = self._normalize_frame_dtypes(
            pd.DataFrame([inputs])[self.last_result["feature_columns"]],
            self.last_result.get("numeric_features", []),
            self.last_result.get("categorical_features", []),
        )
        pred_raw = self.best_pipeline.predict(row_df)[0]
        if self.last_result["task"] != "classification":
            return {"prediction": round(float(pred_raw), 4), "confidence": None, "probabilities": {}}
        classes = self.last_result["label_classes"]
        label = classes[int(pred_raw)] if int(pred_raw) < len(classes) else str(pred_raw)
        confidence, probabilities = None, {}
        if hasattr(self.best_pipeline, "predict_proba"):
            probs = self.best_pipeline.predict_proba(row_df)[0]
            confidence = round(float(np.max(probs)), 4)
            probabilities = {classes[i] if i < len(classes) else str(i): round(float(p), 4) for i, p in enumerate(probs)}
        return {"prediction": label, "confidence": confidence, "probabilities": probabilities}

    def predict_batch(self, df_new: pd.DataFrame) -> pd.DataFrame:
        """Score an entire DataFrame using the trained pipeline."""
        if self.best_pipeline is None or self.last_result is None:
            raise ValueError("No trained model available.")
        work = df_new.copy()
        for dt_col in self.last_result.get("datetime_source_columns", []):
            if dt_col in work.columns:
                parsed = pd.to_datetime(work[dt_col], errors="coerce")
                work[f"{dt_col}_year"], work[f"{dt_col}_month"], work[f"{dt_col}_dayofweek"] = parsed.dt.year, parsed.dt.month, parsed.dt.dayofweek
        required = self.last_result["feature_columns"]
        missing = [c for c in required if c not in work.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {', '.join(missing)}")
        feats = self._normalize_frame_dtypes(work[required], self.last_result.get("numeric_features", []), self.last_result.get("categorical_features", []))
        preds = self.best_pipeline.predict(feats)
        out, target = df_new.copy(), self.last_result["target"]
        if self.last_result["task"] == "classification":
            classes = self.last_result["label_classes"]
            out[f"predicted_{target}"] = [classes[int(p)] if int(p) < len(classes) else str(p) for p in preds]
            if hasattr(self.best_pipeline, "predict_proba"):
                out["prediction_confidence"] = np.round(np.max(self.best_pipeline.predict_proba(feats), axis=1), 4)
        else:
            out[f"predicted_{target}"] = np.round(preds.astype(float), 4)
        if self.security:
            self.security.log_event("batch_predict", f"Scored {len(out)} rows for target '{target}'")
        return out


AutoModeler = ModelBuilder


# ============================================================
# 10. REPORT GENERATOR
# ============================================================

class ReportGenerator:
    """Generates self-contained styled HTML reports without external template dependencies."""

    @staticmethod
    def _table_html(rows: list[dict[str, Any]], max_rows: int = 20) -> str:
        """Render a list of dicts as a clean HTML table."""
        if not rows:
            return "<p class='muted'>No records available.</p>"
        cols = list(rows[0].keys())
        head = "".join(f"<th>{html_lib.escape(str(c))}</th>" for c in cols)
        body = "".join(
            "<tr>" + "".join(f"<td>{html_lib.escape(str(r.get(c, '')))}</td>" for c in cols) + "</tr>"
            for r in rows[:max_rows]
        )
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    @staticmethod
    def _quality_section(quality: dict[str, Any]) -> str:
        """Build HTML section showing Data Quality score, grade badge, and dimension bars."""
        dims = [("Completeness", quality.get("completeness", 0)), ("Uniqueness", quality.get("uniqueness", 0)), ("Validity", quality.get("validity", 0)), ("Consistency", quality.get("consistency", 0))]
        bars = "".join(
            f"<div class='bar-row'><span>{n} ({v}/25)</span><div class='track'><div class='fill' style='width:{min(100, v * 4):.0f}%'></div></div></div>"
            for n, v in dims
        )
        return f"<section><h2>Data Quality Score: {quality.get('score', 0)}/100 (Grade {html_lib.escape(str(quality.get('grade', 'F')))})</h2>{bars}</section>"

    @staticmethod
    def _insights_section(report: dict[str, Any], pii: dict[str, Any] | None) -> str:
        """Build HTML section for automated insights, quality flags, and PII summary."""
        items = "".join(f"<li>{html_lib.escape(re.sub(r'[*`$]', '', i))}</li>" for i in report.get("insights", []))
        pii_note = f"<p>Unmasked PII flagged: <strong>{len(pii or {})}</strong> column(s).</p>"
        return f"<section><h2>Automated Insights & Governance</h2>{pii_note}<ul>{items}</ul></section>"

    def generate_html(
        self,
        df: pd.DataFrame,
        analysis_report: dict[str, Any],
        quality_report: dict[str, Any] | None = None,
        pii_findings: dict[str, Any] | None = None,
        model_result: dict[str, Any] | None = None,
        dataset_name: str = "FlowSight Dataset",
    ) -> str:
        """Render a complete standalone styled HTML5 report."""
        quality = quality_report or analysis_report.get("health", {})
        summary = analysis_report.get("summary", {})
        profile_html = self._table_html(analysis_report.get("profile", []), max_rows=25)
        model_html = (
            f"<section><h2>AutoML Leaderboard ({html_lib.escape(str(model_result['target']))})</h2>"
            f"<p>Best Model: <strong>{html_lib.escape(str(model_result['best_model_name']))}</strong> "
            f"({html_lib.escape(str(model_result['primary_metric_name']))} = {model_result['primary_metric_value']})</p>"
            f"{self._table_html(model_result.get('leaderboard', []))}</section>"
            if model_result else ""
        )
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        return self._assemble_html(dataset_name, ts, summary, quality, analysis_report, pii_findings, profile_html, model_html)

    def _assemble_html(
        self,
        dataset_name: str,
        timestamp: str,
        summary: dict[str, Any],
        quality: dict[str, Any],
        report: dict[str, Any],
        pii: dict[str, Any] | None,
        profile_html: str,
        model_html: str,
    ) -> str:
        """Assemble full HTML document with embedded dark-slate CSS."""
        css = (
            "body{font-family:system-ui,-apple-system,sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:2rem;line-height:1.5}"
            ".wrap{max-width:1050px;margin:auto}header{background:#1e293b;padding:1.5rem;border-radius:14px;border:1px solid #334155;margin-bottom:1.5rem}"
            "h1{margin:0 0 .3rem;color:#38bdf8}section{background:#1e293b;padding:1.25rem;border-radius:12px;border:1px solid #334155;margin-bottom:1.25rem}"
            ".kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:.8rem;margin-bottom:1.25rem}.kpi{background:#0f172a;padding:.9rem;border-radius:10px;border:1px solid #334155}"
            ".kpi strong{display:block;font-size:1.35rem;color:#f8fafc}table{width:100%;border-collapse:collapse;font-size:.88rem}th,td{padding:.5rem;border-bottom:1px solid #334155;text-align:left}"
            "th{color:#7dd3fc}.bar-row{margin:.45rem 0}.track{height:8px;background:#0f172a;border-radius:99px;overflow:hidden}.fill{height:100%;background:linear-gradient(90deg,#0ea5e9,#34d399)}"
        )
        kpis = (
            f"<div class='kpis'><div class='kpi'><span>Rows</span><strong>{summary.get('rows', 0):,}</strong></div>"
            f"<div class='kpi'><span>Columns</span><strong>{summary.get('columns', 0)}</strong></div>"
            f"<div class='kpi'><span>Missing</span><strong>{summary.get('missing_pct', 0)}%</strong></div>"
            f"<div class='kpi'><span>Duplicates</span><strong>{summary.get('duplicates', 0):,}</strong></div></div>"
        )
        return (
            f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>FlowSight Report — {html_lib.escape(dataset_name)}</title>"
            f"<style>{css}</style></head><body><div class='wrap'><header><h1>FlowSight Analysis Report</h1>"
            f"<p>Dataset: <strong>{html_lib.escape(dataset_name)}</strong> · Generated {timestamp}</p></header>"
            f"{kpis}{self._quality_section(quality)}{self._insights_section(report, pii)}"
            f"<section><h2>Column Profile</h2>{profile_html}</section>{model_html}</div></body></html>"
        )

    @staticmethod
    def generate_pipeline_script(
        dataset_name: str = "dataset.csv",
        target: str | None = None,
        cleaning_cfg: dict[str, Any] | None = None,
        exclude_cols: list[str] | None = None,
        time_col: str | None = None,
        balance_classes: bool = False,
    ) -> str:
        """Generate a reproducible standalone Python script mirroring the FlowSight workflow."""
        cfg = cleaning_cfg or {}
        clean_args = (
            f"anonymize={cfg.get('anonymize', True)!r}, mask_strategy={cfg.get('mask_strategy', 'partial')!r}, "
            f"drop_duplicates={cfg.get('drop_duplicates', True)!r}, parse_types={cfg.get('parse_types', True)!r}, "
            f"normalize_case={cfg.get('normalize_case', 'none')!r}, cap_outliers={cfg.get('handle_outliers', True)!r}, "
            f"iqr_factor={cfg.get('iqr_factor', 1.5)!r}, missing_numeric={cfg.get('missing_numeric', 'median')!r}, "
            f"missing_categorical={cfg.get('missing_categorical', 'mode')!r}"
        )
        model_block = (
            f"engine.model(target={target!r}, exclude_cols={exclude_cols or []!r}, "
            f"time_col={time_col!r}, balance_classes={balance_classes!r})\n"
            f"print('Best Model:', engine.model_result['best_model_name'], engine.model_result['primary_metric_value'])\n"
            if target else ""
        )
        return (
            '"""Reproducible FlowSight Data & ML Pipeline."""\n\n'
            "from autodata import FlowSightEngine\n\n"
            "engine = FlowSightEngine()\n"
            f"engine.load({dataset_name!r})\n"
            f"engine.clean({clean_args})\n"
            f"engine.analyze(target={target!r})\n"
            f"{model_block}"
            "engine.export('flowsight_cleaned.csv')\n"
        )


# ============================================================
# 11. DATA SCIENCE WORKBENCH MODULES
# ============================================================

class LeakageAndCollinearityGuard:
    """Detects target leakage candidates and multicollinearity (VIF) across features."""

    @staticmethod
    def check_leakage(df: pd.DataFrame, target: str) -> list[dict[str, Any]]:
        """Flag numeric or categorical columns with suspiciously deterministic target overlap."""
        if target not in df.columns or df.empty:
            return []
        flags: list[dict[str, Any]] = []
        y = df[target]
        y_is_num = pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y)
        for col in df.columns:
            if col == target:
                continue
            s = df[col]
            if y_is_num and pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                r = s.corr(pd.to_numeric(y, errors="coerce"))
                if pd.notna(r) and abs(float(r)) >= 0.95:
                    flags.append({"Column": str(col), "Signal": f"|r| = {abs(float(r)):.3f}", "Severity": "high", "Reason": "Near-linear correlation with target"})
            elif s.nunique(dropna=True) <= 25 and y.nunique(dropna=True) <= 15:
                grp = df[[col, target]].dropna().groupby(col)[target].nunique()
                if not grp.empty and (grp == 1).mean() >= 0.95 and s.nunique(dropna=True) >= 2:
                    flags.append({"Column": str(col), "Signal": f"{(grp == 1).mean() * 100:.0f}% pure groups", "Severity": "medium", "Reason": "Category nearly determines target"})
        return flags

    @staticmethod
    def compute_vif(df: pd.DataFrame, columns: list[str] | None = None) -> list[dict[str, Any]]:
        """Compute Variance Inflation Factor (VIF) for numeric columns via 1 / (1 - R^2)."""
        from sklearn.linear_model import LinearRegression

        num_df = df.select_dtypes(include=[np.number]).copy()
        num_df = num_df[[c for c in (columns or num_df.columns) if c in num_df.columns and not pd.api.types.is_bool_dtype(num_df[c])]]
        num_df = num_df.loc[:, num_df.nunique(dropna=True) > 1].dropna()
        if num_df.shape[1] < 2 or len(num_df) < 5:
            return []
        X_mat = num_df.to_numpy(dtype=float)
        rows: list[dict[str, Any]] = []
        for idx, col in enumerate(num_df.columns):
            other = np.delete(X_mat, idx, axis=1)
            r2 = float(LinearRegression().fit(other, X_mat[:, idx]).score(other, X_mat[:, idx]))
            vif = round(float(min(9999.0, 1.0 / max(1.0 - r2, 1e-4))), 2)
            rows.append({"Column": str(col), "VIF": vif, "Status": "high" if vif >= 10 else ("moderate" if vif >= 5 else "ok")})
        rows.sort(key=lambda r: r["VIF"], reverse=True)
        return rows


class HypothesisTester:
    """Runs statistical significance tests (Welch t-test, Mann-Whitney U, Chi-Square)."""

    @staticmethod
    def _test_numeric(df: pd.DataFrame, group_col: str, target_col: str, group_a: str | None, group_b: str | None) -> dict[str, Any]:
        """Compare two groups on a numeric target using Welch's t-test, Mann-Whitney U, and Cohen's d."""
        sub = df[[group_col, target_col]].dropna()
        counts = sub[group_col].astype(str).value_counts()
        if len(counts) < 2:
            raise ValueError("Need at least 2 groups with non-null target values.")
        ga = str(group_a) if group_a in counts.index else str(counts.index[0])
        gb = str(group_b) if (group_b in counts.index and str(group_b) != ga) else str([g for g in counts.index if str(g) != ga][0])
        a = pd.to_numeric(sub.loc[sub[group_col].astype(str) == ga, target_col], errors="coerce").dropna().to_numpy()
        b = pd.to_numeric(sub.loc[sub[group_col].astype(str) == gb, target_col], errors="coerce").dropna().to_numpy()
        if len(a) < 2 or len(b) < 2:
            raise ValueError("Each compared group needs at least 2 numeric observations.")
        t_stat, p_welch = scipy_stats.ttest_ind(a, b, equal_var=False)
        _, p_mw = scipy_stats.mannwhitneyu(a, b, alternative="two-sided")
        pooled_sd = np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / max(len(a) + len(b) - 2, 1))
        cohens_d = float((np.mean(a) - np.mean(b)) / (pooled_sd or 1.0))
        return {
            "test_type": "Numeric (Welch t-test & Mann-Whitney U)", "group_a": ga, "group_b": gb,
            "n_a": int(len(a)), "n_b": int(len(b)), "mean_a": round(float(np.mean(a)), 4), "mean_b": round(float(np.mean(b)), 4),
            "t_stat": round(float(t_stat), 4), "p_value": round(float(p_welch), 6), "mann_whitney_p": round(float(p_mw), 6),
            "effect_size_name": "Cohen's d", "effect_size": round(cohens_d, 4), "significant": bool(p_welch < 0.05),
        }

    @staticmethod
    def _test_categorical(df: pd.DataFrame, group_col: str, target_col: str) -> dict[str, Any]:
        """Test association between two categorical columns using Chi-Square and Cramer's V."""
        ct = pd.crosstab(df[group_col].astype(str), df[target_col].astype(str))
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            raise ValueError("Contingency table needs at least 2 rows and 2 columns.")
        chi2, p_val, dof, _ = scipy_stats.chi2_contingency(ct)
        n = int(ct.to_numpy().sum())
        cramers_v = float(np.sqrt(chi2 / max(n * (min(ct.shape) - 1), 1)))
        return {
            "test_type": "Categorical (Chi-Square)", "chi2": round(float(chi2), 4), "dof": int(dof),
            "p_value": round(float(p_val), 6), "effect_size_name": "Cramer's V",
            "effect_size": round(cramers_v, 4), "significant": bool(p_val < 0.05), "contingency": ct,
        }

    def compare_groups(
        self, df: pd.DataFrame, group_col: str, target_col: str, group_a: str | None = None, group_b: str | None = None
    ) -> dict[str, Any]:
        """Run parametric/non-parametric or Chi-Square hypothesis test based on target type."""
        if group_col not in df.columns or target_col not in df.columns:
            raise ValueError("Both group_col and target_col must exist in DataFrame.")
        s = df[target_col]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.nunique(dropna=True) > 5:
            return self._test_numeric(df, group_col, target_col, group_a, group_b)
        return self._test_categorical(df, group_col, target_col)


class UnsupervisedLab:
    """Provides Isolation Forest anomaly detection and K-Means segmentation with PCA."""

    @staticmethod
    def _encode_features(df: pd.DataFrame, max_rows: int = 5000) -> tuple[pd.DataFrame, np.ndarray]:
        """Preprocess numeric and low-cardinality categorical columns into scaled matrix."""
        work = df.head(max_rows).copy()
        num_cols = [c for c in work.columns if pd.api.types.is_numeric_dtype(work[c]) and not pd.api.types.is_bool_dtype(work[c])]
        cat_cols = [c for c in work.columns if c not in num_cols and 2 <= work[c].nunique(dropna=True) <= 20]
        if not num_cols and not cat_cols:
            raise ValueError("No usable numeric or categorical features for unsupervised modeling.")
        work = ModelBuilder._normalize_frame_dtypes(work, num_cols, cat_cols)
        prep = ModelBuilder._build_preprocessor(num_cols, cat_cols)
        return work, prep.fit_transform(work[num_cols + cat_cols])

    def detect_anomalies(self, df: pd.DataFrame, contamination: float = 0.05, random_state: int = 42) -> dict[str, Any]:
        """Score multivariate anomalies using IsolationForest."""
        work, X_mat = self._encode_features(df)
        iso = IsolationForest(contamination=contamination, random_state=random_state, n_jobs=1)
        preds = iso.fit_predict(X_mat)
        scores = -iso.decision_function(X_mat)
        out = work.copy()
        out["anomaly_score"] = np.round(scores, 4)
        out["is_anomaly"] = preds == -1
        anomalies = out[out["is_anomaly"]].sort_values("anomaly_score", ascending=False)
        return {"total_rows": len(out), "anomaly_count": int(len(anomalies)), "anomaly_pct": round(100.0 * len(anomalies) / max(len(out), 1), 2), "anomalies": anomalies}

    def segment_clusters(self, df: pd.DataFrame, n_clusters: int = 4, random_state: int = 42) -> dict[str, Any]:
        """Segment records with KMeans, returning silhouette score, PCA 2D coords, and personas."""
        work, X_mat = self._encode_features(df)
        k = max(2, min(n_clusters, len(work) - 1))
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X_mat)
        sil = round(float(silhouette_score(X_mat, labels)), 4) if len(set(labels)) > 1 and len(work) > k else 0.0
        coords = PCA(n_components=min(2, X_mat.shape[1]), random_state=random_state).fit_transform(X_mat)
        labeled = work.copy()
        labeled["cluster"] = [f"Cluster {c}" for c in labels]
        num_cols = [c for c in work.columns if pd.api.types.is_numeric_dtype(work[c]) and not pd.api.types.is_bool_dtype(work[c])]
        summary = labeled.groupby("cluster")[num_cols[:6]].mean().round(2).reset_index() if num_cols else labeled.groupby("cluster").size().reset_index(name="count")
        summary["size"] = labeled.groupby("cluster").size().reindex(summary["cluster"]).to_numpy()
        pca_df = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1] if coords.shape[1] > 1 else 0.0, "Cluster": labeled["cluster"]})
        return {"n_clusters": k, "silhouette": sil, "summary": summary, "pca_df": pca_df, "labeled_df": labeled}


class FeatureAndSQLWorkbench:
    """In-memory SQLite query runner and feature engineering transformer."""

    FORBIDDEN_SQL = re.compile(r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA)\b", re.IGNORECASE)

    def run_sql(self, df: pd.DataFrame, query: str, table_name: str = "data") -> pd.DataFrame:
        """Execute a read-only SELECT/WITH SQL query against df in an ephemeral :memory: SQLite DB."""
        q = query.strip().rstrip(";")
        if not q.lower().startswith(("select", "with")) or self.FORBIDDEN_SQL.search(q):
            raise ValueError("Only read-only SELECT / WITH queries are permitted.")
        conn = sqlite3.connect(":memory:")
        try:
            df.to_sql(table_name, conn, index=False, if_exists="replace")
            return pd.read_sql_query(q, conn)
        finally:
            conn.close()

    @staticmethod
    def apply_transform(
        df: pd.DataFrame, op: str, col_a: str, col_b: str | None = None, new_col: str | None = None, bins: int = 4
    ) -> pd.DataFrame:
        """Create an engineered feature via log1p, zscore, ratio, diff, or quantile_bin."""
        if col_a not in df.columns:
            raise ValueError(f"Column '{col_a}' not found.")
        out = df.copy()
        a = pd.to_numeric(out[col_a], errors="coerce")
        target_name = (new_col or f"{col_a}_{op}").strip()
        if op == "log1p":
            out[target_name] = np.log1p(np.clip(a, 0.0, None))
        elif op == "zscore":
            out[target_name] = (a - a.mean()) / (a.std(ddof=0) or 1.0)
        elif op == "quantile_bin":
            out[target_name] = pd.qcut(a, q=max(2, bins), duplicates="drop").astype(str)
        elif op in ("ratio", "diff"):
            if not col_b or col_b not in df.columns:
                raise ValueError("Second column col_b required for ratio/diff.")
            b = pd.to_numeric(out[col_b], errors="coerce")
            out[target_name] = (a / b.replace(0, np.nan)) if op == "ratio" else (a - b)
        else:
            raise ValueError(f"Unsupported transform op: {op}")
        return out


# ============================================================
# 12. MAIN ORCHESTRATOR — One-Line Pipeline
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

    def __init__(self, key: bytes | str | None = None, log_file: str | None = None) -> None:
        """Initialize all FlowSight subsystems with shared SecurityManager."""
        self.security = SecurityManager(key=key, log_file=log_file)
        self.quality_scorer = DataQualityScorer()
        self.schema_validator = SchemaValidator()
        self.cleaner = DataCleaner(security=self.security)
        self.analyzer = DataAnalyzer(security=self.security, quality_scorer=self.quality_scorer)
        self.drift_detector = DriftDetector()
        self.privacy = PrivacyEnhancer()
        self.transfer = DataTransfer(security=self.security)
        self.modeler = ModelBuilder(security=self.security)
        self.reporter = ReportGenerator()
        self.leakage_guard = LeakageAndCollinearityGuard()
        self.hypothesis = HypothesisTester()
        self.unsupervised = UnsupervisedLab()
        self.workbench = FeatureAndSQLWorkbench()
        self.df: pd.DataFrame | None = None
        self.report: dict[str, Any] | None = None
        self.model_result: dict[str, Any] | None = None
        self.pii_findings: dict[str, dict[str, Any]] | None = None
        self.last_export_path: str | None = None
        self.bundle: list[dict[str, Any]] = []

    def load_file(self, uploaded_file: Any, filename: str) -> pd.DataFrame:
        """Load file-like upload into engine and return DataFrame."""
        df = self.transfer.load(uploaded_file, filename=filename)
        self.df, self.report, self.model_result = df, None, None
        self.pii_findings = self.security.detect_pii(df)
        return df

    def load_bundle(
        self,
        sources: list[Any],
        combine: bool = False,
        passphrase: str | None = None,
        key: bytes | None = None,
    ) -> list[dict[str, Any]]:
        """Load multiple files, ZIP archives, and/or folders into self.bundle."""
        entries = self.transfer.load_many(sources, passphrase=passphrase, key=key)
        self.bundle = entries
        valid = [e for e in entries if e.get("df") is not None]
        if valid:
            active = self.transfer.combine_tables(valid) if combine and len(valid) > 1 else valid[0]["df"].copy()
            self.df, self.report, self.model_result = active, None, None
            self.pii_findings = self.security.detect_pii(active)
        return entries

    def inspect_bundle(self, entries: list[dict[str, Any]] | None = None) -> pd.DataFrame:
        """Run quality scoring and PII scan across every table in a loaded bundle."""
        rows: list[dict[str, Any]] = []
        for item in entries if entries is not None else self.bundle:
            df_item = item.get("df")
            if df_item is None:
                rows.append({"File": item["name"], "Folder": item["folder"], "Archive": item["archive"], "Format": item["format"], "Rows": 0, "Cols": 0, "Missing %": None, "Score": None, "Grade": "-", "PII Cols": 0, "Status": f"Error: {item['error']}"})
                continue
            q = self.quality_scorer.score(df_item)
            pii = self.security.detect_pii(df_item)
            miss_pct = round(100.0 * int(df_item.isna().sum().sum()) / max(df_item.shape[0] * df_item.shape[1], 1), 1)
            rows.append({"File": item["name"], "Folder": item["folder"], "Archive": item["archive"], "Format": item["format"], "Rows": len(df_item), "Cols": len(df_item.columns), "Missing %": miss_pct, "Score": q["score"], "Grade": q["grade"], "PII Cols": len(pii), "Status": "OK"})
        return pd.DataFrame(rows)

    def load(
        self,
        source: str | os.PathLike[str] | pd.DataFrame | Any,
        filename: str | None = None,
        passphrase: str | None = None,
        key: bytes | None = None,
    ) -> FlowSightEngine:
        """Load dataset from path, file-like object, or DataFrame."""
        if isinstance(source, pd.DataFrame):
            self.df = source.copy()
            self.security.log_event("file_load", f"Loaded in-memory DataFrame ({len(self.df)} rows)")
        else:
            self.df = self.transfer.load(source, filename=filename, passphrase=passphrase, key=key)
        self.report, self.model_result = None, None
        self.pii_findings = self.security.detect_pii(self.df)
        return self

    def clean(
        self, anonymize: bool = True, mask_strategy: str = "partial", columns: list[str] | None = None, **cleaner_kwargs: Any
    ) -> FlowSightEngine:
        """Run automated cleaning and mask detected PII columns."""
        if self.df is None:
            raise ValueError("No dataset loaded. Call load() first.")
        cleaned = self.cleaner.clean(self.df, **cleaner_kwargs)
        detected = self.security.detect_pii(cleaned)
        if anonymize and detected:
            cols = [c for c in (columns or list(detected.keys())) if c in detected]
            if cols:
                cleaned = self.security.mask_pii(cleaned, pii_report=detected, strategy=mask_strategy, columns=cols)
                detected = {k: v for k, v in detected.items() if k not in cols}
        self.df, self.pii_findings = cleaned, detected
        return self

    def score_quality(self) -> dict[str, Any]:
        """Return DataQualityScorer result for active DataFrame."""
        if self.df is None:
            raise ValueError("No dataset loaded. Call load() first.")
        return self.quality_scorer.score(self.df)

    def validate_schema(self, rules: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Validate active DataFrame against column schema rules."""
        if self.df is None:
            raise ValueError("No dataset loaded. Call load() first.")
        return self.schema_validator.validate(self.df, rules)

    def analyze(self, target: str | None = None) -> FlowSightEngine:
        """Analyze active DataFrame and populate self.report."""
        if self.df is None:
            raise ValueError("No dataset loaded. Call load() first.")
        self.report = self.analyzer.analyze(self.df, target=target)
        return self

    def detect_drift(self, reference_df: pd.DataFrame, columns: list[str] | None = None) -> dict[str, Any]:
        """Compute PSI drift between reference_df and active DataFrame."""
        if self.df is None:
            raise ValueError("No dataset loaded. Call load() first.")
        return self.drift_detector.detect(reference_df, self.df, columns=columns)

    def enhance_privacy(self, quasi_identifiers: list[str], k: int = 5) -> dict[str, Any]:
        """Compute SHA-256 fingerprint and k-anonymity diagnostics for active DataFrame."""
        if self.df is None:
            raise ValueError("No dataset loaded. Call load() first.")
        res = self.privacy.check_k_anonymity(self.df, quasi_identifiers=quasi_identifiers, k=k)
        res["fingerprint"] = self.privacy.fingerprint(self.df)
        return res

    def model(
        self,
        target: str,
        test_size: float = 0.2,
        exclude_cols: list[str] | None = None,
        cv_folds: int = 5,
        tune: bool = False,
        time_col: str | None = None,
        balance_classes: bool = False,
        random_state: int = 42,
    ) -> FlowSightEngine:
        """Train and benchmark AutoML models on the active DataFrame."""
        if self.df is None:
            raise ValueError("No dataset loaded. Call load() first.")
        self.model_result = self.modeler.build(
            self.df, target=target, test_size=test_size, exclude_cols=exclude_cols, cv_folds=cv_folds, tune=tune, time_col=time_col, balance_classes=balance_classes, random_state=random_state
        )
        return self

    def generate_report(self, dataset_name: str = "FlowSight Dataset") -> str:
        """Generate standalone HTML report from current engine state."""
        if self.df is None:
            raise ValueError("No dataset loaded. Call load() first.")
        rep = self.report or self.analyzer.analyze(self.df)
        return self.reporter.generate_html(
            self.df, rep, quality_report=rep["health"], pii_findings=self.pii_findings, model_result=self.model_result, dataset_name=dataset_name
        )

    def export(
        self, destination: str | os.PathLike[str], encrypt: bool = False, passphrase: str | None = None, key: bytes | None = None
    ) -> FlowSightEngine:
        """Export active DataFrame to destination path with optional encryption."""
        if self.df is None:
            raise ValueError("No dataset loaded. Call load() first.")
        self.last_export_path = self.transfer.export(self.df, destination=destination, encrypt=encrypt, passphrase=passphrase, key=key)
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
        """Execute load -> clean -> analyze -> optional model -> optional export end-to-end."""
        self.load(source).clean(anonymize=anonymize, mask_strategy=mask_strategy, **cleaner_kwargs).analyze(target=target)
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


# ============================================================
# SAMPLE DATASETS & CLI DEMO
# ============================================================

def _generate_saas_churn(rng: np.random.Generator) -> pd.DataFrame:
    """Generate synthetic SaaS churn classification dataset."""
    n = 500
    plans = rng.choice(["Starter", "Growth", "Enterprise"], size=n, p=[0.45, 0.35, 0.20])
    tenure = rng.integers(1, 48, size=n)
    spend = np.where(plans == "Starter", rng.normal(29, 6, n), np.where(plans == "Growth", rng.normal(99, 18, n), rng.normal(349, 55, n))).clip(15, 600)
    tickets, usage = rng.poisson(2.2, n), rng.normal(68, 18, n).clip(5, 100)
    prob = 1 / (1 + np.exp(-(-1.1 - 0.04 * tenure + 0.35 * tickets - 0.03 * usage)))
    return pd.DataFrame({
        "account_id": [f"ACC-{1000 + i}" for i in range(n)], "plan_tier": plans, "tenure_months": tenure,
        "monthly_spend_usd": np.round(spend, 2), "support_tickets_90d": tickets, "weekly_active_score": np.round(usage, 1),
        "auto_renew": rng.choice([True, False], size=n, p=[0.78, 0.22]), "churned": (rng.random(n) < prob).astype(int),
    })


def _generate_retail_revenue(rng: np.random.Generator) -> pd.DataFrame:
    """Generate synthetic retail store revenue regression dataset."""
    n = 450
    tier = rng.choice(["Flagship", "Urban", "Suburban"], size=n, p=[0.25, 0.45, 0.30])
    ad_spend, traffic = rng.uniform(500, 8000, n), rng.integers(120, 1800, n)
    disc = rng.choice([0, 5, 10, 15, 20], size=n, p=[0.30, 0.25, 0.25, 0.12, 0.08])
    boost = np.where(tier == "Flagship", 4200, np.where(tier == "Urban", 2100, 900))
    rev = (1800 + boost + 2.4 * ad_spend + 5.2 * traffic - 95.0 * disc + rng.normal(0, 850, n)).clip(1200, None)
    return pd.DataFrame({
        "store_id": [f"STR-{100 + (i % 45)}" for i in range(n)], "report_date": pd.date_range("2025-01-01", periods=n, freq="D"),
        "store_tier": tier, "region": rng.choice(["North", "South", "East", "West"], size=n),
        "ad_spend_usd": np.round(ad_spend, 2), "foot_traffic": traffic, "discount_pct": disc, "daily_revenue_usd": np.round(rev, 2),
    })


def generate_sample_dataset(kind: str = "ecommerce_messy") -> pd.DataFrame:
    """Generate built-in realistic datasets for instant demos and testing."""
    rng = np.random.default_rng(42)
    if kind == "retail_revenue":
        return _generate_retail_revenue(rng)
    if kind == "saas_churn":
        return _generate_saas_churn(rng)
    n = 400
    sessions, cart_adds = rng.integers(1, 25, n), rng.integers(0, 8, n)
    spend = np.clip(18 + sessions * 4.5 + cart_adds * 14.0 + rng.normal(0, 12, n), 8, 350)
    spend[rng.choice(n, size=8, replace=False)] *= 5.5
    df = pd.DataFrame({
        "order_id": [f"ORD-{5000 + i}" for i in range(n)],
        "customer_email": [f"shopper{i}@example.com" for i in range(n)],
        "phone_number": [f"555-{100 + (i % 899):03d}-{1000 + (i * 7 % 8999):04d}" for i in range(n)],
        "order_date": [d.strftime("%Y-%m-%d") for d in pd.date_range("2025-01-01", periods=n, freq="6h")],
        "channel": rng.choice(["Organic ", "Paid Search", " social", "Email", "Direct"], size=n),
        "device": rng.choice(["desktop", "mobile", "tablet"], size=n, p=[0.52, 0.40, 0.08]),
        "region": rng.choice(["North America", "Europe", "APAC", "LATAM"], size=n, p=[0.45, 0.28, 0.20, 0.07]),
        "sessions_count": sessions, "cart_adds": cart_adds,
        "order_total": [f"${val:,.2f}" for val in spend], "converted": (cart_adds > 0).astype(int),
    })
    df.loc[rng.choice(n, 24, replace=False), "region"] = np.nan
    df.loc[rng.choice(n, 15, replace=False), "channel"] = "N/A"
    df.loc[rng.choice(n, 12, replace=False), "order_total"] = "-"
    return pd.concat([df, df.iloc[:10]], ignore_index=True)


def run_demo_pipeline() -> dict[str, Any]:
    """Run an end-to-end in-memory FlowSight demo pipeline on generated messy data."""
    raw = generate_sample_dataset("ecommerce_messy")
    engine = FlowSightEngine()
    summary = engine.full_pipeline(raw, target="converted", normalize_case="title")
    html_out = engine.generate_report("ecommerce_messy_demo")
    return {
        "rows": len(summary["df"]),
        "quality_grade": summary["report"]["health"]["grade"],
        "quality_score": summary["report"]["health"]["score"],
        "best_model": summary["model_result"]["best_model_name"],
        "html_length": len(html_out),
    }


if __name__ == "__main__":
    demo_result = run_demo_pipeline()
    print("FlowSight CLI Demo Completed:", demo_result)
