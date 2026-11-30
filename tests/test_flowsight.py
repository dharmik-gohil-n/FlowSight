"""Comprehensive acceptance and unit tests for FlowSight (unittest & pytest compatible)."""

from __future__ import annotations

import ast
import io
import os
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from autodata import (  # noqa: E402
    AutoDataTool,
    DataQualityScorer,
    DriftDetector,
    FlowSightEngine,
    PrivacyEnhancer,
    ReportGenerator,
    SchemaValidator,
    SecurityManager,
    generate_sample_dataset,
    run_demo_pipeline,
)


class TestSecurityAndPrivacy(unittest.TestCase):
    """Tests for SecurityManager and PrivacyEnhancer."""

    def test_pii_detection_masking_and_preview(self) -> None:
        """Verify regex/heuristic PII detection, masking strategies, and preview."""
        df = generate_sample_dataset("ecommerce_messy")
        sec = SecurityManager()
        findings = sec.detect_pii(df)
        self.assertIn("customer_email", findings)
        self.assertIn("phone_number", findings)
        self.assertEqual(findings["customer_email"]["type"], "email")

        preview = sec.preview_masking(df, findings, strategy="partial", rows=3)
        self.assertEqual(len(preview), 3)
        self.assertIn("customer_email (masked)", preview.columns)

        masked = sec.mask_pii(df, findings, strategy="partial", columns=["customer_email"])
        self.assertTrue(all("***@" in str(v) for v in masked["customer_email"].dropna()))
        self.assertEqual(masked["phone_number"].iloc[0], df["phone_number"].iloc[0])

        hashed = sec.mask_pii(df, findings, strategy="hash", columns=["phone_number"])
        self.assertTrue(all(str(v).startswith("anon_") for v in hashed["phone_number"].dropna()))

    def test_encrypt_decrypt_roundtrip_and_optional_log_file(self) -> None:
        """Verify Fernet key/passphrase encryption round-trip and optional audit file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = os.path.join(tmpdir, "audit_log.txt")
            sec = SecurityManager(log_file=log_path)
            payload = b"FlowSight confidential export"

            enc_pass, key_none = sec.encrypt_bytes(payload, passphrase="strong-passphrase")
            self.assertIsNone(key_none)
            self.assertTrue(enc_pass.startswith(b"FSENC1"))
            self.assertEqual(sec.decrypt_bytes(enc_pass, passphrase="strong-passphrase"), payload)

            enc_key, key = sec.encrypt_bytes(payload)
            self.assertIsNotNone(key)
            self.assertEqual(sec.decrypt_bytes(enc_key, key=key), payload)
            self.assertTrue(os.path.exists(log_path))

    def test_privacy_enhancer_k_anonymity_laplace_and_fingerprint(self) -> None:
        """Verify k-anonymity check, Laplace noise injection, and SHA-256 fingerprint."""
        priv = PrivacyEnhancer()
        df = pd.DataFrame({
            "zip": ["10001"] * 5 + ["10002"] * 2,
            "age_group": ["30-39"] * 5 + ["40-49"] * 2,
            "spend": [100.0, 120.0, 110.0, 130.0, 115.0, 200.0, 210.0],
        })
        res_fail = priv.check_k_anonymity(df, ["zip", "age_group"], k=5)
        self.assertFalse(res_fail["satisfies_k"])
        self.assertEqual(res_fail["violating_rows"], 2)

        res_pass = priv.check_k_anonymity(df.iloc[:5], ["zip", "age_group"], k=5)
        self.assertTrue(res_pass["satisfies_k"])

        noisy = priv.add_laplace_noise(df, ["spend"], epsilon=1.0, random_state=42)
        self.assertFalse(noisy["spend"].equals(df["spend"]))
        self.assertEqual(priv.fingerprint(df), priv.fingerprint(df.copy()))


class TestCleaningQualitySchemaAndDrift(unittest.TestCase):
    """Tests for DataCleaner idempotency, DataQualityScorer, SchemaValidator, DriftDetector."""

    def test_cleaning_idempotency_and_quality_grades(self) -> None:
        """Cleaning twice produces identical output; bad data grades < C while clean grades >= B."""
        engine = FlowSightEngine()
        raw = generate_sample_dataset("ecommerce_messy")
        bad_df = pd.DataFrame({
            "const_col": [1] * 20,
            "price": ["$10.00"] * 10 + ["NA"] * 10,
            "missing_col": [np.nan] * 16 + ["x"] * 4,
        })
        bad_df = pd.concat([bad_df, bad_df], ignore_index=True)

        bad_score = DataQualityScorer().score(bad_df)
        self.assertLess(bad_score["score"], 70.0)
        self.assertIn(bad_score["grade"], ("D", "F"))

        cleaned_once = engine.cleaner.clean(raw, normalize_case="title")
        cleaned_twice = engine.cleaner.clean(cleaned_once, normalize_case="title")
        pd.testing.assert_frame_equal(cleaned_once, cleaned_twice)

        clean_score = DataQualityScorer().score(cleaned_once)
        self.assertGreaterEqual(clean_score["score"], 80.0)
        self.assertIn(clean_score["grade"], ("A", "B"))

    def test_schema_validator_pass_and_fail(self) -> None:
        """Verify SchemaValidator detects dtype, nullability, range, and regex violations."""
        validator = SchemaValidator()
        df = pd.DataFrame({
            "age": [25, 35, 45],
            "email": ["a@example.com", "b@example.com", "c@example.com"],
        })
        rules = {
            "age": {"dtype": "numeric", "nullable": False, "min": 18, "max": 99},
            "email": {"dtype": "string", "nullable": False, "regex": r"^[^@]+@[^@]+\.[^@]+$"},
        }
        self.assertTrue(validator.validate(df, rules)["valid"])

        bad_df = pd.DataFrame({"age": [12, None, 150], "email": ["a@example.com", "invalid", "c@example.com"]})
        fail_res = validator.validate(bad_df, rules)
        self.assertFalse(fail_res["valid"])
        self.assertGreaterEqual(len(fail_res["violations"]), 4)

    def test_drift_detector_psi(self) -> None:
        """Verify PSI is near zero for same distribution and significant for shifted data."""
        rng = np.random.default_rng(42)
        ref = pd.DataFrame({"val": rng.normal(50, 5, 500), "cat": rng.choice(["A", "B"], 500)})
        shifted = pd.DataFrame({"val": rng.normal(75, 5, 500), "cat": rng.choice(["A", "C"], 500)})
        det = DriftDetector()
        same_res = det.detect(ref, ref.copy())
        self.assertLess(same_res["max_psi"], 0.05)

        drift_res = det.detect(ref, shifted)
        self.assertGreaterEqual(drift_res["max_psi"], 0.25)
        self.assertIn("val", drift_res["drifted_columns"])


class TestAutoModelerAndReporting(unittest.TestCase):
    """Tests for ModelBuilder, ReportGenerator, and FlowSightEngine."""

    def test_classification_with_tuning_and_predict(self) -> None:
        """Verify ModelBuilder supports RandomizedSearchCV tuning and unified predict()."""
        engine = FlowSightEngine()
        df = generate_sample_dataset("saas_churn")
        res = engine.modeler.build(df, target="churned", test_size=0.2, cv_folds=3, tune=True)
        self.assertEqual(res["task"], "classification")
        self.assertIn("roc_curve", res["evaluation"])

        sample_row = {m["name"]: m["default"] for m in res["feature_meta"]}
        single = engine.modeler.predict(sample_row)
        self.assertIn(single["prediction"], res["label_classes"])
        self.assertIsNotNone(single["confidence"])

        batch = engine.modeler.predict(df.drop(columns=["churned"]).head(10))
        self.assertIn("predicted_churned", batch.columns)

    def test_cli_demo_and_standalone_html_report(self) -> None:
        """Verify python autodata.py demo pipeline and standalone HTML report generation."""
        demo_summary = run_demo_pipeline()
        self.assertGreater(demo_summary["rows"], 300)
        self.assertGreater(demo_summary["html_length"], 500)

        raw = generate_sample_dataset("ecommerce_messy")
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(tmpdir, "in.csv")
            out = os.path.join(tmpdir, "out.csv")
            raw.to_csv(src, index=False)
            engine = AutoDataTool(key="test-secret")
            res = engine.full_pipeline(src, target="converted", export_path=out, encrypt=True)
            html_report = engine.generate_report("Test Report")
            self.assertTrue(os.path.exists(res["export_path"]))
            self.assertIn("<!DOCTYPE html>", html_report)
            self.assertIn("<style>", html_report)
            self.assertNotIn("cdn.", html_report)

    def test_multi_zip_xlsx_csv_and_folder_scanning(self) -> None:
        """Verify loading and checking multiple ZIP archives, XLSX/CSV files, and folders."""
        engine = FlowSightEngine()
        df_a = pd.DataFrame({"id": [1, 2], "email": ["a@example.com", "b@example.com"], "amount": [10.0, 20.0]})
        df_b = pd.DataFrame({"id": [3, 4], "email": ["c@example.com", "d@example.com"], "amount": [30.0, 40.0]})
        xlsx_bytes = engine.transfer.to_bytes(df_b, fmt="xlsx")

        with tempfile.TemporaryDirectory() as tmpdir:
            zip1_path = os.path.join(tmpdir, "batch1.zip")
            with zipfile.ZipFile(zip1_path, "w") as zf:
                zf.writestr("jan/orders.csv", df_a.to_csv(index=False))
                zf.writestr("jan/orders.xlsx", xlsx_bytes)
                zf.writestr("__MACOSX/._orders.csv", "junk")

            zip2_buf = io.BytesIO()
            with zipfile.ZipFile(zip2_buf, "w") as zf:
                zf.writestr("feb/more_orders.csv", df_b.to_csv(index=False))
            zip2_buf.seek(0)
            zip2_buf.name = "batch2.zip"

            sub_dir = os.path.join(tmpdir, "local_folder", "nested")
            os.makedirs(sub_dir, exist_ok=True)
            df_a.to_csv(os.path.join(sub_dir, "local.csv"), index=False)

            entries = engine.load_bundle([zip1_path, zip2_buf, os.path.join(tmpdir, "local_folder")])
            self.assertEqual(len(entries), 4)
            manifest = engine.inspect_bundle(entries)
            self.assertEqual(len(manifest), 4)
            self.assertTrue(all(status == "OK" for status in manifest["Status"]))
            self.assertTrue(all(cnt >= 1 for cnt in manifest["PII Cols"]))

            combined = engine.transfer.combine_tables(entries)
            self.assertEqual(len(combined), 8)
            self.assertIn("_source_file", combined.columns)

    def test_qa_edge_cases_codes_percentages_psi_empty_and_sql(self) -> None:
        """Verify leading-zero preservation, % scaling, dirty PSI, 0-row profile, and SQL I/O."""
        engine = FlowSightEngine()
        df = pd.DataFrame({
            "zip_code": ["02138", "02139", "10001", "07030"],
            "phone": ["5551234567", "5552345678", "5553456789", "5554567890"],
            "discount_pct": ["10%", "20%", "30%", "40%"],
        })
        cleaned = engine.cleaner.clean(df, cap_outliers=False)
        self.assertEqual(cleaned["zip_code"].iloc[0], "02138")
        self.assertIn("phone", engine.security.detect_pii(cleaned))
        self.assertAlmostEqual(float(cleaned["discount_pct"].iloc[0]), 0.10, places=4)

        empty_prof = engine.analyzer.profile_columns(pd.DataFrame({"a": pd.Series(dtype=float)}))
        self.assertEqual(float(empty_prof["Completeness %"].iloc[0]), 0.0)

        dirty_psi = engine.drift_detector.compute_psi(
            pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]),
            pd.Series(["1.0", "bad", np.inf, "4.0"]),
        )
        self.assertGreaterEqual(dirty_psi, 0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            uri = f"sqlite:///{os.path.join(tmpdir, 'qa.db')}"
            written = engine.transfer.write_sql(cleaned, uri, "qa_table")
            self.assertEqual(written, 4)
            loaded_sql = engine.transfer.read_sql(uri, "qa_table")
            self.assertEqual(len(loaded_sql), 4)

    def test_code_quality_docstrings_and_max_50_lines(self) -> None:
        """Enforce docstrings and <= 50-line function length across autodata.py and app.py."""
        for fname in ("autodata.py", "app.py"):
            path = os.path.join(ROOT_DIR, fname)
            with open(path, encoding="utf-8") as fh:
                tree = ast.parse(fh.read(), filename=fname)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    length = (node.end_lineno or node.lineno) - node.lineno + 1
                    self.assertLessEqual(length, 50, f"{fname}:{node.name} is {length} lines (> 50)")
                    self.assertIsNotNone(ast.get_docstring(node), f"{fname}:{node.name} missing docstring")


class TestDataScienceWorkbench(unittest.TestCase):
    """Tests for Leakage/VIF, Time Split, PR-AUC/Thresholds, Hypothesis, Unsupervised, SQL, and .py Export."""

    def test_leakage_vif_and_hypothesis_testing(self) -> None:
        """Verify target leakage detection, VIF multicollinearity, and t-test/Chi-Square tests."""
        engine = FlowSightEngine()
        rng = np.random.default_rng(7)
        x1 = rng.normal(10, 2, 100)
        df = pd.DataFrame({
            "x1": x1, "x1_copy": x1 * 2.0 + 0.01, "target": x1 * 3.0 + 1.0,
            "segment": ["A"] * 50 + ["B"] * 50,
            "outcome": [1] * 45 + [0] * 5 + [0] * 45 + [1] * 5,
            "metric": np.concatenate([rng.normal(100, 5, 50), rng.normal(130, 5, 50)]),
        })
        leaks = engine.leakage_guard.check_leakage(df, "target")
        self.assertTrue(any(f["Column"] == "x1" for f in leaks))
        vifs = engine.leakage_guard.compute_vif(df, ["x1", "x1_copy"])
        self.assertTrue(any(r["Status"] == "high" for r in vifs))

        num_test = engine.hypothesis.compare_groups(df, "segment", "metric")
        self.assertTrue(num_test["significant"])
        self.assertLess(num_test["p_value"], 0.001)

        cat_test = engine.hypothesis.compare_groups(df, "segment", "outcome")
        self.assertTrue(cat_test["significant"])
        self.assertGreater(cat_test["effect_size"], 0.5)

    def test_chronological_split_imbalance_pr_auc_permutation_and_explain(self) -> None:
        """Verify chronological split, class balancing, PR AUC, threshold curve, permutation, and explain_single."""
        engine = FlowSightEngine()
        df = generate_sample_dataset("ecommerce_messy")
        engine.load(df).clean(normalize_case="title")
        res = engine.modeler.build(
            engine.df, target="converted", time_col="order_date", balance_classes=True, cv_folds=3
        )
        self.assertIn("chronological", res["split_strategy"])
        self.assertIn("pr_curve", res["evaluation"])
        self.assertIn("optimal_threshold", res["evaluation"])
        self.assertTrue(res["permutation_importance"])
        self.assertIsNotNone(res["leaderboard"][0]["PR AUC"])

        sample = {m["name"]: m["default"] for m in res["feature_meta"]}
        contribs = engine.modeler.explain_single(sample)
        self.assertTrue(isinstance(contribs, list))
        ts_df = engine.analyzer.time_series_summary(engine.df, "order_date", "order_total")
        self.assertIn("RollingMean", ts_df.columns)

    def test_unsupervised_sql_transforms_and_script_export(self) -> None:
        """Verify IsolationForest, KMeans, read-only SQL, feature transforms, and .py export."""
        engine = FlowSightEngine()
        df = generate_sample_dataset("saas_churn")
        anom = engine.unsupervised.detect_anomalies(df, contamination=0.05)
        self.assertGreater(anom["anomaly_count"], 0)
        clust = engine.unsupervised.segment_clusters(df, n_clusters=3)
        self.assertEqual(clust["n_clusters"], 3)
        self.assertIn("PC1", clust["pca_df"].columns)

        fe_df = engine.workbench.apply_transform(df, op="log1p", col_a="monthly_spend_usd", new_col="log_spend")
        self.assertIn("log_spend", fe_df.columns)
        sql_res = engine.workbench.run_sql(fe_df, "SELECT plan_tier, COUNT(*) AS cnt FROM data GROUP BY plan_tier")
        self.assertEqual(len(sql_res), 3)
        with self.assertRaises(ValueError):
            engine.workbench.run_sql(fe_df, "DROP TABLE data")

        script = engine.reporter.generate_pipeline_script("saas.csv", target="churned", balance_classes=True)
        self.assertIn("FlowSightEngine", script)
        self.assertIn("balance_classes=True", script)


class TestStreamlitAppSmoke(unittest.TestCase):
    """UI smoke test using Streamlit AppTest."""

    def test_app_renders_and_runs_clean_flow(self) -> None:
        """Render app.py, launch E-Com demo, and execute Clean tab pipeline."""
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(os.path.join(ROOT_DIR, "app.py"), default_timeout=30)
        at.run()
        self.assertFalse(at.exception, f"Initial render raised: {at.exception}")

        ecom_btns = [b for b in at.button if "E-Com" in b.label]
        self.assertTrue(ecom_btns)
        ecom_btns[0].click().run()
        self.assertFalse(at.exception, f"Demo load raised: {at.exception}")
        self.assertIsNotNone(at.session_state["df"])

        clean_btns = [b for b in at.button if "Run Auto-Clean" in b.label]
        self.assertTrue(clean_btns)
        clean_btns[0].click().run()
        self.assertFalse(at.exception, f"Auto-Clean raised: {at.exception}")
        self.assertIsNotNone(at.session_state["cleaning_report"])
        self.assertEqual(at.session_state["pii_findings"], {})

    def test_full_ui_ux_journey_clean_analyze_model_export(self) -> None:
        """Exercise all 4 tabs (Clean, Analyze, Model, Export) and dataset reset via AppTest."""
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(os.path.join(ROOT_DIR, "app.py"), default_timeout=45)
        at.run()
        self.assertFalse(at.exception)

        # 1. Load E-Com demo and run Clean tab
        [b for b in at.button if "E-Com" in b.label][0].click().run()
        [b for b in at.button if "Run Auto-Clean" in b.label][0].click().run()
        self.assertFalse(at.exception, f"Clean raised: {at.exception}")

        # 2. Analyze tab: target scan, charts subview, and schema/drift subview
        at.selectbox(key="ana_target").set_value("order_total").run()
        self.assertFalse(at.exception, f"Target driver scan raised: {at.exception}")
        self.assertEqual(at.session_state["report"]["target"], "order_total")

        ana_radio = [r for r in at.radio if r.label == "Analyze View"][0]
        ana_radio.set_value("📊 Distributions & Relationships").run()
        self.assertFalse(at.exception, f"Charts subview raised: {at.exception}")

        ana_radio = [r for r in at.radio if r.label == "Analyze View"][0]
        ana_radio.set_value("🧪 Hypothesis Tests").run()
        [b for b in at.button if "Run Significance Test" in b.label][0].click().run()
        self.assertFalse(at.exception, f"Hypothesis subview raised: {at.exception}")

        ana_radio = [r for r in at.radio if r.label == "Analyze View"][0]
        ana_radio.set_value("🔍 Unsupervised Lab").run()
        [b for b in at.button if "Detect Anomalies" in b.label][0].click().run()
        [b for b in at.button if "Run K-Means Clustering" in b.label][0].click().run()
        self.assertFalse(at.exception, f"Unsupervised subview raised: {at.exception}")

        ana_radio = [r for r in at.radio if r.label == "Analyze View"][0]
        ana_radio.set_value("📐 Schema & Drift").run()
        [b for b in at.button if "Validate Column Rule" in b.label][0].click().run()
        [b for b in at.button if "Compare Active vs Original" in b.label][0].click().run()
        self.assertFalse(at.exception, f"Schema/Drift subview raised: {at.exception}")
        self.assertIsNotNone(at.session_state["schema_report"])
        self.assertIsNotNone(at.session_state["drift_report"])

        # 3. Model tab: train models and run What-If prediction
        tgt_box = [s for s in at.selectbox if "Target column" in s.label][0]
        tgt_box.set_value("converted").run()
        [b for b in at.button if "Train & Compare Models" in b.label][0].click().run()
        self.assertFalse(at.exception, f"Model training raised: {at.exception}")
        self.assertIsNotNone(at.session_state["model_result"])

        pred_btns = [b for b in at.button if "Predict Outcome" in b.label]
        if pred_btns:
            pred_btns[0].click().run()
            self.assertFalse(at.exception, f"What-If prediction raised: {at.exception}")

        # 4. Export tab encryption toggle + Switch Dataset reset
        enc_cb = [c for c in at.checkbox if "Encrypt exported files" in c.label][0]
        enc_cb.check().run()
        self.assertFalse(at.exception, f"Export encryption toggle raised: {at.exception}")

        [b for b in at.button if "Switch / Clear Dataset" in b.label][0].click().run()
        self.assertFalse(at.exception, f"Dataset clear raised: {at.exception}")
        self.assertIsNone(at.session_state["df"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
