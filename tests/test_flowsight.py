"""Automated tests for FlowSight engine and Streamlit UI."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from autodata import (  # noqa: E402
    AutoDataTool,
    FlowSightEngine,
    SecurityManager,
    generate_sample_dataset,
)


class TestSecurityManager(unittest.TestCase):
    def test_pii_detection_masking_and_preview(self) -> None:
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
        # Non-selected column remains untouched
        self.assertEqual(masked["phone_number"].iloc[0], df["phone_number"].iloc[0])

        hashed = sec.mask_pii(df, findings, strategy="hash", columns=["phone_number"])
        self.assertTrue(all(str(v).startswith("anon_") for v in hashed["phone_number"].dropna()))

        redacted = sec.mask_pii(df, findings, strategy="redact", columns=["phone_number"])
        self.assertTrue(all(str(v) == "[REDACTED:PHONE]" for v in redacted["phone_number"].dropna()))

    def test_encryption_roundtrip_passphrase_and_key(self) -> None:
        sec = SecurityManager()
        payload = b"FlowSight secret payload"

        enc_pass, key_none = sec.encrypt_bytes(payload, passphrase="strong-passphrase")
        self.assertIsNone(key_none)
        self.assertTrue(enc_pass.startswith(b"FSENC1"))
        self.assertEqual(sec.decrypt_bytes(enc_pass, passphrase="strong-passphrase"), payload)

        enc_key, key = sec.encrypt_bytes(payload)
        self.assertIsNotNone(key)
        self.assertEqual(sec.decrypt_bytes(enc_key, key=key), payload)


class TestDataCleanerAndAnalyzer(unittest.TestCase):
    def test_cleaning_ecommerce_messy_improves_health(self) -> None:
        engine = FlowSightEngine()
        raw = generate_sample_dataset("ecommerce_messy")
        before = engine.analyzer.analyze(raw)

        cleaned = engine.cleaner.clean(
            raw,
            drop_duplicates=True,
            normalize_case="title",
            cap_outliers=True,
            parse_types=True,
        )
        after = engine.analyzer.analyze(cleaned, target="order_total")

        cr = engine.cleaner.cleaning_report
        self.assertGreaterEqual(cr["duplicates_removed"], 10)
        self.assertEqual(cr["missing_after"], 0)
        self.assertEqual(cr["converted_types"].get("order_total"), "numeric")
        self.assertEqual(cr["converted_types"].get("order_date"), "datetime")
        self.assertGreater(cr["total_outliers_capped"], 0)
        self.assertGreater(after["health"]["score"], before["health"]["score"])
        self.assertEqual(after["target"], "order_total")
        self.assertTrue(after["target_drivers"])
        self.assertTrue(after["target_category_breakdown"])

    def test_dedupe_columns_and_anomaly_flags(self) -> None:
        engine = AutoDataTool()
        df = pd.DataFrame(
            [[-5.0 if i == 0 else 0.0, "a"] for i in range(25)],
            columns=["price_usd", "cat"],
        )
        df.columns = ["price_usd", "price_usd"]
        cleaned = engine.cleaner.clean(df, cap_outliers=False)
        self.assertEqual(list(cleaned.columns), ["price_usd", "price_usd_2"])

        rep = engine.analyzer.analyze(
            pd.DataFrame({"price_usd": [-5.0, 12.5] + [0.0] * 23, "const": [1] * 25})
        )
        joined = " ".join(rep["quality_flags"])
        self.assertIn("zero-inflated", joined)
        self.assertIn("negative values", joined)


class TestAutoModeler(unittest.TestCase):
    def test_classification_cv_roc_and_batch_scoring(self) -> None:
        engine = FlowSightEngine()
        df = generate_sample_dataset("saas_churn")
        res = engine.modeler.build(df, target="churned", test_size=0.2, cv_folds=3)

        self.assertEqual(res["task"], "classification")
        self.assertGreaterEqual(len(res["leaderboard"]), 3)
        self.assertIsNotNone(res["leaderboard"][0]["CV Mean"])
        self.assertIn("roc_curve", res["evaluation"])
        self.assertIn("per_class", res["evaluation"])

        sample_row = {m["name"]: m["default"] for m in res["feature_meta"]}
        single = engine.modeler.predict_single(sample_row)
        self.assertIn(single["prediction"], res["label_classes"])
        self.assertIsNotNone(single["confidence"])
        self.assertEqual(set(single["probabilities"].keys()), set(res["label_classes"]))

        scored = engine.modeler.predict_batch(df.drop(columns=["churned"]).head(15))
        self.assertEqual(len(scored), 15)
        self.assertIn("predicted_churned", scored.columns)
        self.assertIn("prediction_confidence", scored.columns)

    def test_regression_with_datetime_and_batch_scoring(self) -> None:
        engine = FlowSightEngine()
        df = generate_sample_dataset("retail_revenue")
        res = engine.modeler.build(df, target="daily_revenue_usd", test_size=0.2, cv_folds=3)

        self.assertEqual(res["task"], "regression")
        self.assertGreater(res["primary_metric_value"], 0.7)
        self.assertIn("report_date", res["datetime_source_columns"])

        scored = engine.modeler.predict_batch(df.drop(columns=["daily_revenue_usd"]).head(10))
        self.assertEqual(len(scored), 10)
        self.assertIn("predicted_daily_revenue_usd", scored.columns)

    def test_rejects_too_few_rows(self) -> None:
        engine = FlowSightEngine()
        tiny = pd.DataFrame({"x": range(10), "y": [0, 1] * 5})
        with self.assertRaises(ValueError):
            engine.modeler.build(tiny, target="y")


class TestStreamlitAppSmoke(unittest.TestCase):
    def test_app_renders_and_runs_demo_flow(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(os.path.join(ROOT_DIR, "app.py"), default_timeout=30)
        at.run()
        self.assertFalse(at.exception, f"Initial render raised: {at.exception}")

        # Click the E-Commerce demo button
        ecom_btns = [b for b in at.button if "E-Com" in b.label]
        self.assertTrue(ecom_btns)
        ecom_btns[0].click().run()
        self.assertFalse(at.exception, f"Demo load raised: {at.exception}")
        self.assertIsNotNone(at.session_state["df"])

        # Run Auto-Clean
        clean_btns = [b for b in at.button if "Run Auto-Clean" in b.label]
        self.assertTrue(clean_btns)
        clean_btns[0].click().run()
        self.assertFalse(at.exception, f"Auto-Clean raised: {at.exception}")
        self.assertIsNotNone(at.session_state["cleaning_report"])
        self.assertEqual(at.session_state["pii_findings"], {})


class TestFlowSightPipeline(unittest.TestCase):
    def test_step_by_step_and_one_line_pipeline(self) -> None:
        raw = generate_sample_dataset("ecommerce_messy")
        with tempfile.TemporaryDirectory() as tmpdir:
            src_csv = os.path.join(tmpdir, "raw_orders.csv")
            out_csv = os.path.join(tmpdir, "clean_orders.csv")
            raw.to_csv(src_csv, index=False)

            engine = FlowSightEngine(key="pipeline-passphrase")
            engine.load(src_csv)
            engine.clean()
            engine.analyze(target="order_total")
            engine.model(target="order_total", cv_folds=3)
            engine.export(out_csv, encrypt=True)

            self.assertIsNotNone(engine.df)
            self.assertIsNotNone(engine.report)
            self.assertIsNotNone(engine.model_result)
            self.assertTrue(os.path.exists(f"{out_csv}.enc"))
            self.assertEqual(engine.pii_findings, {})

            # Decrypt and re-load the exported .csv.enc file
            reloaded = engine.transfer.load(f"{out_csv}.enc")
            self.assertEqual(len(reloaded), len(engine.df))

            # Verify one-line full_pipeline
            engine2 = FlowSightEngine()
            summary = engine2.full_pipeline(
                src_csv,
                target="converted",
                export_path=os.path.join(tmpdir, "full_out.csv"),
                encrypt=True,
            )
            self.assertTrue(os.path.exists(summary["export_path"]))
            self.assertEqual(summary["model_result"]["task"], "classification")
            self.assertGreater(len(summary["audit_log"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
