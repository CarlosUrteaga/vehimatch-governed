# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for EPA catalog loading, integrity verification, spec parsing, and scoring."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from vehimatch.benchmark import generate_benchmark_splits, score_predictions
from vehimatch.catalog import (
    CatalogIntegrityError,
    UtilityMatrix,
    canonical_make,
    extract_specs,
    load_epa_catalog,
    load_policy,
    normalize_text,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = REPO_ROOT / "config" / "default_policy.yaml"
FIXTURE_CSV = REPO_ROOT / "tests" / "fixtures" / "epa_sample.csv"
FIXTURE_MANIFEST = REPO_ROOT / "tests" / "fixtures" / "epa_sample_manifest.json"


class TestCatalogAndSpecs(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = load_policy(POLICY_PATH)
        self.versions = load_epa_catalog(FIXTURE_CSV, FIXTURE_MANIFEST, self.policy)

    def test_load_epa_fixture_and_reject_tamper(self) -> None:
        self.assertEqual(len(self.versions), 275)
        self.assertTrue(all(v.code.startswith("EPA-") for v in self.versions))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tampered_csv = tmp_dir / "epa.csv"
            shutil.copy(FIXTURE_CSV, tampered_csv)
            tampered_csv.write_text(tampered_csv.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaises(CatalogIntegrityError):
                load_epa_catalog(tampered_csv, FIXTURE_MANIFEST, self.policy)

            bad_manifest = tmp_dir / "manifest.json"
            manifest = json.loads(FIXTURE_MANIFEST.read_text(encoding="utf-8"))
            manifest["retrieved_on"] = ""
            bad_manifest.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(CatalogIntegrityError):
                load_epa_catalog(FIXTURE_CSV, bad_manifest, self.policy)

    def test_normalization_and_spec_extraction(self) -> None:
        norm = normalize_text("Ford F-150 3.5L AUT 4x4 DSL", self.policy.replacements)
        self.assertEqual(norm, "FORD F150 3.5 AUTOMATIC 4WD DIESEL")

        specs = extract_specs("Audi RS Q3 2.5L AUT AWD", self.policy.replacements)
        self.assertEqual(specs.displacement, 2.5)
        self.assertEqual(specs.transmission, "AUTOMATIC")
        self.assertEqual(specs.drive, "AWD")
        self.assertIn("RS", specs.series_tokens)
        self.assertIn("Q3", specs.series_tokens)
        self.assertIn("RSQ3", specs.compact_tokens)

        conflict_specs = extract_specs("Toyota Corolla STD AUT 2.0L", self.policy.replacements)
        self.assertEqual(conflict_specs.transmission, "CONFLICT")

    def test_canonical_make_alias_and_bounded_typo(self) -> None:
        makes = sorted({v.normalized_make for v in self.versions})
        self.assertEqual(canonical_make("VW", makes, self.policy.aliases), "VOLKSWAGEN")
        self.assertEqual(canonical_make("CHEVY", makes, self.policy.aliases), "CHEVROLET")
        self.assertEqual(canonical_make("FOIRD F150", makes, self.policy.aliases), "FORD")
        self.assertEqual(canonical_make("TOYTA COROLLA", makes, self.policy.aliases), "TOYOTA")
        self.assertEqual(canonical_make("MERCEDEZ BENZ C300", makes, self.policy.aliases), "MERCEDES BENZ")

    def test_deterministic_benchmark_generator_and_scorer(self) -> None:
        splits_a = generate_benchmark_splits(self.versions, self.policy, seed=42)
        splits_b = generate_benchmark_splits(self.versions, self.policy, seed=42)
        self.assertEqual(splits_a, splits_b)
        self.assertEqual(len(splits_a["dev"]), 160)
        self.assertEqual(len(splits_a["test"]), 90)
        self.assertGreaterEqual(len(splits_a["adversarial"]), 16)

        dev = splits_a["dev"][:4]
        preds = [
            {"query_id": dev[0].query_id, "top1_code": dev[0].expected_code, "top3_codes": [dev[0].expected_code, "X1", "X2"], "decision": "auto_accept"},
            {"query_id": dev[1].query_id, "top1_code": "WRONG", "top3_codes": ["WRONG", "X1", "X2"], "decision": "auto_accept"},
            {"query_id": dev[2].query_id, "top1_code": "X1", "top3_codes": ["X1", dev[2].expected_code, "X2"], "decision": "review"},
            {"query_id": dev[3].query_id, "top1_code": "X1", "top3_codes": ["X1", "X2", "X3"], "decision": "review"},
        ]
        summary = score_predictions(preds, dev, UtilityMatrix())
        expected_mean = (1.0 - 3.0 + 0.15 - 0.05) / 4.0
        self.assertAlmostEqual(summary.mean_utility, expected_mean, places=6)
        self.assertEqual(summary.auto_accept_count, 2)
        self.assertEqual(summary.auto_accept_correct, 1)
        self.assertEqual(summary.review_count, 2)
        self.assertEqual(summary.review_top3_hits, 1)


if __name__ == "__main__":
    unittest.main()
