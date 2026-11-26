# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for retrieval, spec-aware ranking, grouped calibration, and review refinement."""

from __future__ import annotations

import unittest
from pathlib import Path

from vehimatch.benchmark import generate_benchmark_splits, score_predictions
from vehimatch.catalog import BrokerQuery, load_epa_catalog, load_policy
from vehimatch.matcher import (
    CatalogRetriever,
    SpecAwareRanker,
    UtilityCalibrator,
    build_evidence,
    refine_review_shortlist,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = REPO_ROOT / "config" / "default_policy.yaml"
FIXTURE_CSV = REPO_ROOT / "tests" / "fixtures" / "epa_sample.csv"
FIXTURE_MANIFEST = REPO_ROOT / "tests" / "fixtures" / "epa_sample_manifest.json"


class TestMatcherAndCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.policy = load_policy(POLICY_PATH)
        cls.versions = load_epa_catalog(FIXTURE_CSV, FIXTURE_MANIFEST, cls.policy)
        cls.versions_by_code = {v.code: v for v in cls.versions}
        cls.retriever = CatalogRetriever(cls.versions, cls.policy)
        cls.ranker = SpecAwareRanker(cls.retriever, cls.policy)

    def test_make_typo_and_glued_model_rescue(self) -> None:
        typo_q = BrokerQuery(
            query_id="t_typo",
            description="FOIRD F150 3.5L AUT 4X4",
            year="2024",
            marca="FOIRD",
            segment="PICKUP",
        )
        ranked = self.ranker.rank(typo_q)
        top1 = next(iter(ranked.values()))
        self.assertEqual(top1.make, "Ford")
        self.assertIn("F150", top1.model)
        self.assertIn("3.5", top1.description)
        self.assertFalse(top1.spec_contradiction)

        glued_q = BrokerQuery(
            query_id="t_glued",
            description="HYUNDAI GRANDI10 1.2L STD",
            year="2024",
            marca="HYUNDAI",
            segment="AUTO",
        )
        ranked_glued = self.ranker.rank(glued_q)
        top1_glued = next(iter(ranked_glued.values()))
        self.assertEqual(top1_glued.model, "Grand i10")

    def test_displacement_and_series_contradiction_blocks_auto_accept(self) -> None:
        # 2024 Audi RS Q3 exists with 2.5L; query has conflicting displacement 4.0L
        q_conflict = BrokerQuery(
            query_id="t_conflict",
            description="AUDI RS Q3 4.0L AUT AWD",
            year="2024",
            marca="AUDI",
            segment="SUV",
        )
        ranked = self.ranker.rank(q_conflict)
        ev = build_evidence(q_conflict, ranked, confidence=0.99, threshold=0.82, policy=self.policy)
        self.assertTrue(ev.spec_contradiction)
        self.assertFalse(ev.auto_quote_allowed)
        self.assertEqual(ev.recommended_decision, "review")

    def test_grouped_calibration_and_utility_evaluation(self) -> None:
        splits = generate_benchmark_splits(self.versions, self.policy, seed=42)
        dev = splits["dev"]
        dev_rankings = {q.query_id: self.ranker.rank(q) for q in dev}
        calibrator = UtilityCalibrator(self.policy)
        oof_probs, threshold = calibrator.fit_and_predict_oof(dev, dev_rankings)
        preds = [
            build_evidence(q, dev_rankings[q.query_id], oof_probs[q.query_id], threshold, self.policy)
            for q in dev
        ]
        pred_rows = [
            {
                "query_id": ev.query_id,
                "top1_code": ev.host_top1_code,
                "top3_codes": ev.host_top3_codes,
                "decision": ev.recommended_decision,
            }
            for ev in preds
        ]
        summary = score_predictions(
            pred_rows,
            dev,
            self.policy.utility,
            pool_codes_by_query={qid: list(r.keys()) for qid, r in dev_rankings.items()},
        )
        self.assertGreater(summary.pool_recall, 0.90)
        self.assertGreater(summary.top3_recall, 0.85)
        self.assertGreater(summary.mean_utility, summary.all_review_utility)
        self.assertGreaterEqual(summary.auto_accept_precision, 0.95)

    def test_review_refinement_preserves_auto_accept_and_surfaces_pair(self) -> None:
        # 2024 Toyota Corolla has both Manual and Automatic 2.0L FWD
        q_review = BrokerQuery(
            query_id="t_pair",
            description="TOYOTA COROLLA 2.0L FWD",
            year="2024",
            marca="TOYOTA",
            segment="AUTO",
        )
        ranked = self.ranker.rank(q_review)
        ev_review = build_evidence(q_review, ranked, confidence=0.55, threshold=0.82, policy=self.policy)
        self.assertFalse(ev_review.auto_quote_allowed)
        refined = refine_review_shortlist(q_review, ev_review, ranked, self.versions_by_code, self.policy)
        self.assertEqual(refined.host_top1_code, ev_review.host_top1_code)
        self.assertEqual(len(set(refined.host_top3_codes)), 3)
        tranys = {self.versions_by_code[c].specs.transmission for c in refined.host_top3_codes[:2]}
        self.assertEqual(tranys, {"MANUAL", "AUTOMATIC"})

        # Auto-accept row must remain byte-identical
        ev_auto = build_evidence(
            BrokerQuery(
                query_id="t_auto",
                description="FORD F150 3.5L AUT 4WD",
                year="2024",
                marca="FORD",
                segment="PICKUP",
            ),
            self.ranker.rank(
                BrokerQuery(
                    query_id="t_auto",
                    description="FORD F150 3.5L AUT 4WD",
                    year="2024",
                    marca="FORD",
                    segment="PICKUP",
                )
            ),
            confidence=0.95,
            threshold=0.82,
            policy=self.policy,
        )
        self.assertTrue(ev_auto.auto_quote_allowed)
        self.assertEqual(refine_review_shortlist(q_review, ev_auto, ranked, self.versions_by_code, self.policy), ev_auto)


if __name__ == "__main__":
    unittest.main()
