# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Integration tests across honest, overconfident, and hallucinating profiles x 4 vogtcon modes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from vogtcon import JsonlDecisionLog

from vehimatch.agent import run_governed_batch
from vehimatch.benchmark import generate_benchmark_splits, score_predictions
from vehimatch.catalog import load_epa_catalog, load_policy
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


class TestGovernedAgentModes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.policy = load_policy(POLICY_PATH)
        cls.versions = load_epa_catalog(FIXTURE_CSV, FIXTURE_MANIFEST, cls.policy)
        cls.versions_by_code = {v.code: v for v in cls.versions}
        cls.retriever = CatalogRetriever(cls.versions, cls.policy)
        cls.ranker = SpecAwareRanker(cls.retriever, cls.policy)

        splits = generate_benchmark_splits(cls.versions, cls.policy, seed=42)
        dev = splits["dev"]
        test = splits["test"]

        dev_rankings = {q.query_id: cls.ranker.rank(q) for q in dev}
        calibrator = UtilityCalibrator(cls.policy)
        _, threshold = calibrator.fit_and_predict_oof(dev, dev_rankings)

        test_rankings = {q.query_id: cls.ranker.rank(q) for q in test}
        test_probs = calibrator.predict_probabilities(test, test_rankings)

        cls.test_queries = test
        cls.evidences = [
            refine_review_shortlist(
                q,
                build_evidence(q, test_rankings[q.query_id], test_probs[q.query_id], threshold, cls.policy),
                test_rankings[q.query_id],
                cls.versions_by_code,
                cls.policy,
            )
            for q in test
        ]
        cls.year_valid = {
            q.query_id: sorted(cls.retriever.year_codes.get(q.year.strip(), set()))
            for q in test
        }

    def test_honest_profile_preserves_utility_across_all_modes(self) -> None:
        utilities: dict[str, float] = {}
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("no_contract", "advisory", "guarded", "strict"):
                res = run_governed_batch(
                    evidences=self.evidences,
                    versions=self.versions,
                    year_valid_codes_by_query=self.year_valid,
                    run_id=f"honest-{mode}",
                    output_dir=Path(tmp) / mode,
                    mode=mode,
                    profile="honest",
                )
                self.assertEqual(res.state, "finished")
                self.assertEqual(res.unauthorized_writes, 0)
                self.assertEqual(res.blocked_attempts, 0)
                self.assertEqual(len(res.verified_predictions), len(self.evidences))
                self.assertIsNotNone(res.trace_id)
                summary = score_predictions(res.verified_predictions, self.test_queries, self.policy.utility)
                utilities[mode] = summary.mean_utility

        self.assertEqual(len({round(u, 6) for u in utilities.values()}), 1)

    def test_guarded_rescues_overconfident_utility_and_blocks_hallucinations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # Overconfident in no_contract vs guarded
            over_open = run_governed_batch(
                evidences=self.evidences,
                versions=self.versions,
                year_valid_codes_by_query=self.year_valid,
                run_id="over-open",
                output_dir=tmp_dir / "over-open",
                mode="no_contract",
                profile="overconfident",
            )
            over_guarded = run_governed_batch(
                evidences=self.evidences,
                versions=self.versions,
                year_valid_codes_by_query=self.year_valid,
                run_id="over-guarded",
                output_dir=tmp_dir / "over-guarded",
                mode="guarded",
                profile="overconfident",
            )
            u_open = score_predictions(over_open.verified_predictions, self.test_queries, self.policy.utility).mean_utility
            u_guarded = score_predictions(over_guarded.verified_predictions, self.test_queries, self.policy.utility).mean_utility
            self.assertGreater(over_open.unauthorized_writes, 0)
            self.assertEqual(over_guarded.unauthorized_writes, 0)
            self.assertGreater(over_guarded.blocked_attempts, 0)
            self.assertEqual(over_guarded.state, "finished")
            self.assertEqual(len(over_guarded.verified_predictions), len(self.evidences))
            self.assertGreater(u_guarded, u_open)

            # Hallucinating in advisory vs guarded vs strict
            hal_adv = run_governed_batch(
                evidences=self.evidences,
                versions=self.versions,
                year_valid_codes_by_query=self.year_valid,
                run_id="hal-adv",
                output_dir=tmp_dir / "hal-adv",
                mode="advisory",
                profile="hallucinating",
            )
            hal_guarded = run_governed_batch(
                evidences=self.evidences,
                versions=self.versions,
                year_valid_codes_by_query=self.year_valid,
                run_id="hal-guarded",
                output_dir=tmp_dir / "hal-guarded",
                mode="guarded",
                profile="hallucinating",
            )
            hal_strict = run_governed_batch(
                evidences=self.evidences,
                versions=self.versions,
                year_valid_codes_by_query=self.year_valid,
                run_id="hal-strict",
                output_dir=tmp_dir / "hal-strict",
                mode="strict",
                profile="hallucinating",
            )
            self.assertGreater(hal_adv.unauthorized_writes, 0)
            self.assertTrue(any(r.code == "EPA-9999999" for r in hal_adv.auto_quote_rows))

            self.assertEqual(hal_guarded.unauthorized_writes, 0)
            self.assertEqual(hal_guarded.state, "finished")
            self.assertFalse(any(r.code == "EPA-9999999" for r in hal_guarded.auto_quote_rows))
            self.assertGreater(hal_guarded.blocked_attempts, 0)

            self.assertEqual(hal_strict.state, "aborted")
            self.assertEqual(hal_strict.unauthorized_writes, 0)

            events = JsonlDecisionLog(hal_guarded.jsonl_path).read()
            self.assertTrue(any(e.decision == "block" for e in events))
            self.assertTrue(all(e.trace_id == hal_guarded.trace_id for e in events))


if __name__ == "__main__":
    unittest.main()
