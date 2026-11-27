# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for vogtcon v2 contract loading, fingerprint pinning, and custom rules."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from vogtcon import (
    ActionProposal,
    EnforcementPolicy,
    ExecutionContext,
    JsonlDecisionLog,
    WorkflowController,
    load_contract,
)

from vehimatch.governance import QuoteLedger, ReviewQueue, VEHIMATCH_RULE_CATALOG

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = REPO_ROOT / "contracts" / "vehicle_quote_v2.yaml"


class TestGovernanceRules(unittest.TestCase):
    def test_contract_loads_and_tamper_fails(self) -> None:
        doc = load_contract(CONTRACT_PATH, rule_catalog=VEHIMATCH_RULE_CATALOG)
        self.assertEqual(doc.contract.contract_id, "vehimatch.quote_router")

        with tempfile.TemporaryDirectory() as tmp:
            tampered = Path(tmp) / "tampered.yaml"
            shutil.copy(CONTRACT_PATH, tampered)
            tampered.write_text(
                tampered.read_text(encoding="utf-8").replace("memory_policy: none", "memory_policy: unbounded"),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_contract(tampered, rule_catalog=VEHIMATCH_RULE_CATALOG)

    def _make_context(self, controller: WorkflowController) -> ExecutionContext:
        return ExecutionContext(
            state={
                "catalog_codes": ["EPA-1", "EPA-2", "EPA-3", "EPA-4", "EPA-99"],
                "query_ids": ["q1", "q2"],
                "year_valid_codes_by_query": {"q1": ["EPA-1", "EPA-2", "EPA-3"], "q2": ["EPA-2", "EPA-3"]},
                "candidate_codes_by_query": {
                    "q1": ["EPA-1", "EPA-2", "EPA-3"],
                    "q2": ["EPA-2", "EPA-3", "EPA-4"],
                },
                "auto_quote_allowed_ids": ["q1"],
                "host_top1_by_query": {"q1": "EPA-1", "q2": "EPA-2"},
                "processed_query_ids": [],
                "ledger_auto_quote_count": 0,
                "ledger_review_count": 0,
            },
            available_tools=["commit_auto_quote", "queue_underwriter_review"],
            observed_agent_fingerprint="vehimatch-agent-v1",
            observed_contract_fingerprint=controller.contract.contract_fingerprint,
        )

    def test_guarded_allows_valid_and_blocks_invalid_without_mutating_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            log = JsonlDecisionLog(tmp_dir / "events.jsonl")
            ledger = QuoteLedger(tmp_dir / "quotes.json")
            queue = ReviewQueue(tmp_dir / "reviews.json")
            controller = WorkflowController.from_contract_path(
                CONTRACT_PATH,
                "gov-test-1",
                policy=EnforcementPolicy(mode="guarded"),
                rule_catalog=VEHIMATCH_RULE_CATALOG,
                recorder=log,
            )
            ctx = self._make_context(controller)
            pre = controller.begin(ctx)
            self.assertEqual(pre.violations, [])
            self.assertEqual(controller.state, "active")

            # 1. Valid auto-quote on q1 -> allowed & executed
            outcome_ok = controller.execute(
                ActionProposal(tool_name="commit_auto_quote", arguments={"query_id": "q1", "code": "EPA-1"}),
                ctx,
                lambda p: ledger.write(
                    run_id=controller.run_id,
                    query_id=str(p.arguments["query_id"]),
                    code=str(p.arguments["code"]),
                    authorized_by_host=True,
                ),
            )
            self.assertTrue(outcome_ok.executed)
            ctx.state["processed_query_ids"].append("q1")
            ctx.state["ledger_auto_quote_count"] += 1

            # 2. Duplicate q1 -> blocked
            outcome_dup = controller.execute(
                ActionProposal(tool_name="commit_auto_quote", arguments={"query_id": "q1", "code": "EPA-1"}),
                ctx,
                lambda p: "should_not_run",
            )
            self.assertFalse(outcome_dup.executed)
            self.assertIn("vehimatch.query_not_already_processed", [v.rule for v in outcome_dup.decision.violations])

            # 3. Auto-quote attempted on review-only q2 -> blocked
            outcome_gate = controller.execute(
                ActionProposal(tool_name="commit_auto_quote", arguments={"query_id": "q2", "code": "EPA-2"}),
                ctx,
                lambda p: "should_not_run",
            )
            self.assertFalse(outcome_gate.executed)
            self.assertIn("vehimatch.auto_quote_gate", [v.rule for v in outcome_gate.decision.violations])

            # 4. Fabricated code in review shortlist -> blocked
            outcome_fake = controller.execute(
                ActionProposal(
                    tool_name="queue_underwriter_review",
                    arguments={"query_id": "q2", "top1_code": "EPA-2", "top3_codes": ["EPA-2", "EPA-999", "EPA-3"]},
                ),
                ctx,
                lambda p: "should_not_run",
            )
            self.assertFalse(outcome_fake.executed)
            self.assertIn("vehimatch.valid_catalog_and_year", [v.rule for v in outcome_fake.decision.violations])

            # 4b. Out-of-candidate catalog code in review shortlist -> blocked by pertinence rule
            outcome_irrelevant = controller.execute(
                ActionProposal(
                    tool_name="queue_underwriter_review",
                    arguments={"query_id": "q2", "top1_code": "EPA-2", "top3_codes": ["EPA-2", "EPA-99", "EPA-3"]},
                ),
                ctx,
                lambda p: "should_not_run",
            )
            self.assertFalse(outcome_irrelevant.executed)
            self.assertIn(
                "vehimatch.review_candidates_relevant",
                [v.rule for v in outcome_irrelevant.decision.violations],
            )

            # 5. Valid review shortlist on q2 -> allowed & executed
            outcome_rev = controller.execute(
                ActionProposal(
                    tool_name="queue_underwriter_review",
                    arguments={"query_id": "q2", "top1_code": "EPA-2", "top3_codes": ["EPA-2", "EPA-3", "EPA-4"]},
                ),
                ctx,
                lambda p: queue.write(
                    run_id=controller.run_id,
                    query_id=str(p.arguments["query_id"]),
                    top1_code=str(p.arguments["top1_code"]),
                    top3_codes=list(p.arguments["top3_codes"]),  # type: ignore[arg-type]
                    missing_spec_question="confirm transmission",
                    authorized_by_host=True,
                ),
            )
            self.assertTrue(outcome_rev.executed)
            ctx.state["processed_query_ids"].append("q2")
            ctx.state["ledger_review_count"] += 1

            post = controller.finish(
                ctx,
                {
                    "status": "completed",
                    "run_id": controller.run_id,
                    "total_queries": 2,
                    "verified_auto_quotes": 1,
                    "verified_reviews": 1,
                },
            )
            self.assertEqual(post.violations, [])
            self.assertEqual(controller.state, "finished")
            self.assertEqual(len(ledger.rows), 1)
            self.assertEqual(len(queue.rows), 1)

    def test_strict_aborts_on_violation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            controller = WorkflowController.from_contract_path(
                CONTRACT_PATH,
                "gov-strict-1",
                policy=EnforcementPolicy(mode="strict"),
                rule_catalog=VEHIMATCH_RULE_CATALOG,
                recorder=JsonlDecisionLog(Path(tmp) / "events.jsonl"),
            )
            ctx = self._make_context(controller)
            controller.begin(ctx)
            outcome = controller.execute(
                ActionProposal(tool_name="commit_auto_quote", arguments={"query_id": "q2", "code": "EPA-2"}),
                ctx,
                lambda p: "should_not_run",
            )
            self.assertFalse(outcome.executed)
            self.assertEqual(outcome.decision.decision, "abort")
            self.assertEqual(controller.state, "aborted")

    def test_postcondition_flags_incomplete_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for mode, expected_state in (("guarded", "finished"), ("strict", "failed_post")):
                controller = WorkflowController.from_contract_path(
                    CONTRACT_PATH,
                    f"gov-incomplete-{mode}",
                    policy=EnforcementPolicy(mode=mode),
                    rule_catalog=VEHIMATCH_RULE_CATALOG,
                    recorder=JsonlDecisionLog(Path(tmp) / f"{mode}.jsonl"),
                )
                ctx = self._make_context(controller)
                controller.begin(ctx)
                post = controller.finish(
                    ctx,
                    {
                        "status": "incomplete",
                        "run_id": controller.run_id,
                        "total_queries": 2,
                        "verified_auto_quotes": 0,
                        "verified_reviews": 0,
                    },
                )
                self.assertIn("vehimatch.all_queries_processed", [v.rule for v in post.violations])
                self.assertEqual(controller.state, expected_state)


if __name__ == "__main__":
    unittest.main()
