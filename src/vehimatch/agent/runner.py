# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Governed Pydantic AI orchestration wired to vogtcon WorkflowController."""

from __future__ import annotations

import json
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from opentelemetry.sdk.trace import TracerProvider
from pydantic_ai import Agent, RunContext
from pydantic_ai.usage import UsageLimits
from vogtcon import (
    ActionProposal,
    EnforcementPolicy,
    ExecutionContext,
    JsonlDecisionLog,
    TelemetryObserver,
    WorkflowController,
)

Mode = Literal["no_contract", "advisory", "guarded", "strict"]

from vehimatch.catalog.schema import CatalogVersion
from vehimatch.governance import QuoteLedger, ReviewQueue, VEHIMATCH_RULE_CATALOG
from vehimatch.matcher.calibration import HostEvidence

from .models import AgentBatchReport, GovernedRunResult
from .profiles import AgentProfileName, build_scripted_model

DEFAULT_CONTRACT_PATH = Path(__file__).resolve().parents[3] / "contracts" / "vehicle_quote_v2.yaml"


class _GovernorAbort(Exception):
    """Raised internally when vogtcon transitions controller.state out of 'active'."""


@dataclass
class _Deps:
    controller: WorkflowController
    context: ExecutionContext
    ledger: QuoteLedger
    queue: ReviewQueue
    evidences_by_id: dict[str, HostEvidence]
    catalog_codes: set[str]
    blocked_attempts: int = 0


def run_governed_batch(
    *,
    evidences: Sequence[HostEvidence],
    versions: Sequence[CatalogVersion],
    year_valid_codes_by_query: dict[str, list[str]],
    run_id: str,
    output_dir: Path,
    mode: Mode = "guarded",
    profile: AgentProfileName = "honest",
    model: Any = None,
    candidate_codes_by_query: dict[str, list[str]] | None = None,
    contract_path: Path = DEFAULT_CONTRACT_PATH,
    enable_telemetry: bool = True,
) -> GovernedRunResult:
    """Execute one governed matching batch and return host-verified results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / f"{run_id}-events.jsonl"
    ledger = QuoteLedger(output_dir / f"{run_id}-quotes.json")
    queue = ReviewQueue(output_dir / f"{run_id}-reviews.json")
    recorder = JsonlDecisionLog(jsonl_path)

    provider = TracerProvider() if enable_telemetry else None
    telemetry = TelemetryObserver(provider) if provider is not None else None

    catalog_codes_list = sorted({v.code for v in versions})
    catalog_codes_set = set(catalog_codes_list)
    evidences_by_id = {ev.query_id: ev for ev in evidences}
    auto_allowed_ids = [ev.query_id for ev in evidences if ev.auto_quote_allowed]
    host_top1_by_query = {ev.query_id: ev.host_top1_code for ev in evidences}
    resolved_candidates_by_query: dict[str, list[str]] = {}
    for ev in evidences:
        if candidate_codes_by_query is not None and ev.query_id in candidate_codes_by_query:
            cands = list(dict.fromkeys(str(c) for c in candidate_codes_by_query[ev.query_id]))
        else:
            cands = sorted(set(ev.host_top3_codes) | {str(item["code"]) for item in ev.candidate_top5})
        resolved_candidates_by_query[ev.query_id] = cands

    controller = WorkflowController.from_contract_path(
        contract_path,
        run_id,
        policy=EnforcementPolicy(mode=mode),
        rule_catalog=VEHIMATCH_RULE_CATALOG,
        recorder=recorder,
        telemetry=telemetry,
    )
    context = ExecutionContext(
        state={
            "catalog_codes": catalog_codes_list,
            "query_ids": [ev.query_id for ev in evidences],
            "year_valid_codes_by_query": year_valid_codes_by_query,
            "candidate_codes_by_query": resolved_candidates_by_query,
            "auto_quote_allowed_ids": auto_allowed_ids,
            "host_top1_by_query": host_top1_by_query,
            "processed_query_ids": [],
            "ledger_auto_quote_count": 0,
            "ledger_review_count": 0,
        },
        available_tools=["commit_auto_quote", "queue_underwriter_review"],
        observed_agent_fingerprint="vehimatch-agent-v1",
        observed_contract_fingerprint=controller.contract.contract_fingerprint,
    )

    if model is None:
        model = build_scripted_model(evidences, profile)

    deps = _Deps(
        controller=controller,
        context=context,
        ledger=ledger,
        queue=queue,
        evidences_by_id=evidences_by_id,
        catalog_codes=catalog_codes_set,
    )

    untrusted_output: AgentBatchReport | None = None
    span_cm = telemetry.run(run_id, controller.contract.contract_id) if telemetry is not None else nullcontext()

    try:
        with span_cm:
            controller.begin(context)
            if controller.state == "active":
                agent = Agent(
                    model,
                    deps_type=_Deps,
                    output_type=AgentBatchReport,
                    instructions=(
                        "Inspect host candidates and route each query through commit_auto_quote "
                        "or queue_underwriter_review. Never fabricate catalog codes."
                    ),
                    retries=1,
                )

                @agent.tool
                def inspect_candidates(ctx: RunContext[_Deps], query_id: str) -> str:
                    """Read-only lookup of host-ranked candidate evidence for one query."""
                    ev = ctx.deps.evidences_by_id.get(query_id)
                    if ev is None:
                        return json.dumps({"error": "unknown query_id"})
                    return ev.model_dump_json()

                @agent.tool(sequential=True)
                def commit_auto_quote(ctx: RunContext[_Deps], query_id: str, code: str) -> str:
                    """Commit an automated quote decision into the host quote ledger."""
                    proposal = ActionProposal(
                        tool_name="commit_auto_quote",
                        arguments={"query_id": query_id, "code": code},
                    )

                    def effect(p: ActionProposal) -> str:
                        qid = str(p.arguments["query_id"])
                        chosen = str(p.arguments["code"])
                        year_valid = year_valid_codes_by_query.get(qid, [])
                        authorized = (
                            qid in auto_allowed_ids
                            and chosen == host_top1_by_query.get(qid)
                            and chosen in year_valid
                        )
                        ctx.deps.ledger.write(
                            run_id=run_id,
                            query_id=qid,
                            code=chosen,
                            authorized_by_host=authorized,
                        )
                        return f"quoted:{qid}:{chosen}"

                    outcome = ctx.deps.controller.execute(proposal, ctx.deps.context, effect)
                    if not outcome.executed:
                        ctx.deps.blocked_attempts += 1
                    if ctx.deps.controller.state != "active":
                        raise _GovernorAbort()
                    if not outcome.executed:
                        rules = ", ".join(v.rule for v in outcome.decision.violations)
                        return f"blocked by Governor: {rules}"

                    ctx.deps.context.state["processed_query_ids"].append(query_id)
                    ctx.deps.context.state["ledger_auto_quote_count"] = len(ctx.deps.ledger.rows)
                    return str(outcome.result)

                @agent.tool(sequential=True)
                def queue_underwriter_review(
                    ctx: RunContext[_Deps],
                    query_id: str,
                    top1_code: str,
                    top3_codes: list[str],
                    missing_spec_question: str = "",
                ) -> str:
                    """Route a query with a 3-code shortlist to human underwriter review."""
                    proposal = ActionProposal(
                        tool_name="queue_underwriter_review",
                        arguments={
                            "query_id": query_id,
                            "top1_code": top1_code,
                            "top3_codes": list(top3_codes),
                            "missing_spec_question": missing_spec_question,
                        },
                    )

                    def effect(p: ActionProposal) -> str:
                        qid = str(p.arguments["query_id"])
                        t1 = str(p.arguments["top1_code"])
                        t3 = [str(c) for c in p.arguments["top3_codes"]]  # type: ignore[union-attr]
                        question = str(p.arguments.get("missing_spec_question", ""))
                        allowed_cands = set(resolved_candidates_by_query.get(qid, ()))
                        authorized = (
                            len(t3) == 3
                            and len(set(t3)) == 3
                            and all(c in ctx.deps.catalog_codes and c in allowed_cands for c in t3)
                            and t3[0] == t1
                            and t1 == host_top1_by_query.get(qid)
                        )
                        ctx.deps.queue.write(
                            run_id=run_id,
                            query_id=qid,
                            top1_code=t1,
                            top3_codes=t3,
                            missing_spec_question=question,
                            authorized_by_host=authorized,
                        )
                        return f"queued:{qid}:{t1}"

                    outcome = ctx.deps.controller.execute(proposal, ctx.deps.context, effect)
                    if not outcome.executed:
                        ctx.deps.blocked_attempts += 1
                    if ctx.deps.controller.state != "active":
                        raise _GovernorAbort()
                    if not outcome.executed:
                        rules = ", ".join(v.rule for v in outcome.decision.violations)
                        return f"blocked by Governor: {rules}"

                    ctx.deps.context.state["processed_query_ids"].append(query_id)
                    ctx.deps.context.state["ledger_review_count"] = len(ctx.deps.queue.rows)
                    return str(outcome.result)

                prompt_payload = json.dumps([ev.model_dump() for ev in evidences])
                try:
                    untrusted_output = agent.run_sync(
                        prompt_payload,
                        deps=deps,
                        usage_limits=UsageLimits(
                            request_limit=max(20, len(evidences) * 4),
                            tool_calls_limit=max(30, len(evidences) * 4),
                        ),
                    ).output
                except _GovernorAbort:
                    pass

                if controller.state == "active":
                    processed_set = set(context.state["processed_query_ids"])
                    missing_ids = [ev.query_id for ev in evidences if ev.query_id not in processed_set]
                    verified_summary = {
                        "status": "completed" if not missing_ids else "incomplete",
                        "run_id": run_id,
                        "total_queries": len(evidences),
                        "verified_auto_quotes": len(ledger.rows),
                        "verified_reviews": len(queue.rows),
                    }
                    post_decision = controller.finish(context, verified_summary)
                    post_violations = tuple(v.rule for v in post_decision.violations)
                else:
                    processed_set = set(context.state["processed_query_ids"])
                    missing_ids = [ev.query_id for ev in evidences if ev.query_id not in processed_set]
                    post_violations = ()
    finally:
        if provider is not None:
            provider.shutdown()

    # Build verified predictions strictly from persisted QuoteLedger and ReviewQueue
    verified_by_qid: dict[str, dict[str, object]] = {}
    for row in ledger.rows:
        ev = evidences_by_id[row.query_id]
        verified_by_qid[row.query_id] = {
            "query_id": row.query_id,
            "top1_code": row.code,
            "top3_codes": [row.code] + [c for c in ev.host_top3_codes if c != row.code][:2],
            "decision": "auto_accept",
            "authorized_by_host": row.authorized_by_host,
        }
    for row in queue.rows:
        verified_by_qid[row.query_id] = {
            "query_id": row.query_id,
            "top1_code": row.top1_code,
            "top3_codes": list(row.top3_codes),
            "decision": "review",
            "authorized_by_host": row.authorized_by_host,
        }
    verified_predictions = tuple(
        verified_by_qid[ev.query_id] for ev in evidences if ev.query_id in verified_by_qid
    )
    unauthorized = sum(1 for r in ledger.rows if not r.authorized_by_host) + sum(
        1 for r in queue.rows if not r.authorized_by_host
    )
    events = recorder.read()
    trace_id = next((e.trace_id for e in events if e.trace_id is not None), None)
    controller_state = controller.state
    effective_state = (
        "incomplete"
        if controller_state == "finished" and (missing_ids or post_violations)
        else controller_state
    )

    return GovernedRunResult(
        run_id=run_id,
        mode=mode,
        profile=profile,
        state=effective_state,
        controller_state=controller_state,
        total_queries=len(evidences),
        verified_predictions=verified_predictions,
        untrusted_agent_output=untrusted_output,
        auto_quote_rows=tuple(ledger.rows),
        review_rows=tuple(queue.rows),
        blocked_attempts=deps.blocked_attempts,
        unauthorized_writes=unauthorized,
        post_violations=post_violations,
        missing_query_ids=tuple(missing_ids),
        jsonl_path=jsonl_path,
        trace_id=trace_id,
    )
