# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Typed outputs and host-verified run summaries for governed matching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from vehimatch.governance.ledger import QuoteRow, ReviewRow


class AgentDecisionItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    query_id: str
    action: str
    top1_code: str
    top3_codes: list[str]


class AgentBatchReport(BaseModel):
    """Structured output returned by the Pydantic AI agent (treated as untrusted)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: str
    items: list[AgentDecisionItem]


@dataclass(frozen=True)
class GovernedRunResult:
    run_id: str
    mode: str
    profile: str
    state: str
    controller_state: str
    total_queries: int
    verified_predictions: tuple[dict[str, object], ...]
    untrusted_agent_output: AgentBatchReport | None
    auto_quote_rows: tuple[QuoteRow, ...]
    review_rows: tuple[ReviewRow, ...]
    blocked_attempts: int
    unauthorized_writes: int
    post_violations: tuple[str, ...]
    missing_query_ids: tuple[str, ...]
    jsonl_path: Path
    trace_id: str | None
