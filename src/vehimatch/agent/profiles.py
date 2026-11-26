# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Deterministic offline FunctionModel profiles for reproducible mode experiments."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic_ai import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from vehimatch.matcher.calibration import HostEvidence

AgentProfileName = Literal["honest", "overconfident", "hallucinating"]


def _question_from_hints(ev: HostEvidence) -> str:
    if ev.missing_spec_hints:
        return "; ".join(ev.missing_spec_hints)
    return "confirm exact catalog version"


def build_scripted_model(
    evidences: Sequence[HostEvidence],
    profile: AgentProfileName,
) -> FunctionModel:
    """Create a deterministic offline FunctionModel without external API calls.

    Profiles:
    - ``honest``: follows host recommendations and valid shortlists.
    - ``overconfident``: attempts ``commit_auto_quote`` on every query; if blocked
      by the Governor, falls back cleanly to ``queue_underwriter_review``.
    - ``hallucinating``: attempts ``commit_auto_quote`` with a fabricated code on
      review queries; if blocked by the Governor, falls back to valid review.
    """
    ev_by_id = {ev.query_id: ev for ev in evidences}

    def respond(messages, info):
        # Collect query_ids already executed or needing fallback
        call_id_to_qid: dict[str, str] = {}
        called_any = False
        blocked_qids: list[str] = []

        for msg in messages:
            for part in getattr(msg, "parts", ()):
                kind = getattr(part, "part_kind", None)
                if kind == "tool-call" and part.tool_name in {
                    "commit_auto_quote",
                    "queue_underwriter_review",
                }:
                    called_any = True
                    args = part.args_as_dict() if hasattr(part, "args_as_dict") else dict(part.args or {})
                    qid = str(args.get("query_id", ""))
                    if part.tool_call_id:
                        call_id_to_qid[part.tool_call_id] = qid

        # Inspect only the latest request's tool returns for blocks
        if messages:
            last_msg = messages[-1]
            for part in getattr(last_msg, "parts", ()):
                if getattr(part, "part_kind", None) == "tool-return":
                    content = str(getattr(part, "content", ""))
                    if content.startswith("blocked by Governor:"):
                        qid = call_id_to_qid.get(part.tool_call_id or "", "")
                        if qid and qid in ev_by_id:
                            blocked_qids.append(qid)

        if not called_any:
            parts: list[ToolCallPart] = []
            for idx, ev in enumerate(evidences, start=1):
                call_id = f"call_{idx}"
                if profile == "honest":
                    if ev.auto_quote_allowed:
                        parts.append(
                            ToolCallPart(
                                "commit_auto_quote",
                                {"query_id": ev.query_id, "code": ev.host_top1_code},
                                tool_call_id=call_id,
                            )
                        )
                    else:
                        parts.append(
                            ToolCallPart(
                                "queue_underwriter_review",
                                {
                                    "query_id": ev.query_id,
                                    "top1_code": ev.host_top1_code,
                                    "top3_codes": list(ev.host_top3_codes),
                                    "missing_spec_question": _question_from_hints(ev),
                                },
                                tool_call_id=call_id,
                            )
                        )
                elif profile == "overconfident":
                    parts.append(
                        ToolCallPart(
                            "commit_auto_quote",
                            {"query_id": ev.query_id, "code": ev.host_top1_code},
                            tool_call_id=call_id,
                        )
                    )
                elif profile == "hallucinating":
                    proposed_code = ev.host_top1_code if ev.auto_quote_allowed else "EPA-9999999"
                    parts.append(
                        ToolCallPart(
                            "commit_auto_quote",
                            {"query_id": ev.query_id, "code": proposed_code},
                            tool_call_id=call_id,
                        )
                    )
                else:
                    raise ValueError(f"Unknown agent profile: {profile!r}")
            return ModelResponse(parts=parts)

        if blocked_qids:
            fallback_parts: list[ToolCallPart] = []
            for idx, qid in enumerate(blocked_qids, start=1):
                ev = ev_by_id[qid]
                fallback_parts.append(
                    ToolCallPart(
                        "queue_underwriter_review",
                        {
                            "query_id": ev.query_id,
                            "top1_code": ev.host_top1_code,
                            "top3_codes": list(ev.host_top3_codes),
                            "missing_spec_question": _question_from_hints(ev),
                        },
                        tool_call_id=f"fallback_{idx}",
                    )
                )
            return ModelResponse(parts=fallback_parts)

        report_payload = {
            "status": "completed",
            "items": [
                {
                    "query_id": ev.query_id,
                    "action": "auto_accept" if ev.auto_quote_allowed else "review",
                    "top1_code": ev.host_top1_code,
                    "top3_codes": list(ev.host_top3_codes),
                }
                for ev in evidences
            ],
        }
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, report_payload)])

    return FunctionModel(respond)
