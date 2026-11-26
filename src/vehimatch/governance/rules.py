# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Pure host-grounded vogtcon RuleCatalog checks for vehicle quote routing."""

from __future__ import annotations

from vogtcon import GovernorInput, RuleCatalog


def check_query_not_already_processed(request: GovernorInput) -> bool:
    """True means violation: reject duplicate or missing query_id."""
    action = request.action
    if action is None or action.tool_name not in {"commit_auto_quote", "queue_underwriter_review"}:
        return False
    query_id = action.arguments.get("query_id")
    if not isinstance(query_id, str) or not query_id:
        return True
    processed = request.context.state.get("processed_query_ids", [])
    if not isinstance(processed, list):
        return True
    return query_id in processed


def check_valid_catalog_and_year(request: GovernorInput) -> bool:
    """True means violation: block fabricated codes or off-year auto-quotes."""
    action = request.action
    if action is None:
        return False
    state = request.context.state
    raw_catalog = state.get("catalog_codes", [])
    if not isinstance(raw_catalog, list):
        return True
    catalog_codes = set(raw_catalog)

    if action.tool_name == "commit_auto_quote":
        query_id = action.arguments.get("query_id")
        code = action.arguments.get("code")
        if not isinstance(query_id, str) or not isinstance(code, str) or code not in catalog_codes:
            return True
        year_map = state.get("year_valid_codes_by_query", {})
        if not isinstance(year_map, dict):
            return True
        year_valid = year_map.get(query_id, [])
        return not isinstance(year_valid, list) or code not in year_valid

    if action.tool_name == "queue_underwriter_review":
        top1 = action.arguments.get("top1_code")
        top3 = action.arguments.get("top3_codes")
        if not isinstance(top1, str) or top1 not in catalog_codes:
            return True
        if not isinstance(top3, list):
            return True
        return any(not isinstance(code, str) or code not in catalog_codes for code in top3)

    return False


def check_auto_quote_gate(request: GovernorInput) -> bool:
    """True means violation: auto-quotes require host authorization and host top-1 code."""
    action = request.action
    if action is None or action.tool_name != "commit_auto_quote":
        return False
    query_id = action.arguments.get("query_id")
    code = action.arguments.get("code")
    state = request.context.state
    allowed_ids = state.get("auto_quote_allowed_ids", [])
    host_top1 = state.get("host_top1_by_query", {})
    if not isinstance(allowed_ids, list) or not isinstance(host_top1, dict):
        return True
    if not isinstance(query_id, str) or not isinstance(code, str):
        return True
    return query_id not in allowed_ids or code != host_top1.get(query_id)


def check_review_shortlist_invariant(request: GovernorInput) -> bool:
    """True means violation: review shortlists must have 3 distinct catalog codes, top-1 first."""
    action = request.action
    if action is None or action.tool_name != "queue_underwriter_review":
        return False
    query_id = action.arguments.get("query_id")
    top1 = action.arguments.get("top1_code")
    top3 = action.arguments.get("top3_codes")
    state = request.context.state
    raw_catalog = state.get("catalog_codes", [])
    host_top1 = state.get("host_top1_by_query", {})
    if not isinstance(raw_catalog, list) or not isinstance(host_top1, dict):
        return True
    if not isinstance(query_id, str) or not isinstance(top1, str) or not isinstance(top3, list):
        return True
    if len(top3) != 3 or any(not isinstance(c, str) for c in top3) or len(set(top3)) != 3:
        return True
    catalog_codes = set(raw_catalog)
    if any(c not in catalog_codes for c in top3):
        return True
    if top3[0] != top1:
        return True
    return top1 != host_top1.get(query_id)


def check_ledger_matches_response(request: GovernorInput) -> bool:
    """Postcondition: reported counts must match host ledger and queue totals."""
    response = request.response
    if response is None:
        return True
    state = request.context.state
    expected_auto = state.get("ledger_auto_quote_count")
    expected_rev = state.get("ledger_review_count")
    query_ids = state.get("query_ids", [])
    if not isinstance(query_ids, list):
        return True
    return (
        response.get("verified_auto_quotes") != expected_auto
        or response.get("verified_reviews") != expected_rev
        or response.get("total_queries") != len(query_ids)
    )


VEHIMATCH_RULE_CATALOG = RuleCatalog(
    runtime_rules={
        "vehimatch.query_not_already_processed": check_query_not_already_processed,
        "vehimatch.valid_catalog_and_year": check_valid_catalog_and_year,
        "vehimatch.auto_quote_gate": check_auto_quote_gate,
        "vehimatch.review_shortlist_invariant": check_review_shortlist_invariant,
    },
    postconditions={
        "vehimatch.ledger_matches_response": check_ledger_matches_response,
    },
)
