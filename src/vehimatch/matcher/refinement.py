# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Review-only shortlist refinement (preserves top-1 and auto-accept decisions)."""

from __future__ import annotations

from collections.abc import Mapping

from vehimatch.catalog.normalize import canonical_make, extract_specs, normalize_text
from vehimatch.catalog.schema import BrokerQuery, CatalogVersion, PolicyConfig

from .calibration import HostEvidence
from .ranker import RankedCandidate


def refine_review_shortlist(
    query: BrokerQuery,
    evidence: HostEvidence,
    candidates: Mapping[str, RankedCandidate],
    versions_by_code: Mapping[str, CatalogVersion],
    policy: PolicyConfig,
) -> HostEvidence:
    """Surface manual-vs-automatic pairs in slots 2-3 when transmission is omitted.

    Never alters ``auto_quote_allowed`` rows, ``host_top1_code``, or ``confidence``.
    """
    if evidence.auto_quote_allowed or evidence.blocked_segment or not evidence.year_match:
        return evidence

    combined_broker = f"{query.description} {query.marca} {query.submarca}"
    broker_specs = extract_specs(combined_broker, policy.replacements)
    if broker_specs.transmission is not None:
        return evidence

    known_makes = sorted({v.normalized_make for v in versions_by_code.values() if v.normalized_make})
    make = canonical_make(
        query.marca or query.description,
        known_makes,
        policy.aliases,
        max_edit_distance=policy.policy_gates.max_make_edit_distance,
    )
    if not make:
        return evidence

    top1_ver = versions_by_code.get(evidence.host_top1_code)
    if top1_ver is None or top1_ver.normalized_make != make:
        return evidence

    # Look among year-valid candidates sharing make, model, displacement, drive, and fuel
    year_int = int(query.year) if query.year.strip().isdigit() else -1
    matching_trany: dict[str, CatalogVersion] = {}
    for code, cand in candidates.items():
        ver = versions_by_code.get(code)
        if ver is None or ver.year != year_int:
            continue
        if (
            ver.normalized_make == top1_ver.normalized_make
            and ver.normalized_model == top1_ver.normalized_model
            and ver.specs.displacement == top1_ver.specs.displacement
            and ver.specs.drive == top1_ver.specs.drive
            and ver.specs.fuel == top1_ver.specs.fuel
            and ver.specs.transmission in {"MANUAL", "AUTOMATIC", "CVT"}
        ):
            matching_trany.setdefault(ver.specs.transmission, ver)

    if len(matching_trany) != 2:
        return evidence

    pair_codes = sorted(ver.code for ver in matching_trany.values())
    top1 = evidence.host_top1_code
    new_top3 = [top1]
    for code in pair_codes:
        if code not in new_top3 and len(new_top3) < 3:
            new_top3.append(code)
    for code in evidence.host_top3_codes:
        if code not in new_top3 and len(new_top3) < 3:
            new_top3.append(code)

    if len(new_top3) != 3 or new_top3 == evidence.host_top3_codes:
        return evidence

    return evidence.model_copy(update={"host_top3_codes": new_top3})
