# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Spec-aware candidate ranking with explicit contradiction detection."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from vehimatch.catalog.normalize import extract_specs
from vehimatch.catalog.schema import BrokerQuery, CatalogVersion, PolicyConfig

from .retriever import CatalogRetriever


class RankedCandidate(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    code: str
    score: float
    coverage: float
    year_match: bool
    make: str
    model: str
    vclass: str
    description: str
    spec_contradiction: bool = False
    contradiction_reasons: tuple[str, ...] = ()


class SpecAwareRanker:
    """Rank pooled catalog versions using lexical, metadata, and structured spec signals."""

    def __init__(self, retriever: CatalogRetriever, policy: PolicyConfig) -> None:
        self.retriever = retriever
        self.policy = policy
        self.versions = retriever.versions

    def rank(self, query: BrokerQuery, *, use_year: bool = True) -> dict[str, RankedCandidate]:
        pool_info = self.retriever.pool(query, use_year=use_year)
        description = str(pool_info["description"])
        make = str(pool_info["make"])
        submodel = str(pool_info["submodel"])
        pooled = pool_info["pooled"]
        base = pool_info["base"]
        coverage = pool_info["coverage"]
        valid_year_codes: set[str] = pool_info["valid_year_codes"]  # type: ignore[assignment]

        query_specs = extract_specs(f"{query.description} {query.submarca}", self.policy.replacements)
        query_segment_terms = tuple(self.policy.segment_map.get(query.segment.upper(), ()))

        scored: list[tuple[float, RankedCandidate]] = []
        for pos, idx_np in enumerate(pooled):
            idx = int(idx_np)
            ver: CatalogVersion = self.versions[idx]
            grade = float(base[idx]) + 0.22 * float(coverage[pos])

            if make and ver.normalized_make == make:
                grade += 0.13
            if submodel and ver.normalized_model == submodel:
                grade += 0.08
            if query_segment_terms and any(term in ver.normalized_vclass for term in query_segment_terms):
                grade += 0.025

            reasons: list[str] = []
            # Displacement check
            if query_specs.displacement is not None and ver.specs.displacement is not None:
                if abs(query_specs.displacement - ver.specs.displacement) < 0.05:
                    grade += 0.08
                else:
                    grade -= 0.16
                    reasons.append(
                        f"displacement:{query_specs.displacement:.1f}!={ver.specs.displacement:.1f}"
                    )

            # Transmission check
            if query_specs.transmission == "CONFLICT":
                reasons.append("broker_transmission_conflict")
            elif query_specs.transmission is not None and ver.specs.transmission is not None:
                if query_specs.transmission == ver.specs.transmission:
                    grade += 0.05
                else:
                    grade -= 0.12
                    reasons.append(f"transmission:{query_specs.transmission}!={ver.specs.transmission}")

            # Drive check
            if query_specs.drive is not None and ver.specs.drive is not None:
                if query_specs.drive == ver.specs.drive:
                    grade += 0.04
                else:
                    grade -= 0.10
                    reasons.append(f"drive:{query_specs.drive}!={ver.specs.drive}")

            # Fuel check
            if query_specs.fuel is not None and ver.specs.fuel is not None:
                if query_specs.fuel == ver.specs.fuel:
                    grade += 0.05
                else:
                    grade -= 0.14
                    reasons.append(f"fuel:{query_specs.fuel}!={ver.specs.fuel}")

            # Series / performance badge conflict check
            if query_specs.series_tokens and ver.specs.series_tokens:
                q_series = set(query_specs.series_tokens)
                v_series = set(ver.specs.series_tokens)
                if not q_series.issubset(v_series):
                    grade -= 0.18
                    reasons.append("series_mismatch")
                else:
                    grade += 0.04

            # Compact glued model token reward
            desc_tokens = set(description.split())
            if ver.specs.compact_tokens and any(tok in desc_tokens for tok in ver.specs.compact_tokens):
                grade += 0.06

            candidate = RankedCandidate(
                code=ver.code,
                score=float(grade),
                coverage=float(coverage[pos]),
                year_match=ver.code in valid_year_codes,
                make=ver.make,
                model=ver.model,
                vclass=ver.vclass,
                description=ver.description,
                spec_contradiction=bool(reasons),
                contradiction_reasons=tuple(reasons),
            )
            scored.append((grade, candidate))

        scored.sort(key=lambda item: (-item[0], item[1].code))
        ranked: dict[str, RankedCandidate] = {}
        for _, cand in scored:
            if cand.code not in ranked:
                ranked[cand.code] = cand

        # Guarantee at least 3 distinct catalog codes even on narrow years
        if len(ranked) < 3:
            import numpy as np

            for idx_np in np.argsort(-base, kind="stable"):
                ver = self.versions[int(idx_np)]
                if ver.code not in ranked:
                    ranked[ver.code] = RankedCandidate(
                        code=ver.code,
                        score=0.0,
                        coverage=0.0,
                        year_match=ver.code in valid_year_codes,
                        make=ver.make,
                        model=ver.model,
                        vclass=ver.vclass,
                        description=ver.description,
                    )
                if len(ranked) >= 3:
                    break
        return ranked
