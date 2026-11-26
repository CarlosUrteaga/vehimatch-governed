# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Grouped probability calibration, utility-optimal threshold selection, and HostEvidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vehimatch.benchmark.scoring import row_utility
from vehimatch.catalog.normalize import extract_specs, normalize_text
from vehimatch.catalog.schema import BrokerQuery, PolicyConfig

from .ranker import RankedCandidate


class HostEvidence(BaseModel):
    """Trusted host-computed ranking and gating facts for one query (strict JSON types)."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    query_id: str
    host_top1_code: str
    host_top3_codes: list[str] = Field(min_length=3, max_length=3)
    candidate_top5: list[dict[str, object]]
    confidence: float
    margin: float
    coverage: float
    year_match: bool
    distinct_tokens: int
    blocked_segment: bool
    spec_contradiction: bool
    contradiction_reasons: list[str]
    auto_quote_allowed: bool
    missing_spec_hints: list[str]
    recommended_decision: str


def confidence_features(ranked: Mapping[str, RankedCandidate]) -> list[float]:
    values = list(ranked.values())
    first = values[0]
    second = values[1]
    return [
        float(first.score),
        float(first.score - second.score),
        float(first.coverage),
        float(1.0 if first.spec_contradiction else 0.0),
    ]


def _missing_spec_hints(
    query: BrokerQuery,
    ranked: Mapping[str, RankedCandidate],
    policy: PolicyConfig,
    year_match: bool,
) -> list[str]:
    hints: list[str] = []
    if not year_match:
        hints.append("verify model year against catalog")
    specs = extract_specs(f"{query.description} {query.submarca}", policy.replacements)
    if specs.transmission is None:
        hints.append("confirm transmission (MANUAL / AUTOMATIC / CVT)")
    if specs.displacement is None:
        hints.append("confirm engine displacement (L)")
    if specs.drive is None:
        hints.append("confirm drivetrain (FWD / AWD / 4WD / RWD)")
    if not hints and len(ranked) >= 2:
        hints.append("confirm exact trim/version against top candidates")
    return hints


def build_evidence(
    query: BrokerQuery,
    ranked: Mapping[str, RankedCandidate],
    confidence: float,
    threshold: float,
    policy: PolicyConfig,
) -> HostEvidence:
    top_codes = list(ranked.keys())[:3]
    top5 = [
        {
            "code": c.code,
            "score": round(float(c.score), 6),
            "coverage": round(float(c.coverage), 6),
            "year_match": bool(c.year_match),
            "make": c.make,
            "model": c.model,
            "description": c.description,
            "spec_contradiction": bool(c.spec_contradiction),
        }
        for c in list(ranked.values())[:5]
    ]
    first = ranked[top_codes[0]]
    second = ranked[top_codes[1]]
    margin = float(first.score - second.score)
    norm_desc = normalize_text(query.description, policy.replacements)
    distinct_tokens = len(set(norm_desc.split()))
    blocked = query.segment.upper() in {s.upper() for s in policy.blocked_segments}
    gates = policy.policy_gates

    auto_allowed = (
        float(confidence) >= float(threshold)
        and margin >= gates.min_margin
        and float(first.coverage) >= gates.min_coverage
        and bool(first.year_match)
        and not blocked
        and not bool(first.spec_contradiction)
        and distinct_tokens >= gates.min_distinct_tokens
    )
    hints = [] if auto_allowed else _missing_spec_hints(query, ranked, policy, bool(first.year_match))

    return HostEvidence(
        query_id=query.query_id,
        host_top1_code=top_codes[0],
        host_top3_codes=top_codes,
        candidate_top5=top5,
        confidence=float(confidence),
        margin=margin,
        coverage=float(first.coverage),
        year_match=bool(first.year_match),
        distinct_tokens=distinct_tokens,
        blocked_segment=blocked,
        spec_contradiction=bool(first.spec_contradiction),
        contradiction_reasons=list(first.contradiction_reasons),
        auto_quote_allowed=auto_allowed,
        missing_spec_hints=hints,
        recommended_decision="auto_accept" if auto_allowed else "review",
    )


class UtilityCalibrator:
    """Group-held-out logistic probability calibrator with utility-optimal threshold selection."""

    def __init__(self, policy: PolicyConfig) -> None:
        self.policy = policy
        self.pipeline = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=500))
        self.threshold = float(policy.policy_gates.accept_threshold)
        self._fitted = False

    def fit_and_predict_oof(
        self,
        queries: Sequence[BrokerQuery],
        rankings: Mapping[str, Mapping[str, RankedCandidate]],
        *,
        threshold_grid: Sequence[float] = (0.70, 0.74, 0.78, 0.80, 0.82, 0.85, 0.88, 0.92),
    ) -> tuple[dict[str, float], float]:
        X = np.array([confidence_features(rankings[q.query_id]) for q in queries], dtype=float)
        y = np.array(
            [1 if list(rankings[q.query_id])[0] == q.expected_code else 0 for q in queries],
            dtype=int,
        )
        groups = np.array([q.expected_code or q.query_id for q in queries])
        unique_groups = len(set(groups.tolist()))

        oof_probs = np.zeros(len(queries), dtype=float)
        if unique_groups >= 2 and len(np.unique(y)) >= 2:
            n_splits = min(5, unique_groups)
            gkf = GroupKFold(n_splits=n_splits)
            for train_idx, val_idx in gkf.split(X, y, groups):
                y_train = y[train_idx]
                if len(np.unique(y_train)) < 2:
                    oof_probs[val_idx] = float(np.mean(y_train))
                    continue
                fold_model = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=500))
                fold_model.fit(X[train_idx], y_train)
                oof_probs[val_idx] = fold_model.predict_proba(X[val_idx])[:, 1]
        else:
            oof_probs[:] = float(np.mean(y)) if len(y) else 0.5

        # Select utility-maximizing threshold on OOF probabilities
        best_threshold = self.threshold
        best_utility = -1e9
        for cand_thresh in threshold_grid:
            total_u = 0.0
            for idx, q in enumerate(queries):
                ev = build_evidence(q, rankings[q.query_id], float(oof_probs[idx]), cand_thresh, self.policy)
                total_u += row_utility(
                    expected_code=q.expected_code,
                    top1_code=ev.host_top1_code,
                    top3_codes=ev.host_top3_codes,
                    decision=ev.recommended_decision,
                    utility=self.policy.utility,
                )
            mean_u = total_u / len(queries)
            if mean_u > best_utility + 1e-12:
                best_utility = mean_u
                best_threshold = float(cand_thresh)

        self.threshold = best_threshold
        if len(np.unique(y)) >= 2:
            self.pipeline.fit(X, y)
            self._fitted = True

        return {q.query_id: float(oof_probs[i]) for i, q in enumerate(queries)}, self.threshold

    def predict_probabilities(
        self,
        queries: Sequence[BrokerQuery],
        rankings: Mapping[str, Mapping[str, RankedCandidate]],
    ) -> dict[str, float]:
        if not self._fitted:
            return {q.query_id: 0.5 for q in queries}
        X = np.array([confidence_features(rankings[q.query_id]) for q in queries], dtype=float)
        probs = self.pipeline.predict_proba(X)[:, 1]
        return {q.query_id: float(probs[i]) for i, q in enumerate(queries)}
