# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Asymmetric business utility scoring and decomposed retrieval/ranking metrics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pydantic import BaseModel, ConfigDict

from vehimatch.catalog.schema import BrokerQuery, UtilityMatrix


class SegmentBreakdown(BaseModel):
    model_config = ConfigDict(frozen=True)

    segment: str
    total: int
    top1_hits: int
    top3_hits: int
    auto_accepts: int
    auto_accept_correct: int
    mean_utility: float


class EvaluationSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    total_queries: int
    pool_hits: int
    pool_recall: float
    top1_hits: int
    top1_accuracy: float
    top1_given_retrieval: float
    top3_hits: int
    top3_recall: float
    review_count: int
    review_top3_hits: int
    review_top3_recall: float
    auto_accept_count: int
    auto_accept_coverage: float
    auto_accept_correct: int
    auto_accept_precision: float
    mean_utility: float
    all_review_utility: float
    all_accept_utility: float
    segments: tuple[SegmentBreakdown, ...]


def row_utility(
    *,
    expected_code: str | None,
    top1_code: str,
    top3_codes: Sequence[str],
    decision: str,
    utility: UtilityMatrix,
) -> float:
    if expected_code is None:
        return 0.0
    if decision == "auto_accept":
        return utility.auto_accept_correct if top1_code == expected_code else utility.auto_accept_wrong
    return utility.review_hit if expected_code in top3_codes else utility.review_miss


def score_predictions(
    predictions: Sequence[Mapping[str, object]],
    queries: Sequence[BrokerQuery],
    utility: UtilityMatrix,
    *,
    pool_codes_by_query: Mapping[str, Sequence[str]] | None = None,
) -> EvaluationSummary:
    """Compute decomposed retrieval, ranking, acceptance, and business utility metrics."""
    query_by_id = {q.query_id: q for q in queries}
    total = len(predictions)
    if total == 0:
        raise ValueError("Cannot score empty predictions")

    pool_hits = 0
    top1_hits = 0
    top3_hits = 0
    review_count = 0
    review_top3_hits = 0
    auto_accept_count = 0
    auto_accept_correct = 0
    total_utility = 0.0
    total_all_review = 0.0
    total_all_accept = 0.0

    seg_stats: dict[str, list[float | int]] = defaultdict(lambda: [0, 0, 0, 0, 0, 0.0])

    for pred in predictions:
        qid = str(pred["query_id"])
        query = query_by_id[qid]
        expected = query.expected_code
        top1 = str(pred["top1_code"])
        raw_top3 = pred["top3_codes"]
        top3 = list(raw_top3) if isinstance(raw_top3, (list, tuple)) else str(raw_top3).split("|")
        decision = str(pred["decision"])

        in_pool = (
            expected in pool_codes_by_query[qid]
            if pool_codes_by_query is not None and qid in pool_codes_by_query
            else expected in top3
        )
        is_top1 = expected is not None and top1 == expected
        is_top3 = expected is not None and expected in top3

        if in_pool:
            pool_hits += 1
        if is_top1:
            top1_hits += 1
        if is_top3:
            top3_hits += 1

        if decision == "auto_accept":
            auto_accept_count += 1
            if is_top1:
                auto_accept_correct += 1
        else:
            review_count += 1
            if is_top3:
                review_top3_hits += 1

        u = row_utility(
            expected_code=expected,
            top1_code=top1,
            top3_codes=top3,
            decision=decision,
            utility=utility,
        )
        total_utility += u
        total_all_review += utility.review_hit if is_top3 else utility.review_miss
        total_all_accept += utility.auto_accept_correct if is_top1 else utility.auto_accept_wrong

        seg = query.segment or "UNKNOWN"
        bucket = seg_stats[seg]
        bucket[0] += 1
        bucket[1] += int(is_top1)
        bucket[2] += int(is_top3)
        bucket[3] += int(decision == "auto_accept")
        bucket[4] += int(decision == "auto_accept" and is_top1)
        bucket[5] += u

    segments = tuple(
        SegmentBreakdown(
            segment=seg,
            total=int(vals[0]),
            top1_hits=int(vals[1]),
            top3_hits=int(vals[2]),
            auto_accepts=int(vals[3]),
            auto_accept_correct=int(vals[4]),
            mean_utility=float(vals[5]) / int(vals[0]),
        )
        for seg, vals in sorted(seg_stats.items())
    )

    return EvaluationSummary(
        total_queries=total,
        pool_hits=pool_hits,
        pool_recall=pool_hits / total,
        top1_hits=top1_hits,
        top1_accuracy=top1_hits / total,
        top1_given_retrieval=(top1_hits / pool_hits) if pool_hits else 0.0,
        top3_hits=top3_hits,
        top3_recall=top3_hits / total,
        review_count=review_count,
        review_top3_hits=review_top3_hits,
        review_top3_recall=(review_top3_hits / review_count) if review_count else 0.0,
        auto_accept_count=auto_accept_count,
        auto_accept_coverage=auto_accept_count / total,
        auto_accept_correct=auto_accept_correct,
        auto_accept_precision=(auto_accept_correct / auto_accept_count) if auto_accept_count else 1.0,
        mean_utility=total_utility / total,
        all_review_utility=total_all_review / total,
        all_accept_utility=total_all_accept / total,
        segments=segments,
    )
