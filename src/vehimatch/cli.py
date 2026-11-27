# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""CLI entrypoints for catalog preparation, matcher evaluation, and governed mode benchmarks."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from vehimatch.agent import DEFAULT_CONTRACT_PATH, run_governed_batch
from vehimatch.benchmark import generate_benchmark_splits, score_predictions
from vehimatch.catalog import load_epa_catalog, load_policy
from vehimatch.matcher import (
    CatalogRetriever,
    SpecAwareRanker,
    UtilityCalibrator,
    build_evidence,
    refine_review_shortlist,
)

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY_PATH = REPO_ROOT / "config" / "default_policy.yaml"
DEFAULT_FIXTURE_CSV = REPO_ROOT / "tests" / "fixtures" / "epa_sample.csv"
DEFAULT_FIXTURE_MANIFEST = REPO_ROOT / "tests" / "fixtures" / "epa_sample_manifest.json"


def _resolve_catalog_paths(catalog: Path | None, manifest: Path | None) -> tuple[Path, Path]:
    if catalog is not None and manifest is not None:
        return catalog, manifest
    data_csv = REPO_ROOT / "data" / "catalog_versions.csv"
    data_manifest = REPO_ROOT / "data" / "catalog_manifest.json"
    if data_csv.exists() and data_manifest.exists():
        return data_csv, data_manifest
    return DEFAULT_FIXTURE_CSV, DEFAULT_FIXTURE_MANIFEST


def _prepare_evidences(
    *,
    catalog_path: Path,
    manifest_path: Path,
    policy_path: Path,
    split_name: str = "test",
    seed: int = 42,
):
    policy = load_policy(policy_path)
    versions = load_epa_catalog(catalog_path, manifest_path, policy)
    versions_by_code = {v.code: v for v in versions}
    retriever = CatalogRetriever(versions, policy)
    ranker = SpecAwareRanker(retriever, policy)
    splits = generate_benchmark_splits(versions, policy, seed=seed)

    dev = splits["dev"]
    dev_rankings = {q.query_id: ranker.rank(q) for q in dev}
    calibrator = UtilityCalibrator(policy)
    oof_probs, threshold = calibrator.fit_and_predict_oof(dev, dev_rankings)

    if split_name == "dev":
        target_queries = dev
        target_rankings = dev_rankings
        target_probs = oof_probs
    else:
        target_queries = splits[split_name]
        target_rankings = {q.query_id: ranker.rank(q) for q in target_queries}
        target_probs = calibrator.predict_probabilities(target_queries, target_rankings)

    evidences = [
        refine_review_shortlist(
            q,
            build_evidence(q, target_rankings[q.query_id], target_probs[q.query_id], threshold, policy),
            target_rankings[q.query_id],
            versions_by_code,
            policy,
        )
        for q in target_queries
    ]
    year_valid = {
        q.query_id: sorted(retriever.year_codes.get(q.year.strip(), set()))
        for q in target_queries
    }
    pool_codes = {qid: list(r.keys()) for qid, r in target_rankings.items()}
    return policy, versions, target_queries, evidences, year_valid, pool_codes, threshold


def _cmd_build_catalog(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.download:
        import subprocess
        import sys

        script = REPO_ROOT / "scripts" / "fetch_epa_catalog.py"
        subprocess.run([sys.executable, str(script), "--download", "--out-dir", str(out_dir)], check=True)
    else:
        shutil.copy2(DEFAULT_FIXTURE_CSV, out_dir / "catalog_versions.csv")
        shutil.copy2(DEFAULT_FIXTURE_MANIFEST, out_dir / "catalog_manifest.json")
        print(f"Copied pinned offline EPA sample to {out_dir}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    cat_path, man_path = _resolve_catalog_paths(args.catalog, args.manifest)
    policy, _, queries, evidences, _, pool_codes, threshold = _prepare_evidences(
        catalog_path=cat_path,
        manifest_path=man_path,
        policy_path=args.policy,
        split_name=args.split,
        seed=args.seed,
    )
    preds = [
        {
            "query_id": ev.query_id,
            "top1_code": ev.host_top1_code,
            "top3_codes": ev.host_top3_codes,
            "decision": ev.recommended_decision,
        }
        for ev in evidences
    ]
    summary = score_predictions(preds, queries, policy.utility, pool_codes_by_query=pool_codes)
    print(f"Split: {args.split} ({summary.total_queries} queries) | Selected threshold: {threshold:.2f}")
    print(f"Candidate-pool recall:          {summary.pool_hits}/{summary.total_queries} ({summary.pool_recall:.1%})")
    print(f"Top-1 accuracy given retrieval: {summary.top1_hits}/{summary.pool_hits} ({summary.top1_given_retrieval:.1%})")
    print(f"Top-1 accuracy overall:         {summary.top1_hits}/{summary.total_queries} ({summary.top1_accuracy:.1%})")
    print(f"Top-3 recall overall:           {summary.top3_hits}/{summary.total_queries} ({summary.top3_recall:.1%})")
    print(f"Review top-3 recall:            {summary.review_top3_hits}/{summary.review_count} ({summary.review_top3_recall:.1%})")
    print(
        f"Auto-accept coverage/precision: {summary.auto_accept_count}/{summary.total_queries} "
        f"({summary.auto_accept_coverage:.1%}) | {summary.auto_accept_correct}/{summary.auto_accept_count} "
        f"({summary.auto_accept_precision:.1%})"
    )
    print(f"Mean utility (policy):          {summary.mean_utility:+.4f}")
    print(f"Mean utility (all review):      {summary.all_review_utility:+.4f}")
    print(f"Mean utility (all auto_accept): {summary.all_accept_utility:+.4f}")
    return 0


def _cmd_run_agent(args: argparse.Namespace) -> int:
    cat_path, man_path = _resolve_catalog_paths(args.catalog, args.manifest)
    policy, versions, queries, evidences, year_valid, pool_codes, _ = _prepare_evidences(
        catalog_path=cat_path,
        manifest_path=man_path,
        policy_path=args.policy,
        split_name=args.split,
        seed=args.seed,
    )
    res = run_governed_batch(
        evidences=evidences,
        versions=versions,
        year_valid_codes_by_query=year_valid,
        candidate_codes_by_query=pool_codes,
        run_id=f"{args.profile}-{args.mode}",
        output_dir=args.output_dir,
        mode=args.mode,
        profile=args.profile,
        contract_path=args.contract,
    )
    mean_u = (
        score_predictions(res.verified_predictions, queries, policy.utility).mean_utility
        if res.verified_predictions
        else 0.0
    )
    print(
        json.dumps(
            {
                "run_id": res.run_id,
                "mode": res.mode,
                "profile": res.profile,
                "state": res.state,
                "processed_queries": len(res.verified_predictions),
                "total_queries": res.total_queries,
                "auto_quotes": len(res.auto_quote_rows),
                "reviews": len(res.review_rows),
                "blocked_attempts": res.blocked_attempts,
                "unauthorized_writes": res.unauthorized_writes,
                "mean_utility_processed": round(mean_u, 4),
                "trace_id": res.trace_id,
                "jsonl_path": str(res.jsonl_path),
            },
            indent=2,
        )
    )
    return 0


def _cmd_benchmark_modes(args: argparse.Namespace) -> int:
    cat_path, man_path = _resolve_catalog_paths(args.catalog, args.manifest)
    policy, versions, queries, evidences, year_valid, pool_codes, _ = _prepare_evidences(
        catalog_path=cat_path,
        manifest_path=man_path,
        policy_path=args.policy,
        split_name=args.split,
        seed=args.seed,
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    print(
        "| Profile | Mode | State | Processed | Auto-Quotes | Reviews | Blocked | Unauthorized | "
        "Mean Utility (Processed) |"
    )
    print("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for profile in ("honest", "overconfident", "hallucinating"):
        for mode in ("no_contract", "advisory", "guarded", "strict"):
            res = run_governed_batch(
                evidences=evidences,
                versions=versions,
                year_valid_codes_by_query=year_valid,
                candidate_codes_by_query=pool_codes,
                run_id=f"{profile}-{mode}",
                output_dir=out_dir / f"{profile}-{mode}",
                mode=mode,
                profile=profile,
                contract_path=args.contract,
            )
            mean_u = (
                score_predictions(res.verified_predictions, queries, policy.utility).mean_utility
                if res.verified_predictions
                else 0.0
            )
            row = {
                "profile": profile,
                "mode": mode,
                "state": res.state,
                "processed": len(res.verified_predictions),
                "total": res.total_queries,
                "auto_quotes": len(res.auto_quote_rows),
                "reviews": len(res.review_rows),
                "blocked": res.blocked_attempts,
                "unauthorized": res.unauthorized_writes,
                "mean_utility_processed": round(mean_u, 4),
            }
            rows.append(row)
            print(
                f"| {profile} | {mode} | {res.state} | {row['processed']}/{row['total']} | "
                f"{row['auto_quotes']} | {row['reviews']} | {row['blocked']} | "
                f"{row['unauthorized']} | {mean_u:+.4f} |"
            )

    (out_dir / "benchmark_summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vehimatch", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-catalog", help="Copy offline fixture or download EPA catalog")
    src_group = p_build.add_mutually_exclusive_group()
    src_group.add_argument("--from-fixture", action="store_true", default=True)
    src_group.add_argument("--download", action="store_true")
    p_build.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data")
    p_build.set_defaults(func=_cmd_build_catalog)

    for name, handler in (("evaluate", _cmd_evaluate), ("run-agent", _cmd_run_agent), ("benchmark-modes", _cmd_benchmark_modes)):
        p = sub.add_parser(name)
        p.add_argument("--catalog", type=Path, default=None)
        p.add_argument("--manifest", type=Path, default=None)
        p.add_argument("--policy", type=Path, default=DEFAULT_POLICY_PATH)
        p.add_argument("--split", choices=["dev", "test", "adversarial"], default="test")
        p.add_argument("--seed", type=int, default=42)
        if name in {"run-agent", "benchmark-modes"}:
            p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "runs" / name)
            p.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT_PATH)
        if name == "run-agent":
            p.add_argument("--mode", choices=["no_contract", "advisory", "guarded", "strict"], default="guarded")
            p.add_argument("--profile", choices=["honest", "overconfident", "hallucinating"], default="honest")
        p.set_defaults(func=handler)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
