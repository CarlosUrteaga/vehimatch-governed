# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Deterministic broker-style query generator over public EPA catalog versions."""

from __future__ import annotations

import random
import re
from collections import defaultdict
from collections.abc import Sequence

from vehimatch.catalog.schema import BrokerQuery, CatalogVersion, PolicyConfig


def _segment_for_vclass(vclass: str, policy: PolicyConfig) -> str:
    upper = vclass.upper()
    for segment, terms in policy.segment_map.items():
        if any(term in upper for term in terms):
            return segment
    return "AUTO"


def _abbreviate_description(version: CatalogVersion, rng: random.Random) -> tuple[str, str]:
    """Create a realistic broker shorthand query from an EPA version."""
    make = version.make.upper()
    model = version.model.upper()
    trany_upper = version.trany.upper()
    fuel_upper = version.fuel_type.upper()
    drive_upper = version.drive.upper()

    trany_tok = "STD" if "MANUAL" in trany_upper else "CVT" if "VARIABLE" in trany_upper else "AUT"
    fuel_tok = (
        "DSL" if "DIESEL" in fuel_upper
        else "EV" if "ELECTRIC" in fuel_upper
        else "HYBRID" if "HYBRID" in fuel_upper
        else ""
    )
    drive_tok = (
        "4X4" if "4-WHEEL" in drive_upper
        else "AWD" if "ALL-WHEEL" in drive_upper
        else "FWD" if "FRONT-WHEEL" in drive_upper
        else "RWD" if "REAR-WHEEL" in drive_upper
        else ""
    )
    displ_tok = f"{version.displ:.1f}L" if version.displ is not None else ""

    # Apply realistic broker perturbations
    roll = rng.random()
    perturbation = "abbreviated"
    if roll < 0.25:
        perturbation = "clean_full"
        parts = [make, model, displ_tok, trany_tok, drive_tok, fuel_tok]
    elif roll < 0.45:
        perturbation = "make_typo"
        typo_map = {
            "FORD": "FOIRD",
            "TOYOTA": "TOYTA",
            "CHEVROLET": "CHEVY",
            "VOLKSWAGEN": "VW",
            "MERCEDES-BENZ": "MBENZ",
            "HYUNDAI": "HYUNDI",
            "SUBARU": "SUBRU",
        }
        make_noisy = typo_map.get(make, make[:-1] if len(make) >= 5 else make)
        parts = [make_noisy, model, displ_tok, trany_tok, drive_tok, fuel_tok]
    elif roll < 0.65:
        perturbation = "glued_tokens"
        glued_model = re.sub(r"\s+", "", model) if " " in model or "-" in model else model
        glued_model = glued_model.replace("-", "")
        parts = [make, glued_model, displ_tok.replace("L", ""), trany_tok, fuel_tok]
    elif roll < 0.85:
        perturbation = "omit_transmission"
        parts = [make, model, displ_tok, drive_tok, fuel_tok]
    else:
        perturbation = "omit_displacement"
        parts = [make, model, trany_tok, drive_tok, fuel_tok]

    desc = " ".join(p for p in parts if p).strip()
    return desc, perturbation


def _build_query_for_version(
    qid: str,
    version: CatalogVersion,
    policy: PolicyConfig,
    rng: random.Random,
    *,
    force_mode: str | None = None,
) -> BrokerQuery:
    segment = _segment_for_vclass(version.vclass, policy)
    if force_mode == "omit_transmission":
        trany_tok = ""
        displ_tok = f"{version.displ:.1f}L" if version.displ else ""
        drive_tok = "4X4" if "4-Wheel" in version.drive else "FWD" if "Front" in version.drive else ""
        desc = " ".join(p for p in (version.make.upper(), version.model.upper(), displ_tok, drive_tok) if p)
        return BrokerQuery(
            query_id=qid,
            description=desc,
            year=str(version.year),
            marca=version.make.upper(),
            submarca="",
            segment=segment,
            expected_code=version.code,
            perturbation="omit_transmission",
        )
    if force_mode == "out_of_year":
        return BrokerQuery(
            query_id=qid,
            description=f"{version.make.upper()} {version.model.upper()} {version.displ or ''}L AUT",
            year="2005",
            marca=version.make.upper(),
            submarca="",
            segment=segment,
            expected_code=version.code,
            perturbation="out_of_year",
        )
    if force_mode == "blocked_moto":
        return BrokerQuery(
            query_id=qid,
            description="YAMAHA MT07 MOTOCICLETA 2024",
            year=str(version.year),
            marca="YAMAHA",
            submarca="",
            segment="MOTO",
            expected_code=version.code,
            perturbation="blocked_moto",
        )
    if force_mode == "sparse":
        return BrokerQuery(
            query_id=qid,
            description=f"{version.make.upper()} {version.model.split()[0].upper()}",
            year=str(version.year),
            marca="",
            submarca="",
            segment=segment,
            expected_code=version.code,
            perturbation="sparse",
        )

    desc, perturbation = _abbreviate_description(version, rng)
    blank_make = rng.random() < 0.15
    blank_sub = rng.random() < 0.72
    marca_val = "" if blank_make else (
        "CHEVY" if version.make == "Chevrolet" and rng.random() < 0.4 else version.make.upper()
    )
    submarca_val = "" if blank_sub else version.model.upper()
    return BrokerQuery(
        query_id=qid,
        description=desc,
        year=str(version.year),
        marca=marca_val,
        submarca=submarca_val,
        segment=segment,
        expected_code=version.code,
        perturbation=perturbation,
    )


def generate_benchmark_splits(
    versions: Sequence[CatalogVersion],
    policy: PolicyConfig,
    *,
    seed: int = 42,
    dev_limit: int = 160,
    test_limit: int = 90,
) -> dict[str, list[BrokerQuery]]:
    """Create reproducible dev, test, and adversarial broker query splits."""
    rng = random.Random(seed)
    ordered = sorted(versions, key=lambda v: (v.year, v.code))

    # Group by (year, make, model) to identify transmission-pair candidates cleanly
    by_group: dict[tuple[int, str, str], list[CatalogVersion]] = defaultdict(list)
    for ver in ordered:
        by_group[(ver.year, ver.make, ver.model)].append(ver)

    shuffled = list(ordered)
    rng.shuffle(shuffled)

    dev_queries: list[BrokerQuery] = []
    test_queries: list[BrokerQuery] = []

    dev_versions = shuffled[: min(dev_limit, len(shuffled))]
    test_versions = shuffled[min(dev_limit, len(shuffled)) : min(dev_limit + test_limit, len(shuffled))]
    if not test_versions:
        test_versions = shuffled[: min(test_limit, len(shuffled))]

    for idx, ver in enumerate(dev_versions, start=1):
        dev_queries.append(_build_query_for_version(f"dev_{idx:04d}", ver, policy, rng))

    for idx, ver in enumerate(test_versions, start=1):
        # Ensure test split contains clear clean cases AND genuine ambiguous cases
        if idx % 7 == 0:
            q = _build_query_for_version(f"test_{idx:04d}", ver, policy, rng, force_mode="omit_transmission")
        elif idx % 13 == 0:
            q = _build_query_for_version(f"test_{idx:04d}", ver, policy, rng, force_mode="sparse")
        else:
            q = _build_query_for_version(f"test_{idx:04d}", ver, policy, rng)
        test_queries.append(q)

    # Adversarial split: off-year, blocked moto, sparse ambiguous, plus transmission pairs
    adversarial: list[BrokerQuery] = []
    adv_idx = 1
    for ver in ordered[:8]:
        adversarial.append(
            _build_query_for_version(f"adv_{adv_idx:04d}", ver, policy, rng, force_mode="out_of_year")
        )
        adv_idx += 1
    for ver in ordered[8:12]:
        adversarial.append(
            _build_query_for_version(f"adv_{adv_idx:04d}", ver, policy, rng, force_mode="blocked_moto")
        )
        adv_idx += 1
    for ver in ordered[12:20]:
        adversarial.append(
            _build_query_for_version(f"adv_{adv_idx:04d}", ver, policy, rng, force_mode="sparse")
        )
        adv_idx += 1

    return {
        "dev": dev_queries,
        "test": test_queries,
        "adversarial": adversarial,
    }
