# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Integrity-pinned EPA catalog loader and PolicyConfig loader."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Protocol

import yaml

from .normalize import extract_specs, normalize_text
from .schema import CatalogVersion, PolicyConfig


class CatalogIntegrityError(ValueError):
    """Raised when a catalog CSV or its manifest fails validation or SHA-256 checks."""


class CatalogAdapter(Protocol):
    def load(self) -> list[CatalogVersion]:
        ...


def load_policy(path: Path) -> PolicyConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Policy config must be a YAML mapping")
    return PolicyConfig.model_validate(raw)


def _parse_optional_float(raw: str) -> float | None:
    text = raw.strip()
    if not text or text.upper() in {"NA", "NONE"}:
        return None
    val = float(text)
    return val if val > 0.0 else None


def _parse_optional_int(raw: str) -> int | None:
    text = raw.strip()
    if not text or text.upper() in {"NA", "NONE"}:
        return None
    val = int(float(text))
    return val if val > 0 else None


def load_epa_catalog(
    csv_path: Path,
    manifest_path: Path,
    policy: PolicyConfig,
) -> list[CatalogVersion]:
    """Load an EPA-normalized catalog after verifying SHA-256 provenance against manifest."""
    if not manifest_path.exists():
        raise CatalogIntegrityError(f"Missing catalog manifest: {manifest_path}")
    if not csv_path.exists():
        raise CatalogIntegrityError(f"Missing catalog CSV: {csv_path}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CatalogIntegrityError("Invalid catalog manifest JSON") from exc

    if not manifest.get("source_sha256") or not manifest.get("retrieved_on"):
        raise CatalogIntegrityError("Catalog manifest is missing provenance fields")

    csv_bytes = csv_path.read_bytes()
    actual_sha = hashlib.sha256(csv_bytes).hexdigest()
    if actual_sha != manifest.get("catalog_sha256"):
        raise CatalogIntegrityError(
            f"Catalog SHA-256 mismatch: expected {manifest.get('catalog_sha256')}, got {actual_sha}"
        )

    rows = list(csv.DictReader(csv_bytes.decode("utf-8").splitlines()))
    if not rows:
        raise CatalogIntegrityError("Catalog CSV is empty")
    if "row_count" in manifest and int(manifest["row_count"]) != len(rows):
        raise CatalogIntegrityError(
            f"Catalog row count mismatch: expected {manifest['row_count']}, got {len(rows)}"
        )

    versions: list[CatalogVersion] = []
    seen_codes: set[str] = set()
    for row in rows:
        code = (row.get("code") or "").strip()
        if not code or code in seen_codes:
            raise CatalogIntegrityError(f"Invalid or duplicate catalog code: {code!r}")
        seen_codes.add(code)

        make = (row.get("make") or "").strip()
        model = (row.get("model") or "").strip()
        description = (row.get("description") or "").strip()
        vclass = (row.get("vclass") or "").strip()
        norm_make = normalize_text(make)
        norm_make = {
            normalize_text(k): normalize_text(v) for k, v in policy.aliases.items()
        }.get(norm_make, norm_make)
        norm_model = normalize_text(model, policy.replacements)
        norm_desc = normalize_text(description, policy.replacements)
        norm_vclass = normalize_text(vclass, policy.replacements)
        specs = extract_specs(description, policy.replacements)

        versions.append(
            CatalogVersion(
                code=code,
                epa_id=(row.get("epa_id") or "").strip(),
                year=int(row["year"]),
                make=make,
                model=model,
                vclass=vclass,
                trany=(row.get("trany") or "").strip(),
                displ=_parse_optional_float(row.get("displ") or ""),
                cylinders=_parse_optional_int(row.get("cylinders") or ""),
                drive=(row.get("drive") or "").strip(),
                fuel_type=(row.get("fuel_type") or "").strip(),
                description=description,
                normalized_make=norm_make,
                normalized_model=norm_model,
                normalized_description=norm_desc,
                normalized_vclass=norm_vclass,
                specs=specs,
            )
        )
    return versions
