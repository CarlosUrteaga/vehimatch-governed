# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Fetch or convert public U.S. DOE/EPA Fuel Economy vehicle data with SHA-256 pinning."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
import urllib.request
import zipfile

EPA_VEHICLES_ZIP_URL = "https://www.fueleconomy.gov/feg/epadata/vehicles.csv.zip"
REQUIRED_SOURCE_COLUMNS = (
    "id",
    "year",
    "make",
    "model",
    "VClass",
    "trany",
    "displ",
    "cylinders",
    "drive",
    "fuelType",
)
OUTPUT_COLUMNS = (
    "code",
    "epa_id",
    "year",
    "make",
    "model",
    "vclass",
    "trany",
    "displ",
    "cylinders",
    "drive",
    "fuel_type",
    "description",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_description(row: dict[str, str]) -> str:
    parts = [row.get("make", "").strip(), row.get("model", "").strip()]
    displ = row.get("displ", "").strip()
    if displ and displ.upper() not in {"NA", "NONE"}:
        try:
            parts.append(f"{float(displ):.1f}L")
        except ValueError:
            parts.append(displ)
    for key in ("trany", "drive", "fuelType", "VClass"):
        val = row.get(key, "").strip()
        if val and val.upper() not in {"NA", "NONE"}:
            parts.append(val)
    return " ".join(part for part in parts if part)


def normalize_epa_csv_bytes(
    raw_csv: bytes,
    *,
    out_csv_path: Path,
    manifest_path: Path,
    source_url: str,
    source_sha256: str,
    min_year: int = 2015,
    max_rows: int | None = None,
) -> dict[str, object]:
    text_stream = io.StringIO(raw_csv.decode("utf-8", errors="replace"))
    reader = csv.DictReader(text_stream)
    missing = [col for col in REQUIRED_SOURCE_COLUMNS if col not in (reader.fieldnames or ())]
    if missing:
        raise ValueError(f"Missing required EPA columns: {', '.join(missing)}")

    rows_out: list[dict[str, str]] = []
    seen_codes: set[str] = set()
    for row in reader:
        epa_id = (row.get("id") or "").strip()
        year_str = (row.get("year") or "").strip()
        make = (row.get("make") or "").strip()
        model = (row.get("model") or "").strip()
        if not epa_id or not year_str or not make or not model:
            continue
        try:
            year_int = int(year_str)
        except ValueError:
            continue
        if year_int < min_year:
            continue
        code = f"EPA-{epa_id}"
        if code in seen_codes:
            continue
        seen_codes.add(code)
        rows_out.append({
            "code": code,
            "epa_id": epa_id,
            "year": str(year_int),
            "make": make,
            "model": model,
            "vclass": (row.get("VClass") or "").strip(),
            "trany": (row.get("trany") or "").strip(),
            "displ": (row.get("displ") or "").strip(),
            "cylinders": (row.get("cylinders") or "").strip(),
            "drive": (row.get("drive") or "").strip(),
            "fuel_type": (row.get("fuelType") or "").strip(),
            "description": build_description(row),
        })
        if max_rows is not None and len(rows_out) >= max_rows:
            break

    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows_out)
    catalog_bytes = buffer.getvalue().encode("utf-8")
    out_csv_path.write_bytes(catalog_bytes)

    manifest = {
        "schema_version": 1,
        "source_url": source_url,
        "retrieved_on": datetime.now(timezone.utc).date().isoformat(),
        "source_sha256": source_sha256,
        "catalog_sha256": sha256_bytes(catalog_bytes),
        "row_count": len(rows_out),
        "min_year": min_year,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def download_epa_zip(url: str = EPA_VEHICLES_ZIP_URL, timeout: float = 30.0) -> tuple[bytes, str]:
    req = urllib.request.Request(url, headers={"User-Agent": "vehimatch-governed/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        zip_bytes = resp.read()
    zip_sha = sha256_bytes(zip_bytes)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_names = [name for name in zf.namelist() if name.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("EPA zip archive contained no CSV file")
        raw_csv = zf.read(csv_names[0])
    return raw_csv, zip_sha


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--download", action="store_true", help="Download vehicles.csv.zip from FuelEconomy.gov")
    group.add_argument("--from-local-csv", type=Path, help="Build pinned catalog from a local EPA-schema CSV")
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--csv-name", default="catalog_versions.csv")
    parser.add_argument("--manifest-name", default="catalog_manifest.json")
    parser.add_argument("--min-year", type=int, default=2015)
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    if args.download:
        raw_csv, source_sha = download_epa_zip()
        source_url = EPA_VEHICLES_ZIP_URL
    else:
        raw_csv = args.from_local_csv.read_bytes()
        source_sha = sha256_bytes(raw_csv)
        source_url = f"local:{args.from_local_csv.name}"

    manifest = normalize_epa_csv_bytes(
        raw_csv,
        out_csv_path=args.out_dir / args.csv_name,
        manifest_path=args.out_dir / args.manifest_name,
        source_url=source_url,
        source_sha256=source_sha,
        min_year=args.min_year,
        max_rows=args.max_rows,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
