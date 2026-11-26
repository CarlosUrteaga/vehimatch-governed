# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Canonical v2 contract fingerprint computation and CLI verification."""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import yaml


def compute_contract_fingerprint(data: dict) -> str:
    """Compute vogtcon-compatible SHA-256 fingerprint over parsed contract data."""
    payload = deepcopy(data)
    payload.pop("contract_fingerprint", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_or_stamp_contract(path: Path, *, stamp: bool = False) -> str:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Contract YAML must contain a mapping")
    expected = compute_contract_fingerprint(data)
    if stamp:
        data["contract_fingerprint"] = expected
        path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return expected
    actual = data.get("contract_fingerprint")
    if actual != expected:
        raise ValueError(f"Contract fingerprint mismatch: expected {expected}, got {actual}")
    return expected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", action="store_true")
    group.add_argument("--stamp", action="store_true")
    args = parser.parse_args()

    fp = verify_or_stamp_contract(args.contract, stamp=args.stamp)
    print(fp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
