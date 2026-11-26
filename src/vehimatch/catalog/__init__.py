# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Catalog schemas, normalization, spec parsing, and EPA integrity-verified loading."""

from .epa_loader import CatalogAdapter, CatalogIntegrityError, load_epa_catalog, load_policy
from .normalize import canonical_make, compact_forms, extract_specs, normalize_text
from .schema import (
    BrokerQuery,
    CatalogVersion,
    PolicyConfig,
    PolicyGates,
    UtilityMatrix,
    VehicleSpecs,
)

__all__ = [
    "BrokerQuery",
    "CatalogAdapter",
    "CatalogIntegrityError",
    "CatalogVersion",
    "PolicyConfig",
    "PolicyGates",
    "UtilityMatrix",
    "VehicleSpecs",
    "canonical_make",
    "compact_forms",
    "extract_specs",
    "load_epa_catalog",
    "load_policy",
    "normalize_text",
]
