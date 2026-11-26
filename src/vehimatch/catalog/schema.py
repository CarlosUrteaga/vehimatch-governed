# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Typed data boundaries for public vehicle catalogs, queries, and policy config."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class VehicleSpecs(FrozenModel):
    displacement: float | None = None
    transmission: str | None = None
    drive: str | None = None
    fuel: str | None = None
    series_tokens: tuple[str, ...] = ()
    compact_tokens: tuple[str, ...] = ()


class CatalogVersion(FrozenModel):
    code: str = Field(min_length=1)
    epa_id: str = Field(min_length=1)
    year: int
    make: str = Field(min_length=1)
    model: str = Field(min_length=1)
    vclass: str = ""
    trany: str = ""
    displ: float | None = None
    cylinders: int | None = None
    drive: str = ""
    fuel_type: str = ""
    description: str = Field(min_length=1)
    normalized_make: str = ""
    normalized_model: str = ""
    normalized_description: str = ""
    normalized_vclass: str = ""
    specs: VehicleSpecs


class BrokerQuery(FrozenModel):
    query_id: str = Field(min_length=1)
    description: str
    year: str
    marca: str = ""
    submarca: str = ""
    segment: str = ""
    expected_code: str | None = None
    perturbation: str = "clean"


class UtilityMatrix(FrozenModel):
    auto_accept_correct: float = 1.0
    auto_accept_wrong: float = -3.0
    review_hit: float = 0.15
    review_miss: float = -0.05


class PolicyGates(FrozenModel):
    accept_threshold: float = 0.82
    min_margin: float = 0.035
    min_coverage: float = 0.45
    min_distinct_tokens: int = 3
    top_k_per_lane: int = 50
    max_make_edit_distance: int = 1


class PolicyConfig(FrozenModel):
    aliases: dict[str, str] = Field(default_factory=dict)
    replacements: dict[str, str] = Field(default_factory=dict)
    segment_map: dict[str, list[str]] = Field(default_factory=dict)
    blocked_segments: list[str] = Field(default_factory=list)
    utility: UtilityMatrix = Field(default_factory=UtilityMatrix)
    policy_gates: PolicyGates = Field(default_factory=PolicyGates)
