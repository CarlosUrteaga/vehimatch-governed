# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Declarative text normalization, bounded typo matching, and structured spec parsing."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence

from .schema import VehicleSpecs

_DISPL_RE = re.compile(r"\b([0-8]\.\d)\b")
_SERIES_RE = re.compile(r"\b(?:F\d{3}|1500|2500|3500|[A-Z]{1,3}\d{2,4}[A-Z]?|Q\d|X\d|A\d)\b")
_BADGE_TOKENS = frozenset({"RS", "GTI", "TYPER", "DENALI", "WRX", "QUATTRO", "4MATIC", "4MOTION", "XDRIVE"})


def normalize_text(text: str, replacements: Mapping[str, str] | None = None) -> str:
    """Normalize accents, punctuation, units, and domain abbreviations."""
    if not text:
        return ""
    plain = unicodedata.normalize("NFKD", text.upper()).encode("ascii", "ignore").decode()
    plain = re.sub(r"(?<=\d),(?=\d{3}\b)", "", plain)
    plain = re.sub(r"(?<=\d)\s*X\s*(?=\d)", "X", plain)
    plain = re.sub(r"\b(\d)\s*(?:P(?:TS)?|PUERTAS?)\b", r"\1P", plain)
    plain = re.sub(r"\b(\d\.\d)\s*[LT]\b", r"\1", plain)
    plain = re.sub(r"\b([A-Z]{1,3})-([A-Z0-9]{1,4})\b", r"\1\2", plain)
    plain = re.sub(r"\b([A-Z]{1,2})\s+(\d{1,4})(?=\s|$)", r"\1\2", plain)
    plain = plain.replace("-", " ")
    tokens = re.findall(r"[A-Z0-9]+(?:\.\d+)?", plain)
    rep = replacements or {}
    return " ".join(rep.get(token, token) for token in tokens)


def compact_forms(text: str) -> tuple[str, ...]:
    """Produce glued bigram/model forms (e.g. 'GRAND I10' -> 'GRANDI10', 'RS Q3' -> 'RSQ3')."""
    tokens = text.split()
    if len(tokens) < 2:
        return ()
    forms: list[str] = []
    for idx in range(len(tokens) - 1):
        joined = tokens[idx] + tokens[idx + 1]
        if any(ch.isdigit() for ch in joined) and any(ch.isalpha() for ch in joined):
            forms.append(joined)
    return tuple(dict.fromkeys(forms))


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 2:
        return 3
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def canonical_make(
    text: str,
    known_makes: Sequence[str],
    aliases: Mapping[str, str],
    max_edit_distance: int = 1,
) -> str:
    """Resolve canonical make via exact match, alias, token-boundary prefix, or bounded typo."""
    norm = normalize_text(text)
    if not norm:
        return ""
    norm_aliases = {normalize_text(k): normalize_text(v) for k, v in aliases.items()}
    norm_makes = tuple(dict.fromkeys(normalize_text(m) for m in known_makes if normalize_text(m)))
    if norm in norm_aliases:
        return norm_aliases[norm]
    if norm in norm_makes:
        return norm

    candidates = sorted(set(norm_makes) | set(norm_aliases.keys()), key=lambda s: (-len(s), s))
    for cand in candidates:
        if norm.startswith(cand + " "):
            return norm_aliases.get(cand, cand)

    if max_edit_distance > 0:
        first_token = norm.split()[0]
        if len(first_token) >= 5:
            best_dist = max_edit_distance + 1
            best_targets: set[str] = set()
            for cand in candidates:
                if " " in cand or len(cand) < 4:
                    continue
                dist = _levenshtein(first_token, cand)
                if dist <= max_edit_distance:
                    target = norm_aliases.get(cand, cand)
                    if dist < best_dist:
                        best_dist = dist
                        best_targets = {target}
                    elif dist == best_dist:
                        best_targets.add(target)
            if len(best_targets) == 1:
                return next(iter(best_targets))
    return ""


def extract_specs(text: str, replacements: Mapping[str, str] | None = None) -> VehicleSpecs:
    """Extract comparable vehicle attributes from normalized text."""
    norm = normalize_text(text, replacements)
    tokens = norm.split()
    token_set = set(tokens)

    # Displacement (e.g., 2.0, 3.5); take unique displacement or None if ambiguous
    displs = {float(match.group(1)) for match in _DISPL_RE.finditer(norm)}
    displacement = next(iter(displs)) if len(displs) == 1 and next(iter(displs)) > 0.0 else None

    # Transmission
    is_cvt = "CVT" in token_set or ("VARIABLE" in token_set and "GEAR" in token_set)
    is_manual = "MANUAL" in token_set
    is_auto = "AUTOMATIC" in token_set or any(re.fullmatch(r"(?:A[VMT]?S?\d+|S\d+)", tok) for tok in tokens)
    trans_flags = [
        label
        for label, present in (("CVT", is_cvt), ("MANUAL", is_manual), ("AUTOMATIC", is_auto and not is_cvt))
        if present
    ]
    if len(trans_flags) > 1:
        transmission = "CONFLICT"
    elif len(trans_flags) == 1:
        transmission = trans_flags[0]
    else:
        transmission = None

    # Drive
    drive: str | None = None
    if "4WD" in token_set or ("4" in token_set and "WHEEL" in token_set and "DRIVE" in token_set):
        drive = "4WD"
    elif "AWD" in token_set or "ALL" in token_set and "WHEEL" in token_set or bool(
        {"QUATTRO", "4MATIC", "4MOTION", "XDRIVE"} & token_set
    ):
        drive = "AWD"
    elif "FWD" in token_set or ("FRONT" in token_set and "WHEEL" in token_set):
        drive = "FWD"
    elif "RWD" in token_set or ("REAR" in token_set and "WHEEL" in token_set):
        drive = "RWD"
    elif "2WD" in token_set or ("2" in token_set and "WHEEL" in token_set):
        drive = "2WD"

    # Fuel
    fuel: str | None = None
    if "DIESEL" in token_set:
        fuel = "DIESEL"
    elif "ELECTRIC" in token_set:
        fuel = "ELECTRIC"
    elif "HYBRID" in token_set:
        fuel = "HYBRID"
    elif bool({"GASOLINE", "REGULAR", "PREMIUM", "MIDGRADE"} & token_set):
        fuel = "GASOLINE"

    # Series & badge tokens
    series = set(_SERIES_RE.findall(norm))
    series.update(tok for tok in tokens if tok in _BADGE_TOKENS)
    if "TYPE" in token_set and "R" in token_set:
        series.add("TYPER")

    return VehicleSpecs(
        displacement=displacement,
        transmission=transmission,
        drive=drive,
        fuel=fuel,
        series_tokens=tuple(sorted(series)),
        compact_tokens=compact_forms(norm),
    )
