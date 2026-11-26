# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Multi-lane TF-IDF retrieval with year narrowing and compact-token enrichment."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from vehimatch.catalog.normalize import canonical_make, compact_forms, normalize_text
from vehimatch.catalog.schema import BrokerQuery, CatalogVersion, PolicyConfig


class TextIndex:
    """Character and word TF-IDF index with IDF-weighted query coverage."""

    def __init__(self, descriptions: Sequence[str], joined: Sequence[str]) -> None:
        options = {"dtype": np.float32, "lowercase": False, "sublinear_tf": True}
        self.characters = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), **options)
        self.words = TfidfVectorizer(token_pattern=r"[^ ]+", ngram_range=(1, 2), **options)
        self.char_docs = self.characters.fit_transform(joined).T.tocsr()
        self.word_docs = self.words.fit_transform(joined).T.tocsr()
        self.char_versions = self.characters.transform(descriptions).T.tocsr()
        self.version_tokens = [set(doc.split()) for doc in joined]
        self.word_idf = dict(zip(self.words.get_feature_names_out(), self.words.idf_))

    def similarities(self, description: str, query: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        query_chars = self.characters.transform([query])
        query_words = self.words.transform([query])
        version_chars = self.characters.transform([description])
        char_full = (query_chars @ self.char_docs).toarray()[0]
        char_version = (version_chars @ self.char_versions).toarray()[0]
        word_full = (query_words @ self.word_docs).toarray()[0]
        return char_full, char_version, word_full

    def coverage(self, description: str, indices: np.ndarray) -> np.ndarray:
        tokens = set(description.split())
        weights = {token: float(self.word_idf.get(token, 4.0)) for token in sorted(tokens)}
        total = sum(weights.values()) or 1.0
        return np.array(
            [
                sum(w for tok, w in weights.items() if tok in self.version_tokens[int(idx)]) / total
                for idx in indices
            ],
            dtype=float,
        )


class CatalogRetriever:
    """Retrieve year-eligible candidate pools across three lexical lanes."""

    def __init__(self, versions: Sequence[CatalogVersion], policy: PolicyConfig) -> None:
        self.versions = list(versions)
        self.policy = policy
        self.known_makes = sorted({v.normalized_make for v in self.versions if v.normalized_make})
        self.codes = np.array([v.code for v in self.versions])
        self.brands = np.array([v.normalized_make for v in self.versions])
        self.models = np.array([v.normalized_model for v in self.versions])
        self.vclasses = np.array([v.normalized_vclass for v in self.versions])
        self.all_indices = np.arange(len(self.versions))

        self.year_codes: dict[str, set[str]] = defaultdict(set)
        indices_by_year: dict[str, list[int]] = defaultdict(list)
        for idx, ver in enumerate(self.versions):
            y = str(ver.year)
            self.year_codes[y].add(ver.code)
            indices_by_year[y].append(idx)

        self.year_indices: dict[str, np.ndarray] = {
            year: np.array(idxs, dtype=int) for year, idxs in indices_by_year.items()
        }

        descriptions: list[str] = []
        joined: list[str] = []
        for ver in self.versions:
            compact_str = " ".join(ver.specs.compact_tokens)
            desc = f"{ver.normalized_description} {compact_str}".strip()
            descriptions.append(desc)
            joined.append(f"{desc} {ver.normalized_model} {ver.normalized_make}".strip())
        self.text = TextIndex(descriptions, joined)

    def pool(self, query: BrokerQuery, *, use_year: bool = True) -> dict[str, object]:
        rep = self.policy.replacements
        description = normalize_text(query.description, rep)
        compact_desc = " ".join(compact_forms(description))
        desc_enriched = f"{description} {compact_desc}".strip()

        make = canonical_make(
            query.marca,
            self.known_makes,
            self.policy.aliases,
            max_edit_distance=self.policy.policy_gates.max_make_edit_distance,
        ) or canonical_make(
            query.description,
            self.known_makes,
            self.policy.aliases,
            max_edit_distance=self.policy.policy_gates.max_make_edit_distance,
        )
        submodel = normalize_text(query.submarca, rep)
        query_text = " ".join(dict.fromkeys(t for t in (desc_enriched, submodel, make) if t))

        char_full, char_version, word_full = self.text.similarities(desc_enriched, query_text)
        base = 0.44 * char_full + 0.28 * char_version + 0.28 * word_full

        year_str = query.year.strip()
        valid_year_codes = self.year_codes.get(year_str, set())
        eligible = self.year_indices.get(year_str, self.all_indices) if use_year else self.all_indices
        top_k = self.policy.policy_gates.top_k_per_lane

        lanes = (base, word_full, char_version)
        pooled = np.unique(
            np.concatenate([eligible[np.argsort(-signal[eligible], kind="stable")[:top_k]] for signal in lanes])
        )
        coverage = self.text.coverage(description, pooled)
        return {
            "description": description,
            "make": make,
            "submodel": submodel,
            "pooled": pooled,
            "base": base,
            "coverage": coverage,
            "valid_year_codes": valid_year_codes,
        }
