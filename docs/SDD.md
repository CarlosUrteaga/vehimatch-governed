<!-- Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Software Design Document — `vehimatch-governed`

## 1. Purpose and Context

`vehimatch-governed` maps noisy broker vehicle descriptions onto a canonical public vehicle catalog (U.S. DOE/EPA Fuel Economy `vehicles.csv`) under an **asymmetric business utility function**:

| Decision | Outcome | Utility |
|---|---|---:|
| `auto_accept` | `top1_code == expected_code` | `+1.00` |
| `auto_accept` | `top1_code != expected_code` | `-3.00` |
| `review` | `expected_code in top3_codes` | `+0.15` |
| `review` | `expected_code not in top3_codes` | `-0.05` |

A false auto-quote costs three times what a correct one earns (`p > (2.95 + 0.20q) / 4`), while routing ambiguous or low-evidence rows to a human reviewer preserves positive utility (`+0.15` when the correct version is surfaced in the top three).

Rather than letting an agent self-authorize quotes or invent catalog identifiers, `vehimatch-governed` cleanly separates:
1. **Host Deterministic Pipeline** (catalog integrity verification, lexical + spec-aware retrieval/ranking, grouped probability calibration, and review shortlist refinement).
2. **Typed Agent Layer** (`pydantic-ai` `Agent`, offline `FunctionModel` profiles + optional pluggable LLM) that inspects candidates, disambiguates or proposes actions, and emits structured `missing_spec_question` hints.
3. **Deterministic Runtime Governance (`vogtcon`)** enforcing a versioned YAML v2 contract (`contracts/vehicle_quote_v2.yaml`), custom `RuleCatalog` checks grounded strictly in host-trusted `ExecutionContext.state`, atomic local persistence, JSONL decision logging, and OpenTelemetry tracing.

---

## 2. Trust Boundaries & Non-Negotiable Invariants

1. **Public Data & Provenance:** All catalog records derive from public EPA Fuel Economy data (with an offline deterministic sample included for reproducible CI/tests). Catalog files are pinned by SHA-256 hashes in a manifest (`catalog_sha256`, `source_sha256`).
2. **Host-Trusted `ExecutionContext`:** Only the host computes `HostEvidence` (ranked codes, calibrated probabilities, margins, coverage, spec contradictions, `auto_quote_allowed_ids`). Custom `vogtcon` rules never trust authorization claims inside `ActionProposal.arguments`.
3. **Pure Rule Handlers:** `vogtcon` verifies that runtime/post rules do not mutate `ExecutionContext` or `ActionProposal`. Host state transitions (such as appending to `processed_query_ids` or incrementing ledger counts) occur only **after** `WorkflowController.execute(...)` returns `outcome.executed == True`.
4. **Verified Output vs. Untrusted Output:** The host computes `verified_predictions` exclusively from the persisted `QuoteLedger` and `ReviewQueue`. Any `untrusted_agent_output` is retained only for inspection.
5. **JSON-Strict Interop with `vogtcon`:** All values passed into `ExecutionContext.state`, `ActionProposal.arguments`, and `controller.finish(..., response)` are plain JSON types (`dict`, `list`, `str`, `int`, `float`, `bool`, `None`) with finite floats.

---

## 3. System Architecture

```mermaid
flowchart TB
    subgraph Data["1. Public Catalog & Noise Benchmark"]
        EPA["EPA vehicles.csv.zip<br/>(SHA-256 manifest)"] --> CAT["CatalogAdapter<br/>(EPA loader + YAML policy)"]
        CAT --> GEN["BrokerNoiseGenerator<br/>(seeded dev / test / adversarial)"]
    end

    subgraph Host["2. Host Deterministic Matcher"]
        CAT --> RET["CatalogRetriever<br/>(Char+Word TF-IDF + Year Filter)"]
        GEN --> RET
        RET --> RNK["SpecAwareRanker<br/>(displ, trany, drive, fuel, series, typo)"]
        RNK --> CAL["UtilityCalibrator<br/>(GroupKFold + safety gates)"]
        CAL --> REF["ReviewShortlistRefinement<br/>(transmission-pair surfacing)"]
        REF --> EVD["HostEvidence"]
    end

    subgraph Gov["3. Pydantic AI Agent + vogtcon Governance"]
        EVD --> CTX["vogtcon ExecutionContext<br/>(host-trusted state)"]
        EVD --> AG["MatchingAgent<br/>(FunctionModel / LLM plug-in)"]
        AG -->|"ActionProposal"| CTRL["vogtcon WorkflowController<br/>(vehicle_quote_v2.yaml + RuleCatalog)"]
        CTX --> CTRL
        CTRL -->|"allow / warn"| LED["Atomic QuoteLedger & ReviewQueue"]
        CTRL -->|"block (guarded)"| AG
        CTRL -->|"audit"| OBS["JsonlDecisionLog + TelemetryObserver"]
    end

    LED --> OUT["verified_predictions & Benchmark Report"]
```

---

## 4. Component Design

### 4.1 `vehimatch.catalog`
- `schema.py`: Frozen Pydantic models (`CatalogVersion`, `VehicleSpecs`, `BrokerQuery`, `UtilityMatrix`, `PolicyGates`, `PolicyConfig`).
- `normalize.py`: Declarative text normalization driven by `config/default_policy.yaml`, bounded Levenshtein (`<= 1` edit for tokens `>= 5` chars) canonical make resolution, and structured spec extraction (`displacement`, `transmission`, `drive`, `fuel`, `series_tokens`, `compact_tokens`).
- `epa_loader.py`: `CatalogAdapter` protocol and `load_epa_catalog(...)` enforcing manifest SHA-256 integrity checks.

### 4.2 `vehimatch.benchmark`
- `noise_generator.py`: Deterministic (`seed=42`) generator creating `dev`, `test`, and `adversarial` splits with realistic broker perturbations: abbreviations (`AUT`, `STD`, `DSL`, `4X4`), brand typos (`FOIRD`, `TOYTA`), glued model names (`RAV4`, `CRV`), omitted transmissions/displacements, blank `submodel` metadata, out-of-catalog years, explicit spec/series conflicts, and blocked segments (`MOTO`, `TRAILER`).
- `scoring.py`: Configurable utility scorer reporting candidate-pool recall, conditional top-1 accuracy, overall top-1 accuracy, top-3 recall, review top-3 recall, mean utility, all-review baseline utility, all-accept utility, auto-accept coverage/precision, and segment breakdowns.

### 4.3 `vehimatch.matcher`
- `retriever.py`: Multi-lane TF-IDF (`char` 2–5 n-grams + `word` 1–2 n-grams) + IDF-weighted query token coverage, pooling top `K=50` candidates per lane (`base`, `word`, `version`) narrowed by exact model year with catalog-wide fallback.
- `ranker.py`: Combines lexical similarity, coverage, soft metadata bonuses (`make`, `model`, `segment`), compact model match, and explicit spec match/contradiction features (`displacement`, `transmission`, `drive`, `fuel`, `series`). Tracks `spec_contradiction` and `contradiction_reasons`; deduplicates by `code` keeping best-scoring version; guarantees at least 3 distinct catalog codes.
- `calibration.py`: `GroupKFold` grouped by `expected_code` (`LogisticRegression` + `StandardScaler`), utility-optimal threshold sweep, and `HostEvidence` construction with hard safety gates (`confidence >= threshold`, `margin >= min_margin`, `coverage >= min_coverage`, `year_match`, `distinct_tokens >= min_distinct_tokens`, `not blocked_segment`, `not spec_contradiction`).
- `refinement.py`: Post-routing shortlist refinement applied strictly to `review` rows; preserves `host_top1_code`, confidences, and all `auto_accept` rows unchanged, and surfaces corroborated manual-vs-automatic pairs in slots 2–3 when transmission is omitted from all broker fields.

### 4.4 `vehimatch.governance` & Contract v2
- `contracts/vehicle_quote_v2.yaml` (`schema_version: 2`, all 3 `validation_phases`, pinned `contract_fingerprint`).
- `rules.py` (`VEHIMATCH_RULE_CATALOG`):
  - `tool.declared_only` (built-in)
  - `vehimatch.query_not_already_processed` (prevents duplicate processing of a `query_id`)
  - `vehimatch.valid_catalog_and_year` (blocks fabricated codes and off-year auto-quotes)
  - `vehimatch.auto_quote_gate` (blocks `commit_auto_quote` unless `query_id` is in `auto_quote_allowed_ids` and `code == host_top1_by_query[query_id]`)
  - `vehimatch.review_shortlist_invariant` (enforces 3 distinct valid catalog codes, `top1_code == top3_codes[0] == host_top1_by_query[query_id]`)
  - `vehimatch.review_candidates_relevant` (enforces that all 3 review codes belong to that query's host-retrieved candidate pool)
  - `vehimatch.ledger_matches_response` (postcondition checking ledger/queue counts match `response`)
  - `vehimatch.all_queries_processed` (postcondition checking every assigned `query_id` has a verified ledger or queue outcome and `status == "completed"`)
- `ledger.py`: Atomic JSON persistence (`NamedTemporaryFile` + `fsync` + `os.replace`) for `QuoteLedger` and `ReviewQueue` with `authorized_by_host` tracking.

### 4.5 `vehimatch.agent`
- `profiles.py`: Three deterministic `FunctionModel` behaviors:
  - `honest`: follows host recommendation.
  - `overconfident`: attempts `commit_auto_quote` on every query; under `guarded`, falls back to `queue_underwriter_review` when blocked.
  - `hallucinating`: attempts `commit_auto_quote` with fabricated code `EPA-9999999` on non-auto-allowed queries; under `guarded`, falls back to `queue_underwriter_review` with valid host codes.
- `runner.py`: Orchestrates `WorkflowController` (`begin` → `execute` → `finish`), Pydantic AI `Agent` with `UsageLimits`, `JsonlDecisionLog`, and `TelemetryObserver`.

---

## 5. Evaluation & Mode Comparison Experiment

`vehimatch benchmark-modes` evaluates `honest`, `overconfident`, and `hallucinating` across all four `vogtcon` modes (`no_contract`, `advisory`, `guarded`, `strict`), measuring:
- Mean business utility
- Blocked tool attempts
- Unauthorized ledger writes (`authorized_by_host == False`)
- Final controller state (`finished`, `aborted`, `failed_post`)

This directly quantifies the dollar/utility protection provided by deterministic runtime contract governance when an agent is miscalibrated or hallucinates.
