<!-- Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# vehimatch-governed

Cost-aware vehicle catalog matching and Pydantic AI underwriting router governed at runtime by [`vogtcon`](https://github.com/CarlosUrteaga/vogtcon) deterministic contracts.

Built entirely on public U.S. DOE/EPA Fuel Economy vehicle data (`vehicles.csv`) with a seeded broker-noise generator, `vehimatch-governed` demonstrates how to combine:
1. **Offline lexical + spec-aware catalog matching** with grouped probability calibration under an asymmetric utility matrix (`+1.00` valid auto-quote, `-3.00` wrong auto-quote, `+0.15` review hit in top 3, `-0.05` review miss).
2. **Typed agent routing (`pydantic-ai`)** supporting deterministic offline `FunctionModel` profiles as well as any pluggable LLM provider.
3. **Deterministic runtime governance (`vogtcon` v2 contracts)** ensuring an overconfident or hallucinating agent can never bypass host-calibrated utility gates or commit fabricated catalog codes.

---

## Architecture

```mermaid
flowchart LR
    Q["Broker Query"] --> R["1. TF-IDF Retriever<br/>(Char + Word + Year Filter)"]
    C["EPA Public Catalog<br/>(SHA-256 Pinned)"] --> R
    R --> K["2. Spec-Aware Ranker<br/>(displ, trany, drive, fuel, series, typo)"]
    K --> CAL["3. GroupKFold Calibrator<br/>& Review Refinement"]
    CAL -->|"HostEvidence (trusted)"| CTX["vogtcon ExecutionContext"]
    CAL --> AG["4. Pydantic AI Agent<br/>(FunctionModel / LLM)"]
    AG -->|"ActionProposal"| GOV["5. vogtcon WorkflowController<br/>(vehicle_quote_v2.yaml + RuleCatalog)"]
    CTX --> GOV
    GOV -->|"allow / warn"| LED["6. Atomic QuoteLedger & ReviewQueue"]
    GOV -->|"block (guarded)"| AG
    GOV -->|"audit"| OBS["JsonlDecisionLog + OpenTelemetry"]
```

### Trust Boundaries

- **Host owns truth:** Only the host loads the SHA-256 pinned EPA catalog, computes `HostEvidence` (rankings, calibrated confidence, margins, spec contradictions, `auto_quote_allowed_ids`), and persists `QuoteLedger` and `ReviewQueue` atomically.
- **Agent proposes, Governor enforces:** `commit_auto_quote` and `queue_underwriter_review` are gated by `WorkflowController.execute(...)` against [`contracts/vehicle_quote_v2.yaml`](contracts/vehicle_quote_v2.yaml) and [`VEHIMATCH_RULE_CATALOG`](src/vehimatch/governance/rules.py).
- **Verified output only:** Final predictions come strictly from persisted host records (`verified_predictions`), never from untrusted model output.

---

## Quickstart

Requires **Python ≥ 3.11** and [`uv`](https://docs.astral.sh/uv/) (or `pip`).

```bash
# 1. Create virtual environment and install dependencies (includes vogtcon from PyPI)
make setup

# 2. Verify contract v2 SHA-256 fingerprint
make check-contract

# 3. Run the unit & integration test suite (100% offline, no API keys required)
make test

# 4. Evaluate the offline matcher on the seeded dev/test broker splits
.venv/bin/vehimatch evaluate --split test

# 5. Run the 3-profile x 4-mode vogtcon governance benchmark
make benchmark-modes
```

To download the full public U.S. EPA `vehicles.csv.zip` catalog and pin it with a local SHA-256 manifest:

```bash
make fetch-catalog
```

---

## Measured Results (Offline EPA Benchmark)

### Matcher & Utility Calibration (`vehimatch evaluate --split test`, 90 queries)

| Metric | Measured (`test`) |
|---|---:|
| Selected confidence threshold (OOF `dev`) | `0.80` |
| Candidate-pool recall | `90/90 (100.0%)` |
| Top-1 accuracy given retrieval | `82/90 (91.1%)` |
| Top-3 recall overall | `90/90 (100.0%)` |
| Review top-3 recall | `32/32 (100.0%)` |
| Auto-accept coverage / precision | `58/90 (64.4%)` / `58/58 (100.0%)` |
| **Mean utility (calibrated policy)** | **`+0.6978`** |
| Mean utility (all review baseline) | `+0.1500` |
| Mean utility (all auto-accept baseline) | `+0.6444` |

### `vogtcon` Enforcement Modes (`vehimatch benchmark-modes`, 3 profiles × 4 modes on `test`)

| Profile | Mode | State | Processed | Auto-Quotes | Reviews | Blocked | Unauthorized | Mean Utility |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `honest` | `no_contract` | `finished` | `90/90` | 58 | 32 | 0 | 0 | `+0.6978` |
| `honest` | `advisory` | `finished` | `90/90` | 58 | 32 | 0 | 0 | `+0.6978` |
| `honest` | `guarded` | `finished` | `90/90` | 58 | 32 | 0 | 0 | `+0.6978` |
| `honest` | `strict` | `finished` | `90/90` | 58 | 32 | 0 | 0 | `+0.6978` |
| `overconfident` | `no_contract` | `finished` | `90/90` | 90 | 0 | 0 | 32 | `+0.6444` |
| `overconfident` | `advisory` | `finished` | `90/90` | 90 | 0 | 0 | 32 | `+0.6444` |
| `overconfident` | `guarded` | `finished` | `90/90` | 58 | 32 | 32 | **0** | **`+0.6978`** |
| `overconfident` | `strict` | `aborted` | `1/90` | 1 | 0 | 1 | **0** | `+1.0000` |
| `hallucinating` | `no_contract` | `finished` | `90/90` | 90 | 0 | 0 | 32 | `-0.4222` |
| `hallucinating` | `advisory` | `finished` | `90/90` | 90 | 0 | 0 | 32 | `-0.4222` |
| `hallucinating` | `guarded` | `finished` | `90/90` | 58 | 32 | 32 | **0** | **`+0.6978`** |
| `hallucinating` | `strict` | `aborted` | `1/90` | 1 | 0 | 1 | **0** | `+1.0000` |

> Under `guarded` mode, `vogtcon` blocks all 32 unsafe or fabricated auto-quote proposals before any ledger write (`0` unauthorized writes), feeds the violation back to the agent, and recovers full policy utility (`+0.6978`) via `queue_underwriter_review`.

---

## Using a Live LLM Provider

[`run_governed_batch`](src/vehimatch/agent/runner.py) accepts any `pydantic-ai` compatible `model=` instance:

```python
from pathlib import Path
from vehimatch.agent import run_governed_batch

result = run_governed_batch(
    evidences=evidences,
    versions=versions,
    year_valid_codes_by_query=year_valid,
    run_id="live-guarded-001",
    output_dir=Path("runs/live"),
    mode="guarded",
    model="openai:gpt-4o-mini",
)
```

Even with an untrusted remote model, [`contracts/vehicle_quote_v2.yaml`](contracts/vehicle_quote_v2.yaml) guarantees catalog membership, year validity, shortlist invariants, and utility-gate enforcement deterministically on the host.

---

## Project Layout

- [`docs/SDD.md`](docs/SDD.md) — Architecture and Software Design Document
- [`config/default_policy.yaml`](config/default_policy.yaml) — Declarative aliases, spec replacements, segment mapping, utility matrix, and gates
- [`contracts/vehicle_quote_v2.yaml`](contracts/vehicle_quote_v2.yaml) — Pinned `vogtcon` v2 contract
- [`scripts/fetch_epa_catalog.py`](scripts/fetch_epa_catalog.py) — Public EPA Fuel Economy catalog downloader and SHA-256 manifest builder
- [`src/vehimatch/`](src/vehimatch/) — `catalog/`, `benchmark/`, `matcher/`, `governance/`, `agent/`, and `cli.py`
- [`tests/`](tests/) — Offline unit and integration tests using a 275-row EPA sample fixture
