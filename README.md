# Texas legislative models

This repository builds a canonical Texas legislative-election warehouse, a
retrospective Candidate Margin Overperformance (CMO) index, and a separate
baseline-first 2026 Texas House and Senate forecast.

The 2024 foundation now includes RDH block-disaggregated legislative and presidential
returns, block CVAP, and ACS race/education estimates aggregated to all 150 House and
31 Senate districts. Block-group ACS counts are assigned across split districts using
block-level CVAP weights; this approximation is explicitly retained in the output.

Historical leakage-safe ACS features and plan-comparable presidential trends now cover
2012-2024. The official SOS 2026 general-election portal supplies 323 candidates across
150 House and 16 scheduled Senate races. The full TEC filer database resolves 313
candidate filer IDs and matches 297 candidates to an applicable July 15 report;
three baseline-only environment scenarios are built.

CMO is a cross-fitted race residual for contested Democratic-versus-Republican
general elections. It is not a causal candidate effect and is not itself the
2026 forecast. The prospective forecast starts from the 2024 presidential
margin in the applicable legislative districts and promotes additional layers
only when they improve expanding-window forward tests.

## Status

The historical warehouse uses official Texas SOS legislative and statewide
returns for 2012-2024. The source catalog and cycle/plan matrix are implemented,
acquisition is hash-tracked, and Texas Legislative Council district allocations
are retained with provenance.

## Commands

```powershell
python -m pip install -r requirements.txt
python scripts/build_source_catalog.py
python scripts/acquire_sources.py --group bootstrap
python scripts/acquire_sources.py --group plan_crosswalk
python scripts/ingest_rdh_2024.py
python scripts/ingest_rdh_2024_blocks.py
python scripts/ingest_rdh_2024_demographics.py
python scripts/build_2024_district_demographics.py
python scripts/download_historical_acs_block_groups.py
python scripts/build_presidential_trends.py
python scripts/build_historical_district_demographics.py
python scripts/build_election_database.py
python scripts/audit_candidate_identity.py
python scripts/build_tlc_district_baselines.py
python scripts/build_historical_features.py
python scripts/fit_cmo.py
python scripts/acquire_2026_candidate_roster.py
python scripts/build_tec_filer_crosswalk.py
python scripts/build_2026_forecast.py
python scripts/build_readiness.py
python -m pytest scripts/tests -q
```

Raw provider files are immutable inputs under `data/raw`. Derived tables and
the SQLite warehouse belong under `data/processed`. Publication files under
`docs` must never be used as upstream model inputs.

For coordinated or parallel agent work, follow the
[dedicated agent workflow](project_docs/coordination/AGENT_WORKFLOW.md). It
defines domain ownership, task and handoff contracts, the single-writer
warehouse rule, and independent release gates. Validate the task ledger with:

```powershell
python scripts/validate_agent_workflow.py
```
