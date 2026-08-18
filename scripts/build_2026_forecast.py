"""Publish a versioned polling-informed 2026 legislative forecast candidate."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, ROOT, ensure_layout

RUN_ID = "TX-2026-POLL-20260817"


def cdf(x: float) -> float:
    return .5 * (1 + math.erf(x / math.sqrt(2)))


def main() -> None:
    ensure_layout()
    base = pd.read_csv(PROCESSED / "features" / "2026_direct_baseline.csv")
    races = pd.read_csv(PROCESSED / "features" / "2026_race_universe.csv")
    polling = pd.read_csv(PROCESSED / "features" / "2026_polling_environment.csv").set_index("feature")
    demo = pd.read_csv(PROCESSED / "features" / "2026_polling_demographic_sensitivity.csv")
    history = pd.read_csv(PROCESSED / "features" / "historical_cmo_features.csv")
    history = history[history.model_eligible.astype(bool)].copy()
    history["forward_error"] = history.legislative_dem_margin - history.state_top_ticket_margin
    historical_sigma = history.groupby("chamber").forward_error.std().to_dict()

    central = float(polling.loc["central_texas_dem_swing", "estimate"])
    polling_se = float(polling.loc["central_texas_dem_swing", "standard_error"])
    scenarios = {
        "polling_low": (central - polling_se, "none"),
        "polling_central": (central, "none"),
        "polling_high": (central + polling_se, "none"),
        "hispanic_rebound": (central, "rebound"),
        "hispanic_backslide": (central, "backslide"),
    }

    scheduled = base.merge(races, on=["chamber", "district"], how="left", suffixes=("", "_roster"))
    scheduled = scheduled.merge(demo, on=["chamber", "district"], how="left", validate="one_to_one")
    scheduled["scheduled_2026"] = scheduled.contest_status.notna()
    finance = pd.read_csv(PROCESSED / "features" / "2026_candidate_finance.csv")
    money = finance[finance.party.isin(["D", "R"])].pivot_table(
        index=["chamber", "district"], columns="party",
        values=["cash_on_hand", "total_contributions"], aggfunc="sum").reset_index()
    money.columns = ["_".join(str(v) for v in col if str(v)) if isinstance(col, tuple) else col for col in money.columns]
    scheduled = scheduled.merge(money, on=["chamber", "district"], how="left")

    outputs = []
    for name, (swing, demographic_mode) in scenarios.items():
        frame = scheduled.copy()
        frame["run_id"] = RUN_ID
        frame["scenario"] = name
        frame["environment_dem_swing"] = swing
        if demographic_mode == "rebound":
            frame["demographic_adjustment"] = frame.hispanic_rebound_5pt_adjustment
        elif demographic_mode == "backslide":
            frame["demographic_adjustment"] = frame.hispanic_backslide_5pt_adjustment
        else:
            frame["demographic_adjustment"] = 0.0
        frame["forecast_dem_margin"] = frame.state_top_ticket_margin + swing + frame.demographic_adjustment
        frame["historical_error_sd"] = frame.chamber.map(historical_sigma)
        frame["total_uncertainty_sd"] = np.sqrt(frame.historical_error_sd ** 2 + polling_se ** 2)
        frame["dem_win_probability"] = [cdf(m / s) if pd.notna(m) and s > 0 else np.nan
                                         for m, s in zip(frame.forecast_dem_margin, frame.total_uncertainty_sd)]
        frame["forecast_method"] = "2024_aggregated_top_ticket_plus_polling_swing"
        outputs.append(frame)
    result = pd.concat(outputs, ignore_index=True)
    result.to_csv(PROCESSED / "models" / "2026_polling_informed_district_forecast.csv", index=False)
    # Preserve the established three-scenario compatibility contract; the
    # versioned file additionally carries demographic sensitivities.
    result[result.scenario.isin(["polling_low", "polling_central", "polling_high"])].to_csv(
        PROCESSED / "models" / "2026_district_forecast_scenarios.csv", index=False)
    summary = (result[result.scheduled_2026]
               .groupby(["run_id", "scenario", "chamber"], as_index=False)
               .agg(scheduled_races=("district", "size"),
                    expected_dem_wins=("dem_win_probability", "sum"),
                    dem_favored=("forecast_dem_margin", lambda values: int((values > 0).sum())),
                    mean_margin=("forecast_dem_margin", "mean")))
    summary.to_csv(PROCESSED / "models" / "2026_forecast_summary.csv", index=False)

    card = {
        "run_id": RUN_ID, "status": "validation_candidate",
        "central_scenario": "polling_central",
        "method": "2024 aggregated state top-ticket district baseline plus quality-weighted polling swing",
        "central_environment_dem_swing": central,
        "polling_uncertainty_sd": polling_se,
        "candidate_finance_used_in_prediction": False,
        "incumbency_used_in_prediction": False,
        "candidate_cmo_used_in_prediction": False,
        "candidate_statewide_polls_used_in_prediction": False,
        "hispanic_crosstabs_used_in_central_prediction": False,
        "historical_error_sd": historical_sigma,
        "scheduled_races": int(scheduled.scheduled_2026.sum()),
        "limitations": [
            "Only one direct Texas legislative generic poll is available",
            "Hispanic crosstab subgroup size is unpublished for UT and therefore sensitivity-only",
            "Catalist public Texas detail gives a college-voter change but no Texas racial-group support levels",
            "Finance is not historically comparable at the current July reporting cutoff",
            "Headline CMO and incumbency specifications failed the latest-cycle promotion gate",
            "Senate and governor polling contains candidate effects and is diagnostic only",
        ],
    }
    (PROCESSED / "models" / "2026_forecast_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    methodology = f"""# 2026 polling-informed forecast candidate

Run ID: `{RUN_ID}`. Evidence cutoff: 2026-08-17. Status: validation candidate, not release-approved.

The central forecast adds a **D+{central:.3f}** polling environment to each district's 2024 aggregated state top-ticket margin. Its probability denominator combines chamber-specific historical baseline error with a {polling_se:.1f}-point polling/transfer uncertainty floor.

The central run does not add candidate statewide polls, Hispanic crosstabs, finance, incumbency, or candidate CMO. Those exclusions are deliberate: candidate statewide polls conflate candidate effects; the UT Hispanic subgroup n is unpublished; finance is not yet time-comparable; and the latest-cycle validation gates did not promote the headline CMO or incumbency specifications.

Five scenarios are published: central and ±1 polling-SE environments, plus centered five-point Hispanic rebound/backslide redistributions. The demographic scenarios change districts according to Hispanic CVAP exposure relative to the statewide mean, so they do not create another statewide swing.
"""
    doc_path = ROOT / "project_docs" / "model" / "2026_FORECAST_POLLING.md"
    doc_path.write_text(methodology, encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
