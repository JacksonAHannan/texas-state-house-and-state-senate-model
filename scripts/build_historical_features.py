"""Assemble the currently available historical CMO feature mart."""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, ROOT, ensure_layout


def main() -> None:
    ensure_layout()
    database = PROCESSED / "elections" / "texas_elections.sqlite"
    with sqlite3.connect(database) as connection:
        races = pd.read_sql("select * from mart_legislative_race", connection)
        candidates = pd.read_sql("select * from fact_candidate_election", connection)
    baselines = pd.read_csv(PROCESSED / "features" / "district_partisan_baselines.csv")
    features = races.merge(
        baselines[baselines.cycle.isin(races.cycle.unique())],
        on=["cycle", "chamber", "district"], how="left", validate="one_to_one",
    )
    incumbency = (candidates[candidates.party.isin(["D", "R"])]
                  .pivot_table(index=["cycle", "chamber", "district"], columns="party",
                               values="incumbent", aggfunc="max", fill_value=False).reset_index())
    incumbency = incumbency.rename(columns={"D": "dem_incumbent", "R": "rep_incumbent"})
    for column in ("dem_incumbent", "rep_incumbent"):
        if column not in incumbency:
            incumbency[column] = False
    features = features.merge(incumbency, on=["cycle", "chamber", "district"], how="left")
    features[["dem_incumbent", "rep_incumbent"]] = features[["dem_incumbent", "rep_incumbent"]].fillna(False)
    finance_path = PROCESSED / "features" / "historical_candidate_finance.csv"
    if finance_path.exists():
        finance = pd.read_csv(finance_path)
        finance = finance[finance.party.isin(["D", "R"])].pivot_table(
            index=["cycle", "chamber", "district"], columns="party", values="cash_on_hand", aggfunc="max").reset_index()
        finance = finance.rename(columns={"D": "dem_cash_on_hand", "R": "rep_cash_on_hand"})
        features = features.merge(finance, on=["cycle", "chamber", "district"], how="left", validate="one_to_one")
        features["finance_complete"] = features[["dem_cash_on_hand", "rep_cash_on_hand"]].notna().all(axis=1)
        features["log_cash_ratio_d_to_r"] = np.log1p(features.dem_cash_on_hand) - np.log1p(features.rep_cash_on_hand)
    trends_path = PROCESSED / "features" / "historical_presidential_trends.csv"
    if trends_path.exists():
        trends = pd.read_csv(trends_path)
        trends = trends.rename(columns={"presidential_dem_margin": "reconstructed_presidential_dem_margin"})
        features = features.merge(trends[["cycle", "chamber", "district", "reconstructed_presidential_dem_margin", "presidential_trend",
                                          "prior_comparable_presidential_margin", "presidential_margin_source"]],
                                  on=["cycle", "chamber", "district"], how="left", validate="one_to_one")
        features["presidential_dem_margin"] = features.presidential_dem_margin.fillna(
            features.reconstructed_presidential_dem_margin)
    demos_path = PROCESSED / "features" / "historical_district_demographics.csv"
    if demos_path.exists():
        demos = pd.read_csv(demos_path)
        demo_cols = ["cycle", "chamber", "district", "nonwhite_share", "black_share", "asian_share",
                     "hispanic_share", "college_share", "demographic_allocation_method"]
        current = pd.read_csv(PROCESSED / "features" / "2024_district_demographics.csv")
        current["demographic_allocation_method"] = current.acs_allocation_method
        current["black_share"] = current.BLK_NHSP24 / current.TOT_POP24
        current["asian_share"] = current.ASN_NHSP24 / current.TOT_POP24
        current["hispanic_share"] = current.HSP_POP24 / current.TOT_POP24
        demos = pd.concat([demos[demo_cols], current[demo_cols]], ignore_index=True)
        features = features.merge(demos, on=["cycle", "chamber", "district"], how="left", validate="one_to_one")
    features["raw_overperformance"] = features.legislative_dem_margin - features.statewide_index_margin
    environment = pd.read_csv(ROOT / "config" / "national_environment.csv")
    features = features.merge(environment, on="cycle", how="left", validate="many_to_one")
    features["state_baseline_missing"] = features.state_top_ticket_margin.isna()
    features["presidential_trend_missing"] = features.presidential_trend.isna()
    features["model_eligible"] = features.contest_status.eq("contested_dr") & features.statewide_index_margin.notna()
    features["feature_tier"] = "baseline_presidential_trend_demographics_finance"
    output = PROCESSED / "features" / "historical_cmo_features.csv"
    features.to_csv(output, index=False)
    print(f"Wrote {len(features)} rows; {int(features.model_eligible.sum())} currently model-eligible")


if __name__ == "__main__":
    main()
