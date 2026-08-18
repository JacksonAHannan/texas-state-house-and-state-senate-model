from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def test_cycle_plan_universe():
    plans = pd.read_csv(ROOT / "config" / "cycle_plan_matrix.csv")
    assert not plans.duplicated(["cycle", "chamber"]).any()
    assert set(plans.chamber) == {"house", "senate"}
    assert set(plans.loc[plans.chamber.eq("house"), "district_count"]) == {150}
    assert set(plans.loc[plans.chamber.eq("senate"), "district_count"]) == {31}


def test_canonical_database_keys():
    database = ROOT / "data" / "processed" / "elections" / "texas_elections.sqlite"
    assert database.exists()
    with sqlite3.connect(database) as connection:
        races = pd.read_sql("select * from mart_legislative_race", connection)
        candidates = pd.read_sql("select * from fact_candidate_election", connection)
    assert not races.duplicated(["cycle", "chamber", "district"]).any()
    assert not candidates.candidate_id.duplicated().any()
    assert races.legislative_dem_margin.dropna().between(-100, 100).all()


def test_tlc_baselines_complete_by_chamber_cycle():
    baseline = pd.read_csv(ROOT / "data" / "processed" / "features" / "district_partisan_baselines.csv")
    counts = baseline.groupby(["cycle", "chamber"]).district.nunique()
    for (_, chamber), count in counts.items():
        assert count == (150 if chamber == "house" else 31)
    assert baseline.statewide_index_margin.notna().all()


def test_2026_direct_baseline_complete():
    baseline = pd.read_csv(ROOT / "data" / "processed" / "features" / "2026_direct_baseline.csv")
    assert len(baseline) == 181
    assert baseline.groupby("chamber").district.nunique().to_dict() == {"house": 150, "senate": 31}
    assert baseline.presidential_dem_margin.notna().all()
    assert baseline.presidential_dem_margin.between(-100, 100).all()


def test_rdh_2024_contested_results_loaded():
    totals = pd.read_csv(ROOT / "data" / "processed" / "elections" / "rdh_2024_legislative_totals.csv")
    assert set(totals.chamber) == {"house", "senate"}
    assert totals.votes.ge(0).all()
    assert not totals.duplicated(["cycle", "chamber", "district", "field"]).any()
    races = pd.read_csv(ROOT / "data" / "processed" / "elections" / "legislative_races.csv")
    assert (races.cycle == 2024).sum() == 181
    assert ((races.cycle == 2024) & (races.contest_status == "contested_dr")).sum() > 0


def test_rdh_block_and_vtd_totals_are_identical():
    audit = pd.read_csv(ROOT / "data" / "processed" / "qa" / "rdh_2024_block_vtd_audit.csv")
    assert audit.difference.abs().max() == 0


def test_2024_district_demographics_complete_and_bounded():
    frame = pd.read_csv(ROOT / "data" / "processed" / "features" / "2024_district_demographics.csv")
    assert len(frame) == 181
    assert frame.groupby("chamber").district.nunique().to_dict() == {"house": 150, "senate": 31}
    columns = ["nonwhite_cvap_share", "black_cvap_share", "hispanic_cvap_share", "nonwhite_share", "college_share"]
    assert all(frame[column].between(0, 1).all() for column in columns)


def test_historical_demographics_and_trends_complete():
    demos = pd.read_csv(ROOT / "data" / "processed" / "features" / "historical_district_demographics.csv")
    assert len(demos) == 6 * 181
    assert demos[["nonwhite_share", "college_share"]].apply(lambda x: x.between(0, 1).all()).all()
    trends = pd.read_csv(ROOT / "data" / "processed" / "features" / "historical_presidential_trends.csv")
    assert trends.presidential_trend.notna().sum() == 5 * 181


def test_2026_roster_and_scenario_forecast():
    roster = pd.read_csv(ROOT / "data" / "processed" / "features" / "2026_race_universe.csv")
    assert roster.groupby("chamber").district.nunique().to_dict() == {"house": 150, "senate": 16}
    forecast = pd.read_csv(ROOT / "data" / "processed" / "models" / "2026_district_forecast_scenarios.csv")
    assert forecast.scenario.nunique() == 3
    assert forecast.dem_win_probability.dropna().between(0, 1).all()
