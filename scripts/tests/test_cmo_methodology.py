from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]


def test_president_is_not_in_state_top_ticket_index():
    offices = pd.read_csv(ROOT / "data" / "processed" / "features" / "district_top_ticket_offices.csv")
    baselines = pd.read_csv(ROOT / "data" / "processed" / "features" / "district_partisan_baselines.csv")
    state = offices[offices.office_type.eq("state_top_ticket")]
    expected = state.groupby(["cycle", "chamber", "district"]).dem_margin.mean().rename("expected")
    check = baselines.join(expected, on=["cycle", "chamber", "district"])
    assert (check.state_top_ticket_margin.round(10) == check.expected.round(10)).all()
    assert not state.office.str.startswith("PRESIDENT", na=False).any()


def test_raw_overperformance_uses_state_ticket_baseline():
    features = pd.read_csv(ROOT / "data" / "processed" / "features" / "historical_cmo_features.csv")
    expected = features.legislative_dem_margin - features.state_top_ticket_margin
    pd.testing.assert_series_equal(features.raw_overperformance, expected, check_names=False)
