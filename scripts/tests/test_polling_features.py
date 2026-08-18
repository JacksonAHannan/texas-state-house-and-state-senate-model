from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def test_poll_registry_is_rated_and_reconstructs_margins():
    root = ROOT / "data" / "processed" / "staging" / "polls"
    obs = pd.read_csv(root / "poll_observations.csv")
    ratings = pd.read_csv(root / "pollster_ratings.csv")
    assert set(obs.rating_name).issubset(set(ratings.rating_name))
    complete = obs.dropna(subset=["dem_pct", "rep_pct"])
    expected = 100 * (complete.dem_pct - complete.rep_pct) / (complete.dem_pct + complete.rep_pct)
    assert np.allclose(complete.two_party_dem_margin, expected)
    assert obs.loc[obs.observation_id.eq("TX-GOV-HSP-FOX-20260727"), "subgroup_sample_size"].iloc[0] == 556


def test_polling_feature_decomposition_and_forecast_reconstruct():
    features = pd.read_csv(ROOT / "data" / "processed" / "features" / "2026_polling_environment.csv")
    row = features.set_index("feature")
    reconstructed = (
        row.loc["national_movement_from_2024_president", "estimate"] * .3
        + row.loc["texas_direct_movement_from_2024_president", "estimate"] * .7
    )
    assert np.isclose(reconstructed, row.loc["central_texas_dem_swing", "estimate"])
    forecast = pd.read_csv(ROOT / "data" / "processed" / "models" / "2026_polling_informed_district_forecast.csv")
    expected = forecast.state_top_ticket_margin + forecast.environment_dem_swing + forecast.demographic_adjustment
    assert np.allclose(forecast.forecast_dem_margin, expected)
    central = forecast[forecast.scenario.eq("polling_central")]
    assert central.demographic_adjustment.eq(0).all()
