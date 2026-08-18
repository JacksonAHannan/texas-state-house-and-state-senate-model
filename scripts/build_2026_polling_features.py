"""Construct quality-weighted 2026 polling features without double counting layers."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, ROOT

CUTOFF = pd.Timestamp("2026-08-17")
TX_2024_PRES_MARGIN = -13.878067801618457
US_2024_PRES_MARGIN = -1.500344
POP_FACTOR = {"likely_voters": 1.0, "likely_electorate": 1.0,
              "registered_voters": .85, "adult_citizens": .65, "adults": .60}


def weighted_mean(frame: pd.DataFrame, value: str = "bias_corrected_margin") -> tuple[float, float, float]:
    w = frame.final_weight.to_numpy(float)
    x = frame[value].to_numpy(float)
    mean = float(np.average(x, weights=w))
    # Kish effective poll count and disagreement; minimum 2-point measurement floor.
    neff = float(w.sum() ** 2 / np.square(w).sum())
    disagreement = float(np.sqrt(np.average(np.square(x - mean), weights=w)))
    se = max(2.0 / math.sqrt(neff), disagreement / math.sqrt(max(neff, 1)))
    return mean, se, neff


def main() -> None:
    staging = PROCESSED / "staging" / "polls"
    out = PROCESSED / "features"
    obs = pd.read_csv(staging / "poll_observations.csv")
    ratings = pd.read_csv(staging / "pollster_ratings.csv")
    x = obs.merge(ratings[["rating_name", "grade_clean", "quality_score", "bias_dem_points", "predictive_plus_minus", "number_of_polls"]], on="rating_name", how="left", validate="many_to_one")
    if x.quality_score.isna().any():
        raise ValueError("Every observation must have a quality score")
    x["field_end"] = pd.to_datetime(x.field_end)
    x["days_old"] = (CUTOFF - x.field_end).dt.days.clip(lower=0)
    x["recency_weight"] = np.power(.5, x.days_old / 45.0)
    x["population_weight"] = x.population.map(POP_FACTOR).fillna(.5)
    x["sample_weight"] = np.sqrt(x.sample_size / 1000.0).clip(upper=1.35)
    x["raw_weight"] = x.quality_score * x.recency_weight * x.population_weight * x.sample_weight
    x["bias_corrected_margin"] = x.two_party_dem_margin - x.bias_dem_points
    # Cap a pollster at 60% inside each independently aggregated layer.
    x["final_weight"] = x.raw_weight
    for _, idx in x.groupby(["geography", "contest", "subgroup"]).groups.items():
        total = x.loc[idx, "raw_weight"].sum()
        x.loc[idx, "final_weight"] = np.minimum(x.loc[idx, "raw_weight"], .60 * total)
    x.to_csv(out / "2026_polling_observation_weights.csv", index=False, date_format="%Y-%m-%d")

    national = x[(x.contest == "generic_congressional") & (x.source_tier == "central")]
    nat_margin, nat_se, nat_neff = weighted_mean(national)
    national_movement = nat_margin - US_2024_PRES_MARGIN

    tx_leg = x[(x.contest == "generic_state_legislature") & (x.subgroup == "all")]
    tx_margin, tx_se, tx_neff = weighted_mean(tx_leg)
    texas_direct_movement = tx_margin - TX_2024_PRES_MARGIN

    # Direct legislative evidence dominates; national evidence regularizes one sparse Texas poll.
    direct_share = .70
    central_swing = direct_share * texas_direct_movement + (1 - direct_share) * national_movement
    component_se = math.sqrt((direct_share * tx_se) ** 2 + ((1 - direct_share) * nat_se) ** 2)
    central_se = max(4.0, component_se)  # sparse-state-poll/model-transfer floor
    environment = pd.DataFrame([
        {"feature": "national_generic_margin", "estimate": nat_margin, "standard_error": nat_se, "effective_poll_count": nat_neff, "weight_in_central_swing": 0.0},
        {"feature": "national_movement_from_2024_president", "estimate": national_movement, "standard_error": nat_se, "effective_poll_count": nat_neff, "weight_in_central_swing": 1-direct_share},
        {"feature": "texas_legislative_generic_margin", "estimate": tx_margin, "standard_error": tx_se, "effective_poll_count": tx_neff, "weight_in_central_swing": 0.0},
        {"feature": "texas_direct_movement_from_2024_president", "estimate": texas_direct_movement, "standard_error": tx_se, "effective_poll_count": tx_neff, "weight_in_central_swing": direct_share},
        {"feature": "central_texas_dem_swing", "estimate": central_swing, "standard_error": central_se, "effective_poll_count": np.nan, "weight_in_central_swing": 1.0},
    ])
    environment.to_csv(out / "2026_polling_environment.csv", index=False)

    # Candidate races remain diagnostics. Their spread is evidence of candidate effects.
    context_rows = []
    for contest in ("us_senate", "governor"):
        layer = x[(x.contest == contest) & (x.subgroup == "all")]
        mean, se, neff = weighted_mean(layer)
        context_rows.append({"contest": contest, "bias_corrected_margin": mean,
                             "standard_error": se, "effective_poll_count": neff,
                             "difference_from_legislative_generic": mean - tx_margin,
                             "use": "context_only_candidate_effect_not_added_to_legislative_swing"})
    pd.DataFrame(context_rows).to_csv(out / "2026_polling_candidate_context.csv", index=False)

    demo = pd.read_csv(PROCESSED / "features" / "2024_district_demographics.csv")
    state_hsp = float(np.average(demo.hispanic_cvap_share, weights=demo.CVAP_TOT24))
    # Centered redistribution scenarios: no statewide shift, avoids double counting the generic ballot.
    demo["state_hispanic_cvap_share"] = state_hsp
    demo["hispanic_exposure_centered"] = demo.hispanic_cvap_share - state_hsp
    demo["hispanic_rebound_5pt_adjustment"] = 5.0 * demo.hispanic_exposure_centered
    demo["hispanic_backslide_5pt_adjustment"] = -5.0 * demo.hispanic_exposure_centered
    demo[["chamber", "district", "hispanic_cvap_share", "state_hispanic_cvap_share",
          "hispanic_exposure_centered", "hispanic_rebound_5pt_adjustment",
          "hispanic_backslide_5pt_adjustment"]].to_csv(out / "2026_polling_demographic_sensitivity.csv", index=False)

    doc = f"""# 2026 polling features

Evidence cutoff: 2026-08-17.

The polling-selected central Texas Democratic swing is **{central_swing:.3f} points** from the 2024 presidential district baseline, with a **{central_se:.3f}-point uncertainty floor**. It is 70% direct Texas legislative evidence and 30% national movement evidence.

- High-quality national generic ballot (Silver A- or better), bias-corrected: **D+{nat_margin:.3f}**; movement from the 2024 national presidential result: **D+{national_movement:.3f}**.
- June UT/YouGov Texas legislative generic ballot, bias-corrected: **D{tx_margin:+.3f}**; movement from the official 2024 Texas presidential two-party margin: **D+{texas_direct_movement:.3f}**.
- Candidate Senate/governor polls are diagnostics only. They are not averaged into the legislative environment because candidate quality and incumbency are separate model terms.

Weights multiply Silver grade score, a 45-day recency decay, sample-size scaling, and population quality. Pollster bias is subtracted using Silver's signed mean-reverted bias. Within an aggregate, no pollster can exceed 60% weight.

## Demographics

Catalist's national voter-file model records a 2020-2024 Democratic support decline of 10 points among non-college Latinos and 7 among college Latinos, plus a Texas-specific five-point decline among college voters. Those backward-looking changes discipline sensitivity bounds; they are not added to a 2024 baseline that already contains them.

UT's current Texas legislative crosstab is D 50/R 40 among Hispanic voters versus D 44/R 50 statewide. Because UT does not publish the Hispanic subgroup n, the central forecast does not use that crosstab as a point adjustment. Instead, the output contains centered ±5-point Hispanic redistribution scenarios by district Hispanic CVAP share. Centering prevents a second statewide swing from being smuggled into the forecast.
"""
    path = ROOT / "project_docs" / "model" / "2026_POLLING.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding="utf-8")
    print(environment.to_string(index=False))


if __name__ == "__main__":
    main()
