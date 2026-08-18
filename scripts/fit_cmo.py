"""Fit Alabama-compatible residual CMO specifications with forward validation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, ensure_layout

# Total CMO deliberately excludes candidate-derived incumbency and finance.  Those
# enter separate predictive/sensitivity layers, as in the Alabama methodology.
SPECS = {
    "headline_total_cmo": [
        "presidential_dem_margin", "prior_comparable_presidential_margin",
        "presidential_trend", "national_environment_movement", "nonwhite_share",
        "black_share", "hispanic_share", "asian_share", "college_share",
    ],
    "predictive_incumbency": [
        "presidential_dem_margin", "prior_comparable_presidential_margin",
        "presidential_trend", "national_environment_movement", "nonwhite_share",
        "black_share", "hispanic_share", "asian_share", "college_share",
        "dem_incumbent", "rep_incumbent",
    ],
    "finance_adjusted": [
        "presidential_dem_margin", "prior_comparable_presidential_margin",
        "presidential_trend", "national_environment_movement", "nonwhite_share",
        "black_share", "hispanic_share", "asian_share", "college_share",
        "log_cash_ratio_d_to_r",
    ],
}
CATEGORICAL = ["chamber"]


def pipeline(numeric: list[str]) -> Pipeline:
    transform = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CATEGORICAL),
    ])
    return Pipeline([("features", transform), ("model", RidgeCV(alphas=np.logspace(-3, 3, 31)))])


def main() -> None:
    ensure_layout()
    frame = pd.read_csv(PROCESSED / "features" / "historical_cmo_features.csv")
    frame = frame[frame.model_eligible.astype(bool)].copy()
    forward, loco = [], []
    for name, numeric in SPECS.items():
        eligible = frame.dropna(subset=numeric + ["raw_overperformance"]).copy()
        cycles = sorted(eligible.cycle.unique())
        for cycle in cycles:
            train, test = eligible[eligible.cycle.ne(cycle)], eligible[eligible.cycle.eq(cycle)]
            if train.empty or test.empty:
                continue
            pred_resid = pipeline(numeric).fit(train[numeric + CATEGORICAL], train.raw_overperformance).predict(test[numeric + CATEGORICAL])
            pred_margin = test.state_top_ticket_margin + pred_resid
            loco.append({"specification": name, "test_cycle": int(cycle), "n_test": len(test),
                         "residual_mae": mean_absolute_error(test.raw_overperformance, pred_resid),
                         "margin_mae": mean_absolute_error(test.legislative_dem_margin, pred_margin),
                         "residual_r2": r2_score(test.raw_overperformance, pred_resid)})
        for cycle in cycles[1:]:
            train, test = eligible[eligible.cycle.lt(cycle)], eligible[eligible.cycle.eq(cycle)]
            if train.empty or test.empty:
                continue
            pred_resid = pipeline(numeric).fit(train[numeric + CATEGORICAL], train.raw_overperformance).predict(test[numeric + CATEGORICAL])
            pred_margin = test.state_top_ticket_margin + pred_resid
            forward.append({"specification": name, "test_cycle": int(cycle), "train_through": int(train.cycle.max()),
                            "n_test": len(test), "model_margin_mae": mean_absolute_error(test.legislative_dem_margin, pred_margin),
                            "zero_cmo_state_baseline_mae": mean_absolute_error(test.legislative_dem_margin, test.state_top_ticket_margin),
                            "presidential_baseline_mae": mean_absolute_error(test.legislative_dem_margin, test.presidential_dem_margin)})
    forward, loco = pd.DataFrame(forward), pd.DataFrame(loco)
    comparison = forward.groupby("specification", as_index=False).agg(
        mean_forward_model_mae=("model_margin_mae", "mean"),
        mean_forward_state_baseline_mae=("zero_cmo_state_baseline_mae", "mean"),
        mean_forward_presidential_mae=("presidential_baseline_mae", "mean"),
        forward_cycles=("test_cycle", "nunique"), latest_cycle=("test_cycle", "max"))
    latest = forward.sort_values("test_cycle").groupby("specification", as_index=False).tail(1)
    latest = latest[["specification", "model_margin_mae", "zero_cmo_state_baseline_mae"]].rename(
        columns={"model_margin_mae": "latest_model_mae", "zero_cmo_state_baseline_mae": "latest_state_baseline_mae"})
    comparison = comparison.merge(latest, on="specification")
    comparison["promotable"] = ((comparison.mean_forward_model_mae < comparison.mean_forward_state_baseline_mae)
                                 & (comparison.latest_model_mae < comparison.latest_state_baseline_mae)
                                 & comparison.forward_cycles.ge(3))

    # Headline CMO always uses the candidate-neutral specification; promotion only
    # controls whether its residual is allowed into the forecast.
    selected = "headline_total_cmo"
    numeric = SPECS[selected]
    eligible = frame.dropna(subset=numeric + ["raw_overperformance"]).copy()
    eligible["oof_expected_overperformance"] = np.nan
    for cycle in sorted(eligible.cycle.unique()):
        train, test = eligible[eligible.cycle.ne(cycle)], eligible[eligible.cycle.eq(cycle)]
        eligible.loc[test.index, "oof_expected_overperformance"] = pipeline(numeric).fit(
            train[numeric + CATEGORICAL], train.raw_overperformance).predict(test[numeric + CATEGORICAL])
    # Candidate CMO is the remainder after the contextual expectation.
    eligible["dem_cmo"] = eligible.raw_overperformance - eligible.oof_expected_overperformance
    candidates = pd.read_csv(PROCESSED / "elections" / "canonical_candidates.csv")
    scores = eligible[["cycle", "chamber", "district", "dem_cmo", "oof_expected_overperformance"]].merge(
        candidates, on=["cycle", "chamber", "district"])
    scores = scores[scores.party.isin(["D", "R"])]
    scores["total_cmo"] = np.where(scores.party.eq("D"), scores.dem_cmo, -scores.dem_cmo)
    scores["model_specification"] = selected
    scores.to_csv(PROCESSED / "models" / "preliminary_cmo_candidates.csv", index=False)
    loco.to_csv(PROCESSED / "models" / "cmo_leave_cycle_out.csv", index=False)
    forward.to_csv(PROCESSED / "models" / "cmo_expanding_window_forward.csv", index=False)
    comparison.to_csv(PROCESSED / "models" / "cmo_specification_comparison.csv", index=False)
    chosen = comparison[comparison.specification.eq(selected)].iloc[0]
    card = {"status": "historical_candidate", "target": "legislative margin minus state top-ticket margin",
            "headline_specification": selected, "headline_excludes_incumbency_and_finance": True,
            "headline_residual_promotable": bool(chosen.promotable), "eligible_races": len(eligible),
            "promotable_sensitivity_specifications": comparison.loc[comparison.promotable, "specification"].tolist(),
            "cycles": sorted(map(int, eligible.cycle.unique())),
            "mean_forward_model_mae": float(chosen.mean_forward_model_mae),
            "mean_forward_state_baseline_mae": float(chosen.mean_forward_state_baseline_mae),
            "latest_model_mae": float(chosen.latest_model_mae),
            "latest_state_baseline_mae": float(chosen.latest_state_baseline_mae),
            "limitations": ["historical finance is an 8-day pre-election cash-on-hand sensitivity layer with incomplete applicable-report coverage",
                            "2012 demographics use tract geography",
                            "historical demographic allocation uses representative points"]}
    (PROCESSED / "models" / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    print(json.dumps(card, indent=2)); print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
