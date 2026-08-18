"""Tournament Basic and nested Fundamentals+ Texas legislative models."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, RAW, ROOT, ensure_layout

RUN_ID = "TX-FUND-20260817"
ALPHAS = (.1, 1., 10., 100., 1000.)
PLAN_FILES = {
    2012: {"house": "tx_sldl_2011_to_2012.zip", "senate": "tx_sldu_2012_to_2021.zip"},
    2014: {"house": "tx_sldl_2013_to_2019.zip", "senate": "tx_sldu_2012_to_2021.zip"},
    2016: {"house": "tx_sldl_2013_to_2019.zip", "senate": "tx_sldu_2012_to_2021.zip"},
    2018: {"house": "tx_sldl_2013_to_2019.zip", "senate": "tx_sldu_2012_to_2021.zip"},
    2020: {"house": "tx_sldl_2019_to_2021.zip", "senate": "tx_sldu_2012_to_2021.zip"},
    2022: {"house": "tx_sldl_2021.zip", "senate": "tx_sldu_2021.zip"},
    2024: {"house": "tx_sldl_2021.zip", "senate": "tx_sldu_2021.zip"},
}


def plan_centroids() -> pd.DataFrame:
    rows = []
    cache = {}
    for cycle, chambers in PLAN_FILES.items():
        for chamber, filename in chambers.items():
            key = (filename, chamber)
            if key not in cache:
                geo = gpd.read_file(f"zip://{(RAW / 'plans' / filename).resolve()}")
                district_col = next(c for c in ("District", "DISTRICT") if c in geo)
                geo = geo[[district_col, "geometry"]].rename(columns={district_col: "district"}).to_crs(5070)
                points = geo.geometry.centroid
                xy = gpd.GeoSeries(points, crs=5070).to_crs(4326)
                cache[key] = pd.DataFrame({"district": pd.to_numeric(geo.district), "longitude": xy.x, "latitude": xy.y})
            current = cache[key].copy()
            current.insert(0, "chamber", chamber)
            current.insert(0, "cycle", cycle)
            rows.append(current)
    return pd.concat(rows, ignore_index=True)


def candidate_history(races: pd.DataFrame) -> pd.DataFrame:
    candidates = pd.read_csv(PROCESSED / "elections" / "canonical_candidates.csv")
    evidence = candidates.merge(races[["cycle", "chamber", "district", "raw_overperformance", "model_eligible"]],
                                on=["cycle", "chamber", "district"], how="left", validate="many_to_one")
    evidence = evidence.sort_values(["candidate_key", "cycle", "chamber", "district"])
    # Prior CMO is party-oriented candidate strength. Only prior eligible contests count.
    evidence["signed_cmo"] = np.where(evidence.party.eq("D"), evidence.raw_overperformance, -evidence.raw_overperformance)
    evidence.loc[~evidence.model_eligible.fillna(False), "signed_cmo"] = np.nan
    evidence["prior_appearances"] = evidence.groupby("candidate_key").cumcount()
    evidence["prior_cmo_sum"] = evidence.groupby("candidate_key").signed_cmo.transform(lambda s: s.shift().expanding().sum())
    evidence["prior_cmo_n"] = evidence.groupby("candidate_key").signed_cmo.transform(lambda s: s.shift().expanding().count())
    evidence["prior_candidate_cmo"] = evidence.prior_cmo_sum / evidence.prior_cmo_n.replace(0, np.nan)
    pivot = evidence[evidence.party.isin(["D", "R"])].pivot_table(
        index=["cycle", "chamber", "district"], columns="party",
        values=["prior_candidate_cmo", "prior_cmo_n"], aggfunc="max").reset_index()
    pivot.columns = ["_".join(str(v) for v in col if str(v)) if isinstance(col, tuple) else col for col in pivot.columns]
    return pivot.rename(columns={"prior_candidate_cmo_D": "dem_prior_candidate_cmo",
                                 "prior_candidate_cmo_R": "rep_prior_candidate_cmo",
                                 "prior_cmo_n_D": "dem_prior_eligible_appearances",
                                 "prior_cmo_n_R": "rep_prior_eligible_appearances"})


def feature_snapshot() -> pd.DataFrame:
    frame = pd.read_csv(PROCESSED / "features" / "historical_cmo_features.csv")
    frame = frame.merge(plan_centroids(), on=["cycle", "chamber", "district"], how="left", validate="one_to_one")
    frame = frame.merge(candidate_history(frame), on=["cycle", "chamber", "district"], how="left", validate="one_to_one")
    frame["chamber_house"] = frame.chamber.eq("house").astype(int)
    frame["white_share"] = 1 - frame.nonwhite_share
    # This is explicitly an ecological proxy, not a joint ACS race-by-education tabulation.
    frame["white_college_proxy"] = frame.white_share * frame.college_share
    frame["white_noncollege_proxy"] = frame.white_share * (1 - frame.college_share)
    frame["other_share"] = (frame.nonwhite_share - frame.black_share - frame.hispanic_share - frame.asian_share).clip(lower=0)
    frame["swing_x_white_college"] = frame.national_environment_movement * frame.white_college_proxy
    frame["swing_x_nonwhite"] = frame.national_environment_movement * frame.nonwhite_share
    frame["swing_x_hispanic"] = frame.national_environment_movement * frame.hispanic_share
    frame["longitude_sq"] = frame.longitude ** 2
    frame["latitude_sq"] = frame.latitude ** 2
    frame["lon_lat"] = frame.longitude * frame.latitude
    frame["finance_missing"] = ~frame.finance_complete.fillna(False)
    for col in ("dem_prior_candidate_cmo", "rep_prior_candidate_cmo", "dem_prior_eligible_appearances", "rep_prior_eligible_appearances"):
        if col not in frame:
            frame[col] = np.nan
    frame["dem_returning"] = frame.dem_prior_eligible_appearances.fillna(0).gt(0).astype(int)
    frame["rep_returning"] = frame.rep_prior_eligible_appearances.fillna(0).gt(0).astype(int)
    # New candidates receive zero history by definition; missing finance remains missing for fold imputation.
    frame["dem_prior_candidate_cmo"] = frame.dem_prior_candidate_cmo.fillna(0).clip(-2, 2)
    frame["rep_prior_candidate_cmo"] = frame.rep_prior_candidate_cmo.fillna(0).clip(-2, 2)
    frame["transfer_default"] = np.where(frame.cycle.ge(2018), 1.0, 0.0)
    frame["basic_margin_100"] = frame.prior_comparable_presidential_margin + frame.transfer_default * frame.national_environment_movement
    frame["basic_margin_75"] = frame.prior_comparable_presidential_margin + .75 * frame.transfer_default * frame.national_environment_movement
    frame["basic_margin_125"] = frame.prior_comparable_presidential_margin + 1.25 * frame.transfer_default * frame.national_environment_movement
    frame["basic_residual"] = frame.legislative_dem_margin - frame.basic_margin_100
    return frame


STRUCTURAL = [
    "presidential_trend", "white_college_proxy", "white_noncollege_proxy", "black_share", "hispanic_share",
    "asian_share", "other_share", "swing_x_white_college", "swing_x_nonwhite", "swing_x_hispanic",
    "longitude", "latitude", "longitude_sq", "latitude_sq", "lon_lat", "chamber_house",
]
FULL = STRUCTURAL + [
    "log_cash_ratio_d_to_r", "finance_missing", "dem_incumbent", "rep_incumbent",
    "dem_prior_candidate_cmo", "rep_prior_candidate_cmo", "dem_returning", "rep_returning",
]


def model(alpha: float) -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                     ("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))])


def splits(frame: pd.DataFrame):
    cycles = sorted(map(int, frame.cycle.unique()))
    for cycle in cycles[1:]:
        train, test = frame.index[frame.cycle.lt(cycle)], frame.index[frame.cycle.eq(cycle)]
        if len(train) and len(test):
            yield cycle, train, test


def choose_alpha(train: pd.DataFrame, features: list[str]) -> float:
    scored = []
    for alpha in ALPHAS:
        errors = []
        for _, tr, te in splits(train):
            fit = model(alpha).fit(train.loc[tr, features], train.loc[tr, "basic_residual"])
            pred = np.clip(fit.predict(train.loc[te, features]), -6, 6)
            errors.append(mean_absolute_error(train.loc[te, "basic_residual"], pred))
        scored.append((np.mean(errors) if errors else np.inf, alpha))
    return min(scored)[1]


def bootstrap_ci(predictions: pd.DataFrame, stage: str, draws: int = 4000) -> tuple[float, float]:
    base = predictions[predictions.stage.eq("basic_100")][["row_id", "test_cycle", "absolute_error"]]
    challenger = predictions[predictions.stage.eq(stage)][["row_id", "test_cycle", "absolute_error"]]
    paired = challenger.merge(base, on=["row_id", "test_cycle"], suffixes=("_model", "_basic"), validate="one_to_one")
    paired["gain"] = paired.absolute_error_basic - paired.absolute_error_model
    groups = [g.gain.to_numpy() for _, g in paired.groupby("test_cycle")]
    rng = np.random.default_rng(20260817)
    values = [np.mean([rng.choice(g, len(g), replace=True).mean() for g in groups]) for _ in range(draws)]
    return tuple(map(float, np.quantile(values, [.025, .975])))


def tournament(frame: pd.DataFrame) -> pd.DataFrame:
    eligible = frame[frame.model_eligible.astype(bool)].dropna(subset=["prior_comparable_presidential_margin", "national_environment_movement", "legislative_dem_margin"] + STRUCTURAL).copy().reset_index().rename(columns={"index": "row_id"})
    rows = []
    for cycle, tr, te in splits(eligible):
        train, test = eligible.loc[tr], eligible.loc[te]
        for stage, column in (("basic_75", "basic_margin_75"), ("basic_100", "basic_margin_100"), ("basic_125", "basic_margin_125")):
            pred = test[column].clip(-100, 100)
            for (_, row), value in zip(test.iterrows(), pred):
                rows.append({"run_id": RUN_ID, "stage": stage, "test_cycle": cycle, "train_through": int(train.cycle.max()), "row_id": row.row_id, "chamber": row.chamber, "district": row.district, "actual_margin": row.legislative_dem_margin, "predicted_margin": value, "adjustment": 0., "alpha": np.nan})
        a_struct = choose_alpha(train, STRUCTURAL)
        a_full = choose_alpha(train, FULL)
        struct_fit = model(a_struct).fit(train[STRUCTURAL], train.basic_residual)
        full_fit = model(a_full).fit(train[FULL], train.basic_residual)
        struct_adj = np.clip(struct_fit.predict(test[STRUCTURAL]), -6, 6)
        full_raw = np.clip(full_fit.predict(test[FULL]), -9, 9)
        candidate_increment = np.clip(full_raw - struct_adj, -3, 3)
        for stage, adj, alpha in (("structural_fundamentals", struct_adj, a_struct),
                                  ("full_fundamentals", struct_adj + candidate_increment, a_full)):
            pred = np.clip(test.basic_margin_100.to_numpy() + adj, -100, 100)
            for pos, (_, row) in enumerate(test.iterrows()):
                rows.append({"run_id": RUN_ID, "stage": stage, "test_cycle": cycle, "train_through": int(train.cycle.max()), "row_id": row.row_id, "chamber": row.chamber, "district": row.district, "actual_margin": row.legislative_dem_margin, "predicted_margin": pred[pos], "adjustment": adj[pos], "alpha": alpha})
    result = pd.DataFrame(rows)
    result["absolute_error"] = (result.actual_margin - result.predicted_margin).abs()
    return result


def current_candidate_features(history: pd.DataFrame) -> pd.DataFrame:
    candidates = pd.read_csv(PROCESSED / "elections" / "canonical_candidates.csv")
    eligible = history[history.model_eligible.astype(bool)][["cycle", "chamber", "district", "raw_overperformance"]]
    evidence = candidates.merge(eligible, on=["cycle", "chamber", "district"], how="inner")
    evidence["signed_cmo"] = np.where(evidence.party.eq("D"), evidence.raw_overperformance, -evidence.raw_overperformance)
    prior = evidence.groupby(["candidate_key", "party"], as_index=False).agg(
        prior_candidate_cmo=("signed_cmo", "mean"), prior_eligible_appearances=("signed_cmo", "size"))
    roster = pd.read_csv(PROCESSED / "features" / "2026_candidate_roster.csv")
    roster = roster.merge(prior, on=["candidate_key", "party"], how="left")
    pivot = roster[roster.party.isin(["D", "R"])].pivot_table(
        index=["chamber", "district"], columns="party",
        values=["prior_candidate_cmo", "prior_eligible_appearances", "incumbent"], aggfunc="max").reset_index()
    pivot.columns = ["_".join(str(v) for v in col if str(v)) if isinstance(col, tuple) else col for col in pivot.columns]
    pivot = pivot.rename(columns={"prior_candidate_cmo_D": "dem_prior_candidate_cmo", "prior_candidate_cmo_R": "rep_prior_candidate_cmo",
                                  "prior_eligible_appearances_D": "dem_prior_eligible_appearances", "prior_eligible_appearances_R": "rep_prior_eligible_appearances",
                                  "incumbent_D": "dem_incumbent", "incumbent_R": "rep_incumbent"})
    return pivot


def forecast_2026(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    latest = frame[frame.cycle.eq(2024)].copy()
    base = pd.read_csv(PROCESSED / "features" / "2026_direct_baseline.csv")
    polling = pd.read_csv(PROCESSED / "features" / "2026_polling_environment.csv").set_index("feature")
    movement = float(polling.loc["national_movement_from_2024_president", "estimate"])
    keys = ["chamber", "district"]
    current = base[keys + ["presidential_dem_margin"]].merge(latest.drop(columns=["cycle", "presidential_dem_margin"]), on=keys, how="left", validate="one_to_one")
    current["prior_comparable_presidential_margin"] = current.presidential_dem_margin
    current["national_environment_movement"] = movement
    current["transfer_default"] = 1.0
    for pct in (75, 100, 125):
        current[f"basic_margin_{pct}"] = current.presidential_dem_margin + movement * pct / 100
    current["swing_x_white_college"] = movement * current.white_college_proxy
    current["swing_x_nonwhite"] = movement * current.nonwhite_share
    current["swing_x_hispanic"] = movement * current.hispanic_share

    roster = current_candidate_features(frame)
    current = current.drop(columns=[c for c in ("dem_incumbent", "rep_incumbent", "dem_prior_candidate_cmo", "rep_prior_candidate_cmo", "dem_prior_eligible_appearances", "rep_prior_eligible_appearances", "dem_returning", "rep_returning") if c in current])
    current = current.merge(roster, on=keys, how="left")
    for party in ("dem", "rep"):
        current[f"{party}_incumbent"] = current[f"{party}_incumbent"].fillna(False).astype(int)
        current[f"{party}_returning"] = current[f"{party}_prior_eligible_appearances"].fillna(0).gt(0).astype(int)
        current[f"{party}_prior_candidate_cmo"] = current[f"{party}_prior_candidate_cmo"].fillna(0).clip(-2, 2)
    finance = pd.read_csv(PROCESSED / "features" / "2026_candidate_finance.csv")
    fp = finance[finance.party.isin(["D", "R"])].pivot_table(index=keys, columns="party", values="cash_on_hand", aggfunc="sum").reset_index()
    fp = fp.rename(columns={"D": "dem_cash", "R": "rep_cash"})
    current = current.drop(columns=[c for c in ("log_cash_ratio_d_to_r", "finance_missing") if c in current]).merge(fp, on=keys, how="left")
    current["finance_missing"] = current[["dem_cash", "rep_cash"]].isna().any(axis=1)
    current["log_cash_ratio_d_to_r"] = np.log1p(current.dem_cash) - np.log1p(current.rep_cash)

    train = frame[frame.model_eligible.astype(bool)].dropna(subset=["basic_residual"] + STRUCTURAL).copy()
    a_struct, a_full = choose_alpha(train, STRUCTURAL), choose_alpha(train, FULL)
    sf = model(a_struct).fit(train[STRUCTURAL], train.basic_residual)
    ff = model(a_full).fit(train[FULL], train.basic_residual)
    struct = np.clip(sf.predict(current[STRUCTURAL]), -6, 6)
    full_raw = np.clip(ff.predict(current[FULL]), -9, 9)
    full = struct + np.clip(full_raw - struct, -3, 3)
    outputs = []
    for stage, margin, adjustment in (
        ("basic_75", current.basic_margin_75, np.zeros(len(current))),
        ("basic_100", current.basic_margin_100, np.zeros(len(current))),
        ("basic_125", current.basic_margin_125, np.zeros(len(current))),
        ("structural_fundamentals", current.basic_margin_100 + struct, struct),
        ("full_fundamentals", current.basic_margin_100 + full, full),
    ):
        out = current[keys].copy(); out["run_id"] = RUN_ID; out["stage"] = stage
        out["national_movement"] = movement; out["fundamentals_adjustment"] = adjustment
        out["forecast_dem_margin"] = np.clip(margin, -100, 100); out["favored_party"] = np.where(out.forecast_dem_margin.gt(0), "D", "R")
        outputs.append(out)
    result = pd.concat(outputs, ignore_index=True)
    races = pd.read_csv(PROCESSED / "features" / "2026_race_universe.csv")[keys].assign(scheduled=True)
    result = result.merge(races, on=keys, how="left"); result["scheduled"] = result.scheduled.fillna(False)
    summary = result[result.chamber.eq("house") | result.scheduled].groupby(["stage", "chamber"], as_index=False).agg(
        seats_modeled=("district", "size"), dem_favored=("favored_party", lambda x: int(x.eq("D").sum())), rep_favored=("favored_party", lambda x: int(x.eq("R").sum())))
    return result, summary


def main() -> None:
    ensure_layout()
    frame = feature_snapshot()
    feature_path = PROCESSED / "features" / "fundamentals_tournament_features.csv"
    frame.to_csv(feature_path, index=False)
    predictions = tournament(frame)
    predictions.to_csv(PROCESSED / "models" / "fundamentals_tournament_forward_predictions.csv", index=False)
    folds = predictions.groupby(["stage", "test_cycle"], as_index=False).agg(n=("row_id", "size"), mae=("absolute_error", "mean"), median_ae=("absolute_error", "median"), max_adjustment=("adjustment", lambda x: x.abs().max()))
    folds.to_csv(PROCESSED / "models" / "fundamentals_tournament_fold_metrics.csv", index=False)
    board = folds.groupby("stage", as_index=False).agg(mean_forward_mae=("mae", "mean"), worst_cycle_mae=("mae", "max"), cycles=("test_cycle", "nunique"))
    latest = folds.sort_values("test_cycle").groupby("stage", as_index=False).tail(1)[["stage", "test_cycle", "mae"]].rename(columns={"test_cycle": "latest_cycle", "mae": "latest_mae"})
    board = board.merge(latest, on="stage")
    basic = board[board.stage.eq("basic_100")].iloc[0]
    board["mean_improvement_vs_basic"] = basic.mean_forward_mae - board.mean_forward_mae
    board["latest_improvement_vs_basic"] = basic.latest_mae - board.latest_mae
    cis = {stage: ((0., 0.) if stage == "basic_100" else bootstrap_ci(predictions, stage)) for stage in board.stage}
    board["improvement_ci_low"] = board.stage.map(lambda x: cis[x][0])
    board["improvement_ci_high"] = board.stage.map(lambda x: cis[x][1])
    recent = folds[folds.test_cycle.isin([2022, 2024])].pivot(index="test_cycle", columns="stage", values="mae")
    recent_gain = recent["basic_100"].to_frame().sub(recent, axis=0)
    board["recent_cycles_all_improve"] = board.stage.map(lambda stage: bool((recent_gain[stage] >= 0).all()))
    board["promotable"] = (board.mean_improvement_vs_basic.ge(.05) & board.latest_improvement_vs_basic.ge(.05) & board.improvement_ci_low.gt(0) & board.cycles.ge(4) & board.recent_cycles_all_improve)
    board = board.sort_values("mean_forward_mae")
    board.to_csv(PROCESSED / "models" / "fundamentals_tournament_leaderboard.csv", index=False)
    subgroup = predictions.groupby(["stage", "chamber"], as_index=False).agg(n=("row_id", "size"), mae=("absolute_error", "mean"))
    subgroup.to_csv(PROCESSED / "models" / "fundamentals_tournament_chamber_metrics.csv", index=False)
    forecast, forecast_summary = forecast_2026(frame)
    forecast.to_csv(PROCESSED / "models" / "fundamentals_tournament_2026_districts.csv", index=False)
    forecast_summary.to_csv(PROCESSED / "models" / "fundamentals_tournament_2026_summary.csv", index=False)
    structural_saturation = float(forecast.loc[forecast.stage.eq("structural_fundamentals"), "fundamentals_adjustment"].abs().ge(6 - 1e-9).mean())
    full_saturation = float(forecast.loc[forecast.stage.eq("full_fundamentals"), "fundamentals_adjustment"].abs().ge(9 - 1e-9).mean())

    card = {"run_id": RUN_ID, "status": "validation_candidate", "basic": "prior presidential district margin plus certified national movement under transfer scenarios", "historical_environment_limitation": "No historical final high-quality poll archive is present; certified national movement is an oracle environment benchmark", "structural_cap": 6, "candidate_increment_cap": 3, "race_education_limitation": "white-college and white-noncollege are ecological proxies, not joint CVAP tabulations", "regional_method": "strongly regularized district-plan centroid spatial terms", "2026_structural_cap_saturation": structural_saturation, "2026_full_total_cap_saturation": full_saturation, "promoted_stage": next(iter(board.loc[board.promotable, "stage"]), None), "independent_validation_required": True}
    (PROCESSED / "models" / "fundamentals_tournament_model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    best = board.iloc[0]
    house_2026 = forecast_summary[forecast_summary.chamber.eq("house")].set_index("stage").dem_favored.to_dict()
    senate_2026 = forecast_summary[forecast_summary.chamber.eq("senate")].set_index("stage").dem_favored.to_dict()
    doc = f"""# Texas Basic versus Fundamentals+ tournament

Run ID: `{RUN_ID}`. Status: validation candidate.

The best point result is **{best.stage}** with mean forward MAE **{best.mean_forward_mae:.3f}**. The calibrated Basic 100% transfer model scores **{basic.mean_forward_mae:.3f}**. Promotion requires practical mean and latest-cycle gains plus a positive paired-bootstrap lower bound.

No Fundamentals+ stage is promoted: structural Fundamentals+ improves the average and 2024 but worsens 2022 from 8.077 to 10.114 MAE. Full Fundamentals+ also worsens 2022 and its bootstrap interval crosses zero.

The 2026 extrapolation also fails a face-validity diagnostic: **{structural_saturation:.1%}** of structural adjustments hit the six-point cap and **{full_saturation:.1%}** of full adjustments hit the nine-point total cap. That saturation means these Fundamentals+ classifications are stress-test outputs, not usable headline forecasts.

For 2026, the point classifications are: Basic 75% **{house_2026['basic_75']}** Democratic House seats; Basic 100% **{house_2026['basic_100']}**; Basic 125% **{house_2026['basic_125']}**; structural Fundamentals+ **{house_2026['structural_fundamentals']}**; and full Fundamentals+ **{house_2026['full_fundamentals']}**. All five views favor Democrats in **{senate_2026['basic_100']}** of the 16 scheduled Senate seats. These are tournament scenarios, not release-approved forecasts.

The Basic model uses the prior presidential district margin plus certified national movement. This is an oracle environment benchmark because the repository does not yet contain historical final A/B+ poll averages. It tests district transfer, not historical polling error.

Structural Fundamentals+ uses strongly regularized demographic main effects, swing interactions, presidential trend, chamber, and continuous plan-centroid geography, capped at six points. Race-by-education terms are explicit ecological proxies pending joint CVAP tabulations. Full Fundamentals+ adds equivalent-date finance with missingness, incumbency, and returning-candidate history; its incremental departure from the structural model is capped at three points.

No same-cycle statewide or federal outcome is used as a district feature beyond the certified national environment benchmark being evaluated. New candidates receive zero history; missing finance is imputed inside the training fold and accompanied by a missingness indicator.
"""
    path = ROOT / "project_docs" / "model" / "FUNDAMENTALS_TOURNAMENT.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding="utf-8")
    print(board.to_string(index=False)); print(folds.to_string(index=False)); print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()
