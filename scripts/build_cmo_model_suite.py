"""Run a deterministic, leakage-safe tournament of historical Texas CMO models."""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, ROOT, ensure_layout

RUN_ID = "TX-CMO-SUITE-20260817"
TARGET = "raw_overperformance"
BASELINE = "state_top_ticket_margin"
CORE = [
    "presidential_dem_margin", "prior_comparable_presidential_margin",
    "presidential_trend", "national_environment_movement", "nonwhite_share",
    "black_share", "hispanic_share", "asian_share", "college_share",
    "state_top_ticket_office_count", "chamber_house",
]
FAMILIES = {
    "candidate_neutral": CORE,
    "incumbency": CORE + ["dem_incumbent", "rep_incumbent"],
    "finance": CORE + ["log_cash_ratio_d_to_r"],
}


@dataclass(frozen=True)
class Candidate:
    name: str
    estimator: object
    grid: tuple[dict, ...]


def candidates() -> list[Candidate]:
    linear = lambda model: Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", model)])
    interactions = lambda model: Pipeline([("impute", SimpleImputer(strategy="median")),
                                           ("interactions", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
                                           ("scale", StandardScaler()), ("model", model)])
    trees = lambda model: Pipeline([("impute", SimpleImputer(strategy="median")), ("model", model)])
    return [
        Candidate("ridge", linear(Ridge()), tuple({"model__alpha": value} for value in (.1, 1., 10., 100.))),
        Candidate("elastic_net", linear(ElasticNet(max_iter=20000, random_state=2026)),
                  tuple({"model__alpha": a, "model__l1_ratio": l1} for a in (.01, .1, 1.) for l1 in (.1, .5, .9))),
        Candidate("elastic_net_interactions", interactions(ElasticNet(max_iter=30000, random_state=2026)),
                  tuple({"model__alpha": a, "model__l1_ratio": l1} for a in (.03, .1, .3, 1.) for l1 in (.1, .5, .9))),
        Candidate("huber", linear(HuberRegressor(max_iter=2000)), tuple({"model__epsilon": e, "model__alpha": a} for e in (1.2, 1.5, 2.0) for a in (.0001, .01))),
        Candidate("gradient_boosting", trees(GradientBoostingRegressor(loss="huber", random_state=2026, n_estimators=150)),
                  tuple({"model__max_depth": d, "model__learning_rate": lr, "model__min_samples_leaf": leaf} for d in (1, 2) for lr in (.03, .07) for leaf in (8, 16))),
        Candidate("random_forest", trees(RandomForestRegressor(n_estimators=400, random_state=2026, n_jobs=-1, max_features=.7)),
                  tuple({"model__min_samples_leaf": leaf, "model__max_depth": depth} for leaf in (5, 12) for depth in (3, None))),
        Candidate("extra_trees", trees(ExtraTreesRegressor(n_estimators=400, random_state=2026, n_jobs=-1, max_features=.8)),
                  tuple({"model__min_samples_leaf": leaf, "model__max_depth": depth} for leaf in (5, 12) for depth in (3, None))),
        Candidate("hist_gradient_boosting", trees(HistGradientBoostingRegressor(loss="absolute_error", random_state=2026, max_iter=200)),
                  tuple({"model__learning_rate": lr, "model__max_leaf_nodes": leaves, "model__l2_regularization": l2} for lr in (.03, .07) for leaves in (7, 15) for l2 in (1., 10.))),
    ]


def expanding_splits(frame: pd.DataFrame, allowed_test_cycles: list[int] | None = None):
    cycles = sorted(map(int, frame.cycle.unique()))
    tests = cycles[1:] if allowed_test_cycles is None else [c for c in cycles[1:] if c in allowed_test_cycles]
    for cycle in tests:
        train = frame.index[frame.cycle.lt(cycle)]
        test = frame.index[frame.cycle.eq(cycle)]
        if len(train) and len(test):
            yield cycle, train, test


def choose_params(candidate: Candidate, train: pd.DataFrame, features: list[str]) -> tuple[dict, float | None]:
    scores = []
    for params in candidate.grid:
        errors = []
        for _, inner_train, inner_test in expanding_splits(train):
            model = clone(candidate.estimator).set_params(**params)
            model.fit(train.loc[inner_train, features], train.loc[inner_train, TARGET])
            pred = model.predict(train.loc[inner_test, features])
            errors.append(mean_absolute_error(train.loc[inner_test, TARGET], pred))
        scores.append((float(np.mean(errors)) if errors else np.inf, json.dumps(params, sort_keys=True), params))
    score, _, params = min(scores, key=lambda item: (item[0], item[1]))
    return params, None if not np.isfinite(score) else score


def evaluate_family(frame: pd.DataFrame, family: str, features: list[str]) -> pd.DataFrame:
    eligible = frame.dropna(subset=features + [TARGET, BASELINE, "legislative_dem_margin"]).copy()
    predictions = []
    for cycle, train_idx, test_idx in expanding_splits(eligible):
        train, test = eligible.loc[train_idx], eligible.loc[test_idx]
        baseline_pred = test[BASELINE]
        for idx, row in test.iterrows():
            predictions.append({"run_id": RUN_ID, "feature_family": family, "model": "zero_cmo_baseline",
                                "test_cycle": cycle, "train_through": int(train.cycle.max()), "row_index": idx,
                                "chamber": row.chamber, "district": int(row.district), "actual_margin": row.legislative_dem_margin,
                                "baseline_margin": row[BASELINE], "predicted_cmo": 0., "predicted_margin": row[BASELINE],
                                "absolute_error": abs(row.legislative_dem_margin-row[BASELINE]), "selected_params": "{}", "inner_mae": np.nan})
        for candidate in candidates():
            params, inner_mae = choose_params(candidate, train, features)
            model = clone(candidate.estimator).set_params(**params)
            model.fit(train[features], train[TARGET])
            pred_cmo = model.predict(test[features])
            pred_margin = np.clip(baseline_pred.to_numpy() + pred_cmo, -100, 100)
            for pos, (idx, row) in enumerate(test.iterrows()):
                predictions.append({"run_id": RUN_ID, "feature_family": family, "model": candidate.name,
                                    "test_cycle": cycle, "train_through": int(train.cycle.max()), "row_index": idx,
                                    "chamber": row.chamber, "district": int(row.district), "actual_margin": row.legislative_dem_margin,
                                    "baseline_margin": row[BASELINE], "predicted_cmo": pred_cmo[pos], "predicted_margin": pred_margin[pos],
                                    "absolute_error": abs(row.legislative_dem_margin-pred_margin[pos]),
                                    "selected_params": json.dumps(params, sort_keys=True), "inner_mae": inner_mae})
    return pd.DataFrame(predictions)


def bootstrap_improvement(predictions: pd.DataFrame, family: str, model: str, draws: int = 4000) -> tuple[float, float]:
    """Paired, cycle-stratified bootstrap CI for baseline MAE minus model MAE."""
    model_rows = predictions[(predictions.feature_family == family) & (predictions.model == model)]
    baseline_rows = predictions[(predictions.feature_family == family) & (predictions.model == "zero_cmo_baseline")]
    paired = model_rows[["row_index", "test_cycle", "absolute_error"]].merge(
        baseline_rows[["row_index", "test_cycle", "absolute_error"]],
        on=["row_index", "test_cycle"], suffixes=("_model", "_baseline"), validate="one_to_one")
    paired["improvement"] = paired.absolute_error_baseline - paired.absolute_error_model
    rng = np.random.default_rng(20260817)
    samples = np.empty(draws)
    groups = [group.improvement.to_numpy() for _, group in paired.groupby("test_cycle")]
    for draw in range(draws):
        # Preserve equal cycle weighting used by the leaderboard.
        samples[draw] = np.mean([rng.choice(values, size=len(values), replace=True).mean() for values in groups])
    return tuple(map(float, np.quantile(samples, [.025, .975])))


def main() -> None:
    ensure_layout()
    frame = pd.read_csv(PROCESSED / "features" / "historical_cmo_features.csv")
    frame = frame[frame.model_eligible.astype(bool)].copy().reset_index(drop=True)
    frame["chamber_house"] = frame.chamber.eq("house").astype(int)
    all_predictions = pd.concat([evaluate_family(frame, family, features) for family, features in FAMILIES.items()], ignore_index=True)
    all_predictions.to_csv(PROCESSED / "models" / "cmo_suite_forward_predictions.csv", index=False)

    fold = (all_predictions.groupby(["feature_family", "model", "test_cycle"], as_index=False)
            .agg(n_test=("row_index", "size"), margin_mae=("absolute_error", "mean"),
                 median_absolute_error=("absolute_error", "median"),
                 rmse=("absolute_error", lambda value: float(np.sqrt(np.mean(np.square(value)))))))
    fold.to_csv(PROCESSED / "models" / "cmo_suite_fold_metrics.csv", index=False)
    leaderboard = (fold.groupby(["feature_family", "model"], as_index=False)
                   .agg(mean_forward_mae=("margin_mae", "mean"), worst_cycle_mae=("margin_mae", "max"),
                        forward_cycles=("test_cycle", "nunique")))
    latest = fold.sort_values("test_cycle").groupby(["feature_family", "model"], as_index=False).tail(1)
    latest = latest[["feature_family", "model", "test_cycle", "margin_mae"]].rename(columns={"test_cycle": "latest_cycle", "margin_mae": "latest_cycle_mae"})
    leaderboard = leaderboard.merge(latest, on=["feature_family", "model"], validate="one_to_one")
    baseline = leaderboard[leaderboard.model.eq("zero_cmo_baseline")][["feature_family", "mean_forward_mae", "latest_cycle_mae"]].rename(
        columns={"mean_forward_mae": "baseline_mean_mae", "latest_cycle_mae": "baseline_latest_mae"})
    leaderboard = leaderboard.merge(baseline, on="feature_family", validate="many_to_one")
    leaderboard["mean_mae_improvement"] = leaderboard.baseline_mean_mae - leaderboard.mean_forward_mae
    leaderboard["latest_mae_improvement"] = leaderboard.baseline_latest_mae - leaderboard.latest_cycle_mae
    intervals = []
    for row in leaderboard.itertuples(index=False):
        if row.model == "zero_cmo_baseline":
            intervals.append((0.0, 0.0))
        else:
            intervals.append(bootstrap_improvement(all_predictions, row.feature_family, row.model))
    leaderboard[["improvement_ci_low", "improvement_ci_high"]] = pd.DataFrame(intervals, index=leaderboard.index)
    leaderboard["promotable"] = ((leaderboard.model.ne("zero_cmo_baseline"))
                                  & leaderboard.mean_mae_improvement.ge(.05)
                                  & leaderboard.latest_mae_improvement.ge(.05)
                                  & leaderboard.improvement_ci_low.gt(0)
                                  & leaderboard.forward_cycles.ge(4))
    leaderboard = leaderboard.sort_values(["feature_family", "mean_forward_mae", "latest_cycle_mae", "model"])
    leaderboard.to_csv(PROCESSED / "models" / "cmo_suite_leaderboard.csv", index=False)

    diagnostics = (all_predictions.groupby(["feature_family", "model", "chamber"], as_index=False)
                   .agg(n=("row_index", "size"), mae=("absolute_error", "mean"), median_ae=("absolute_error", "median")))
    diagnostics.to_csv(PROCESSED / "models" / "cmo_suite_chamber_diagnostics.csv", index=False)

    neutral = leaderboard[(leaderboard.feature_family == "candidate_neutral") & leaderboard.model.ne("zero_cmo_baseline")]
    winner = neutral.iloc[0]
    promotable = neutral[neutral.promotable]
    selected = promotable.iloc[0] if len(promotable) else None
    card = {
        "run_id": RUN_ID, "status": "validation_candidate", "validation_design": "nested expanding-cycle",
        "outer_test_cycles": sorted(map(int, all_predictions.test_cycle.unique())),
        "models_tested": sorted(set(all_predictions.model) - {"zero_cmo_baseline"}),
        "feature_families": {key: value for key, value in FAMILIES.items()},
        "best_candidate_neutral_model": winner.model,
        "best_candidate_neutral_mean_forward_mae": float(winner.mean_forward_mae),
        "candidate_neutral_baseline_mean_mae": float(winner.baseline_mean_mae),
        "candidate_neutral_latest_mae": float(winner.latest_cycle_mae),
        "candidate_neutral_baseline_latest_mae": float(winner.baseline_latest_mae),
        "selected_for_promotion": None if selected is None else selected.model,
        "promotion_rule": "at least 0.05-point mean and latest-cycle MAE improvement, positive paired-bootstrap 95% lower bound, and four forward cycles",
        "limitations": ["Only five eligible election cycles are available", "Hyperparameters are selected only from prior-cycle inner folds", "Finance family uses a smaller complete-case sample", "Independent validation is still required"],
    }
    (PROCESSED / "models" / "cmo_suite_model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    lines = [
        "# CMO predictive-model suite", "", f"Run ID: `{RUN_ID}`. Status: validation candidate.", "",
        "All preprocessing and hyperparameter selection occur inside nested expanding-cycle folds. The outer test cycle is never used to choose the model or its parameters.", "",
        f"The best candidate-neutral estimator is **{winner.model}**, with mean forward MAE **{winner.mean_forward_mae:.3f}** versus **{winner.baseline_mean_mae:.3f}** for zero CMO. Its 2024 MAE is **{winner.latest_cycle_mae:.3f}** versus **{winner.baseline_latest_mae:.3f}**.", "",
        (f"The promotion gate selects **{selected.model}** for independent review." if selected is not None else "No candidate-neutral model clears the practical-effect and paired-bootstrap promotion gates; the top-ticket baseline remains the production default."), "",
        "Incumbency and finance families are reported as separate predictive experiments. They cannot redefine candidate-neutral CMO, and finance results are not directly transferable until the 2026 reporting cutoff is comparable.", "",
        "See `cmo_suite_leaderboard.csv`, `cmo_suite_fold_metrics.csv`, and `cmo_suite_chamber_diagnostics.csv` for full results.",
    ]
    doc = ROOT / "project_docs" / "model" / "CMO_MODEL_SUITE.md"
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(leaderboard.to_string(index=False))
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()
