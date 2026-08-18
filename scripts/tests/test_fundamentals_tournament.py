import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "data" / "processed" / "models"
FEATURES = ROOT / "data" / "processed" / "features"


def test_fundamentals_tournament_is_forward_and_capped():
    pred = pd.read_csv(MODELS / "fundamentals_tournament_forward_predictions.csv")
    assert pred.train_through.lt(pred.test_cycle).all()
    assert pred.loc[pred.stage.eq("structural_fundamentals"), "adjustment"].abs().max() <= 6
    assert pred.loc[pred.stage.eq("full_fundamentals"), "adjustment"].abs().max() <= 9
    assert pred.test_cycle.sort_values().unique().tolist() == [2018, 2020, 2022, 2024]


def test_basic_formula_and_recent_cycle_promotion_gate():
    features = pd.read_csv(FEATURES / "fundamentals_tournament_features.csv").reset_index().rename(columns={"index": "row_id"})
    pred = pd.read_csv(MODELS / "fundamentals_tournament_forward_predictions.csv")
    basic = pred[pred.stage.eq("basic_100")].merge(features[["row_id", "basic_margin_100"]], on="row_id", validate="many_to_one")
    assert np.allclose(basic.predicted_margin, basic.basic_margin_100.clip(-100, 100))
    board = pd.read_csv(MODELS / "fundamentals_tournament_leaderboard.csv")
    assert board.loc[board.promotable, "recent_cycles_all_improve"].all()
    card = json.loads((MODELS / "fundamentals_tournament_model_card.json").read_text(encoding="utf-8"))
    assert card["promoted_stage"] is None


def test_2026_tournament_scenario_dimensions():
    forecast = pd.read_csv(MODELS / "fundamentals_tournament_2026_districts.csv")
    assert forecast.stage.nunique() == 5
    assert forecast.groupby(["stage", "chamber"]).district.nunique().eq([150, 31] * 5).all()
    assert forecast.forecast_dem_margin.between(-100, 100).all()
