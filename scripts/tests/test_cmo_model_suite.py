import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "data" / "processed" / "models"


def test_cmo_suite_is_strictly_forward_and_reconstructs():
    predictions = pd.read_csv(MODELS / "cmo_suite_forward_predictions.csv")
    assert predictions.train_through.lt(predictions.test_cycle).all()
    expected = np.clip(predictions.baseline_margin + predictions.predicted_cmo, -100, 100)
    assert np.allclose(predictions.predicted_margin, expected)
    assert predictions.test_cycle.sort_values().unique().tolist() == [2018, 2020, 2022, 2024]


def test_cmo_suite_promotion_gate_and_model_card_agree():
    leaderboard = pd.read_csv(MODELS / "cmo_suite_leaderboard.csv")
    promoted = leaderboard[leaderboard.promotable]
    assert promoted.mean_mae_improvement.ge(.05).all()
    assert promoted.latest_mae_improvement.ge(.05).all()
    assert promoted.improvement_ci_low.gt(0).all()
    card = json.loads((MODELS / "cmo_suite_model_card.json").read_text(encoding="utf-8"))
    neutral = promoted[promoted.feature_family.eq("candidate_neutral")]
    expected = None if neutral.empty else neutral.iloc[0].model
    assert card["selected_for_promotion"] == expected
