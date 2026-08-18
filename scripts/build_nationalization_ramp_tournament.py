"""Compare transparent national-environment transfer schedules on historical races."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed/features/vtd_fundamentals_training_features.csv"
OUTPUT = ROOT / "data/processed/models/nationalization_ramp_results.csv"
SUMMARY = ROOT / "data/processed/models/nationalization_ramp_summary.csv"
DOC = ROOT / "project_docs/model/NATIONALIZATION_RAMP.md"


def dual_break_ramp(year: int) -> float:
    """Hypothesis fixed in advance: 0.25 in 2008, 0.75 in 2016, 1.0 in 2024."""
    if year < 2008:
        return 0.0
    if year <= 2016:
        return 0.25 + (year - 2008) * 0.0625
    return min(1.25, 0.75 + (year - 2016) * 0.03125)


def two_break_step(year: int) -> float:
    if year < 2008:
        return 0.0
    if year < 2016:
        return 0.50
    if year < 2022:
        return 0.75
    return 1.0


SCHEDULES = {
    "no_transfer": lambda year: 0.0,
    "flat_75": lambda year: 0.75,
    "flat_100": lambda year: 1.0,
    "flat_125": lambda year: 1.25,
    "two_break_step": two_break_step,
    "dual_break_ramp": dual_break_ramp,
}


def main() -> None:
    data = pd.read_csv(INPUT)
    eligible = data["model_eligible"].astype(str).str.lower().isin(["true", "1"])
    required = ["prior_comparable_presidential_margin", "national_environment_movement", "legislative_dem_margin"]
    data = data.loc[eligible].dropna(subset=required).copy()
    rows = []
    for name, schedule in SCHEDULES.items():
        for cycle, fold in data.groupby("cycle"):
            weight = schedule(int(cycle))
            prediction = fold["prior_comparable_presidential_margin"] + weight * fold["national_environment_movement"]
            error = prediction - fold["legislative_dem_margin"]
            rows.append({
                "schedule": name,
                "cycle": int(cycle),
                "transfer_weight": weight,
                "n": len(fold),
                "mae": error.abs().mean(),
                "rmse": np.sqrt(np.mean(error ** 2)),
                "bias": error.mean(),
            })
    results = pd.DataFrame(rows)
    summary = (results.groupby("schedule", as_index=False)
               .agg(cycle_mean_mae=("mae", "mean"), pooled_n=("n", "sum")))
    pooled = []
    for name, schedule in SCHEDULES.items():
        weight = data["cycle"].map(lambda y: schedule(int(y)))
        err = data["prior_comparable_presidential_margin"] + weight * data["national_environment_movement"] - data["legislative_dem_margin"]
        pooled.append((name, err.abs().mean(), np.sqrt(np.mean(err ** 2)), err.mean(), schedule(2026)))
    pooled = pd.DataFrame(pooled, columns=["schedule", "pooled_mae", "pooled_rmse", "pooled_bias", "implied_2026_weight"])
    summary = summary.merge(pooled, on="schedule").sort_values("cycle_mean_mae")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT, index=False)
    summary.to_csv(SUMMARY, index=False)

    best = summary.iloc[0]
    table = summary.to_markdown(index=False, floatfmt=".3f")
    DOC.write_text(f"""# Nationalization ramp tournament

## Result

On the currently eligible 2012–2024 district-cycle panel, **{best.schedule}** has the lowest
cycle-balanced MAE ({best.cycle_mean_mae:.3f}). This is a structural-baseline test, not a
complete CMO tournament: prediction equals prior comparable presidential margin plus the
scheduled share of certified national-environment movement.

{table}

## Prespecified schedules

- `dual_break_ramp`: 0.25 in 2008, rises linearly to 0.75 in 2016, then to 1.00 in 2024;
  mechanical continuation is 1.0625 in 2026.
- `two_break_step`: 0.50 from 2008–2014, 0.75 from 2016–2020, and 1.00 from 2022.
- Flat schedules are controls, including the existing 75%, 100%, and 125% views.

## Interpretation limits

The panel begins in 2012. It can compare the later portions of these schedules but cannot
identify whether 2008 itself was a breakpoint. The national movement input is the certified
election environment, so results measure transfer mechanics rather than real-time polling
forecast error. The ramp should not be promoted until 2008 and 2010 legislative results are
normalized and a genuinely pre/post-2008 forward test is available.
""", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
