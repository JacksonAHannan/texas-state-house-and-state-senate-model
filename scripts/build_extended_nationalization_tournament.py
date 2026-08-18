"""Test breakpoint and ramp schedules on the extended 1998-2024 panel."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "data/processed/features/pre2012_district_panel.csv"
NEW = ROOT / "data/processed/features/vtd_fundamentals_training_features.csv"
DETAIL = ROOT / "data/processed/models/extended_nationalization_results.csv"
SUMMARY = ROOT / "data/processed/models/extended_nationalization_summary.csv"
DOC = ROOT / "project_docs/model/EXTENDED_NATIONALIZATION.md"


def ramp(year: int) -> float:
    if year < 2008:
        return 0.0
    if year <= 2016:
        return 0.25 + (year - 2008) * 0.0625
    return min(1.25, 0.75 + (year - 2016) * 0.03125)


def step(year: int) -> float:
    return 0.0 if year < 2008 else (0.5 if year < 2016 else (0.75 if year < 2022 else 1.0))


def ramp_from_zero(year: int) -> float:
    """Continuous alternative: no transfer in 2006, 0.5 in 2016, 1.0 in 2026."""
    return max(0.0, min(1.0, (year - 2006) / 20.0))


def breakpoint_ramp(year: int) -> float:
    """A 2008 jump followed by equal incremental gains through 2016 and 2024."""
    if year < 2008:
        return 0.0
    if year <= 2016:
        return 0.50 + (year - 2008) * 0.03125
    return min(1.25, 0.75 + (year - 2016) * 0.03125)


SCHEDULES = {
    "no_transfer": lambda y: 0.0,
    "flat_50": lambda y: 0.5,
    "flat_75": lambda y: 0.75,
    "flat_100": lambda y: 1.0,
    "two_break_step": step,
    "dual_break_ramp": ramp,
    "2008_jump_2016_ramp": breakpoint_ramp,
    "continuous_ramp_2006_2026": ramp_from_zero,
}


def main() -> None:
    old = pd.read_csv(OLD)
    new = pd.read_csv(NEW)
    eligible = new["model_eligible"].astype(str).str.lower().isin(["true", "1"])
    cols = ["cycle", "chamber", "district", "legislative_dem_margin",
            "prior_comparable_presidential_margin", "national_environment_movement"]
    panel = pd.concat([old[cols], new.loc[eligible, cols]], ignore_index=True).dropna()
    rows = []
    for name, schedule in SCHEDULES.items():
        for cycle, fold in panel.groupby("cycle"):
            w = schedule(int(cycle))
            error = (fold["prior_comparable_presidential_margin"]
                     + w * fold["national_environment_movement"]
                     - fold["legislative_dem_margin"])
            rows.append({"schedule": name, "cycle": int(cycle), "era": "pre_2008" if cycle < 2008 else ("2008_2016" if cycle <= 2016 else "post_2016"),
                         "transfer_weight": w, "n": len(fold), "mae": error.abs().mean(),
                         "rmse": np.sqrt(np.mean(error ** 2)), "bias": error.mean()})
    detail = pd.DataFrame(rows)
    summary = detail.groupby("schedule", as_index=False).agg(cycle_mean_mae=("mae", "mean"), cycles=("cycle", "nunique"), n=("n", "sum"))
    era = detail.pivot_table(index="schedule", columns="era", values="mae", aggfunc="mean").reset_index()
    summary = summary.merge(era, on="schedule").sort_values("cycle_mean_mae")
    DETAIL.parent.mkdir(parents=True, exist_ok=True)
    detail.to_csv(DETAIL, index=False); summary.to_csv(SUMMARY, index=False)
    best = summary.iloc[0]
    DOC.write_text(f"""# Extended nationalization breakpoint tournament

The panel now covers contested Texas legislative races from 1998 through 2024, providing
five pre-2008 cycles, five cycles from 2008 through 2016, and four post-2016 cycles.

The lowest cycle-balanced MAE is **{best.schedule}** at **{best.cycle_mean_mae:.3f}**.

{summary.to_markdown(index=False, floatfmt='.3f')}

These are prespecified transfer rules applied to a prior-presidential district baseline and
the certified national environment. They test breakpoint mechanics, not polling error. Results
before 2012 cover contested D/R races only because TLC generally omitted uncontested races before
2008. Independent review is required before any schedule is promoted into the forecast.
""", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
