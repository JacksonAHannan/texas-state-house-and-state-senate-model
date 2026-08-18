"""Build a small static status site from publication-safe outputs."""
from __future__ import annotations

import html
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, ROOT, ensure_layout


def main() -> None:
    ensure_layout()
    docs = ROOT / "docs"
    data = docs / "data"
    data.mkdir(parents=True, exist_ok=True)
    for source in (
        PROCESSED / "qa" / "historical_coverage.csv",
        PROCESSED / "features" / "2026_direct_baseline.csv",
        PROCESSED / "models" / "cmo_leave_cycle_out.csv",
        PROCESSED / "models" / "2026_forecast_summary.csv",
    ):
        if source.exists():
            shutil.copy2(source, data / source.name)
    readiness = json.loads((PROCESSED / "qa" / "readiness.json").read_text(encoding="utf-8"))
    coverage = pd.read_csv(PROCESSED / "qa" / "historical_coverage.csv")
    rows = "".join(
        f"<tr><td>{int(row.cycle)}</td><td>{html.escape(row.chamber)}</td>"
        f"<td>{int(row.observed_races)}/{int(row.universe_rows)}</td><td>{int(row.contested_dr)}</td>"
        f"<td>{int(row.baseline_rows)}</td></tr>" for row in coverage.itertuples(index=False)
    )
    blockers = "".join(f"<li>{html.escape(item)}</li>" for item in readiness["forecast_blockers"])
    page = f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'><title>Texas legislative models</title>
<style>body{{font:16px/1.5 system-ui;max-width:960px;margin:3rem auto;padding:0 1rem;color:#172033}}
h1{{line-height:1.1}} .status{{padding:1rem;border-left:5px solid #b45309;background:#fff7ed}}
table{{border-collapse:collapse;width:100%}}td,th{{padding:.55rem;border-bottom:1px solid #d7dce5;text-align:left}}
small{{color:#596579}}nav a{{font-weight:700;color:#174f82}}</style></head><body><nav><a href='cmo.html'>Interactive Texas CMO explorer →</a></nav><h1>Texas legislative models</h1>
<p>Historical Candidate Margin Overperformance research and a separate baseline-first 2026 forecast.</p>
<div class='status'><strong>Experimental foundation build.</strong> The 2026 forecast is not release-ready.</div>
<h2>Historical coverage</h2><table><thead><tr><th>Cycle</th><th>Chamber</th><th>Observed</th><th>D/R contested</th><th>Baseline</th></tr></thead><tbody>{rows}</tbody></table>
<h2>Forecast blockers</h2><ul>{blockers}</ul>
<p><small>CMO is a zero-sum race residual, not a causal candidate effect. Scenario probabilities use historical direct-baseline error and are not a final polling-informed forecast.</small></p>
</body></html>"""
    (docs / "index.html").write_text(page, encoding="utf-8")
    print(f"Built {docs / 'index.html'}")


if __name__ == "__main__":
    main()
