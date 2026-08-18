"""Validate the declared source catalog and materialize a machine-readable inventory."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, ROOT, ensure_layout

REQUIRED = {
    "source_id", "group", "provider", "authority", "scope", "url",
    "relative_path", "required", "notes",
}


def main() -> None:
    ensure_layout()
    sources = pd.read_csv(ROOT / "config" / "sources.csv", dtype=str).fillna("")
    missing = REQUIRED - set(sources.columns)
    if missing:
        raise ValueError(f"source catalog missing columns: {sorted(missing)}")
    if sources.source_id.duplicated().any():
        raise ValueError("source_id must be unique")
    if sources.relative_path.duplicated().any():
        raise ValueError("relative_path must be unique")
    if not sources.url.str.startswith("https://").all():
        raise ValueError("all remote sources must use HTTPS")
    sources.to_csv(PROCESSED / "qa" / "source_catalog.csv", index=False)
    print(f"Validated {len(sources)} declared sources")


if __name__ == "__main__":
    main()
