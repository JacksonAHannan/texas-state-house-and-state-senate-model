"""Download declared immutable inputs and record retrieval metadata and hashes."""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW, ROOT, ensure_layout, sha256


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", default="bootstrap")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    ensure_layout()
    catalog = pd.read_csv(ROOT / "config" / "sources.csv", dtype=str).fillna("")
    selected = catalog[catalog.group.eq(args.group)]
    if selected.empty:
        raise SystemExit(f"No sources in group {args.group!r}")
    rows = []
    session = requests.Session()
    session.headers["User-Agent"] = "texas-legislative-model/0.1"
    for source in selected.itertuples(index=False):
        destination = RAW / source.relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        status = "cached"
        if args.refresh or not destination.exists():
            response = session.get(source.url, timeout=120)
            response.raise_for_status()
            destination.write_bytes(response.content)
            status = "downloaded"
        rows.append({
            "source_id": source.source_id,
            "relative_path": source.relative_path,
            "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "bytes": destination.stat().st_size,
            "sha256": sha256(destination),
            "status": status,
        })
        print(f"{status}: {source.source_id} ({destination.stat().st_size:,} bytes)")
    manifest = pd.DataFrame(rows)
    manifest_path = RAW / f"{args.group}_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    print(f"Wrote {manifest_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
