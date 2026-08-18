from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_layout() -> None:
    for path in (
        RAW,
        PROCESSED / "elections",
        PROCESSED / "features",
        PROCESSED / "models",
        PROCESSED / "qa",
        ROOT / "docs" / "data",
    ):
        path.mkdir(parents=True, exist_ok=True)
