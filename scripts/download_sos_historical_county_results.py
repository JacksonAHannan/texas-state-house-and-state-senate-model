"""Enumerate and archive Texas SOS county-by-race HTML results, 1992-2018."""
from __future__ import annotations

import argparse
import hashlib
import html
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = "https://elections.sos.state.tx.us/"
ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "data" / "raw" / "tx_sos" / "historical_county_html"
GENERAL = re.compile(r"^(199[2468]|20(?:00|02|04|06|08|10|12|14|16|18)) General Election$", re.I)
MODEL_RACE = re.compile(
    r"^(President|Governor|Lieutenant Governor|Attorney General|Comptroller|"
    r"Commissioner of the General Land Office|Commissioner of Agriculture|"
    r"Railroad Commissioner|State Senator|State Representative)", re.I)
OPTION = re.compile(r"<option\b[^>]*value\s*=\s*['\"]?([^'\"\s>]+)[^>]*>(.*?)(?=<option\b|</select)", re.I | re.S)


def session() -> requests.Session:
    client = requests.Session()
    retry = Retry(total=5, backoff_factor=.4, status_forcelist=(429, 500, 502, 503, 504))
    client.mount("https://", HTTPAdapter(max_retries=retry))
    client.headers["User-Agent"] = "Texas legislative CMO research archive (public SOS results)"
    return client


def label(fragment: str) -> str:
    plain = re.sub(r"<[^>]+>", " ", html.unescape(fragment))
    return re.sub(r"\s+", " ", plain).strip()


def options(markup: str) -> list[tuple[str, str]]:
    return [(value.strip(), label(fragment)) for value, fragment in OPTION.findall(markup)]


def discover_elections(client: requests.Session) -> pd.DataFrame:
    response = client.get(urljoin(BASE, "index.htm"), timeout=60); response.raise_for_status()
    rows = []
    for election_id, name in options(response.text):
        match = GENERAL.match(name)
        if match:
            rows.append({"year": int(match.group(1)), "election_id": int(election_id), "election_name": name})
    result = pd.DataFrame(rows).drop_duplicates("year").sort_values("year")
    expected = set(range(1992, 2020, 2))
    if set(result.year) != expected:
        raise ValueError(f"General-election discovery failed; missing {sorted(expected - set(result.year))}")
    return result


def discover_races(client: requests.Session, elections: pd.DataFrame, scope: str) -> pd.DataFrame:
    rows = []
    for election in elections.itertuples(index=False):
        index_url = urljoin(BASE, f"elchist{election.election_id}_raceselect.htm")
        response = client.get(index_url, timeout=60); response.raise_for_status()
        for race_id, race_name in options(response.text):
            if race_id.isdigit() and (scope == "all" or MODEL_RACE.match(race_name)):
                rows.append({"year": election.year, "election_id": election.election_id,
                             "race_id": int(race_id), "race_name": race_name,
                             "url": urljoin(BASE, f"elchist{election.election_id}_race{race_id}.htm")})
    return pd.DataFrame(rows).drop_duplicates(["election_id", "race_id"])


def archive(client: requests.Session, races: pd.DataFrame) -> pd.DataFrame:
    records = []
    total = len(races)
    for number, race in enumerate(races.itertuples(index=False), 1):
        year_dir = DESTINATION / str(race.year); year_dir.mkdir(parents=True, exist_ok=True)
        path = year_dir / f"election_{race.election_id}_race_{race.race_id}.html"
        if not path.exists():
            response = client.get(race.url, timeout=60); response.raise_for_status()
            if "ALL COUNTIES" not in response.text.upper() and "County" not in response.text:
                raise ValueError(f"Unexpected race page: {race.url}")
            path.write_bytes(response.content)
            time.sleep(.03)
        payload = path.read_bytes()
        records.append({**race._asdict(), "relative_path": path.relative_to(ROOT).as_posix(),
                        "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()})
        if number % 250 == 0:
            print(f"Archived {number:,}/{total:,} race pages")
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("model", "all"), default="model",
                        help="model archives President/state executive/TX legislative races; all archives every race")
    args = parser.parse_args()
    DESTINATION.mkdir(parents=True, exist_ok=True)
    client = session()
    elections = discover_elections(client)
    races = discover_races(client, elections, args.scope)
    manifest = archive(client, races)
    elections.to_csv(DESTINATION / "elections.csv", index=False)
    manifest.to_csv(DESTINATION / f"manifest_{args.scope}.csv", index=False)
    print(f"Archived {len(manifest):,} official county-result race pages across {len(elections)} general elections")


if __name__ == "__main__":
    main()
