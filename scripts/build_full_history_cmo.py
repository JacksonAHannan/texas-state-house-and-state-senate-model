"""Build uniform top-ticket CMO candidate records for every available cycle."""
from __future__ import annotations

import re
import sys
import csv
import io
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_2026_finance_features import match_key
from common import PROCESSED, RAW, ROOT

TLC = RAW / "tx_sos/Texas_Precincts_2012_2020_Downloader/Texas_Precincts_2012_2020"
OFFICIAL = RAW / "tx_sos/historical_county_html"
OUTPUT = PROCESSED / "models/full_history_cmo_candidates.csv"
DOC = ROOT / "project_docs/model/FULL_HISTORY_CMO.md"


def result_file(year: int) -> Path:
    found = list(TLC.rglob(f"{year}_General_Election_Returns.csv"))
    if not found:
        raise FileNotFoundError(year)
    # Prefer the 2012-VTD historical bundle for consistent pre-2012 geography.
    return sorted(found, key=lambda p: ("FTP_Election_Data_12G" not in str(p), len(str(p))))[0]


def official_names() -> dict[tuple[int, str, int, str], str]:
    manifest = pd.read_csv(OFFICIAL / "manifest_model.csv")
    out = {}
    for row in manifest.itertuples(index=False):
        m = re.fullmatch(r"State (?:Representative|Rep|Senator|Senate),? District (\d+)", str(row.race_name), re.I)
        if not m or row.year < 1994:
            continue
        chamber = "senate" if re.search(r"Senat", row.race_name, re.I) else "house"
        path = ROOT / row.relative_path
        try:
            table = pd.read_html(path)[0]
        except (ValueError, FileNotFoundError):
            continue
        for col in table.columns:
            if not isinstance(col, tuple) or len(col) < 3 or str(col[-1]).upper() not in {"DEM", "REP"}:
                continue
            name = " ".join(str(v) for v in col[:-1] if str(v) != "...").strip()
            if name:
                party = "D" if str(col[-1]).upper() == "DEM" else "R"
                out[(int(row.year), chamber, int(m.group(1)), match_key(name.split()[-1]))] = (name, party)
    return out


def canonical_names() -> dict[tuple[int, str, int, str], str]:
    candidates = pd.read_csv(PROCESSED / "elections/canonical_candidates.csv")
    return {(int(r.cycle), r.chamber, int(r.district), r.party): r.candidate_name
            for r in candidates[candidates.party.isin(["D", "R"])].itertuples(index=False)}


def historical_rows(year: int, names: dict, canon: dict) -> list[dict]:
    current_path = result_file(year)
    data = pd.read_csv(current_path, dtype={"FIPS": str, "VTD": str, "cntyvtd": str}, low_memory=False)
    data.columns = data.columns.str.lower()
    data = data.rename(columns={"name": "candidate"})
    data["cntyvtd"] = data["cntyvtd"].astype(str).str.replace(r"\.0$", "", regex=True)
    data["votes"] = pd.to_numeric(data["votes"], errors="coerce")
    parsed = data["office"].str.extract(r"^State (Rep|Sen) (\d+)$")
    leg = data.loc[parsed[0].notna() & data.party.isin(["D", "R"])].copy()
    leg["chamber"] = parsed.loc[leg.index, 0].map({"Rep": "house", "Sen": "senate"})
    leg["district"] = pd.to_numeric(parsed.loc[leg.index, 1])
    top_office = "President" if year % 4 == 0 else "Governor"
    governor = data[data.office.str.fullmatch("Governor", case=False, na=False) & data.party.isin(["D", "R"])]
    governor = governor.groupby(["cntyvtd", "party"], as_index=False).votes.sum()
    current_president = data[data.office.str.fullmatch("President", case=False, na=False) & data.party.isin(["D", "R"])]
    current_president = current_president.groupby(["cntyvtd", "party"], as_index=False).votes.sum()
    prior_year = max((y for y in range(1992, year) if y % 4 == 0), default=None)
    presidential = pd.DataFrame(columns=["cntyvtd", "party", "votes"])
    if prior_year and prior_year >= 1996:
        local = current_path.parent / f"{prior_year}_General_Election_Returns.csv"
        prior_path = local if local.exists() else result_file(prior_year)
        prior = pd.read_csv(prior_path, dtype={"cntyvtd": str}, low_memory=False)
        prior.columns = prior.columns.str.lower(); prior = prior.rename(columns={"name": "candidate"})
        prior["cntyvtd"] = prior.cntyvtd.astype(str).str.replace(r"\.0$", "", regex=True)
        prior["votes"] = pd.to_numeric(prior.votes, errors="coerce")
        presidential = prior[prior.office.str.fullmatch("President", case=False, na=False) & prior.party.isin(["D", "R"])]
        presidential = presidential.groupby(["cntyvtd", "party"], as_index=False).votes.sum()
    rows = []
    for (chamber, district), race in leg.groupby(["chamber", "district"]):
        party_votes = race.groupby("party").votes.sum()
        if not {"D", "R"}.issubset(party_votes.index):
            continue
        vtds = set(race.cntyvtd.dropna())
        gov = governor[governor.cntyvtd.isin(vtds)].groupby("party").votes.sum()
        pres = presidential[presidential.cntyvtd.isin(vtds)].groupby("party").votes.sum()
        current_pres = current_president[current_president.cntyvtd.isin(vtds)].groupby("party").votes.sum()
        baseline = current_pres if top_office == "President" else gov
        if not {"D", "R"}.issubset(baseline.index) or baseline[["D", "R"]].sum() == 0:
            continue
        leg_dem = 100 * (party_votes.D - party_votes.R) / (party_votes.D + party_votes.R)
        top_dem = 100 * (baseline.D - baseline.R) / (baseline.D + baseline.R)
        gov_dem = 100 * (gov.D-gov.R)/(gov.D+gov.R) if {"D","R"}.issubset(gov.index) else None
        pres_dem = 100 * (pres.D-pres.R)/(pres.D+pres.R) if {"D","R"}.issubset(pres.index) else None
        unique = race.groupby(["party", "candidate", "incumbent"], dropna=False).votes.sum().reset_index()
        for c in unique.itertuples(index=False):
            if c.party not in {"D", "R"}:
                continue
            sign = 1 if c.party == "D" else -1
            surname = match_key(str(c.candidate).split()[-1])
            official = names.get((year, chamber, int(district), surname))
            display = canon.get((year, chamber, int(district), c.party)) or (official[0] if official else None) or str(c.candidate).title()
            rows.append({"cycle": year, "chamber": chamber, "district": int(district),
                         "candidate_name": display, "party": c.party, "votes": c.votes,
                         "incumbent": str(c.incumbent).upper() == "Y", "won": c.votes == unique.votes.max(),
                         "candidate_margin": sign * leg_dem, "expected_margin": sign * top_dem,
                         "total_cmo": sign * (leg_dem - top_dem), "baseline_office": top_office,
                         "governor_dem_margin": gov_dem, "presidential_dem_margin": pres_dem,
                         "raw_vs_governor": sign*(leg_dem-gov_dem) if gov_dem is not None else None,
                         "raw_vs_presidential": sign*(leg_dem-pres_dem) if pres_dem is not None else None,
                         "governor_dem_votes": gov.get("D"), "governor_rep_votes": gov.get("R"),
                         "presidential_dem_votes": pres.get("D"), "presidential_rep_votes": pres.get("R"),
                         "presidential_year": prior_year,
                         "model_tier": "uniform_top_ticket_cmo", "source": "tlc_vtd_returns"})
    return rows


def rows_1994(names: dict) -> list[dict]:
    archive = RAW / "tx_sos/OneDrive_2026-08-17.zip"
    with zipfile.ZipFile(archive) as z:
        text = io.TextIOWrapper(z.open("Election Results by Precinct/1994 General.csv"), encoding="utf-8-sig")
        reader = csv.reader(text); next(reader)
        raw = []
        for fields in reader:
            if len(fields) < 8:
                continue
            raw.append(fields[:6] + [",".join(fields[6:-1]), fields[-1]])
    data = pd.DataFrame(raw, columns=["county", "precinct", "vr", "to", "ssvr", "office", "candidate", "votes"])
    data["votes"] = pd.to_numeric(data.votes, errors="coerce")
    data["precinct_key"] = data.county.str.upper().str.strip() + "|" + data.precinct.astype(str).str.strip()
    parsed = data.office.str.extract(r"^State (Rep|Sen) (\d+)$")
    leg = data.loc[parsed[0].notna()].copy()
    leg["chamber"] = parsed.loc[leg.index, 0].map({"Rep": "house", "Sen": "senate"})
    leg["district"] = pd.to_numeric(parsed.loc[leg.index, 1])
    def party_for(r):
        item = names.get((1994, r.chamber, int(r.district), match_key(str(r.candidate).split()[-1])))
        return item[1] if item else None
    leg["party"] = leg.apply(party_for, axis=1)
    top = data[data.office.eq("Governor")].copy()
    top["party"] = top.candidate.map({"Richards": "D", "Bush": "R"})
    top = top[top.party.notna()].groupby(["precinct_key", "party"], as_index=False).votes.sum()
    rows = []
    for (chamber, district), race in leg[leg.party.isin(["D", "R"])].groupby(["chamber", "district"]):
        pv = race.groupby("party").votes.sum()
        if not {"D", "R"}.issubset(pv.index): continue
        baseline = top[top.precinct_key.isin(set(race.precinct_key))].groupby("party").votes.sum()
        if not {"D", "R"}.issubset(baseline.index): continue
        lm = 100 * (pv.D-pv.R)/(pv.D+pv.R); tm = 100 * (baseline.D-baseline.R)/(baseline.D+baseline.R)
        candidates = race.groupby(["party", "candidate"]).votes.sum().reset_index()
        for c in candidates.itertuples(index=False):
            sign = 1 if c.party == "D" else -1
            official = names.get((1994, chamber, int(district), match_key(str(c.candidate).split()[-1])))
            rows.append({"cycle":1994,"chamber":chamber,"district":int(district),
                         "candidate_name":official[0] if official else str(c.candidate).title(),"party":c.party,
                         "votes":c.votes,"incumbent":False,"won":c.votes==candidates.votes.max(),
                         "candidate_margin":sign*lm,"expected_margin":sign*tm,"total_cmo":sign*(lm-tm),
                         "governor_dem_margin":tm,"presidential_dem_margin":None,
                         "raw_vs_governor":sign*(lm-tm),"raw_vs_presidential":None,
                         "governor_dem_votes":baseline.D,"governor_rep_votes":baseline.R,
                         "presidential_dem_votes":None,"presidential_rep_votes":None,"presidential_year":1992,
                         "baseline_office":"Governor","model_tier":"uniform_top_ticket_cmo","source":"sos_precinct_returns"})
    return rows


def recent_rows(canon: dict) -> list[dict]:
    features = pd.read_csv(PROCESSED / "features/historical_cmo_features.csv")
    candidates = pd.read_csv(PROCESSED / "elections/canonical_candidates.csv")
    features = features[features.cycle.isin([2022, 2024]) & features.model_eligible.astype(bool)]
    merged = candidates[candidates.party.isin(["D", "R"])].merge(
        features[["cycle", "chamber", "district", "legislative_dem_margin", "state_top_ticket_margin", "comparison_type", "prior_comparable_presidential_margin"]],
        on=["cycle", "chamber", "district"], how="inner", validate="many_to_one")
    rows = []
    for r in merged.itertuples(index=False):
        sign = 1 if r.party == "D" else -1
        gov_dem = r.state_top_ticket_margin if int(r.cycle) % 4 == 2 else None
        pres_dem = r.prior_comparable_presidential_margin
        rows.append({"cycle": int(r.cycle), "chamber": r.chamber, "district": int(r.district),
                     "candidate_name": r.candidate_name, "party": r.party, "votes": r.votes,
                     "incumbent": bool(r.incumbent), "won": sign * r.legislative_dem_margin > 0,
                     "candidate_margin": sign * r.legislative_dem_margin,
                     "expected_margin": sign * r.state_top_ticket_margin,
                     "total_cmo": sign * (r.legislative_dem_margin - r.state_top_ticket_margin),
                     "governor_dem_margin":gov_dem,"presidential_dem_margin":pres_dem,
                     "raw_vs_governor":sign*(r.legislative_dem_margin-gov_dem) if gov_dem is not None else None,
                     "raw_vs_presidential":sign*(r.legislative_dem_margin-pres_dem) if pd.notna(pres_dem) else None,
                     "governor_dem_votes":None,"governor_rep_votes":None,"presidential_dem_votes":None,"presidential_rep_votes":None,
                     "presidential_year":int(r.cycle)-2 if int(r.cycle)%4==2 else int(r.cycle)-4,
                     "baseline_office": r.comparison_type, "model_tier": "uniform_top_ticket_cmo",
                     "source": "canonical_warehouse"})
    return rows


def main() -> None:
    names, canon = official_names(), canonical_names()
    rows = rows_1994(names)
    for year in range(1996, 2022, 2):
        rows.extend(historical_rows(year, names, canon))
    rows.extend(recent_rows(canon))
    result = pd.DataFrame(rows)
    result["candidate_id"] = result.apply(lambda r: f"TX-{r.cycle}-{r.chamber[0].upper()}{r.district:03d}-{r.party}-{match_key(r.candidate_name)}", axis=1)
    result["percentile"] = result.groupby(["cycle", "chamber"])["total_cmo"].rank(pct=True) * 100
    result = result.sort_values(["cycle", "chamber", "district", "party"])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True); result.to_csv(OUTPUT, index=False)
    coverage = result.groupby(["cycle", "chamber"]).agg(candidates=("candidate_id", "size"), districts=("district", "nunique")).reset_index()
    DOC.write_text("""# Full-history uniform CMO

Candidate CMO is the party-oriented legislative two-party margin minus the same party's
district-allocated presidential margin in presidential years or gubernatorial margin in
midterms. This uniform definition is used for the public historical comparison; it does not
mix later Fundamentals+ residuals with earlier raw residuals.

The 1994 SOS precinct file lacks party identifiers, so candidate parties and full names are
reconciled against the official SOS district tables before scoring. Uncontested races omitted
by older files remain missing, never zero.

""" + coverage.to_markdown(index=False) + "\n", encoding="utf-8")
    print(coverage.to_string(index=False)); print("candidate rows", len(result))


if __name__ == "__main__":
    main()
