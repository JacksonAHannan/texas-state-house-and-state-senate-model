"""Resolve legislative candidates to TEC filer IDs and applicable reports.

The full TEC CSV database supplies stable filer identifiers and explicit SPAC links.
SPAC money is deliberately not attributed to candidates: a SUPPORT/OPPOSE/ASSIST
relationship is not evidence that the candidate controls the committee.
"""
from __future__ import annotations

import re
import sys
import unicodedata
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, RAW, ensure_layout, sha256

ARCHIVE = RAW / "tx_ethics" / "tec_cf_csv" / "TEC_CF_CSV.zip"
OUT = PROCESSED / "features"
EIGHT_DAY_DUE = {
    2012: "20121029", 2014: "20141027", 2016: "20161031",
    2018: "20181029", 2020: "20201026", 2022: "20221031",
    2024: "20241028",
}
OFFICE = {"house": "STATEREP", "senate": "STATESEN"}


def norm(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(c for c in text if not unicodedata.combining(c)).upper()
    return re.sub(r"[^A-Z0-9]+", " ", text).strip()


def person_key(value: object) -> str:
    text = norm(value)
    text = re.sub(r"\b(JR|SR|II|III|IV|MR|MRS|MS|DR)\b", " ", text)
    parts = text.split()
    if not parts:
        return ""
    # TEC normally displays "Last, First"; normalized commas are gone here.
    raw = str(value or "")
    if "," in raw:
        last = [x for x in norm(raw.split(",", 1)[0]).split()
                if x not in {"JR", "SR", "II", "III", "IV"}]
        first = norm(raw.split(",", 1)[1]).split()
        first = [x for x in first if x not in {"JR", "SR", "II", "III", "IV", "MR", "MRS", "MS", "DR"}]
        return " ".join((first[:1] + last[-1:]))
    return " ".join(parts[:1] + parts[-1:]) if len(parts) > 1 else parts[0]


def surname_key(value: object) -> str:
    raw = str(value or "")
    side = raw.split(",", 1)[0] if "," in raw else raw
    parts = [x for x in norm(side).split() if x not in {"JR", "SR", "II", "III", "IV"}]
    return parts[-1] if parts else ""


def number(value: object) -> str:
    match = re.search(r"\d+", str(value or ""))
    return str(int(match.group())) if match else ""


def office_pairs(row: pd.Series, prefixes: tuple[str, ...]) -> set[tuple[str, str]]:
    result = set()
    for prefix in prefixes:
        office, district = row.get(prefix + "OfficeCd"), row.get(prefix + "OfficeDistrict")
        if pd.notna(office) and office in OFFICE.values():
            result.add((str(office), number(district)))
    return result


def load_csv(archive: zipfile.ZipFile, name: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(archive.open(name), dtype=str, low_memory=False, **kwargs)


def choose_filer(candidate: pd.Series, candidates: pd.DataFrame,
                 cycle_reports: pd.DataFrame) -> tuple[str | None, str, int]:
    direct = cycle_reports.loc[
        cycle_reports.cycle.eq(int(candidate.cycle))
        & cycle_reports.person_key.eq(candidate.person_key)
    ]
    if direct.filerIdent.nunique() == 1:
        return direct.filerIdent.iloc[0], "filer_id_cycle_report_name", len(direct)
    subset = candidates.loc[candidates.person_key.eq(candidate.person_key)]
    desired = (OFFICE[candidate.chamber], str(int(candidate.district)))
    compatible = subset.loc[subset.office_pairs.map(lambda pairs: desired in pairs).astype(bool)]
    if compatible.filerIdent.nunique() == 1:
        return compatible.filerIdent.iloc[0], "filer_id_name_office_district", len(compatible)
    if compatible.filerIdent.nunique() > 1:
        # Prefer a filing-time office match over the current filer-index fields.
        filing_time = compatible[compatible.source.eq("cover")]
        if filing_time.filerIdent.nunique() == 1:
            return filing_time.filerIdent.iloc[0], "filer_id_name_cover_office_district", len(compatible)
        return None, "ambiguous_name_office_district", len(compatible)
    if subset.filerIdent.nunique() == 1:
        return subset.filerIdent.iloc[0], "filer_id_unique_name_no_office_match", len(subset)
    # Nicknames and preferred middle names are common (Will/William, Cole/Joseph).
    # A unique surname plus an exact legislative office and district is still a
    # deterministic identity match; never use surname alone.
    surname = candidates.loc[candidates.surname_key.eq(candidate.surname_key)]
    surname = surname.loc[surname.office_pairs.map(lambda pairs: desired in pairs).astype(bool)]
    if surname.filerIdent.nunique() == 1:
        return surname.filerIdent.iloc[0], "filer_id_surname_office_district", len(surname)
    if surname.filerIdent.nunique() > 1:
        return None, "ambiguous_surname_office_district", len(surname)
    if subset.empty:
        return None, "no_name_matched_candidate_filer", 0
    return None, "ambiguous_name_multiple_filers", len(subset)


def build_candidates(filers: pd.DataFrame, covers: pd.DataFrame) -> pd.DataFrame:
    rows = []
    prefixes = ("ctaSeek", "filerHold", "contestSeek")
    for _, row in filers[filers.filerTypeCd.eq("COH")].iterrows():
        rows.append({"filerIdent": row.filerIdent, "filerName": row.filerName,
                     "person_key": person_key(row.filerName), "surname_key": surname_key(row.filerName), "source": "filer_index",
                     "office_pairs": office_pairs(row, prefixes)})
    prefixes = ("filerHold", "filerSeek")
    for _, row in covers[covers.filerTypeCd.eq("COH")].iterrows():
        rows.append({"filerIdent": row.filerIdent, "filerName": row.filerName,
                     "person_key": person_key(row.filerName), "surname_key": surname_key(row.filerName), "source": "cover",
                     "office_pairs": office_pairs(row, prefixes)})
    return pd.DataFrame(rows).drop_duplicates(["filerIdent", "person_key", "source", "filerName"])


def select_reports(covers: pd.DataFrame) -> pd.DataFrame:
    due_to_cycle = {value: key for key, value in EIGHT_DAY_DUE.items()}
    selected = covers[
        covers.dueDt.isin(due_to_cycle)
        & covers.filerTypeCd.eq("COH")
        # A FINAL report can be the candidate's applicable filing on the same
        # statutory due date (and appears in TEC's cash-on-hand publication).
        & covers.reportTypeCd1.isin(["E08DAYBEF", "FINAL"])
        & ~covers.infoOnlyFlag.fillna("N").eq("Y")
    ].copy()
    selected["cycle"] = selected.dueDt.map(due_to_cycle)
    for col in ["receivedDt", "filedDt", "reportInfoIdent"]:
        selected[col + "_sort"] = pd.to_numeric(selected[col], errors="coerce")
    selected = selected.sort_values(
        ["cycle", "filerIdent", "receivedDt_sort", "filedDt_sort", "reportInfoIdent_sort"]
    ).drop_duplicates(["cycle", "filerIdent"], keep="last")
    return selected


def reports_for_resolution(reports: pd.DataFrame, covers: pd.DataFrame) -> pd.DataFrame:
    july = covers[
        covers.dueDt.eq("20260715")
        & covers.filerTypeCd.eq("COH")
        & covers.reportTypeCd1.eq("SEMIJUL")
        & ~covers.infoOnlyFlag.fillna("N").eq("Y")
    ].copy()
    july["cycle"] = 2026
    for col in ["receivedDt", "filedDt", "reportInfoIdent"]:
        july[col + "_sort"] = pd.to_numeric(july[col], errors="coerce")
    july = july.sort_values(
        ["filerIdent", "receivedDt_sort", "filedDt_sort", "reportInfoIdent_sort"]
    ).drop_duplicates("filerIdent", keep="last")
    combined = pd.concat([reports, july], ignore_index=True, sort=False)
    combined["person_key"] = combined.filerName.map(person_key)
    return combined


def main() -> None:
    ensure_layout()
    if not ARCHIVE.exists():
        raise FileNotFoundError(f"Download the TEC full CSV archive to {ARCHIVE}")
    cover_cols = [
        "reportInfoIdent", "receivedDt", "infoOnlyFlag", "filerIdent", "filerTypeCd",
        "filerName", "reportTypeCd1", "sourceCategoryCd", "dueDt", "filedDt",
        "periodStartDt", "periodEndDt", "totalContribAmount", "totalExpendAmount",
        "loanBalanceAmount", "contribsMaintainedAmount", "electionDt", "electionTypeCd",
        "noActivityFlag", "filerHoldOfficeCd", "filerHoldOfficeDistrict",
        "filerSeekOfficeCd", "filerSeekOfficeDistrict",
    ]
    with zipfile.ZipFile(ARCHIVE) as archive:
        filers = load_csv(archive, "filers.csv")
        covers = load_csv(archive, "cover.csv", usecols=cover_cols)
        spacs = load_csv(archive, "spacs.csv")

    filer_candidates = build_candidates(filers, covers)
    reports = select_reports(covers)
    resolution_reports = reports_for_resolution(reports, covers)
    historical = pd.read_csv(PROCESSED / "elections" / "canonical_candidates.csv")
    historical = historical[
        historical.cycle.isin(EIGHT_DAY_DUE) & historical.party.isin(["D", "R"])
    ].copy()
    roster = pd.read_csv(OUT / "2026_candidate_roster.csv")
    targets = pd.concat([historical, roster], ignore_index=True, sort=False)
    targets["person_key"] = targets.candidate_name.map(person_key)
    targets["surname_key"] = targets.candidate_name.map(surname_key)

    resolutions = []
    for _, candidate in targets.iterrows():
        filer_id, method, count = choose_filer(candidate, filer_candidates, resolution_reports)
        resolutions.append({
            "cycle": int(candidate.cycle), "chamber": candidate.chamber,
            "district": int(candidate.district), "party": candidate.party,
            "candidate_name": candidate.candidate_name, "candidate_key": candidate.candidate_key,
            "person_key": candidate.person_key, "filer_id": filer_id,
            "filer_match_method": method, "filer_candidates_considered": count,
        })
    crosswalk = pd.DataFrame(resolutions)
    crosswalk.to_csv(OUT / "tec_candidate_filer_crosswalk.csv", index=False)

    relationships = spacs.rename(columns={
        "candidateFilerIdent": "candidate_filer_id", "spacFilerIdent": "committee_filer_id",
        "spacFilerName": "committee_name", "spacPositionCd": "relationship",
        "spacCommitteeStatusCd": "committee_status",
    })
    keep = ["candidate_filer_id", "candidateFilerName", "committee_filer_id", "committee_name",
            "relationship", "committee_status", "spactreasEffStartDt", "spactreasEffStopDt",
            "candidateEffStartDt", "candidateEffStopDt"]
    relationships = relationships[keep].drop_duplicates()
    relationships["attribution_policy"] = "relationship_only_not_attributed_to_candidate_finance"
    relationships.to_csv(OUT / "tec_candidate_committee_relationships.csv", index=False)

    report_cols = ["cycle", "filerIdent", "reportInfoIdent", "filerName", "reportTypeCd1",
                   "sourceCategoryCd", "dueDt", "filedDt", "periodStartDt", "periodEndDt",
                   "totalContribAmount", "totalExpendAmount", "loanBalanceAmount",
                   "contribsMaintainedAmount", "noActivityFlag"]
    finance = crosswalk[crosswalk.cycle.isin(EIGHT_DAY_DUE)].merge(
        reports[report_cols], left_on=["cycle", "filer_id"], right_on=["cycle", "filerIdent"],
        how="left", validate="many_to_one",
    )
    finance["cash_on_hand"] = pd.to_numeric(finance.contribsMaintainedAmount, errors="coerce")
    finance["total_contributions"] = pd.to_numeric(finance.totalContribAmount, errors="coerce")
    finance["total_expenditures"] = pd.to_numeric(finance.totalExpendAmount, errors="coerce")
    finance["finance_match_method"] = finance.apply(
        lambda r: "tec_filer_id_eight_day_report" if pd.notna(r.reportInfoIdent)
        else (r.filer_match_method if pd.isna(r.filer_id) else "filer_found_no_eight_day_report"), axis=1
    )
    finance["finance_missing_reason"] = finance.apply(
        lambda r: "" if pd.notna(r.reportInfoIdent)
        else ("candidate_filer_unresolved" if pd.isna(r.filer_id) else "no_applicable_eight_day_report"), axis=1
    )
    finance.to_csv(OUT / "historical_candidate_finance.csv", index=False)

    current_xwalk = crosswalk[crosswalk.cycle.eq(2026)].drop(columns=["candidate_name", "party"])
    current = roster.merge(current_xwalk, on=["cycle", "chamber", "district", "candidate_key"],
                           how="left", validate="one_to_one")
    july = resolution_reports[resolution_reports.cycle.eq(2026)]
    current = current.merge(
        july[report_cols], left_on=["cycle", "filer_id"], right_on=["cycle", "filerIdent"],
        how="left", validate="many_to_one",
    )
    current["cash_on_hand"] = pd.to_numeric(current.contribsMaintainedAmount, errors="coerce")
    current["total_contributions"] = pd.to_numeric(current.totalContribAmount, errors="coerce")
    current["total_expenditures"] = pd.to_numeric(current.totalExpendAmount, errors="coerce")
    current["finance_match_method"] = current.apply(
        lambda r: "tec_filer_id_july_semiannual_report" if pd.notna(r.reportInfoIdent)
        else (r.filer_match_method if pd.isna(r.filer_id) else "filer_found_no_july_semiannual_report"), axis=1
    )
    current["finance_missing_reason"] = current.apply(
        lambda r: "" if pd.notna(r.reportInfoIdent)
        else ("candidate_filer_unresolved" if pd.isna(r.filer_id) else "no_applicable_july_semiannual_report"), axis=1
    )
    current.to_csv(OUT / "2026_candidate_finance.csv", index=False)

    manifest = pd.DataFrame([{
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "source_url": "https://prd.tecprd.ethicsefile.com/public/cf/public/TEC_CF_CSV.zip",
        "archive_sha256": sha256(ARCHIVE), "archive_bytes": ARCHIVE.stat().st_size,
        "filer_rows": len(filers), "cover_rows": len(covers), "spac_relationship_rows": len(relationships),
        "candidate_rows": len(crosswalk), "resolved_filer_ids": int(crosswalk.filer_id.notna().sum()),
        "historical_applicable_reports": int(finance.reportInfoIdent.notna().sum()),
        "current_july_reports": int(current.reportInfoIdent.notna().sum()),
    }])
    manifest.to_csv(RAW / "tx_ethics" / "tec_cf_csv" / "manifest.csv", index=False)
    print(f"Resolved {crosswalk.filer_id.notna().sum():,}/{len(crosswalk):,} candidate-cycle rows to filer IDs")
    print(f"Matched {finance.reportInfoIdent.notna().sum():,}/{len(finance):,} historical rows to exact eight-day reports")
    print(f"Recorded {len(relationships):,} SPAC relationships without attributing their money")


if __name__ == "__main__":
    main()
