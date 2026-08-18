"""Build a reviewable evidence ledger for 2026 candidate finance gaps."""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_tec_filer_crosswalk import ARCHIVE, OFFICE, number, person_key, surname_key
from common import PROCESSED, ROOT

OUT = ROOT / "data" / "manual" / "finance" / "2026_finance_adjudication.csv"


def text_join(values: pd.Series) -> str:
    return "; ".join(sorted({str(value) for value in values.dropna() if str(value).strip()}))


def main() -> None:
    finance = pd.read_csv(PROCESSED / "features" / "2026_candidate_finance.csv", dtype={"filer_id": str})
    gaps = finance[finance.reportInfoIdent.isna()].copy()
    with zipfile.ZipFile(ARCHIVE) as archive:
        filers = pd.read_csv(archive.open("filers.csv"), dtype=str, low_memory=False)
        covers = pd.read_csv(
            archive.open("cover.csv"), dtype=str, low_memory=False,
            usecols=["filerIdent", "filerName", "filerTypeCd", "reportInfoIdent", "reportTypeCd1",
                     "dueDt", "filedDt", "periodEndDt", "contribsMaintainedAmount", "noActivityFlag"],
        )
    coh = filers[filers.filerTypeCd.eq("COH")].copy()
    coh["person_key"] = coh.filerName.map(person_key)
    coh["surname_key"] = coh.filerName.map(surname_key)
    coh["office"] = coh.ctaSeekOfficeCd.fillna(coh.contestSeekOfficeCd).fillna(coh.filerHoldOfficeCd)
    coh["district"] = coh.ctaSeekOfficeDistrict.fillna(coh.contestSeekOfficeDistrict).fillna(coh.filerHoldOfficeDistrict).map(number)
    covers["filed_sort"] = pd.to_numeric(covers.filedDt, errors="coerce")
    rows = []
    for row in gaps.itertuples(index=False):
        known = pd.notna(row.filer_id)
        if known:
            candidates = coh[coh.filerIdent.eq(row.filer_id)]
            filer_ids = str(row.filer_id)
            filer_names = text_join(candidates.filerName)
            reports = covers[covers.filerIdent.eq(row.filer_id)]
            same_due = reports[reports.dueDt.eq("20260715")]
            latest = reports.sort_values("filed_sort").tail(1)
            machine_disposition = "known_filer_no_july_semiannual_report"
        else:
            desired_office = OFFICE[row.chamber]
            desired_district = str(int(row.district))
            candidates = coh[
                coh.surname_key.eq(surname_key(row.candidate_name))
                & coh.office.eq(desired_office) & coh.district.eq(desired_district)
            ]
            filer_ids = text_join(candidates.filerIdent)
            filer_names = text_join(candidates.filerName)
            reports = covers[covers.filerIdent.isin(candidates.filerIdent)]
            same_due = reports[reports.dueDt.eq("20260715")]
            latest = reports.sort_values("filed_sort").groupby("filerIdent", as_index=False).tail(1)
            machine_disposition = (
                "ambiguous_candidate_filer_candidates" if len(candidates) else "no_candidate_filer_candidate"
            )
        rows.append({
            "cycle": 2026, "chamber": row.chamber, "district": int(row.district),
            "party": row.party, "candidate_name": row.candidate_name, "candidate_key": row.candidate_key,
            "current_filer_id": row.filer_id if known else "", "filer_match_method": row.filer_match_method,
            "machine_disposition": machine_disposition, "candidate_filer_ids_considered": filer_ids,
            "candidate_filer_names_considered": filer_names,
            "reports_due_20260715": text_join(same_due.reportInfoIdent),
            "report_types_due_20260715": text_join(same_due.reportTypeCd1),
            "latest_report_ids": text_join(latest.reportInfoIdent),
            "latest_report_types": text_join(latest.reportTypeCd1),
            "latest_report_filed_dates": text_join(latest.filedDt),
            "latest_report_period_ends": text_join(latest.periodEndDt),
            "review_status": "pending_human_review", "reviewer": "", "reviewed_utc": "",
            "adjudicated_filer_id": "", "adjudication": "", "adjudication_notes": "",
            "zero_policy": "missing_not_zero_without_explicit_applicable_report",
            "source_snapshot": "TEC_CF_CSV.zip retrieved 2026-08-17",
        })
    ledger = pd.DataFrame(rows).sort_values(["chamber", "district", "party", "candidate_name"])
    if len(ledger) != 26 or ledger.duplicated(["cycle", "chamber", "district", "candidate_key"]).any():
        raise RuntimeError(f"Expected 26 unique finance gaps, found {len(ledger)}")
    if (ledger.zero_policy != "missing_not_zero_without_explicit_applicable_report").any():
        raise RuntimeError("Missing-value policy violation")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(OUT, index=False)
    print(ledger.machine_disposition.value_counts().to_string())
    print(f"Wrote {len(ledger)} review rows to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
