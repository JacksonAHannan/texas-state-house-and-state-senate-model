"""Build auditable polling and Catalist staging ledgers for the 2026 forecast."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW, PROCESSED, ROOT, sha256

RAW_POLLS = RAW / "Polls"
OUT = PROCESSED / "staging" / "polls"

GRADE_SCORE = {
    "A+": 1.00, "A": .95, "A-": .90, "A/B": .85, "B+": .80,
    "B": .70, "B-": .60, "B/C": .50, "C+": .40, "C": .30,
    "C-": .20, "D": .10,
}


def clean_grade(value: object) -> str:
    return str(value).split("@@", 1)[0].strip()


def clean_bias(value: object) -> float:
    text = str(value)
    if "@@" in text:
        try:
            return float(text.rsplit("@@", 1)[1])
        except ValueError:
            pass
    match = re.search(r"([DR])\+([0-9.]+)", text)
    if not match:
        return 0.0
    return float(match.group(2)) * (1 if match.group(1) == "D" else -1)


def observation(
    oid: str, geography: str, contest: str, subgroup: str,
    display: str, rating_name: str, sponsor: str, start: str, end: str,
    population: str, sample: int, dem: float, rep: float, url: str,
    tier: str, source_file: str = "", subgroup_sample: float | None = None,
    moe: float | None = None, notes: str = "",
) -> dict:
    return {
        "observation_id": oid, "geography": geography, "contest": contest,
        "subgroup": subgroup, "pollster_display": display,
        "rating_name": rating_name, "sponsor": sponsor,
        "field_start": start, "field_end": end, "population": population,
        "sample_size": sample, "subgroup_sample_size": subgroup_sample,
        "dem_pct": dem, "rep_pct": rep,
        "raw_dem_margin": dem - rep,
        "two_party_dem_margin": 100 * (dem - rep) / (dem + rep),
        "published_moe": moe, "source_tier": tier, "primary_source": True,
        "source_url": url, "local_source_file": source_file, "notes": notes,
    }


def build_observations() -> pd.DataFrame:
    rows = [
        observation("NAT-GCB-YG-20260810", "US", "generic_congressional", "all",
          "Economist/YouGov", "YouGov", "The Economist", "2026-08-07", "2026-08-10",
          "adult_citizens", 1589, 40, 32,
          "https://d3nkl3psvxxpe9.cloudfront.net/documents/econtoplines_UPccajD.pdf",
          "sensitivity", "Economist_YouGov_August_2026_topline.pdf", moe=3.2,
          notes="Question 23; Silver grade B; retained outside high-quality central tier."),
        observation("NAT-GCB-EMR-20260720", "US", "generic_congressional", "all",
          "Emerson College Polling", "Emerson College", "Emerson College", "2026-07-19", "2026-07-20",
          "likely_voters", 1100, 53, 42,
          "https://emersoncollegepolling.com/july-2026-national-poll-democrats-with-11-point-generic-ballot-advantage/",
          "central", "Emerson_July_2026_release.html", moe=2.9, notes="Silver grade A."),
        observation("NAT-GCB-ECH-20260713", "US", "generic_congressional", "all",
          "Echelon Insights", "Echelon Insights", "Echelon Insights", "2026-07-09", "2026-07-13",
          "likely_electorate", 1004, 50, 44,
          "https://echeloninsights.com/hubfs/_Media%20for%20Insights%20Blog/July%202026%20Voter%20Omnibus%20Topline%20-%20External.pdf",
          "central", "Echelon_July_2026_topline.pdf", moe=3.6,
          notes="Questions 13-14 including leaners; Silver grade A-."),
        observation("NAT-GCB-HCH-20260712", "US", "generic_congressional", "all",
          "Harvard CAPS/Harris", "Harris Insights & Analytics", "Harvard CAPS/Harris", "2026-07-11", "2026-07-12",
          "registered_voters", 1776, 50, 50,
          "https://harvardharrispoll.com/wp-content/uploads/2026/07/HHP_Jul2026_KeyResults.pdf",
          "sensitivity", "Harvard_CAPS_Harris_July_2026.pdf",
          notes="Question CON2026B; Harris rating used; Silver grade B-."),
        observation("TX-LEG-UT-20260612", "TX", "generic_state_legislature", "all",
          "UT/Texas Politics Project", "YouGov", "University of Texas", "2026-06-05", "2026-06-12",
          "registered_voters", 1200, 44, 50,
          "https://texaspolitics.utexas.edu/files/202606_POLL_CROSSTABS-032a55a5.pdf",
          "central", "UT_Texas_Politics_Project_June_2026_crosstabs.pdf", moe=2.83,
          notes="Q28B; YouGov fielded and weighted the poll; direct legislative indicator."),
        observation("TX-LEG-HSP-UT-20260612", "TX", "generic_state_legislature", "hispanic",
          "UT/Texas Politics Project", "YouGov", "University of Texas", "2026-06-05", "2026-06-12",
          "registered_voters", 1200, 50, 40,
          "https://texaspolitics.utexas.edu/files/202606_POLL_CROSSTABS-032a55a5.pdf",
          "demographic", "UT_Texas_Politics_Project_June_2026_crosstabs.pdf",
          notes="Q28B Hispanic row; subgroup n not published; uncertainty flagged."),
        observation("TX-SEN-UT-20260612", "TX", "us_senate", "all",
          "UT/Texas Politics Project", "YouGov", "University of Texas", "2026-06-05", "2026-06-12",
          "registered_voters", 1200, 42, 43,
          "https://texaspolitics.utexas.edu/files/202606_POLL_CROSSTABS-032a55a5.pdf",
          "candidate_context", "UT_Texas_Politics_Project_June_2026_crosstabs.pdf", moe=2.83,
          notes="Q23; candidate-specific context, not a direct legislative margin."),
        observation("TX-SEN-HSP-UT-20260612", "TX", "us_senate", "hispanic",
          "UT/Texas Politics Project", "YouGov", "University of Texas", "2026-06-05", "2026-06-12",
          "registered_voters", 1200, 49, 35,
          "https://texaspolitics.utexas.edu/files/202606_POLL_CROSSTABS-032a55a5.pdf",
          "demographic", "UT_Texas_Politics_Project_June_2026_crosstabs.pdf",
          notes="Q23 Hispanic row; subgroup n not published; uncertainty flagged."),
        observation("TX-GOV-UT-20260612", "TX", "governor", "all",
          "UT/Texas Politics Project", "YouGov", "University of Texas", "2026-06-05", "2026-06-12",
          "registered_voters", 1200, 40, 47,
          "https://texaspolitics.utexas.edu/files/202606_POLL_CROSSTABS-032a55a5.pdf",
          "candidate_context", "UT_Texas_Politics_Project_June_2026_crosstabs.pdf", moe=2.83,
          notes="Q24; candidate-specific context, not a direct legislative margin."),
        observation("TX-GOV-HSP-UT-20260612", "TX", "governor", "hispanic",
          "UT/Texas Politics Project", "YouGov", "University of Texas", "2026-06-05", "2026-06-12",
          "registered_voters", 1200, 47, 38,
          "https://texaspolitics.utexas.edu/files/202606_POLL_CROSSTABS-032a55a5.pdf",
          "demographic", "UT_Texas_Politics_Project_June_2026_crosstabs.pdf",
          notes="Q24 Hispanic row; subgroup n not published; uncertainty flagged."),
        observation("TX-SEN-FOX-20260727", "TX", "us_senate", "all",
          "Fox News/Beacon-Shaw", "Beacon Research/Shaw & Co. Research", "Fox News", "2026-07-23", "2026-07-27",
          "registered_voters", 1006, 51, 48,
          "https://www.foxnews.com/politics/fox-news-poll-gop-divisions-shape-texas-senate-race.amp",
          "candidate_context", "Fox_News_Texas_July_2026_release.html", subgroup_sample=None, moe=3.0,
          notes="High-quality Silver A- poll; candidate-specific context."),
        observation("TX-GOV-FOX-20260727", "TX", "governor", "all",
          "Fox News/Beacon-Shaw", "Beacon Research/Shaw & Co. Research", "Fox News", "2026-07-23", "2026-07-27",
          "registered_voters", 1006, 49, 50,
          "https://www.foxnews.com/politics/fox-news-poll-gop-divisions-shape-texas-senate-race.amp",
          "candidate_context", "Fox_News_Texas_July_2026_release.html", subgroup_sample=None, moe=3.0,
          notes="High-quality Silver A- poll; candidate-specific context."),
        observation("TX-GOV-HSP-FOX-20260727", "TX", "governor", "hispanic",
          "Fox News/Beacon-Shaw", "Beacon Research/Shaw & Co. Research", "Fox News", "2026-07-23", "2026-07-27",
          "registered_voters", 1006, 58, 42,
          "https://www.foxnews.com/politics/fox-news-poll-gop-divisions-shape-texas-senate-race.amp",
          "demographic", "Fox_News_Texas_July_2026_release.html", subgroup_sample=556, moe=4.0,
          notes="Article reports Hinojosa +16, not component shares; 58/42 is algebraic two-party representation and must not be treated as published raw shares."),
    ]
    frame = pd.DataFrame(rows)
    # The Fox Hispanic article gives only a margin. Preserve that distinction.
    fox_hsp = frame.observation_id.eq("TX-GOV-HSP-FOX-20260727")
    frame.loc[fox_hsp, ["dem_pct", "rep_pct", "raw_dem_margin"]] = pd.NA
    frame.loc[fox_hsp, "two_party_dem_margin"] = 16.0
    return frame


def build_catalist() -> pd.DataFrame:
    values = {
        "white_noncollege": (40, 36, 38, 36), "white_college": (47, 49, 54, 51),
        "black_noncollege": (97, 94, 89, 86), "black_college": (96, 92, 88, 85),
        "latino_noncollege": (69, 71, 63, 53), "latino_college": (64, 68, 64, 57),
        "aapi_noncollege": (72, 68, 63, 57), "aapi_college": (75, 72, 67, 65),
    }
    rows = []
    for group, support in values.items():
        for year, dem_support in zip((2012, 2016, 2020, 2024), support):
            rows.append({"geography": "US", "year": year, "group": group,
                         "metric": "two_party_dem_support", "value": dem_support,
                         "source_file": "Catalist_What_Happened_2024_Public_National_Crosstabs.xlsx",
                         "source_url": "https://catalist.us/whathappened2024/",
                         "notes": "Catalist national voter-file modeled estimate; not a poll crosstab."})
    rows.append({"geography": "TX", "year": 2024, "group": "college_voters",
                 "metric": "dem_support_change_from_2020", "value": -5,
                 "source_file": "Catalist_What_Happened_2024.pdf",
                 "source_url": "https://catalist.us/whathappened2024/",
                 "notes": "Only explicit Texas demographic movement in public report; levels not published."})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RAW_POLLS / "data-GiFps.csv")
    ratings = raw.copy()
    ratings["grade_clean"] = ratings["Grade"].map(clean_grade)
    ratings["quality_score"] = ratings["grade_clean"].map(GRADE_SCORE)
    ratings["bias_dem_points"] = ratings["Mean-reverted bias"].map(clean_bias)
    ratings = ratings.rename(columns={"Pollster": "rating_name", "Predictive Plus-Minus": "predictive_plus_minus", "Number of polls": "number_of_polls"})
    ratings[["rating_name", "grade_clean", "quality_score", "predictive_plus_minus", "bias_dem_points", "number_of_polls"]].to_csv(OUT / "pollster_ratings.csv", index=False)

    observations = build_observations()
    known = set(ratings.rating_name)
    missing = sorted(set(observations.rating_name) - known)
    if missing:
        raise ValueError(f"Unmatched Silver rating aliases: {missing}")
    observations.to_csv(OUT / "poll_observations.csv", index=False)
    build_catalist().to_csv(OUT / "catalist_demographic_benchmarks.csv", index=False)

    manifest = []
    for path in sorted(RAW_POLLS.iterdir()):
        if path.is_file():
            manifest.append({"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)})
    pd.DataFrame(manifest).to_csv(OUT / "raw_source_manifest.csv", index=False)

    audit = f"""# 2026 polling source audit

Evidence cutoff: 2026-08-17. Generated by `scripts/build_poll_source_registry.py`.

- Silver ratings: {len(ratings):,} pollsters parsed; all grades and signed mean-reverted biases retained.
- Poll observations: {len(observations):,}; all pollster aliases match the ratings file.
- Raw files hashed: {len(manifest):,}.
- Catalist benchmarks: national voter-file modeled results are stored separately from polling; the public report supplies only a Texas college-voter change, not Texas racial-group levels.
- High-quality rule: grades A-, A, and A+ qualify for the central national aggregate. Direct Texas legislative polling is retained as its own layer even though YouGov is B-rated; candidate-race polls remain contextual and cannot be relabeled as legislative margins.
- Hispanic caution: UT does not publish subgroup n; Fox publishes a Hispanic n of 556 and a governor margin only. Missing subgroup sample sizes remain missing, never zero.
"""
    audit_path = ROOT / "project_docs" / "audits" / "2026_poll_source_audit.md"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(audit, encoding="utf-8")
    print(f"ratings={len(ratings)} observations={len(observations)} catalist={len(build_catalist())} raw_files={len(manifest)}")


if __name__ == "__main__":
    main()
