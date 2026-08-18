from pathlib import Path
import sqlite3

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def test_legacy_sos_published_totals_reconcile():
    audit = pd.read_csv(ROOT / "data/processed/elections/sos_county_total_reconciliation_1992_2018.csv")
    assert not audit.verification_status.eq("mismatch").any()
    assert audit.verification_status.eq("exact_to_all_counties").sum() == 1761


def test_2024_legislative_county_totals_reconcile_to_official():
    audit = pd.read_csv(ROOT / "data/processed/elections/sos_2024_county_official_reconciliation.csv")
    legislative = audit[audit.chamber.isin(["house", "senate"])]
    assert len(legislative) > 250
    assert legislative.matches.all()


def test_modern_legislative_canvass_reconciliation():
    audit = pd.read_csv(ROOT / "data/processed/elections/sos_2020_2024_county_official_reconciliation.csv")
    legislative = audit[audit.chamber.isin(["house", "senate"])]
    displayed = legislative[legislative.county_sum_votes.notna()]
    assert displayed.matches.all()
    official_only = legislative[legislative.county_sum_votes.isna()]
    assert set(official_only.cycle) == {2022}
    assert official_only.official_votes.eq(0).all()


def test_warehouse_uses_official_sos_sources():
    database = ROOT / "data/processed/elections/texas_elections.sqlite"
    with sqlite3.connect(database) as connection:
        sources = pd.read_sql("select cycle, source_id, count(*) n from source_vote_observation "
                              "where chamber is not null group by cycle, source_id", connection)
    for cycle in (2012, 2014, 2016, 2018):
        assert set(sources.loc[sources.cycle.eq(cycle), "source_id"]) == {"tx_sos_historical_county_1992_2018"}
    for cycle in (2020, 2022, 2024):
        assert set(sources.loc[sources.cycle.eq(cycle), "source_id"]) == {"tx_sos_official_canvass_2020_2024"}
