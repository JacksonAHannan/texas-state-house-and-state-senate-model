from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from build_tec_filer_crosswalk import EIGHT_DAY_DUE, person_key


def test_tec_generational_suffixes_do_not_break_identity_key():
    assert person_key("Bryant Jr., John R. (Mr.)") == "JOHN BRYANT"
    assert person_key("Davis IV, John L. (Mr.)") == "JOHN DAVIS"


def test_unresolved_finance_is_not_coerced_to_zero():
    data = pd.read_csv(ROOT / "data/processed/features/historical_candidate_finance.csv")
    unresolved = data[data.reportInfoIdent.isna()]
    assert unresolved.cash_on_hand.isna().all()
    assert unresolved.finance_missing_reason.ne("").all()


def test_historical_reports_use_cycle_specific_due_dates():
    data = pd.read_csv(ROOT / "data/processed/features/historical_candidate_finance.csv")
    matched = data[data.reportInfoIdent.notna()].copy()
    expected = matched.cycle.map(EIGHT_DAY_DUE).astype(str)
    actual = matched.dueDt.astype("Int64").astype(str)
    assert actual.equals(expected)
    assert set(matched.reportTypeCd1) <= {"E08DAYBEF", "FINAL"}


def test_spac_relationships_are_never_attributed_to_candidate_cash():
    rel = pd.read_csv(ROOT / "data/processed/features/tec_candidate_committee_relationships.csv")
    assert rel.attribution_policy.eq(
        "relationship_only_not_attributed_to_candidate_finance"
    ).all()
