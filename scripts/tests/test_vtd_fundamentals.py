from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
def test_tlc_vtd_ingest_and_retraining():
    audit=pd.read_csv(ROOT/'data/processed/staging/tlc_vtd/ingest_audit.csv')
    assert audit.cycle.tolist()==[2012,2014,2016,2018,2020]
    assert audit.loc[audit.cycle.lt(2020),'matched_return_vtd_share'].eq(1).all()
    features=pd.read_csv(ROOT/'data/processed/features/vtd_fundamentals_district_features.csv')
    assert len(features)==392 and features.vtd_prior_presidential_margin.between(-100,100).all()
    pred=pd.read_csv(ROOT/'data/processed/models/vtd_fundamentals_forward_predictions.csv')
    assert pred.train_through.lt(pred.test_cycle).all()
    board=pd.read_csv(ROOT/'data/processed/models/vtd_fundamentals_leaderboard.csv')
    assert board.iloc[0].stage=='basic_75'
