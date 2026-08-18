"""Retrain Fundamentals+ after replacing historical baselines with TLC VTD evidence."""
from __future__ import annotations
import json,sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
import build_fundamentals_tournament as base
from common import PROCESSED,ROOT

RUN_ID='TX-VTD-FUND-20260817'

def vtd_district_features():
 r=pd.read_csv(PROCESSED/'staging/tlc_vtd/vtd_major_party_returns.csv.gz',dtype={'vtd_key':str})
 idx=pd.read_csv(PROCESSED/'staging/tlc_vtd/vtd_index.csv',dtype={'vtd_key':str})
 pres=r[r.office_type.eq('prior_president')].pivot_table(index=['cycle','vtd_key'],columns='party',values='votes',aggfunc='sum').reset_index()
 leg=r[r.office_type.isin(['state_house','state_senate'])].pivot_table(index=['cycle','office_type','district','vtd_key'],columns='party',values='votes',aggfunc='sum').reset_index()
 leg=leg.dropna(subset=['D','R']);leg['chamber']=leg.office_type.map({'state_house':'house','state_senate':'senate'});leg['district']=leg.district.astype(int)
 leg=leg.merge(pres,on=['cycle','vtd_key'],suffixes=('_leg','_pres'),how='left').merge(idx[['cycle','vtd_key','longitude','latitude','area_sq_km']],on=['cycle','vtd_key'],how='left')
 leg['pres_two']=leg.D_pres+leg.R_pres;leg['wlon']=leg.longitude*leg.pres_two;leg['wlat']=leg.latitude*leg.pres_two;leg['warea']=leg.area_sq_km*leg.pres_two
 out=leg.groupby(['cycle','chamber','district'],as_index=False).agg(vtd_dem_pres=('D_pres','sum'),vtd_rep_pres=('R_pres','sum'),vtd_weight=('pres_two','sum'),vtd_wlon=('wlon','sum'),vtd_wlat=('wlat','sum'),vtd_warea=('warea','sum'),vtd_count=('vtd_key','nunique'))
 out['vtd_prior_presidential_margin']=100*(out.vtd_dem_pres-out.vtd_rep_pres)/(out.vtd_dem_pres+out.vtd_rep_pres)
 out['vtd_longitude']=out.vtd_wlon/out.vtd_weight;out['vtd_latitude']=out.vtd_wlat/out.vtd_weight;out['vtd_mean_area']=out.vtd_warea/out.vtd_weight
 return out

def main():
 v=vtd_district_features();v.to_csv(PROCESSED/'features/vtd_fundamentals_district_features.csv',index=False)
 f=base.feature_snapshot().merge(v,on=['cycle','chamber','district'],how='left')
 f['vtd_baseline_available']=f.vtd_prior_presidential_margin.notna()
 f['prior_comparable_presidential_margin_original']=f.prior_comparable_presidential_margin
 f['prior_comparable_presidential_margin']=f.vtd_prior_presidential_margin.fillna(f.prior_comparable_presidential_margin)
 f['vtd_longitude']=f.vtd_longitude.fillna(f.longitude);f['vtd_latitude']=f.vtd_latitude.fillna(f.latitude);f['vtd_mean_area']=f.vtd_mean_area.fillna(f.vtd_mean_area.median())
 f['basic_margin_100']=f.prior_comparable_presidential_margin+f.transfer_default*f.national_environment_movement
 f['basic_margin_75']=f.prior_comparable_presidential_margin+.75*f.transfer_default*f.national_environment_movement
 f['basic_margin_125']=f.prior_comparable_presidential_margin+1.25*f.transfer_default*f.national_environment_movement
 f['basic_residual']=f.legislative_dem_margin-f.basic_margin_100
 extras=['vtd_longitude','vtd_latitude','vtd_mean_area'];base.STRUCTURAL.extend(extras);base.FULL.extend(extras)
 f.to_csv(PROCESSED/'features/vtd_fundamentals_training_features.csv',index=False)
 p=base.tournament(f);p['run_id']=RUN_ID;p.to_csv(PROCESSED/'models/vtd_fundamentals_forward_predictions.csv',index=False)
 folds=p.groupby(['stage','test_cycle'],as_index=False).agg(n=('row_id','size'),mae=('absolute_error','mean'),max_adjustment=('adjustment',lambda x:x.abs().max()))
 board=folds.groupby('stage',as_index=False).agg(mean_forward_mae=('mae','mean'),cycles=('test_cycle','nunique'))
 latest=folds.sort_values('test_cycle').groupby('stage').tail(1)[['stage','test_cycle','mae']].rename(columns={'test_cycle':'latest_cycle','mae':'latest_mae'});board=board.merge(latest,on='stage')
 b=board[board.stage.eq('basic_100')].iloc[0];board['mean_improvement_vs_basic']=b.mean_forward_mae-board.mean_forward_mae;board['latest_improvement_vs_basic']=b.latest_mae-board.latest_mae
 board=board.sort_values('mean_forward_mae');board.to_csv(PROCESSED/'models/vtd_fundamentals_leaderboard.csv',index=False);folds.to_csv(PROCESSED/'models/vtd_fundamentals_fold_metrics.csv',index=False)
 forecast,summary=base.forecast_2026(f);forecast['run_id']=RUN_ID;forecast.to_csv(PROCESSED/'models/vtd_fundamentals_2026_districts.csv',index=False);summary.to_csv(PROCESSED/'models/vtd_fundamentals_2026_summary.csv',index=False)
 card={'run_id':RUN_ID,'status':'validation_candidate','vtd_district_rows':len(v),'vtd_baseline_rows_used':int(f.vtd_baseline_available.sum()),'best_stage':board.iloc[0].stage,'best_mean_mae':float(board.iloc[0].mean_forward_mae),'basic_mean_mae':float(b.mean_forward_mae),'independent_validation_required':True}
 (PROCESSED/'models/vtd_fundamentals_model_card.json').write_text(json.dumps(card,indent=2),encoding='utf-8')
 doc=f"# VTD-informed Fundamentals+ retraining\n\nRun `{RUN_ID}` replaces available 2012-2020 prior-presidential district margins with direct TLC VTD aggregation and adds vote-weighted VTD geography. Best stage: **{board.iloc[0].stage}**, mean forward MAE **{board.iloc[0].mean_forward_mae:.3f}** versus Basic **{b.mean_forward_mae:.3f}**. Results remain a validation candidate pending reconciliation and independent review.\n"
 (ROOT/'project_docs/model/VTD_FUNDAMENTALS.md').write_text(doc,encoding='utf-8');print(board.to_string(index=False));print(summary.to_string(index=False));print(card)
if __name__=='__main__':main()
