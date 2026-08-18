"""Build plan-comparable presidential trends and independent raw-result audits."""
from __future__ import annotations
import sys, zipfile
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED, RAW, ensure_layout

def block_crosswalk(filename: str) -> pd.DataFrame:
    with zipfile.ZipFile(RAW / "plans" / filename) as z:
        n = next(x for x in z.namelist() if x.lower().endswith(".csv"))
        return pd.read_csv(z.open(n), dtype={"SCTBKEY": str}).rename(columns={"SCTBKEY":"GEOID20","DISTRICT":"district"})

def block_presidential(year: int) -> pd.DataFrame:
    path = RAW / "rdh" / f"tx_{year}_gen_2020_blocks.zip"
    frame = gpd.read_file(f"zip://{path.resolve()}", ignore_geometry=True)
    dem = next(c for c in frame if c.startswith(f"G{str(year)[-2:]}PRED"))
    rep = next(c for c in frame if c.startswith(f"G{str(year)[-2:]}PRER"))
    return pd.DataFrame({"GEOID20":frame.GEOID20.astype(str), "dem_votes":pd.to_numeric(frame[dem],errors="coerce").fillna(0), "rep_votes":pd.to_numeric(frame[rep],errors="coerce").fillna(0)})

def aggregate_blocks(votes: pd.DataFrame, chamber: str) -> pd.DataFrame:
    name = "planh2316_blk.zip" if chamber == "house" else "plans2168_blk.zip"
    out = block_crosswalk(name).merge(votes,on="GEOID20",validate="one_to_one").groupby("district",as_index=False)[["dem_votes","rep_votes"]].sum()
    out["presidential_dem_margin"]=(out.dem_votes-out.rep_votes)/(out.dem_votes+out.rep_votes)*100
    out["chamber"]=chamber
    return out

def mggg_presidential(year: int) -> pd.DataFrame:
    path=RAW/"rdh"/"TX_vtds_nested.zip"
    frame=gpd.read_file(f"zip://{path.resolve()}!TX_vtds/TX_vtds.shp",ignore_geometry=True)
    pieces=[]
    for chamber,column in [("house","HD"),("senate","SEND")]:
        x=frame.copy();x["district"]=pd.to_numeric(x[column],errors="coerce")
        x=x[x.district.notna()].groupby("district",as_index=False)[[f"PRES{str(year)[-2:]}D",f"PRES{str(year)[-2:]}R"]].sum()
        x["presidential_dem_margin"]=(x.iloc[:,1]-x.iloc[:,2])/(x.iloc[:,1]+x.iloc[:,2])*100
        x["chamber"]=chamber;pieces.append(x[["chamber","district","presidential_dem_margin"]])
    return pd.concat(pieces,ignore_index=True)

def main() -> None:
    ensure_layout()
    baseline=pd.read_csv(PROCESSED/"features"/"district_partisan_baselines.csv")
    keys=["cycle","chamber","district"]
    trend=baseline[keys+["presidential_dem_margin"]].copy()
    trend["presidential_margin_source"]=np.where(trend.presidential_dem_margin.notna(),"tlc_workbook","")
    trend["prior_comparable_presidential_margin"]=np.nan
    mggg12=mggg_presidential(2012)
    # MGGG tabulates 2012 on the decade plan, supplying the 2014 midterm baseline.
    idx=trend.cycle.eq(2014);matched=trend.loc[idx,["chamber","district"]].merge(mggg12,on=["chamber","district"],how="left")
    trend.loc[idx,"presidential_dem_margin"]=matched.presidential_dem_margin.to_numpy();trend.loc[idx,"presidential_margin_source"]="mggg_2012_decade_plan"
    for cycle in [2016,2018]:
        idx=trend.cycle.eq(cycle);matched=trend.loc[idx,["chamber","district"]].merge(mggg12,on=["chamber","district"],how="left")
        trend.loc[idx,"prior_comparable_presidential_margin"]=matched.presidential_dem_margin.to_numpy()
    # A midterm carries the preceding presidential result on the same plan.
    idx=trend.cycle.eq(2018);cur=baseline[baseline.cycle.eq(2016)][["chamber","district","presidential_dem_margin"]]
    matched=trend.loc[idx,["chamber","district"]].merge(cur,on=["chamber","district"]);trend.loc[idx,"presidential_dem_margin"]=matched.presidential_dem_margin.to_numpy();trend.loc[idx,"presidential_margin_source"]="tlc_2016_carryforward"
    idx=trend.cycle.eq(2020);prior=baseline[baseline.cycle.eq(2016)][["chamber","district","presidential_dem_margin"]].rename(columns={"presidential_dem_margin":"prior"})
    matched=trend.loc[idx,["chamber","district"]].merge(prior,on=["chamber","district"]);trend.loc[idx,"prior_comparable_presidential_margin"]=matched.prior.to_numpy()
    current_plan=[]
    for year in [2016,2020]:
        votes=block_presidential(year)
        for chamber in ["house","senate"]:
            x=aggregate_blocks(votes,chamber);x["year"]=year;current_plan.append(x)
    current_plan=pd.concat(current_plan,ignore_index=True)
    # Fill the 2022 midterm with 2020 results allocated to the newly enacted plan.
    idx=trend.cycle.eq(2022);cur=current_plan[current_plan.year.eq(2020)][["chamber","district","presidential_dem_margin"]]
    matched=trend.loc[idx,["chamber","district"]].merge(cur,on=["chamber","district"]);trend.loc[idx,"presidential_dem_margin"]=matched.presidential_dem_margin.to_numpy();trend.loc[idx,"presidential_margin_source"]="rdh_2020_blocks"
    for cycle, prior_year in [(2022,2016),(2024,2020)]:
        prior=current_plan[current_plan.year.eq(prior_year)][["chamber","district","presidential_dem_margin"]].rename(columns={"presidential_dem_margin":"prior"})
        idx=trend.cycle.eq(cycle)
        matched=trend.loc[idx,["chamber","district"]].merge(prior,on=["chamber","district"],how="left")
        trend.loc[idx,"prior_comparable_presidential_margin"]=matched.prior.to_numpy()
    trend["presidential_trend"]=trend.presidential_dem_margin-trend.prior_comparable_presidential_margin
    trend["presidential_trend_available"]=trend.presidential_trend.notna()
    trend.to_csv(PROCESSED/"features"/"historical_presidential_trends.csv",index=False)
    # Audit MGGG's 2016 decade-plan aggregation against TLC's canonical 2016 result.
    audit=mggg_presidential(2016).merge(baseline[baseline.cycle.eq(2016)][keys+["presidential_dem_margin"]],on=["chamber","district"],suffixes=("_mggg","_tlc"))
    audit["difference"]=audit.presidential_dem_margin_mggg-audit.presidential_dem_margin_tlc
    audit.to_csv(PROCESSED/"qa"/"historical_presidential_tlc_audit.csv",index=False)
    print(f"Wrote {len(trend)} trend rows; {trend.presidential_trend_available.sum()} have comparable trends; TLC audit max delta={audit.difference.abs().max():.6g}")

if __name__=="__main__": main()
