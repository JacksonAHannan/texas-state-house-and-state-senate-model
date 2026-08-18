"""Allocate leakage-safe ACS tract/block-group estimates to election-specific plans."""
from __future__ import annotations
import sys
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import PROCESSED,RAW,ensure_layout

PLAN_FILES={
  2012:{"house":"tx_sldl_2011_to_2012.zip","senate":"tx_sldu_2012_to_2021.zip"},
  2014:{"house":"tx_sldl_2013_to_2019.zip","senate":"tx_sldu_2012_to_2021.zip"},
  2016:{"house":"tx_sldl_2013_to_2019.zip","senate":"tx_sldu_2012_to_2021.zip"},
  2018:{"house":"tx_sldl_2013_to_2019.zip","senate":"tx_sldu_2012_to_2021.zip"},
  2020:{"house":"tx_sldl_2019_to_2021.zip","senate":"tx_sldu_2012_to_2021.zip"},
  2022:{"house":"tx_sldl_2021.zip","senate":"tx_sldu_2021.zip"}}

def demographic_geometry(level:str)->gpd.GeoDataFrame:
    name="tl_2011_48_tract.zip" if level=="tract" else "tl_2019_48_bg.zip"
    if level=="block_group_2020":name="tl_2021_48_bg.zip"
    g=gpd.read_file(f"zip://{(RAW/'census'/'tiger'/name).resolve()}")
    geoid=next(c for c in ["GEOID","GEOID10","GEOID20"] if c in g)
    return g[[geoid,"geometry"]].rename(columns={geoid:"GEOID"}).to_crs(5070)

def plan(cycle:int,chamber:str)->gpd.GeoDataFrame:
    g=gpd.read_file(f"zip://{(RAW/'plans'/PLAN_FILES[cycle][chamber]).resolve()}")
    district=next(c for c in ["District","DISTRICT"] if c in g)
    return g[[district,"geometry"]].rename(columns={district:"district"}).to_crs(5070)

def main()->None:
    ensure_layout()
    demos=pd.read_csv(PROCESSED/"features"/"historical_demographics"/"historical_block_group_demographics.csv",dtype={"GEOID":str})
    geometry_cache={}
    outputs=[];qa=[]
    for cycle in sorted(PLAN_FILES):
        d=demos[demos.cycle.eq(cycle)].copy()
        level="tract" if cycle==2012 else ("block_group_2020" if cycle==2022 else "block_group")
        if level not in geometry_cache:geometry_cache[level]=demographic_geometry(level)
        geo=geometry_cache[level].merge(d,on="GEOID",how="left",validate="one_to_one")
        geo["nonwhite_count"]=geo.nonwhite_share*geo.total_population
        geo["black_count"]=geo.black_share*geo.total_population
        geo["asian_count"]=geo.asian_share*geo.total_population
        geo["hispanic_count"]=geo.hispanic_share*geo.total_population
        geo["college_count"]=geo.college_share*geo.B15003_001E
        counts=["total_population","nonwhite_count","black_count","asian_count","hispanic_count","B15003_001E","college_count"]
        for chamber in ["house","senate"]:
            # Representative points provide a deterministic, fast allocation.
            # The raw source geography is retained for later block-weighted refinement.
            points=geo[["GEOID",*counts,"geometry"]].copy();points.geometry=points.geometry.representative_point()
            pieces=gpd.sjoin(points,plan(cycle,chamber),how="left",predicate="within")
            district=pieces.groupby("district",as_index=False)[counts].sum(min_count=1)
            district.insert(0,"chamber",chamber);district.insert(0,"cycle",cycle)
            district["nonwhite_share"]=district.nonwhite_count/district.total_population
            district["black_share"]=district.black_count/district.total_population
            district["asian_share"]=district.asian_count/district.total_population
            district["hispanic_share"]=district.hispanic_count/district.total_population
            district["college_share"]=district.college_count/district.B15003_001E
            district["demographic_allocation_method"]="source_geography_representative_point"
            outputs.append(district)
            qa.append({"cycle":cycle,"chamber":chamber,"districts":district.district.nunique(),"source_geographies":len(geo),"intersection_pieces":len(pieces),"population_coverage":district.total_population.sum()/d.total_population.sum()})
            print(cycle,chamber,len(district),len(pieces))
    result=pd.concat(outputs,ignore_index=True)
    result.to_csv(PROCESSED/"features"/"historical_district_demographics.csv",index=False)
    pd.DataFrame(qa).to_csv(PROCESSED/"qa"/"historical_demographic_aggregation.csv",index=False)
    print(f"Wrote {len(result)} district-cycle rows")

if __name__=="__main__":main()
