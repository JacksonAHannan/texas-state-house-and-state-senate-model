"""Normalize election-year TLC VTD returns and matching geometry, 2012-2020."""
from __future__ import annotations
import re, sys
from pathlib import Path
import geopandas as gpd
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import PROCESSED,ROOT,sha256

RAW=ROOT/'data/raw/tx_sos/Texas_Precincts_2012_2020_Downloader/Texas_Precincts_2012_2020'
OUT=PROCESSED/'staging/tlc_vtd'

def classify(office:str):
    s=str(office).strip()
    patterns=[(r'^President$',('president',None)),(r'^Governor$',('governor',None)),
              (r'^Lt\. Gov',('lieutenant_governor',None)),(r'^Attorney Gen',('attorney_general',None)),
              (r'^Comptroller',('comptroller',None)),(r'^Land Comm',('land_commissioner',None)),
              (r'^Agriculture Comm',('agriculture_commissioner',None)),(r'^Railroad Comm',('railroad_commissioner',None)),
              (r'^(?:State Rep|State Representative)\s+(\d+)',('state_house','district')),
              (r'^(?:State Sen|State Senator)\s+(\d+)',('state_senate','district'))]
    for pat,(kind,flag) in patterns:
        m=re.search(pat,s,re.I)
        if m:return kind,(int(m.group(1)) if flag else None)
    return None,None

def main():
    OUT.mkdir(parents=True,exist_ok=True); returns=[]; indexes=[]; audit=[]; manifest=[]
    for year in range(2012,2021,2):
        yd=RAW/str(year); result=next(yd.glob(f'*vtd_results/**/{year}_General_Election_Returns.csv'))
        x=pd.read_csv(result,dtype={'FIPS':str,'VTD':str,'cntyvtd':str,'CNTYVTD':str},low_memory=False)
        x.columns=[c.lower() for c in x.columns]; x=x.rename(columns={'name':'candidate'})
        key='cntyvtd'; x[key]=x[key].astype(str).str.replace(r'\.0$','',regex=True)
        x['county_fips']=pd.to_numeric(x.fips,errors='coerce').astype('Int64'); x['vtd']=x.vtd.astype(str).str.zfill(4)
        x['vtd_key']=x.county_fips.astype(str)+x.vtd
        parsed=x.office.map(classify); x['office_type']=[v[0] for v in parsed]; x['district']=[v[1] for v in parsed]
        x=x[x.office_type.notna() & x.party.isin(['D','R'])].copy(); x['votes']=pd.to_numeric(x.votes,errors='coerce')
        if x.votes.isna().any() or x.votes.lt(0).any():raise ValueError(f'Invalid votes in {year}')
        x.insert(0,'cycle',year); returns.append(x[['cycle','county','county_fips','vtd','vtd_key','office','office_type','district','candidate','party','incumbent','votes']])
        prior_year=max(y for y in range(2008,year) if y%4==0)
        prior_file=next(yd.glob(f'*vtd_results/**/{prior_year}_General_Election_Returns.csv'))
        prior=pd.read_csv(prior_file,dtype={'FIPS':str,'VTD':str,'cntyvtd':str},low_memory=False)
        prior.columns=[c.lower() for c in prior.columns];prior=prior.rename(columns={'name':'candidate'})
        prior=prior[prior.office.astype(str).str.fullmatch('President',case=False,na=False)&prior.party.isin(['D','R'])].copy()
        prior['county_fips']=pd.to_numeric(prior.fips,errors='coerce').astype('Int64');prior['vtd']=prior.vtd.astype(str).str.zfill(4);prior['vtd_key']=prior.county_fips.astype(str)+prior.vtd
        prior['votes']=pd.to_numeric(prior.votes,errors='raise');prior.insert(0,'cycle',year);prior['office_type']='prior_president';prior['district']=pd.NA
        returns.append(prior[['cycle','county','county_fips','vtd','vtd_key','office','office_type','district','candidate','party','incumbent','votes']])
        shp=next(yd.glob('*vtd_general/**/*.shp')); g=gpd.read_file(shp)
        g.columns=[c.lower() for c in g.columns]; vtdcol='vtd'; cntycol='cnty'
        g['county_fips']=pd.to_numeric(g[cntycol],errors='coerce').astype('Int64'); g['vtd']=g[vtdcol].astype(str).str.replace(r'\.0$','',regex=True).str.zfill(4); g['vtd_key']=g.county_fips.astype(str)+g.vtd
        ga=g.to_crs(5070); centers=ga.geometry.centroid.to_crs(4326)
        idx=pd.DataFrame({'cycle':year,'county_fips':g.county_fips,'vtd':g.vtd,'vtd_key':g.vtd_key,'longitude':centers.x,'latitude':centers.y,'area_sq_km':ga.geometry.area/1e6,'geometry_source':str(shp.relative_to(ROOT))})
        indexes.append(idx)
        audit.append({'cycle':year,'return_rows':len(x),'return_vtds':x.vtd_key.nunique(),'geometry_rows':len(idx),'geometry_vtds':idx.vtd_key.nunique(),'matched_return_vtd_share':x.vtd_key.isin(set(idx.vtd_key)).mean(),'offices':x.office_type.nunique()})
        for source in (result,shp):manifest.append({'cycle':year,'file':str(source.relative_to(ROOT)),'bytes':source.stat().st_size,'sha256':sha256(source)})
    ret=pd.concat(returns,ignore_index=True); idx=pd.concat(indexes,ignore_index=True)
    if idx.duplicated(['cycle','vtd_key']).any():raise ValueError('Duplicate geometry VTD keys')
    ret.to_csv(OUT/'vtd_major_party_returns.csv.gz',index=False,compression='gzip'); idx.to_csv(OUT/'vtd_index.csv',index=False)
    pd.DataFrame(audit).to_csv(OUT/'ingest_audit.csv',index=False);pd.DataFrame(manifest).to_csv(OUT/'source_manifest.csv',index=False)
    doc='# TLC historical VTD ingest\n\nElection-year general returns only; D/R rows for presidential, statewide, State House, and State Senate offices. Geometry is represented by audited VTD keys, centroids, and areas; raw shapefiles remain immutable.\n\n'+pd.DataFrame(audit).to_markdown(index=False)+'\n'
    p=ROOT/'project_docs/audits/TLC_VTD_INGEST.md';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(doc,encoding='utf-8')
    print(pd.DataFrame(audit).to_string(index=False));print('rows',len(ret))
if __name__=='__main__':main()
