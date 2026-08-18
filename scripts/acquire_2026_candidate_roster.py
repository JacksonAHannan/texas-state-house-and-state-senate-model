"""Acquire and normalize the official Texas SOS 2026 general-election roster."""
from __future__ import annotations
import json,re,sys,unicodedata
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
import requests
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import PROCESSED,RAW,ROOT,ensure_layout,sha256

URL="https://goelect.txelections.civixapps.com/api-ivis-cbp/api/cbp/findQualifiedCandidates"
PAYLOAD={"electionYear":2026,"electionId":53815,"party":None,"officeId":None,"officeType":"SR","status":None,"countyId":None}
def key(x:str)->str:
    x=unicodedata.normalize("NFKD",str(x));return re.sub(r"[^A-Z0-9]+"," ","".join(c for c in x if not unicodedata.combining(c)).upper()).strip()
def main()->None:
    ensure_layout();r=requests.post(URL,json=PAYLOAD,headers={"User-Agent":"texas-legislative-model/0.1"},timeout=120);r.raise_for_status();data=r.json()
    raw=RAW/"tx_sos"/"2026_general_candidate_roster.json";raw.parent.mkdir(parents=True,exist_ok=True);raw.write_text(json.dumps(data,separators=(",",":")),encoding="utf-8")
    rows=[]
    for x in data:
        office=str(x.get("txOfficeName", ""))
        m=re.fullmatch(r"STATE REPRESENTATIVE DISTRICT (\d+)",office)
        chamber="house" if m else None
        if not m:m=re.fullmatch(r"STATE SENATOR, DISTRICT (\d+)",office);chamber="senate" if m else None
        if not m:continue
        rows.append({"cycle":2026,"chamber":chamber,"district":int(m.group(1)),"candidate_name":x.get("txFullNameBallot"),"candidate_key":key(x.get("txFullNameBallot")),"party":x.get("cdParty"),"sos_candidate_id":x.get("idCandidate"),"filing_status":x.get("cdFilingStatus"),"declaration_status":x.get("cdDeclarationStatus"),"filed_date":x.get("dtFiled"),"source":"tx_sos_candidate_portal"})
    roster=pd.DataFrame(rows).sort_values(["chamber","district","party","candidate_name"])
    prior=pd.read_csv(PROCESSED/"elections"/"canonical_candidates.csv")
    prior=prior[(prior.cycle.eq(2024))&prior.incumbent.notna()][["chamber","candidate_key","incumbent"]].drop_duplicates(["chamber","candidate_key"])
    roster=roster.merge(prior,on=["chamber","candidate_key"],how="left");roster["incumbent"]=roster.incumbent.fillna(False);roster["incumbency_method"]="exact_2024_candidate_name_match"
    roster.to_csv(PROCESSED/"features"/"2026_candidate_roster.csv",index=False)
    races=roster[roster.party.isin(["D","R"])].pivot_table(index=["cycle","chamber","district"],columns="party",values="candidate_name",aggfunc="first").reset_index()
    for p in ["D","R"]:
        if p not in races:races[p]=pd.NA
    races["contest_status"]=races.apply(lambda x:"contested_dr" if pd.notna(x.D) and pd.notna(x.R) else ("dem_only" if pd.notna(x.D) else "rep_only"),axis=1)
    races.to_csv(PROCESSED/"features"/"2026_race_universe.csv",index=False)
    manifest={"retrieved_utc":datetime.now(timezone.utc).isoformat(),"url":URL,"election_id":53815,"rows":len(data),"legislative_candidates":len(roster),"sha256":sha256(raw)}
    (RAW/"tx_sos"/"2026_candidate_roster_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(f"Wrote {len(roster)} candidates across {len(races)} scheduled races: {races.contest_status.value_counts().to_dict()}")
if __name__=="__main__":main()
