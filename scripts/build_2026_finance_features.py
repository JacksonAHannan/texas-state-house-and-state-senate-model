"""Parse TEC July semiannual totals and conservatively match 2026 candidates."""
from __future__ import annotations
import re,sys,unicodedata
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
import requests
from pypdf import PdfReader
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import PROCESSED,RAW,ensure_layout,sha256
URL="https://www.ethics.state.tx.us/data/search/cf/2026/CandE072026.pdf"

def norm(value:str)->str:
    s=unicodedata.normalize("NFKD",str(value));s="".join(c for c in s if not unicodedata.combining(c));return re.sub(r"[^A-Z0-9]+"," ",s.upper()).strip()
def match_key(value:str)->str:
    s=re.sub(r"['\"(].*?['\")]|\b(JR|SR|II|III|IV)\b"," ",norm(value));parts=s.split();return " ".join(parts[:1]+parts[-1:]) if len(parts)>1 else s
def main()->None:
    ensure_layout();path=RAW/"tx_ethics"/"CandE072026.pdf";path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        r=requests.get(URL,timeout=180);r.raise_for_status();path.write_bytes(r.content)
    text="\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    pattern=re.compile(r"(\d{9})\s*\n(\d{8})\s*\nReport Due:[^\n]+\n([^\n]+)\n(.*?)Period Covered:\s*([^\n]+)",re.S)
    rows=[]
    for report_id,filer_id,name,body,period in pattern.findall(text):
        amounts=re.findall(r"(?m)^([\d,]+\.\d{2})\s*$",body)
        if len(amounts)<6:continue
        a=[float(x.replace(",","")) for x in amounts[-6:]]
        rows.append({"report_id":report_id,"filer_id":filer_id,"filer_name":name.strip(),"small_contributions":a[0],"total_contributions":a[1],"small_expenditures":a[2],"total_expenditures":a[3],"cash_on_hand":a[4],"outstanding_loans":a[5],"period_covered":period.strip()})
    filings=pd.DataFrame(rows);filings["match_key"]=filings.filer_name.map(lambda x:match_key(" ".join(reversed(x.split(",",1))) if "," in x else x))
    roster=pd.read_csv(PROCESSED/"features"/"2026_candidate_roster.csv");roster["match_key"]=roster.candidate_name.map(match_key)
    dup=set(filings.loc[filings.match_key.duplicated(False),"match_key"]);unique=filings[~filings.match_key.isin(dup)]
    matched=roster.merge(unique,on="match_key",how="left",validate="many_to_one")
    matched["finance_match_method"]=matched.filer_id.notna().map({True:"conservative_first_last_exact",False:"unmatched"})
    matched.to_csv(PROCESSED/"features"/"2026_candidate_finance.csv",index=False)
    pd.DataFrame([{"retrieved_utc":datetime.now(timezone.utc).isoformat(),"url":URL,"sha256":sha256(path),"parsed_filings":len(filings),"matched_candidates":int(matched.filer_id.notna().sum()),"candidate_rows":len(matched)}]).to_csv(RAW/"tx_ethics"/"2026_finance_manifest.csv",index=False)
    print(f"Parsed {len(filings):,} filings; conservatively matched {matched.filer_id.notna().sum()}/{len(matched)} legislative candidates")
if __name__=="__main__":main()
