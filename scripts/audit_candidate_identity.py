"""Report exact-name identity ambiguity and incumbency evidence coverage."""
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import PROCESSED,ensure_layout

def main()->None:
    ensure_layout();c=pd.read_csv(PROCESSED/"elections"/"canonical_candidates.csv")
    real=c[c.party.isin(["D","R","L","G"]) & ~c.candidate_key.isin(["TOTAL","UNDERVOTES","OVERVOTES","WRITE IN"])].copy()
    ambiguity=(real.groupby(["cycle","chamber","candidate_key"],as_index=False).agg(district_count=("district","nunique"),parties=("party",lambda x:",".join(sorted(set(x)))),candidate_name=("candidate_name","first")))
    ambiguity=ambiguity[ambiguity.district_count.gt(1)]
    ambiguity.to_csv(PROCESSED/"qa"/"candidate_identity_ambiguities.csv",index=False)
    coverage=(real.groupby(["cycle","chamber"],as_index=False).agg(candidates=("candidate_id","size"),incumbents=("incumbent","sum"),repeat_names=("person_id",lambda x:int(x.duplicated().sum()))))
    coverage.to_csv(PROCESSED/"qa"/"candidate_identity_coverage.csv",index=False)
    print(f"Identity rows {len(real)}; ambiguous same-cycle names {len(ambiguity)}; inferred/source incumbents {int(real.incumbent.sum())}")
if __name__=="__main__":main()
