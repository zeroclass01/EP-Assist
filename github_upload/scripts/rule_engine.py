from __future__ import annotations

import numpy as np
import pandas as pd
from common import DATA, RESULTS, ensure_dirs, json_dump

RULE_COLUMNS=["Hypogammaglobulinemia_Flag","Spot_Urine_Protein_Increased","Urine_24h_Protein_Increased","Selective_Proteinuria_Flag"]

def apply_rules(df: pd.DataFrame) -> pd.DataFrame:
    out=df[["patient_id","episode_id","split"]].copy()
    gamma=pd.to_numeric(df["Gamma_Fraction_g_dL"],errors="coerce")
    spot=pd.to_numeric(df["Spot_Urine_Protein_mg_dL"],errors="coerce")
    urine24=pd.to_numeric(df["Urine_24h_Protein_mg_day"],errors="coerce")
    selective_sum=df[["Urine_Albumin_Percent","Urine_Alpha1_Percent","Urine_Beta_Percent"]].apply(pd.to_numeric,errors="coerce").sum(axis=1,min_count=3)
    out["Hypogammaglobulinemia_Flag"]=np.where(gamma.isna(),"NOT_TESTED",np.where(gamma<.5,"Y","N"))
    out["Spot_Urine_Protein_Increased"]=np.where(spot.isna(),"NOT_TESTED",np.where(spot>=30,"Y","N"))
    out["Urine_24h_Protein_Increased"]=np.where(urine24.isna(),"NOT_TESTED",np.where(urine24>=150,"Y","N"))
    out["Selective_Proteinuria_Flag"]=np.where(selective_sum.isna(),"NOT_TESTED",np.where(selective_sum>80,"Y","N"))
    out["Selective_Rule_Sum_Percent"]=selective_sum
    return out

def main():
    ensure_dirs(); df=pd.read_csv(DATA/"episodes.csv",low_memory=False); out=apply_rules(df)
    audit={"architecture":"deterministic_rule_engine","rows":len(out),"rules":{
      "Hypogammaglobulinemia_Flag":"Gamma_Fraction_g_dL < 0.5",
      "Spot_Urine_Protein_Increased":"Spot_Urine_Protein_mg_dL >= 30",
      "Urine_24h_Protein_Increased":"Urine_24h_Protein_mg_day >= 150; missing -> NOT_TESTED",
      "Selective_Proteinuria_Flag":"Urine_Albumin_Percent + Urine_Alpha1_Percent + Urine_Beta_Percent > 80",
    },"agreement_with_synthetic_reference":{}}
    for col in RULE_COLUMNS:
        ref=df[col].fillna("NOT_TESTED").astype(str); audit["agreement_with_synthetic_reference"][col]=float((out[col]==ref).mean())
    out.to_csv(RESULTS/"rule_engine_results.csv",index=False); json_dump(audit,RESULTS/"rule_engine_audit.json")
    print(pd.Series(audit["agreement_with_synthetic_reference"]))

if __name__=="__main__": main()
