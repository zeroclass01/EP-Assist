from __future__ import annotations

import numpy as np
import pandas as pd
from common import DATA, RESULTS, ensure_dirs, json_dump

def check(name, condition, report):
    ok=bool(condition); report[name]=ok
    if not ok: raise AssertionError(name)

def main():
    ensure_dirs(); df=pd.read_csv(DATA/"episodes.csv",low_memory=False); c=np.load(DATA/"curves.npz")
    report={"patients":int(df.patient_id.nunique()),"episodes":int(len(df))}
    check("at_least_5000_patients",df.patient_id.nunique()>=5000,report)
    check("at_least_15000_episodes",len(df)>=15000,report)
    check("spep_exactly_300",c["spep"].shape==(len(df),300),report)
    check("upep_exactly_300",c["upep"].shape==(len(df),300),report)
    check("isub_6x300",c["isub"].shape==(len(df),6,300),report)
    patient_split=df.groupby("patient_id").split.nunique()
    check("no_patient_split_leakage",patient_split.max()==1,report)
    check("date_range",pd.to_datetime(df.collection_datetime).between("2024-01-01","2026-06-30").all(),report)
    check("gamma_threshold_exact",((df.Gamma_Fraction_g_dL<.5)==df.Hypogammaglobulinemia_Flag.eq("Y")).all(),report)
    check("spot_threshold_exact",((df.Spot_Urine_Protein_mg_dL>=30)==df.Spot_Urine_Protein_Increased.eq("Y")).all(),report)
    tested=df.Urine_24h_Protein_mg_day.notna()
    check("urine24_threshold_exact",((df.loc[tested,"Urine_24h_Protein_mg_day"]>=150)==df.loc[tested,"Urine_24h_Protein_Increased"].eq("Y")).all(),report)
    check("urine_fractions_sum_100",np.allclose(df[["Urine_Albumin_Percent","Urine_Alpha1_Percent","Urine_Alpha2_Percent","Urine_Beta_Percent","Urine_Gamma_Percent"]].sum(axis=1),100,atol=.02),report)
    check("selective_threshold_exact",((df.Alb_A1_Beta_Sum_Percent>80)==df.Selective_Proteinuria_Flag.eq("Y")).all(),report)
    check("missing_curves_match_flags",np.array_equal(np.isnan(c["upep"][:,0]),df.UPEP_Performed.eq("N").to_numpy()),report)
    check("all_ep_states_present",df.EP_State.nunique()==13,report)
    check("daratumumab_cases_present",df.Daratumumab_Exposure.eq("Y").sum()>50,report)
    report["split_patients"]={k:int(v) for k,v in df.groupby("split").patient_id.nunique().items()}
    report["daratumumab_class_counts"]={k:int(v) for k,v in df.Daratumumab_Interference_Class.value_counts().items()}
    json_dump(report,RESULTS/"data_validation.json"); print("All validation checks passed")

if __name__=="__main__": main()

