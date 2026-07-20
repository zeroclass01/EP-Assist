from __future__ import annotations

import argparse,gc,hashlib,subprocess,sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from common import DATA,RESULTS
from compare_models import evaluate

TASKS=["Peak_Present","ISUB_Required","Daratumumab_Interference_Class","Review_Priority","Serum_Urine_Discordance"]
GROUPS=["A_SPEP_curve_only","B_curve_demographics","C_curve_demographics_labs","D_curve_labs_longitudinal"]
LABS=["total_protein","albumin","globulin","A_G_ratio","IgG","IgA","IgM","free_kappa","free_lambda","FLC_ratio","creatinine","eGFR","BUN","calcium","hemoglobin","WBC","platelet","MCV","beta_2_microglobulin","LD","CRP","ESR","AST","ALT","ALP","GGT","total_bilirubin","urine_creatinine"]
HISTORY=["episode_index","days_since_previous","prior_peak_position","prior_m_protein","Days_Since_Last_Dose"]

def numeric_block(df,cols):
    x=df[cols].apply(pd.to_numeric,errors="coerce")
    return np.concatenate([x.fillna(0).to_numpy(np.float32),x.isna().to_numpy(np.float32)],1)

def matrix_for(group,df,curve):
    blocks=[curve]
    if group!="A_SPEP_curve_only":
        blocks.append(np.concatenate([numeric_block(df,["age"]),pd.get_dummies(df[["sex","department"]].fillna("NOT_AVAILABLE").astype(str),dtype=np.float32).to_numpy()],1))
    if group in ("C_curve_demographics_labs","D_curve_labs_longitudinal"):
        blocks.append(numeric_block(df,LABS))
    if group=="D_curve_labs_longitudinal":
        blocks.append(np.concatenate([numeric_block(df,HISTORY),pd.get_dummies(df[["Daratumumab_Exposure"]].fillna("N").astype(str),dtype=np.float32).to_numpy()],1))
    return blocks[0] if len(blocks)==1 else np.concatenate(blocks,1)

def run_group(group):
    df=pd.read_csv(DATA/"episodes.csv",low_memory=False); curves=np.load(DATA/"curves.npz"); curve=np.nan_to_num(curves["spep"][:,::2].astype(np.float32)); X=matrix_for(group,df,curve)
    tr=df.split.eq("train").to_numpy(); te=df.split.eq("test").to_numpy(); signature=hashlib.sha256("|".join(df.loc[te,"episode_id"]).encode()).hexdigest()[:16]
    rows=[]
    for target in TASKS:
        enc=LabelEncoder().fit(df[target].astype(str)); y=enc.transform(df[target].astype(str))
        model=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=20,learning_rate=.08,l2_regularization=.4,random_state=42).fit(X[tr],y[tr])
        pred=model.predict(X[te]); prob=model.predict_proba(X[te]); yname=enc.inverse_transform(y[te]); pname=enc.inverse_transform(pred)
        row={"feature_group":group,"task":target,"feature_count":X.shape[1],"test_split_signature":signature}; row.update(evaluate(yname,pname,prob,enc.classes_)); rows.append(row)
        pd.DataFrame(rows).to_csv(RESULTS/f"ablation_{group}.csv",index=False); print(group,target,row["average_precision"],row["balanced_accuracy"],flush=True)
        del model,pred,prob; gc.collect()

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--group",choices=GROUPS); args=parser.parse_args()
    if args.group: run_group(args.group); return
    parts=[]
    for group in GROUPS:
        subprocess.run([sys.executable,__file__,"--group",group],check=True)
        parts.append(pd.read_csv(RESULTS/f"ablation_{group}.csv"))
    pd.concat(parts,ignore_index=True).to_csv(RESULTS/"ablation_results.csv",index=False)

if __name__=="__main__": main()
