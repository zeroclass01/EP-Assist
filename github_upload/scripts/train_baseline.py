from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, average_precision_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from common import AI_BANNED_FEATURES, AI_TARGETS, MODELS, RESULTS, ensure_dirs, feature_matrix, json_dump, load_data

def metrics(y, pred, proba):
    out={"accuracy":accuracy_score(y,pred),"balanced_accuracy":balanced_accuracy_score(y,pred),"macro_f1":f1_score(y,pred,average="macro",zero_division=0)}
    try:
        if proba.shape[1]==2:
            out["auroc"]=roc_auc_score(y,proba[:,1]); out["average_precision"]=average_precision_score(y,proba[:,1])
        else: out["auroc_macro_ovr"]=roc_auc_score(y,proba,multi_class="ovr",average="macro")
    except ValueError: pass
    return out

def main():
    ensure_dirs(); df,c=load_data(); X,feature_names=feature_matrix(df,c,return_names=True)
    tr=df.split.eq("train").to_numpy(); va=df.split.eq("validation").to_numpy(); te=df.split.eq("test").to_numpy()
    scaler=StandardScaler().fit(X[tr]); Xtr=scaler.transform(X[tr]); Xte=scaler.transform(X[te])
    bundle={"scaler":scaler,"models":{},"encoders":{},"targets":AI_TARGETS,"feature_names":feature_names,"banned_features":AI_BANNED_FEATURES}; report={}; out=df.loc[te,["patient_id","episode_id"]].reset_index(drop=True)
    for target in AI_TARGETS:
        enc=LabelEncoder().fit(df[target].astype(str)); y=enc.transform(df[target].astype(str))
        model=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=20,learning_rate=.08,l2_regularization=.4,random_state=42).fit(Xtr,y[tr])
        pred=model.predict(Xte); proba=model.predict_proba(Xte)
        bundle["models"][target]=model; bundle["encoders"][target]=enc; report[target]=metrics(y[te],pred,proba)
        out[target+"__true"]=enc.inverse_transform(y[te]); out[target+"__pred"]=enc.inverse_transform(pred)
        for i,name in enumerate(enc.classes_): out[f"{target}__p__{name}"]=proba[:,i]
        print(target,report[target])
    p=lambda col: out[col] if col in out else pd.Series(np.zeros(len(out)))
    out["Daratumumab_Only"]=p("Daratumumab_Interference_Class__p__Daratumumab_Only")
    out["Endogenous_MProtein_Only"]=p("Daratumumab_Interference_Class__p__Endogenous_MProtein_Only")
    out["Both_Daratumumab_and_MProtein"]=p("Daratumumab_Interference_Class__p__Both_Daratumumab_and_MProtein")
    out["Indeterminate_Overlap"]=p("Daratumumab_Interference_Class__p__Indeterminate_Overlap")
    out["Daratumumab_Interference_Probability"]=(out["Daratumumab_Only"]+out["Both_Daratumumab_and_MProtein"]+out["Indeterminate_Overlap"]).clip(0,1)
    out["Endogenous_M_Protein_Probability"]=(out["Endogenous_MProtein_Only"]+out["Both_Daratumumab_and_MProtein"]+out["Indeterminate_Overlap"]).clip(0,1)
    out["Additional_Review_Recommended"]=np.where(out["Indeterminate_Overlap"]>=.30,"Y","N")
    out["Daratumumab_Specific_Confirmation_Recommended"]=np.where((out["Indeterminate_Overlap"]>=.30)|(out["Daratumumab_Interference_Probability"].between(.35,.65)),"Y","N")
    out["Overflow_Proteinuria_Probability"]=p("Urine_Proteinuria_Type__p__Overflow monoclonal light-chain proteinuria")
    report["_feature_policy"]={"feature_count":len(feature_names),"banned_feature_count":len(AI_BANNED_FEATURES),"rule_targets_excluded":["Hypogammaglobulinemia_Flag","Spot_Urine_Protein_Increased","Urine_24h_Protein_Increased","Selective_Proteinuria_Flag"]}
    joblib.dump(bundle,MODELS/"baseline.joblib",compress=3); out.to_csv(RESULTS/"baseline_predictions.csv",index=False); json_dump(report,RESULTS/"baseline_metrics.json")

if __name__=="__main__": main()
