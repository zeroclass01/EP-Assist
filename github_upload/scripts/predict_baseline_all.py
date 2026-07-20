from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from common import DATA,MODELS,RESULTS,feature_matrix,load_data

def main():
    df,curves=load_data(); bundle=joblib.load(MODELS/"baseline.joblib")
    X=feature_matrix(df,curves); X=bundle["scaler"].transform(X)
    out=df[["patient_id","episode_id","split"]].copy()
    for target in bundle["targets"]:
        model=bundle["models"][target]; enc=bundle["encoders"][target]; prob=model.predict_proba(X); pred=model.predict(X)
        out[target+"__pred"]=enc.inverse_transform(pred)
        for i,name in enumerate(enc.classes_): out[f"{target}__p__{name}"]=prob[:,i]
    p=lambda col: out[col] if col in out else pd.Series(np.zeros(len(out)))
    out["Daratumumab_Only"]=p("Daratumumab_Interference_Class__p__Daratumumab_Only")
    out["Endogenous_MProtein_Only"]=p("Daratumumab_Interference_Class__p__Endogenous_MProtein_Only")
    out["Both_Daratumumab_and_MProtein"]=p("Daratumumab_Interference_Class__p__Both_Daratumumab_and_MProtein")
    out["Indeterminate_Overlap"]=p("Daratumumab_Interference_Class__p__Indeterminate_Overlap")
    out["Daratumumab_Interference_Probability"]=(out["Daratumumab_Only"]+out["Both_Daratumumab_and_MProtein"]+out["Indeterminate_Overlap"]).clip(0,1)
    out["Endogenous_M_Protein_Probability"]=(out["Endogenous_MProtein_Only"]+out["Both_Daratumumab_and_MProtein"]+out["Indeterminate_Overlap"]).clip(0,1)
    out.to_csv(RESULTS/"baseline_predictions_all.csv",index=False)
    print(f"Saved {len(out):,} episode predictions")

if __name__=="__main__": main()
