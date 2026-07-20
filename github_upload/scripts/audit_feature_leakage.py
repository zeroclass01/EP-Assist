from __future__ import annotations

import joblib
import pandas as pd
from common import (AI_BANNED_FEATURES,AI_CATEGORICAL_FEATURES,AI_NUMERIC_FEATURES,
                    AI_TARGETS,DATA,MODELS,RESULTS,RULE_TARGETS,json_dump)

DIRECT_RULE_INPUTS={
 "Gamma_Fraction_g_dL","Spot_Urine_Protein_mg_dL","Urine_24h_Protein_mg_day","24_hour_urine_protein",
 "Urine_Albumin_Percent","Urine_Alpha1_Percent","Urine_Beta_Percent","Alb_A1_Beta_Sum_Percent",
}

def main():
    selected=set(AI_NUMERIC_FEATURES)|set(AI_CATEGORICAL_FEATURES); banned=set(AI_BANNED_FEATURES)
    bundle=joblib.load(MODELS/"baseline.joblib") if (MODELS/"baseline.joblib").exists() else {}
    predictions=pd.read_csv(RESULTS/"baseline_predictions.csv",nrows=1) if (RESULTS/"baseline_predictions.csv").exists() else pd.DataFrame()
    checks={
      "ai_and_rule_targets_disjoint":not bool(set(AI_TARGETS)&set(RULE_TARGETS)),
      "selected_features_exclude_banned":not bool(selected&banned),
      "selected_features_exclude_direct_rule_inputs":not bool(selected&DIRECT_RULE_INPUTS),
      "trained_model_targets_match_policy":set(bundle.get("targets",[]))==set(AI_TARGETS),
      "trained_model_feature_names_exclude_banned":not bool(set(bundle.get("feature_names",[]))&banned),
      "ai_prediction_file_has_no_rule_predictions":not any(any(c.startswith(t+"__") for c in predictions.columns) for t in RULE_TARGETS),
    }
    report={"status":"PASS" if all(checks.values()) else "FAIL","checks":checks,"ai_targets":AI_TARGETS,"rule_targets":RULE_TARGETS,
            "allowed_tabular_features":AI_NUMERIC_FEATURES+AI_CATEGORICAL_FEATURES,"banned_features":AI_BANNED_FEATURES,
            "dataset_column_count":len(pd.read_csv(DATA/"episodes.csv",nrows=0).columns)}
    json_dump(report,RESULTS/"feature_leakage_audit.json"); print(report["status"],checks)
    if report["status"]!="PASS": raise SystemExit(1)

if __name__=="__main__": main()
