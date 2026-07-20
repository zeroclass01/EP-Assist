from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

AI_TARGETS = [
    "Peak_Present", "EP_State", "ISUB_Required", "Review_Priority",
    "Daratumumab_Interference_Class", "Urine_Proteinuria_Type", "Serum_Urine_Discordance",
]
TARGETS = AI_TARGETS  # backward-compatible import for the CNN script

RULE_TARGETS = [
    "Hypogammaglobulinemia_Flag", "Spot_Urine_Protein_Increased",
    "Urine_24h_Protein_Increased", "Selective_Proteinuria_Flag",
]

AI_NUMERIC_FEATURES = [
    "age", "total_protein", "albumin", "globulin", "A_G_ratio", "IgG", "IgA",
    "IgM", "free_kappa", "free_lambda", "FLC_ratio", "creatinine", "eGFR", "BUN",
    "calcium", "hemoglobin", "WBC", "platelet", "MCV", "beta_2_microglobulin", "LD",
    "CRP", "ESR", "AST", "ALT", "ALP", "GGT", "total_bilirubin", "urine_creatinine",
    "Days_Since_Last_Dose", "Urine_Volume_mL", "Collection_Duration_hours",
    "episode_index", "days_since_previous", "prior_peak_position", "prior_m_protein",
]

AI_CATEGORICAL_FEATURES = [
    "sex", "department", "setting", "domain_randomization", "Urine_Specimen_Type",
    "Urine_Collection_Complete", "Daratumumab_Exposure", "UPEP_Performed",
]

# These columns are labels, post-label annotations, exact rule inputs, direct label-defining
# derivatives, or synthetic ground-truth components. They must never enter an AI matrix.
AI_BANNED_FEATURES = [
    *AI_TARGETS, *RULE_TARGETS, "Clone_Type", "M_Protein_Level",
    "New_or_Changed_Component", "Artifact_Present", "Urine_Protein_Increased",
    "Gamma_Fraction_g_dL", "Spot_Urine_Protein_mg_dL", "Urine_24h_Protein_mg_day",
    "24_hour_urine_protein", "urine_protein_creatinine_ratio",
    "Urine_Albumin_Percent", "Urine_Alpha1_Percent", "Urine_Alpha2_Percent",
    "Urine_Beta_Percent", "Urine_Gamma_Percent", "Alb_A1_Beta_Sum_Percent",
    "Daratumumab_Peak_Present", "Daratumumab_Peak_Position", "Daratumumab_Peak_g_dL",
    "Endogenous_M_Protein_Present", "Endogenous_M_Protein_Position",
    "Endogenous_M_Protein_g_dL", "Daratumumab_MProtein_Overlap",
    "Suspected_Therapeutic_mAb_Interference", "ISUB_Performed",
    "ISUB_Components_JSON", "Biclonal_Morphology", "Biclonal_Interpretation_Truth",
    "Serum_ISUB_Pattern_Valid", "Serum_ISUB_Invalid_Reason",
    "Urine_ISUB_Pattern_Valid", "Urine_ISUB_Invalid_Reason",
    "Urine_24h_ISUB_Pattern_Valid", "Urine_24h_ISUB_Invalid_Reason",
    *[f"Component_{n}_{field}" for n in range(1,4) for field in ["clone_type","heavy_chain","light_chain","center","width","height","source"]],
]

def ensure_dirs() -> None:
    for path in (DATA, MODELS, RESULTS, ROOT / "app"):
        path.mkdir(parents=True, exist_ok=True)

def load_data():
    df = pd.read_csv(DATA / "episodes.csv", low_memory=False)
    curves = np.load(DATA / "curves.npz")
    return df, curves

def feature_matrix(df: pd.DataFrame, curves, return_names: bool = False):
    overlap=(set(AI_NUMERIC_FEATURES)|set(AI_CATEGORICAL_FEATURES))&set(AI_BANNED_FEATURES)
    if overlap: raise RuntimeError(f"Banned AI features selected: {sorted(overlap)}")
    numeric=df.reindex(columns=AI_NUMERIC_FEATURES).apply(pd.to_numeric,errors="coerce")
    missing=numeric.isna().astype(np.float32); numeric=numeric.fillna(0).to_numpy(np.float32)
    categorical=pd.get_dummies(df.reindex(columns=AI_CATEGORICAL_FEATURES).fillna("NOT_AVAILABLE").astype(str),dtype=np.float32)
    spep=np.nan_to_num(curves["spep"][:,::10].astype(np.float32))
    upep_raw=curves["upep"].astype(np.float32); upep_missing=np.isnan(upep_raw).all(axis=1,keepdims=True).astype(np.float32)
    upep=np.nan_to_num(upep_raw[:,::10])
    matrix=np.concatenate([numeric,missing.to_numpy(),categorical.to_numpy(),spep,upep,upep_missing],axis=1)
    names=(AI_NUMERIC_FEATURES+[f"missing__{x}" for x in AI_NUMERIC_FEATURES]+categorical.columns.tolist()+
           [f"SPEP_{i}" for i in range(0,300,10)]+[f"UPEP_{i}" for i in range(0,300,10)]+["UPEP_curve_missing"])
    return (matrix,names) if return_names else matrix

def json_dump(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
