from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import generate_data as base_generator

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_DATA = ROOT / "data_submission"
DOMAIN_RESULTS = ROOT / "results" / "domain_gap"
X = base_generator.X.astype(float)

SUBTYPES = {
    "NORMAL": ["clean normal", "noisy normal", "low gamma normal", "beta prominence normal", "mild inflammatory-like normal", "fibrinogen-like artifact normal"],
    "MONOCLONAL": ["narrow gamma", "broad gamma", "beta-region IgA", "beta-gamma border", "shoulder peak", "small hidden peak", "polyclonal background", "hypogamma background", "biclonal separated", "biclonal overlapping"],
    "NEPHROTIC": ["classic", "mild", "inflammatory nephrotic", "renal impairment", "polyclonal background", "partial nephrotic"],
    "ACUTE_INFLAMMATION": ["mild", "severe", "hypoalbuminemic", "renal-associated", "polyclonal-associated"],
    "POLYCLONAL": ["broad mild", "broad marked", "liver-associated", "inflammatory-associated", "asymmetric gamma increase"],
    "HYPOPROTEINEMIC": ["albumin predominant decrease", "generalized protein decrease", "low albumin and low gamma", "mixed mild decrease"],
}
MONO_STATES = {"NEW_MONOCLONAL", "STABLE_MONOCLONAL", "PROGRESSIVE_MONOCLONAL", "TREATMENT_RESPONSE", "RELAPSE", "BICLONAL"}

RNG: np.random.Generator
CALIBRATION: dict[str, pd.DataFrame]
SUBTYPE_LOG: list[str]


def broad_class(state: str) -> str:
    if state in MONO_STATES: return "MONOCLONAL"
    if state == "HYPOGAMMAGLOBULINEMIA": return "HYPOPROTEINEMIC"
    if state == "CHRONIC_INFLAMMATION": return "POLYCLONAL"
    if state == "LIVER_BETA_GAMMA_BRIDGING": return "POLYCLONAL"
    return state if state in SUBTYPES else "NORMAL"


def load_calibration() -> dict[str, pd.DataFrame]:
    # Required gap analysis input; feature sampling itself excludes the locked final split.
    comparison = pd.read_csv(DOMAIN_RESULTS / "feature_distribution_comparison.csv")
    if comparison.empty: raise RuntimeError("feature_distribution_comparison.csv is empty")
    features = pd.read_csv(DOMAIN_RESULTS / "harvard_curve_features.csv")
    split = pd.read_csv(ROOT / "results" / "external_validation" / "transfer_split.csv")[["sample_key", "transfer_split"]]
    features = features.merge(split, on="sample_key", how="inner")
    features = features[features.transfer_split.ne("test")].copy()
    return {name: group.reset_index(drop=True) for name, group in features.groupby("class")}


def empirical(class_name: str, feature: str, default: float, low: float | None = None, high: float | None = None) -> float:
    frame = CALIBRATION.get(class_name)
    if frame is None or feature not in frame: value = default
    else:
        values = pd.to_numeric(frame[feature], errors="coerce").dropna().to_numpy(float)
        if not len(values): value = default
        else:
            value = float(RNG.choice(values)); iqr = float(np.subtract(*np.percentile(values, [75, 25])))
            value += float(RNG.normal(0, max(iqr, abs(value)*.02, 1e-5)*.06))
    if low is not None: value = max(value, low)
    if high is not None: value = min(value, high)
    return value


def area_gaussian(center: float, sigma: float, area: float, skew: float = 0.0) -> np.ndarray:
    sigma = max(float(sigma), .003)
    left_sigma = sigma * max(1 - skew, .35); right_sigma = sigma * max(1 + skew, .35)
    denominator = np.where(X < center, left_sigma, right_sigma)
    profile = np.exp(-.5 * ((X-center)/denominator)**2)
    integral = float(np.trapezoid(profile, X))
    return profile * max(area, 0) / max(integral, 1e-10)


def subtype_for(class_name: str, state: str, components: list[dict]) -> str:
    if class_name == "MONOCLONAL" and state == "BICLONAL":
        return "biclonal overlapping" if any(float(c.get("width",0)) > .015 for c in components[:2]) else "biclonal separated"
    choices = SUBTYPES[class_name][:-2] if class_name == "MONOCLONAL" else SUBTYPES[class_name]
    return str(RNG.choice(choices))


def target_fractions(class_name: str, subtype: str) -> dict[str, float]:
    values = {
        "albumin": empirical(class_name, "albumin_peak_area", .50, .20, .75),
        "alpha1": empirical(class_name, "alpha1_area_ratio", .07, .02, .20),
        "alpha2": empirical(class_name, "alpha2_area_ratio", .09, .03, .24),
        "beta": empirical(class_name, "beta_area_ratio", .10, .025, .23),
        "gamma": empirical(class_name, "gamma_area_ratio", .18, .025, .48),
    }
    # Borderline subtype overlap is intentional and parameteric, never a copied curve.
    if subtype in {"mild inflammatory-like normal", "inflammatory nephrotic", "inflammatory-associated", "polyclonal-associated"}:
        values["alpha1"] *= RNG.uniform(1.08,1.28); values["gamma"] *= RNG.uniform(1.05,1.25)
    if subtype == "low gamma normal": values["gamma"] *= RNG.uniform(.45,.72)
    if subtype == "beta prominence normal": values["beta"] *= RNG.uniform(1.25,1.55)
    if subtype in {"broad marked", "polyclonal background", "polyclonal-associated"}: values["gamma"] *= RNG.uniform(1.20,1.50)
    if subtype in {"albumin predominant decrease", "hypoalbuminemic", "classic"}: values["albumin"] *= RNG.uniform(.62,.82)
    if subtype == "generalized protein decrease":
        # Area normalization removes absolute concentration; retain a flatter, overlapping morphology.
        values = {key: value*RNG.uniform(.88,1.12) for key,value in values.items()}
    if subtype == "low albumin and low gamma": values["albumin"] *= .72; values["gamma"] *= .58
    if subtype in {"mild", "partial nephrotic", "mixed mild decrease"}:
        values = {key: .65*value + .35*target for (key,value),target in zip(values.items(),[.52,.07,.09,.10,.18])}
    total=sum(values.values()); return {key:value/total for key,value in values.items()}


def configure_components(components: list[dict], subtype: str, m_level: float) -> list[tuple[dict,float]]:
    configured=[]
    endogenous=[c for c in components if c.get("source","endogenous")=="endogenous"]
    if subtype == "biclonal separated" and len(endogenous)>=2:
        center=RNG.uniform(.72,.82); endogenous[0]["center"]=center-RNG.uniform(.045,.075); endogenous[1]["center"]=center+RNG.uniform(.045,.075)
    if subtype == "biclonal overlapping" and len(endogenous)>=2:
        center=RNG.uniform(.72,.84); delta=RNG.uniform(.016,.035); endogenous[0]["center"]=center-delta/2; endogenous[1]["center"]=center+delta/2
    for component in components:
        therapeutic=component.get("source")=="daratumumab"
        area=float(RNG.uniform(.012,.035) if therapeutic else np.clip(.025+.045*m_level, .025, .23))
        if subtype == "narrow gamma": center=RNG.uniform(.76,.90); sigma=RNG.uniform(.008,.015)
        elif subtype == "broad gamma": center=RNG.uniform(.75,.89); sigma=RNG.uniform(.025,.045); area*=.85
        elif subtype == "beta-region IgA": center=RNG.uniform(.58,.68); sigma=RNG.uniform(.012,.026)
        elif subtype == "beta-gamma border": center=RNG.uniform(.67,.74); sigma=RNG.uniform(.012,.026)
        elif subtype == "shoulder peak": center=RNG.uniform(.72,.86); sigma=RNG.uniform(.020,.040); area*=.55
        elif subtype == "small hidden peak": center=RNG.uniform(.70,.90); sigma=RNG.uniform(.008,.018); area=RNG.uniform(.010,.035)
        else: center=float(component.get("center",RNG.uniform(.68,.88))); sigma=RNG.uniform(.012,.030)
        if therapeutic: center=float(component.get("center",.805)); sigma=RNG.uniform(.007,.012)
        if subtype.startswith("biclonal") and not therapeutic:
            center=float(component["center"]); sigma=RNG.uniform(.010,.020) if subtype.endswith("separated") else RNG.uniform(.015,.028); area*=.62
        component["center"]=float(np.clip(center,.56,.92)); component["width"]=float(sigma)
        configured.append((component,area))
    return configured


def make_curve_submission(base, state, clone, m_level, m_pos, dara_level, dara_pos, strength, rng, components=None):
    class_name=broad_class(state); components=[] if components is None else components
    subtype=subtype_for(class_name,state,components); SUBTYPE_LOG.append(subtype)
    fractions=target_fractions(class_name,subtype)
    albumin_center=empirical(class_name,"albumin_peak_position",.10,.055,.16)
    albumin_width=empirical(class_name,"albumin_peak_width",.073,.045,.12); albumin_sigma=albumin_width/2.355
    centers={"alpha1":RNG.normal(.365,.012),"alpha2":RNG.normal(.485,.014),"beta":RNG.normal(.615,.018),"gamma":RNG.normal(.80,.035)}
    sigmas={"alpha1":RNG.uniform(.018,.030),"alpha2":RNG.uniform(.025,.040),"beta":RNG.uniform(.030,.050),"gamma":RNG.uniform(.075,.135)}

    configured=configure_components(components,subtype,m_level) if class_name=="MONOCLONAL" else []
    component_area=sum(area for _,area in configured)
    if configured:
        target_region="beta" if np.mean([c["center"] for c,_ in configured])<.70 else "gamma"
        fractions[target_region]=max(fractions[target_region]-component_area,.012)
    total=sum(fractions.values())+component_area
    fractions={key:value/total for key,value in fractions.items()}; configured=[(c,area/total) for c,area in configured]

    y=area_gaussian(albumin_center,albumin_sigma,fractions["albumin"])
    y+=area_gaussian(centers["alpha1"],sigmas["alpha1"],fractions["alpha1"])
    y+=area_gaussian(centers["alpha2"],sigmas["alpha2"],fractions["alpha2"])
    y+=area_gaussian(centers["beta"],sigmas["beta"],fractions["beta"])
    gamma_skew=RNG.uniform(.12,.42) if subtype in {"asymmetric gamma increase","liver-associated"} else RNG.uniform(-.12,.18)
    y+=area_gaussian(centers["gamma"],sigmas["gamma"],fractions["gamma"],gamma_skew)
    for component,area in configured:
        profile=area_gaussian(component["center"],component["width"],area,RNG.uniform(-.22,.22))
        component["height"]=float(profile.max()); y+=profile

    if subtype == "fibrinogen-like artifact normal": y+=area_gaussian(RNG.uniform(.655,.69),RNG.uniform(.006,.012),RNG.uniform(.008,.022))
    desired_maxima=int(round(empirical(class_name,"number_of_local_maxima",6,3,9)))
    extra=max(0,desired_maxima-5-len(configured));
    if subtype in {"clean normal","narrow gamma"}: extra=max(0,extra-1)
    for _ in range(min(extra,3)):
        center=RNG.uniform(.34,.90); area=RNG.uniform(.0025,.009); sigma=RNG.uniform(.006,.018)
        y+=area_gaussian(center,sigma,area)

    rough=empirical(class_name,"baseline_roughness",.010,.004,.025)
    if subtype=="noisy normal": rough*=RNG.uniform(1.35,1.8)
    rms=max(float(np.sqrt(np.mean(y*y))),1e-6)
    drift=RNG.normal(0,rough*rms*.12)+RNG.normal(0,rough*rms*.18)*(X-.5)
    noise=RNG.normal(0,rough*rms*.75,len(X))
    y=np.clip(y+drift+noise,0,None)
    scale=rng.lognormal(0,.06); return (y*scale).astype(np.float32)


def main(patients=5000,min_episodes=15000,seed=20260721,strength="medium"):
    global RNG,CALIBRATION,SUBTYPE_LOG
    SUBMISSION_DATA.mkdir(parents=True,exist_ok=True); RNG=np.random.default_rng(seed+991); CALIBRATION=load_calibration(); SUBTYPE_LOG=[]
    original_data=base_generator.DATA; original_curve=base_generator.make_curve
    try:
        base_generator.DATA=SUBMISSION_DATA; base_generator.make_curve=make_curve_submission
        base_generator.main(n_patients=patients,min_episodes=min_episodes,seed=seed,strength=strength)
    finally:
        base_generator.DATA=original_data; base_generator.make_curve=original_curve
    frame=pd.read_csv(SUBMISSION_DATA/"episodes.csv",low_memory=False)
    if len(frame)!=len(SUBTYPE_LOG): raise RuntimeError(f"subtype log mismatch {len(SUBTYPE_LOG)} vs {len(frame)}")
    frame["Curve_Subtype"]=SUBTYPE_LOG; frame["Generator_Version"]="submission"
    frame.loc[frame.EP_State.eq("HYPOGAMMAGLOBULINEMIA"),"EP_State"]="HYPOPROTEINEMIC"
    frame.to_csv(SUBMISSION_DATA/"episodes.csv",index=False)
    manifest=json.loads((SUBMISSION_DATA/"manifest.json").read_text()); manifest.update({"generator_version":"submission","calibration_source":"Harvard group-level features; final transfer test excluded from sampler","subtype_counts":frame.Curve_Subtype.value_counts().to_dict()})
    (SUBMISSION_DATA/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    # Reuse the corrected component-based serum/urine ISUB regeneration without touching the base dataset.
    import augment_urine_isub as augment
    audit_dir=DOMAIN_RESULTS/"submission_generation"; audit_dir.mkdir(parents=True,exist_ok=True)
    old_data,old_results=augment.DATA,augment.RESULTS
    try:
        augment.DATA=SUBMISSION_DATA; augment.RESULTS=audit_dir; augment.main()
    finally:
        augment.DATA=old_data; augment.RESULTS=old_results
    print(frame.Curve_Subtype.value_counts().sort_index().to_string())


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--patients",type=int,default=5000); parser.add_argument("--min-episodes",type=int,default=15000); parser.add_argument("--seed",type=int,default=20260721); parser.add_argument("--strength",choices=["low","medium","high"],default="medium")
    args=parser.parse_args(); main(args.patients,args.min_episodes,args.seed,args.strength)
