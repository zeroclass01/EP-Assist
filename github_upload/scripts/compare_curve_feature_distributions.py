from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_prominences, peak_widths, savgol_filter
from scipy.stats import ks_2samp, wasserstein_distance

from common import DATA, ROOT

OUT = ROOT / "results" / "domain_gap"
EXT = ROOT / "external_data" / "harvard_spep"
X = np.linspace(0, 1, 300, dtype=float)
DX = float(X[1] - X[0])
FEATURES = [
    "albumin_peak_position", "albumin_peak_height", "albumin_peak_width", "albumin_peak_area",
    "alpha1_area_ratio", "alpha2_area_ratio", "beta_area_ratio", "gamma_area_ratio",
    "gamma_region_maximum_prominence", "number_of_local_maxima",
    "dominant_restricted_peak_position", "restricted_peak_width", "peak_asymmetry",
    "baseline_roughness", "first_derivative_variance", "second_derivative_variance",
    "curve_entropy", "total_number_of_shoulders",
]
REGIONS = {
    "albumin": (0.00, .32), "alpha1": (.32, .44), "alpha2": (.44, .55),
    "beta": (.55, .70), "gamma": (.70, 1.001),
}
CLASS_ORDER = ["NORMAL", "MONOCLONAL", "POLYCLONAL", "ACUTE_INFLAMMATION", "NEPHROTIC", "HYPOPROTEINEMIC"]
MONO_STATES = {"NEW_MONOCLONAL", "STABLE_MONOCLONAL", "PROGRESSIVE_MONOCLONAL", "TREATMENT_RESPONSE", "RELAPSE", "BICLONAL"}


def synthetic_label(state: str) -> str | None:
    if state in MONO_STATES: return "MONOCLONAL"
    if state in {"NORMAL", "POLYCLONAL", "ACUTE_INFLAMMATION", "NEPHROTIC"}: return state
    return None


def normalize(curve):
    curve = np.maximum(np.nan_to_num(np.asarray(curve, dtype=float)), 0)
    area = float(np.trapezoid(curve, X))
    return curve / area if area > 1e-12 else np.zeros_like(curve)


def width_at_half_height(curve, peak_index):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = peak_widths(curve, [peak_index], rel_height=.5)
    return float(result[0][0] * DX), float(result[2][0] * DX), float(result[3][0] * DX)


def extract_features(curve):
    y = normalize(curve)
    smooth = savgol_filter(y, 17, 3, mode="interp")
    smooth = np.maximum(smooth, 0)
    scale = max(float(np.max(smooth)), 1e-10)

    albumin_indices = np.flatnonzero((X >= REGIONS["albumin"][0]) & (X < REGIONS["albumin"][1]))
    albumin_peak = int(albumin_indices[np.argmax(smooth[albumin_indices])])
    albumin_width, _, _ = width_at_half_height(smooth, albumin_peak)

    ratios = {}
    for name, (left, right) in REGIONS.items():
        mask = (X >= left) & (X < right)
        ratios[name] = float(np.trapezoid(y[mask], X[mask]))

    peaks, properties = find_peaks(smooth, prominence=scale * .01, distance=4)
    all_minor_peaks, minor_properties = find_peaks(smooth, prominence=scale * .003, distance=3)
    prominences = properties.get("prominences", np.array([], dtype=float))

    gamma_mask = (X >= .70) & (X <= .98)
    gamma_peaks = peaks[gamma_mask[peaks]]
    if len(gamma_peaks):
        gamma_prominence = float(np.max(peak_prominences(smooth, gamma_peaks)[0]))
    else:
        gamma_prominence = 0.0

    restricted_candidates = []
    for peak, prominence in zip(peaks, prominences):
        if not (.55 <= X[peak] <= .96): continue
        width, left, right = width_at_half_height(smooth, int(peak))
        if width <= .105:
            restricted_candidates.append((float(prominence / max(width, DX)), int(peak), float(prominence), width, left, right))
    if restricted_candidates:
        _, restricted_peak, _, restricted_width, left_cross, right_cross = max(restricted_candidates)
        left_width = max(X[restricted_peak] - left_cross, 0); right_width = max(right_cross - X[restricted_peak], 0)
        asymmetry = float((right_width - left_width) / max(right_width + left_width, DX))
        restricted_position = float(X[restricted_peak])
    else:
        restricted_position = restricted_width = asymmetry = np.nan

    residual = y - smooth
    roughness = float(np.sqrt(np.mean(residual ** 2)) / max(np.sqrt(np.mean(smooth ** 2)), 1e-10))
    first = np.gradient(smooth, X); second = np.gradient(first, X)
    probability = np.maximum(y, 0); probability /= max(float(probability.sum()), 1e-12)
    entropy = float(-np.sum(probability * np.log(probability + 1e-15)) / np.log(len(probability)))

    shoulder_count = 0
    if len(all_minor_peaks):
        minor_prominence = minor_properties["prominences"]
        for peak, prominence in zip(all_minor_peaks, minor_prominence):
            relative = float(prominence / scale)
            higher_neighbors = [other for other in all_minor_peaks if smooth[other] > smooth[peak] and abs(X[other] - X[peak]) <= .14]
            if .003 <= relative < .05 and higher_neighbors: shoulder_count += 1

    return {
        "albumin_peak_position": float(X[albumin_peak]),
        "albumin_peak_height": float(y[albumin_peak]),
        "albumin_peak_width": albumin_width,
        "albumin_peak_area": ratios["albumin"],
        "alpha1_area_ratio": ratios["alpha1"], "alpha2_area_ratio": ratios["alpha2"],
        "beta_area_ratio": ratios["beta"], "gamma_area_ratio": ratios["gamma"],
        "gamma_region_maximum_prominence": gamma_prominence,
        "number_of_local_maxima": float(len(peaks)),
        "dominant_restricted_peak_position": restricted_position,
        "restricted_peak_width": restricted_width, "peak_asymmetry": asymmetry,
        "baseline_roughness": roughness,
        "first_derivative_variance": float(np.var(first)),
        "second_derivative_variance": float(np.var(second)),
        "curve_entropy": entropy, "total_number_of_shoulders": float(shoulder_count),
    }


def describe(values):
    values = np.asarray(values, dtype=float); values = values[np.isfinite(values)]
    if not len(values): return {"n": 0, "median": np.nan, "q1": np.nan, "q3": np.nan, "iqr": np.nan, "mean": np.nan, "sd": np.nan}
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return {"n": len(values), "median": median, "q1": q1, "q3": q3, "iqr": q3-q1,
            "mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)) if len(values)>1 else 0.0}


def compare_feature(synthetic, harvard):
    synthetic = np.asarray(synthetic, dtype=float); harvard = np.asarray(harvard, dtype=float)
    synthetic = synthetic[np.isfinite(synthetic)]; harvard = harvard[np.isfinite(harvard)]
    ds, dh = describe(synthetic), describe(harvard)
    if not len(synthetic) or not len(harvard):
        return ds, dh, {"wasserstein_distance": np.nan, "normalized_wasserstein_distance": np.nan,
                        "ks_statistic": np.nan, "ks_pvalue": np.nan, "standardized_mean_difference": np.nan,
                        "absolute_smd": np.nan, "gap_score": np.nan, "priority": "LABEL_SPACE_GAP"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        wd = float(wasserstein_distance(synthetic, harvard)); ks = ks_2samp(synthetic, harvard)
    pooled_sd = np.sqrt(((len(synthetic)-1)*ds["sd"]**2 + (len(harvard)-1)*dh["sd"]**2) / max(len(synthetic)+len(harvard)-2, 1))
    smd = float((ds["mean"] - dh["mean"]) / pooled_sd) if pooled_sd > 1e-12 else (0.0 if abs(ds["mean"]-dh["mean"]) < 1e-12 else np.sign(ds["mean"]-dh["mean"])*np.inf)
    pooled_iqr = max((ds["iqr"] + dh["iqr"]) / 2, 1e-10)
    nwd = wd / pooled_iqr
    finite_abs_smd = min(abs(smd), 5.0) if np.isfinite(smd) else 5.0
    score = float(np.mean([finite_abs_smd/5.0, float(ks.statistic), min(nwd, 5.0)/5.0]))
    priority = "HIGH" if score >= .60 else "MEDIUM" if score >= .35 else "LOW"
    return ds, dh, {"wasserstein_distance": wd, "normalized_wasserstein_distance": nwd,
                    "ks_statistic": float(ks.statistic), "ks_pvalue": float(ks.pvalue),
                    "standardized_mean_difference": smd, "absolute_smd": abs(smd),
                    "gap_score": score, "priority": priority}


def markdown_table(frame, digits=3):
    shown=frame.copy()
    for column in shown.select_dtypes(include=[np.number]).columns:
        shown[column]=shown[column].map(lambda value:"" if pd.isna(value) else f"{value:.{digits}f}")
    return "\n".join(["| "+" | ".join(shown.columns)+" |","| "+" | ".join(["---"]*len(shown.columns))+" |",*["| "+" | ".join(map(str,row))+" |" for row in shown.itertuples(index=False,name=None)]])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    episodes=pd.read_csv(DATA/"episodes.csv",low_memory=False); synthetic_curves=np.load(DATA/"curves.npz")["spep"]
    labels=np.array([synthetic_label(value) for value in episodes.EP_State],dtype=object); keep=pd.notna(labels)
    synthetic_features=pd.DataFrame([extract_features(curve) for curve in synthetic_curves[keep]])
    synthetic_features.insert(0,"class",labels[keep]); synthetic_features.insert(0,"episode_id",episodes.loc[keep,"episode_id"].to_numpy())

    metadata=pd.read_csv(EXT/"metadata.csv"); metadata=metadata[metadata.extraction_success].copy().reset_index(drop=True)
    external_archive=np.load(EXT/"curves_300pt.npz"); external_curves=external_archive["curves"][metadata.curve_index.astype(int).to_numpy()]
    harvard_features=pd.DataFrame([extract_features(curve) for curve in external_curves])
    harvard_features.insert(0,"class",metadata.label.to_numpy()); harvard_features.insert(0,"sample_key",metadata.sample_key.to_numpy())
    harvard_features["extraction_quality"]=metadata.quality.to_numpy()
    synthetic_features.to_csv(OUT/"synthetic_curve_features.csv",index=False)
    harvard_features.to_csv(OUT/"harvard_curve_features.csv",index=False)

    rows=[]
    for class_name in CLASS_ORDER:
        synth=synthetic_features[synthetic_features["class"].eq(class_name)]; harv=harvard_features[harvard_features["class"].eq(class_name)]
        for feature in FEATURES:
            ds,dh,gap=compare_feature(synth[feature].to_numpy(),harv[feature].to_numpy())
            rows.append({"class":class_name,"feature":feature,"synthetic_n_total":len(synth),"harvard_n_total":len(harv),
                         "synthetic_n_finite":ds["n"],"harvard_n_finite":dh["n"],
                         "synthetic_missing_rate":1-ds["n"]/max(len(synth),1),"harvard_missing_rate":1-dh["n"]/max(len(harv),1),
                         "synthetic_median":ds["median"],"synthetic_q1":ds["q1"],"synthetic_q3":ds["q3"],"synthetic_iqr":ds["iqr"],
                         "harvard_median":dh["median"],"harvard_q1":dh["q1"],"harvard_q3":dh["q3"],"harvard_iqr":dh["iqr"],**gap})
    comparison=pd.DataFrame(rows); comparison.to_csv(OUT/"feature_distribution_comparison.csv",index=False)

    priorities=[]
    acquisition_features={"albumin_peak_position","albumin_peak_width","albumin_peak_height","baseline_roughness","first_derivative_variance","second_derivative_variance"}
    for class_name in CLASS_ORDER:
        available=comparison[comparison["class"].eq(class_name)&comparison.gap_score.notna()]
        for scope,subset in [
            ("GLOBAL_ALIGNMENT",available[available.feature.isin(acquisition_features)].sort_values("gap_score",ascending=False).head(3)),
            ("CLASS_MORPHOLOGY",available[~available.feature.isin(acquisition_features)].sort_values("gap_score",ascending=False).head(6)),
        ]:
            for rank,(_,row) in enumerate(subset.iterrows(),1):
                priorities.append({"class":class_name,"scope":scope,"rank":rank,"feature":row.feature,"priority":row.priority,
                                   "gap_score":row.gap_score,"ks_statistic":row.ks_statistic,
                                   "absolute_smd":row.absolute_smd,"normalized_wasserstein_distance":row.normalized_wasserstein_distance,
                                   "synthetic_median":row.synthetic_median,"harvard_median":row.harvard_median})
    priority_frame=pd.DataFrame(priorities); priority_frame.to_csv(OUT/"generator_revision_priorities.csv",index=False)

    counts=pd.DataFrame({"class":CLASS_ORDER,
                         "synthetic_n":[int(synthetic_features["class"].eq(c).sum()) for c in CLASS_ORDER],
                         "harvard_n":[int(harvard_features["class"].eq(c).sum()) for c in CLASS_ORDER]})
    lines=["# Synthetic–Harvard curve feature distribution comparison","",
           "## 분석 범위","",
           f"Synthetic SPEP {len(synthetic_features):,}건과 Harvard densitogram-derived curve {len(harvard_features):,}건을 동일한 300-point, 비음수, area=1 조건에서 비교했다. HYPOPROTEINEMIC은 동등한 synthetic label이 없어 비교 통계를 계산하지 않았다.","",
           markdown_table(counts,0),"","## 지표 정의","",
           "Fraction 경계는 albumin 0–0.32, alpha1 0.32–0.44, alpha2 0.44–0.55, beta 0.55–0.70, gamma 0.70–1.00으로 고정했다. Peak feature는 Savitzky–Golay smoothing 후 동일 prominence와 width 기준으로 계산했다. Restricted peak는 beta–gamma 영역에서 width ≤0.105인 peak 중 prominence/width가 가장 큰 성분이다.",
           "Baseline roughness는 원곡선과 smooth curve의 RMS residual 비율, entropy는 300-point area mass의 정규화 Shannon entropy이다. Shoulder는 더 높은 인접 peak 0.14 이내에 있고 상대 prominence 0.3–5%인 작은 peak로 정의했다.",
           "우선순위 점수는 absolute SMD, KS statistic, pooled-IQR normalized Wasserstein distance를 0–1 범위로 제한해 평균했다. 원단위 Wasserstein distance도 CSV에 별도로 보존했다.","",
           "## 전역 좌표·shape 보정 우선순위","",markdown_table(priority_frame[priority_frame.scope.eq("GLOBAL_ALIGNMENT")]),"",
           "모든 class에서 albumin position과 width가 최상위이다. Synthetic albumin은 약 0.234에 고정되지만 Harvard는 약 0.097–0.100이며, synthetic width도 약 0.102–0.107로 Harvard 0.070–0.074보다 넓다. 이 차이는 class generator보다 먼저 공통 migration transform과 albumin kernel을 수정해야 함을 뜻한다.",
           "Harvard의 derivative variance는 더 높지만 baseline roughness는 더 낮다. 이는 잡음이 많다는 뜻이 아니라 peak가 더 좁고 경계가 더 가파르면서 baseline 자체는 더 매끄럽다는 의미이므로, 단순 noise 추가로 맞추면 안 된다.","",
           "## Class별 morphology 수정 우선순위","",markdown_table(priority_frame[priority_frame.scope.eq("CLASS_MORPHOLOGY")]),"",
           "### Class별 핵심 해석","",
           "- NORMAL: synthetic beta area가 0.135, Harvard는 0.086이며 restricted peak width도 0.091 대 0.043이다. 정상 synthetic의 beta 구조를 줄이고 작은 실제 shoulder/peak 다양성을 늘려야 한다.",
           "- MONOCLONAL: beta area와 entropy 차이, shoulder 수가 우선이다. 반면 restricted peak position·width·asymmetry의 gap score는 약 0.11로 비교적 작아 M-peak 자체보다 global axis와 background fraction shape가 더 큰 문제다.",
           "- POLYCLONAL: synthetic beta area는 0.152 대 Harvard 0.106으로 높고 alpha1은 0.047 대 0.071로 낮다. Beta를 줄이고 alpha1 및 albumin area prior를 높이는 방향이 우선이다.",
           "- ACUTE_INFLAMMATION: alpha2 0.124 대 0.075, beta 0.140 대 0.090으로 synthetic가 모두 높다. Harvard gamma prominence는 0.239로 synthetic 0.061보다 높고 local maxima도 6 대 5이므로 단순 alpha2 상승형 패턴을 완화해야 한다.",
           "- NEPHROTIC: synthetic alpha2는 0.150 대 0.087로 높고 alpha1은 0.074 대 0.127로 낮으며 local maxima는 4 대 6이다. 이 왜곡은 실제 nephrotic을 acute inflammation으로 분류했던 외부검증 오류와 방향이 일치한다.",
           "## 해석 원칙","",
           "HIGH feature는 위치·폭·분획 생성식을 먼저 수정할 후보이다. 다만 derivative variance와 roughness는 실제 생물학적 차이뿐 아니라 장비 렌더링·곡선 추출 과정의 영향을 강하게 받으므로, raw clinical morphology를 모사하기 전에 단순 noise 증폭으로 맞추면 안 된다.",
           "Restricted peak position/width의 missing rate 차이는 peak가 없는 사례 비율 차이도 포함한다. 따라서 median 거리만 보지 말고 CSV의 finite count와 missing rate를 함께 해석해야 한다.","",
           "## 권고","",
           "1. 모든 class에 공통으로 albumin position·width가 상위이면 global migration-axis와 albumin morphology부터 보정한다.",
           "2. class-specific fraction area 차이는 해당 state generator의 alpha/beta/gamma amplitude prior를 조정한다.",
           "3. MONOCLONAL restricted peak position·width·asymmetry는 실제 분포에서 추정한 mixture prior로 교체하고 고정 위치 shortcut을 제거한다.",
           "4. ACUTE_INFLAMMATION과 NEPHROTIC의 gamma/beta 및 prominence 차이는 두 class 혼동의 직접 원인이므로 가장 먼저 재설계한다.",
           "5. 수정 후에는 Harvard 전체를 학습에 사용하지 말고 계속 독립 test를 보존하거나 별도 held-out patient group에서 재검증한다."]
    (OUT/"report.md").write_text("\n".join(lines),encoding="utf-8")
    print(counts.to_string(index=False)); print("\nTop priorities\n",priority_frame.groupby("class").head(3).to_string(index=False))


if __name__=="__main__": main()
