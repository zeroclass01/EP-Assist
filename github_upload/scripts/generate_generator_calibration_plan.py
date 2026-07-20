from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results" / "domain_gap" / "feature_distribution_comparison.csv"
REPORT = ROOT / "results" / "domain_gap" / "report.md"
OUTPUT = ROOT / "results" / "domain_gap" / "generator_calibration_plan.md"

CLASS_ORDER = ["NORMAL", "MONOCLONAL", "POLYCLONAL", "ACUTE_INFLAMMATION", "NEPHROTIC"]


def parameter_action(feature: str, class_name: str, row: pd.Series) -> str:
    direction = "낮춤" if row.synthetic_median > row.harvard_median else "높임"
    common = {
        "albumin_peak_position": "전역 `alb_mu=rng.normal(.235,.012)`를 patient-group calibration 분포(중앙 약 0.10)로 이동하고 class별 고정값 대신 장비별 affine migration transform을 추가",
        "albumin_peak_width": "전역 albumin `gauss(..., sigma=.045, ...)`를 우선 약 .030 수준으로 축소하고 Harvard IQR에 맞춘 sigma 분포로 변경",
        "albumin_peak_height": "albumin sigma 보정 후 `rng.uniform(.75,1.05)` amplitude 범위를 재추정; height만 직접 증폭하지 말고 area와 동시 보정",
        "albumin_peak_area": "albumin amplitude 범위 `.75–1.05`와 다른 fraction amplitude의 상대비를 조정해 albumin area prior를 Harvard IQR에 맞춤",
        "alpha1_area_ratio": f"base alpha1 `gauss(X,.39,.025,.12)`의 amplitude/width를 {direction}; class별 multiplier를 도입",
        "alpha2_area_ratio": f"base alpha2 `gauss(X,.49,.035,.17)` 및 state-specific alpha2 component amplitude를 {direction}",
        "beta_area_ratio": f"base beta `gauss(X,.61,.045,.16)` amplitude와 width를 {direction}; state별 beta multiplier를 분리",
        "gamma_area_ratio": f"base gamma `gauss(X,gamma_mu,.12,U(.08,.18))`의 amplitude/width prior를 {direction}",
        "gamma_region_maximum_prominence": "broad gamma amplitude만 바꾸지 말고 gamma subpeak/shoulder 수·높이·폭 mixture를 추가해 prominence 분포를 보정",
        "number_of_local_maxima": "고정 5-peak base 대신 class별 minor-component count prior를 도입하고 center 간 최소거리와 prominence를 Harvard 분포에 맞춤",
        "dominant_restricted_peak_position": "monoclonal이면 `mpos` beta/gamma mixture(.22/.78)와 center 범위를, 비단클론 class이면 beta/gamma shoulder center prior를 조정",
        "restricted_peak_width": "`Component_*_width`, monoclonal `U(.009,.020)` 및 fallback `sigma=.008+U(0,.025)`를 Harvard width IQR에 맞춘 mixture로 변경",
        "peak_asymmetry": "`gauss(..., skew=U(-.25,.25))`의 skew 분포를 class/clone별 empirical prior로 교체하고 shoulder morphology와 함께 보정",
        "baseline_roughness": "`drift` 계수(.006), sinusoid amplitude U(0,.006), noise `.003+.008*sqrt(y)`를 축소·분리; peak를 날카롭게 하기 위해 noise를 늘리지 않음",
        "first_derivative_variance": "albumin/fraction sigma와 restricted-peak width를 먼저 축소해 edge steepness를 높이고, derivative를 noise scale로 직접 맞추지 않음",
        "second_derivative_variance": "albumin·alpha·beta·restricted peak sigma 및 clipping/smoothing kernel을 보정; 고주파 noise 증폭은 금지",
        "curve_entropy": "fraction amplitude concentration과 broad-component width를 조정하고 class별 shoulder count prior를 도입해 signal mass 집중도를 보정",
        "total_number_of_shoulders": "class별 shoulder count 분포와 minor peak prominence(.3–5%)·offset 범위를 명시적으로 생성",
    }
    action = common[feature]
    if feature == "alpha2_area_ratio" and class_name == "ACUTE_INFLAMMATION":
        action = "acute 추가 component `gauss(.52,.07,.10)`과 base alpha2 `.17`을 낮추고, `.38` component가 alpha1/alpha2 경계를 넘지 않도록 width를 재조정"
    elif feature == "alpha2_area_ratio" and class_name == "NEPHROTIC":
        action = "nephrotic `gauss(.50,.06,.13)` amplitude/width와 base alpha2 `.17`을 낮추고 class-specific alpha2 multiplier를 도입"
    elif feature == "alpha1_area_ratio" and class_name == "NEPHROTIC":
        action = "nephrotic 전용 alpha1 component 또는 base `.39,.025,.12` multiplier를 높여 Harvard 0.116–0.146 IQR을 목표로 조정"
    elif feature == "number_of_local_maxima" and class_name in {"ACUTE_INFLAMMATION", "NEPHROTIC"}:
        action = "해당 state에 minor peak/shoulder 1–3개를 추가하는 count prior를 도입해 median 6을 목표로 하되 prominence 기준 미달 noise peak는 제외"
    elif feature == "beta_area_ratio" and class_name in {"NORMAL", "MONOCLONAL", "POLYCLONAL", "ACUTE_INFLAMMATION", "NEPHROTIC"}:
        action = f"base beta `gauss(.61,.045,.16)`에 `{class_name}_beta_multiplier`를 추가하고 Harvard median 방향으로 amplitude를 {direction}"
    elif feature == "restricted_peak_width" and class_name != "MONOCLONAL":
        action = "비단클론 curve에서 restricted peak로 검출되는 beta/gamma shoulder의 sigma(`.045`, `.12`)와 minor-component width prior를 축소하고 false restricted peak 발생률도 함께 재검증"
    return action


def number(value):
    value = float(value)
    if abs(value) >= 1000 or (0 < abs(value) < .001): return f"{value:.3e}"
    return f"{value:.4f}"


def table(rows: pd.DataFrame) -> str:
    header = ["순위", "Feature", "Synthetic median", "Synthetic IQR (Q1–Q3)", "Harvard median", "Harvard IQR (Q1–Q3)", "Wasserstein", "SMD", "수정할 generator parameter"]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    for rank, (_, row) in enumerate(rows.iterrows(), 1):
        values = [
            str(rank), str(row.feature), number(row.synthetic_median),
            f"{number(row.synthetic_iqr)} ({number(row.synthetic_q1)}–{number(row.synthetic_q3)})",
            number(row.harvard_median), f"{number(row.harvard_iqr)} ({number(row.harvard_q1)}–{number(row.harvard_q3)})",
            number(row.wasserstein_distance), number(row.standardized_mean_difference),
            parameter_action(str(row.feature), str(row["class"]), row),
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main():
    comparison = pd.read_csv(SOURCE)
    if not REPORT.exists(): raise FileNotFoundError(REPORT)
    _ = REPORT.read_text(encoding="utf-8")  # Explicitly consume the paired interpretation report.
    sections = [
        "# Synthetic generator calibration plan", "",
        "## 선정 기준", "",
        "`feature_distribution_comparison.csv`의 composite `gap_score`를 class 내부에서 내림차순 정렬해 상위 10개 feature를 선정했다. 표의 Wasserstein distance는 feature 원단위이며, SMD 부호는 `(synthetic mean - Harvard mean)`이다.",
        "", "중요: Harvard 전체를 calibration에 사용한 뒤 같은 전체 데이터로 외부 성능을 다시 보고하면 검증 오염이다. 실제 parameter 추정 전 파일명 기반 patient-group으로 calibration/holdout을 다시 나누고, holdout은 generator 수정과 threshold 선택에 사용하지 않아야 한다.", "",
        "## 공통 선행 보정", "",
        "모든 class에서 albumin position과 width가 최상위다. 먼저 전역 migration axis(`alb_mu`)와 albumin sigma를 보정한 뒤 나머지 feature를 재추출해야 한다. 현재 derivative variance는 Harvard가 더 크지만 baseline roughness는 더 작으므로, noise를 늘리는 대신 peak width를 줄이고 baseline drift/noise를 낮추는 방향이 맞다.", "",
    ]
    for class_name in CLASS_ORDER:
        top = comparison[(comparison["class"] == class_name) & comparison.gap_score.notna()].nlargest(10, "gap_score")
        if len(top) != 10: raise AssertionError(f"{class_name}: expected 10 features, got {len(top)}")
        sections.extend([f"## {class_name}", "", table(top), ""])
    sections.extend([
        "## HYPOPROTEINEMIC", "",
        "Harvard 249건은 존재하지만 대응 synthetic class가 0건이므로 median/IQR·거리 기반 상위 10개를 산출할 수 없다. `HYPOGAMMAGLOBULINEMIA`를 강제 대응시키지 말고, 별도의 hypoproteinemic morphology 정의와 생성 규칙을 만든 뒤 독립적으로 calibration해야 한다.", "",
        "## 적용 순서", "",
        "1. 전역 albumin center와 sigma 및 migration transform 보정", "2. baseline drift/noise를 낮추고 peak width를 줄여 derivative/roughness를 동시에 보정",
        "3. NORMAL·MONOCLONAL·POLYCLONAL의 beta amplitude multiplier 조정", "4. ACUTE_INFLAMMATION의 alpha2/beta 과다와 gamma prominence 부족 수정",
        "5. NEPHROTIC의 alpha2 과다·alpha1 부족·local maxima 부족 수정", "6. patient-group holdout에서 feature distance와 외부 분류 성능을 다시 평가",
    ])
    OUTPUT.write_text("\n".join(sections), encoding="utf-8")
    print(f"saved {OUTPUT}")


if __name__ == "__main__": main()
