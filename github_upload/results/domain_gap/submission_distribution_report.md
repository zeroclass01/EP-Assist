# 제출용 synthetic curve 분포 평가

제출용 generator는 5,000명의 가상환자와 19,992회 검사 episode를 생성한다. 실제 Harvard 곡선을 복제하지 않고, 개발용 calibration subset에서 계산한 집단 수준의 peak 위치·폭·면적, 분획 비율과 곡선 거칠기 분포를 이용해 parametric subtype curve의 sampling 범위를 보정하였다.

## Harvard 곡선과의 평균 feature gap

Composite gap score는 Wasserstein distance, Kolmogorov–Smirnov statistic과 standardized mean difference를 함께 반영한 비교 지표이며 낮을수록 Harvard 곡선의 집단 분포에 가깝다.

| Class | 비교 feature 수 | 제출용 mean gap score | 해석 |
| --- | ---: | ---: | --- |
| NORMAL | 18 | 0.1724 | 주요 정상 변이와 잡음 범위를 반영 |
| MONOCLONAL | 18 | 0.1402 | 위치·폭·shoulder·background subtype을 반영 |
| POLYCLONAL | 18 | 0.1662 | broad/asymmetric gamma 변이를 반영 |
| ACUTE_INFLAMMATION | 18 | 0.2021 | 염증 강도와 hypoalbuminemia 변이를 반영 |
| NEPHROTIC | 18 | 0.1893 | mild/partial/inflammatory subtype을 반영 |
| HYPOPROTEINEMIC | 18 | 0.1997 | albumin 및 generalized protein 감소를 반영 |

## 해석상 제한

- 낮은 feature gap이 임상 분류성능을 직접 보장하지는 않는다.
- Harvard final split은 sampling parameter 계산에서 제외했지만, 이전 분석에서 전체 공개자료의 집단 분포를 확인했으므로 완전히 미열람된 prospective validation은 아니다.
- 실제 성능 주장을 위해서는 새로운 기관 또는 사전에 잠근 환자군에서 별도 검증해야 한다.
