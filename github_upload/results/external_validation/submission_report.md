# 제출용 모델 공개 SPEP 탐색평가

## 평가 범위

제출용 synthetic generator로 5,000명의 가상환자와 19,992회 검사 episode를 생성하였다. 36개 class–subtype 조합을 포함했으며 Harvard 공개 SPEP 곡선과 6자리 반올림 기준으로 동일한 곡선은 없었다. Component 기반 ISUB 10,246건을 자동 검사하여 유효 패턴 9,610건만 표시하고, 유효성 검사를 통과하지 못한 636건은 출력에서 제외하였다.

공개 평가는 area-normalized 300-point SPEP 입력과 동일한 HistGradientBoosting 설정을 사용하였다. 모든 수치는 공개자료에서 분리한 동일 final test 268건에 대한 탐색 결과다. 공개자료의 분포를 개발 과정에서 확인했으므로 독립적인 전향적 외부검증으로 해석하지 않는다.

## 전체 성능

| n | accuracy | balanced accuracy | macro F1 | macro AUROC OvR | macro average precision |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 268 | 0.448 | 0.347 | 0.275 | 0.874 | 0.589 |

Class imbalance를 고려하여 accuracy보다 balanced accuracy, macro F1, class별 sensitivity와 average precision을 우선 해석하였다.

## Class별 성능

| Class | Support | Sensitivity | Specificity | AUROC | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| NORMAL | 59 | 0.966 | 0.593 | 0.845 | 0.552 |
| MONOCLONAL | 64 | 0.828 | 0.725 | 0.876 | 0.838 |
| POLYCLONAL | 49 | 0.102 | 0.995 | 0.981 | 0.893 |
| ACUTE_INFLAMMATION | 14 | 0.000 | 0.996 | 0.926 | 0.348 |
| NEPHROTIC | 27 | 0.185 | 0.988 | 0.920 | 0.617 |
| HYPOPROTEINEMIC | 55 | 0.000 | 0.991 | 0.698 | 0.289 |

MONOCLONAL sensitivity는 0.828, average precision은 0.838이었다. 반면 POLYCLONAL, ACUTE_INFLAMMATION, NEPHROTIC 및 HYPOPROTEINEMIC의 argmax sensitivity가 낮아 broad six-class 자동 확정에는 사용할 수 없다. 일부 class에서 AUROC가 sensitivity보다 높은 것은 ranking signal은 있으나 class prior와 decision boundary의 보정이 더 필요함을 시사한다.

## 지정 오류

- Normal → monoclonal: 2/59, 3.4%
- Nephrotic → acute inflammation: 1/27, 3.7%
- Monoclonal false positive: 56/204, 27.5%
- Monoclonal false negative: 11/64, 17.2%

## 제한

- Harvard 공개자료에는 UPEP, ISUB, daratumumab 및 longitudinal label이 없어 해당 기능은 평가하지 못했다.
- 공개자료 전체의 집단 feature 분포를 개발 과정에서 확인했으므로 완전히 미열람된 임상 외부검증이 아니다.
- 동일 환자의 중복 가능성을 완전히 배제하지 못했으며 실제 임상 적용 전 비식별 후향적 검증과 다기관 검증이 필요하다.

상세 수치는 `submission_metrics.csv`를 참조한다.
