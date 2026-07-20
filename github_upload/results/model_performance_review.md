# Baseline 및 stress-test 성능 검토

> 주의: 이 문서는 leakage-safe architecture 적용 전 baseline을 분석한 기록이다. 현재 모델 지표는 재학습된 `baseline_metrics.json`을 확인하고, 현재 구조는 `system_architecture.md`를 기준으로 한다.

## 검토 범위와 지표 정의

이 문서는 `baseline_metrics.json`, `stress_test_metrics.json`, test split의 `baseline_predictions.csv`와 `episodes.csv`를 함께 사용해 지표를 재계산한 결과다. Test set은 synthetic patient 750명, 3,002 episodes이며 환자 단위 split 누수는 데이터 검증에서 발견되지 않았다.

- 이진 task의 prevalence와 sensitivity는 `Y` class를 positive로 정의했다.
- 다중분류 task의 prevalence는 class별 비율을 제시했다. Sensitivity, specificity, AUROC, average precision(AP)은 one-vs-rest macro 평균이다.
- Balanced accuracy는 이진분류에서는 sensitivity와 specificity의 평균, 다중분류에서는 class별 recall의 macro 평균이다.
- Accuracy는 참고용으로만 제시한다. 불균형 task의 주된 해석 기준은 AP와 positive-class sensitivity다.
- 모든 결과는 synthetic 생성 규칙에 대한 내부평가이며 실제 임상 성능을 의미하지 않는다.

## Task별 종합 결과

| Task | Prevalence | Sensitivity | Specificity | AUROC | AP | Balanced accuracy | Macro F1 | Accuracy (참고) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Peak present | Y 43.94% | 99.92% | 99.88% | 1.0000 | 1.0000 | 99.90% | 99.90% | 99.90% |
| EP pattern | 13 classes; 4.13–20.22% | 77.14% | 98.59% | 0.9847 | 0.7960 | 77.14% | 76.65% | 83.01% |
| ISUB required | Y 37.81% | 48.19% | 89.98% | 0.8109 | 0.7350 | 69.09% | 69.90% | 74.18% |
| Review priority | HIGH 33.68%, ROUTINE 55.70%, STAT 10.63% | 93.57% | 97.22% | 0.9783 | 0.9582 | 93.57% | 93.93% | 95.50% |
| Daratumumab interference class | 5 classes; 0.43–55.56% | 80.00% | 99.91% | 0.9984 | 0.8820 | 80.00% | 78.76% | 99.57% |
| Hypogammaglobulinemia | Y 9.66% | 100.00% | 100.00% | 1.0000 | 1.0000 | 100.00% | 100.00% | 100.00% |
| Urine proteinuria type | 8 classes; 5.93–36.91% | 66.97% | 96.47% | 0.9593 | 0.7356 | 66.97% | 67.35% | 77.42% |
| Selective proteinuria | Y 15.36% | 100.00% | 99.96% | 1.0000 | 1.0000 | 99.98% | 99.94% | 99.97% |
| Serum–urine discordance | Y 20.25% | 64.80% | 96.91% | 0.8465 | 0.7666 | 80.86% | 83.70% | 90.41% |

### 다중분류 prevalence 상세

| Task | Class prevalence |
|---|---|
| EP pattern | NORMAL 20.22%; STABLE_MONOCLONAL 11.06%; NEW_MONOCLONAL 10.03%; TREATMENT_RESPONSE 8.29%; POLYCLONAL 7.79%; PROGRESSIVE_MONOCLONAL 6.03%; ACUTE_INFLAMMATION 6.00%; CHRONIC_INFLAMMATION 5.96%; HYPOGAMMAGLOBULINEMIA 5.76%; LIVER_BETA_GAMMA_BRIDGING 5.70%; BICLONAL 4.90%; NEPHROTIC 4.13%; RELAPSE 4.13% |
| Daratumumab class | Neither 55.56%; Endogenous only 40.01%; Both 3.26%; Daratumumab only 0.73%; Indeterminate overlap 0.43% |
| Urine type | Normal/minimal 36.91%; Overflow light-chain 13.56%; Tubular 11.26%; Selective glomerular 9.43%; Indeterminate low-concentration 8.13%; Nonselective glomerular 7.83%; Mixed glomerular-tubular 6.96%; Albumin-predominant nephrotic 5.93% |

## Task별 해석

### Peak present

AP 1.0000, sensitivity 99.92%로 사실상 완벽하다. 그러나 입력 feature에 `M_Protein_Level`, `Daratumumab_Peak_g_dL`, `Endogenous_M_Protein_g_dL`이 포함되어 있고 label은 이 값들의 존재와 크기로 직접 결정된다. 따라서 이 결과는 곡선에서 peak를 발견하는 일반화 성능이라기보다 생성 label 산식을 다시 읽은 성능에 가깝다. Curve-only 또는 해당 농도·존재 컬럼을 제외한 ablation 평가가 필요하다.

### EP pattern

Macro AP 0.7960과 balanced accuracy 77.14%는 AUROC 0.9847보다 현실적인 성능 수준을 보여준다. 주요 약점은 RELAPSE sensitivity 20.16%, CHRONIC_INFLAMMATION 31.84%, BICLONAL 40.14%, ACUTE_INFLAMMATION 57.22%다. 반면 NEPHROTIC, POLYCLONAL, LIVER_BETA_GAMMA_BRIDGING은 100% sensitivity였다.

낮은 class recall의 원인은 다음과 같다.

- RELAPSE, progression, stable, treatment response가 동일한 monoclonal baseline에서 연속적인 M-protein 변화로 생성되어 단일 episode feature만으로 경계가 겹친다.
- Chronic/acute inflammation은 유사한 fraction 변화와 lab 분포를 공유한다.
- Biclonal peak가 겹치거나 한 component가 작을 때 30-point downsampled SPEP feature에서 정보가 손실될 수 있다.
- 다중분류 학습에 class weighting이나 rare-class sampling을 적용하지 않았다.

개선 시에는 이전 2–3 episode의 peak 크기·위치 변화량을 명시적으로 넣고, RELAPSE/BICLONAL oversampling과 class-weighted loss를 적용해야 한다.

### ISUB required

Accuracy 74.18%보다 중요한 수치는 양성 sensitivity 48.19%와 AP 0.7350이다. 즉, ISUB가 필요한 synthetic episode의 절반 이상을 기본 0.5 threshold에서 놓친다. Specificity 89.98%는 높지만 검사 누락 비용을 고려하면 현재 operating point는 지나치게 보수적이다.

ISUB label이 신규 peak, 변화량, FLC 불균형, serum–urine discordance, artifact, 최근 ISUB와 저장 serum 여부의 확률 조합으로 생성되고 5% 판단 불일치가 추가된 반면, baseline feature에는 이 조건이 전부 명시적으로 포함되지 않는다. Validation set의 precision–recall curve에서 threshold를 낮춰 sensitivity 우선 operating point를 선택하고, false-negative cost 또는 class weighting을 적용하는 것이 적절하다.

### Review priority

Macro AP 0.9582, balanced accuracy 93.57%로 매우 높다. STAT sensitivity는 88.71%로 HIGH 94.76%, ROUTINE 97.25%보다 낮지만 심한 불균형은 아니다. 다만 priority가 EP state와 `New_or_Changed_Component`에 가까운 규칙으로 생성되고 모델이 M-protein, prior M-protein, episode index 등 같은 생성 원인을 사용하므로 shortcut 가능성이 있다. 생성 규칙 컬럼을 제외한 temporal/curve-only 평가로 성능 유지 여부를 확인해야 한다.

### Daratumumab interference class

Accuracy 99.57%만 보면 우수해 보이지만 rare class 실패를 가린다. `Indeterminate_Overlap` prevalence는 0.43%(test 약 13건)이며 sensitivity가 0%다. 나머지 네 class sensitivity가 100%여서 macro sensitivity가 정확히 80%가 되었다. Macro AP도 0.8820으로 accuracy보다 상당히 낮다.

또한 입력 feature에 `Days_Since_Last_Dose`, `Daratumumab_Peak_g_dL`, `Endogenous_M_Protein_g_dL`이 포함된다. 이는 exposure 및 class 산식과 직접 연결되므로 Neither, endogenous-only, daratumumab-only 분류는 label leakage/shortcut 위험이 매우 높다. 특히 완전 중첩 감별이라는 핵심 임상 난점과 달리 모델은 `Indeterminate_Overlap`을 한 건도 검출하지 못했다.

Overlap class 표본을 충분히 늘리고, class-balanced objective를 사용하며, 직접적인 component 정답 농도·존재 컬럼을 제거해야 한다. 치료 전 곡선과 투여 후 시간 정보만 사용한 별도 longitudinal benchmark가 필요하다.

### Hypogammaglobulinemia

Positive prevalence가 9.66%인 불균형 task인데 AP, sensitivity, specificity가 모두 100%다. 이는 `Hypogammaglobulinemia_Flag = Gamma_Fraction_g_dL < 0.5`이고 동일한 `Gamma_Fraction_g_dL`이 모델 입력에 포함되기 때문이다. 규칙 자동화가 목적이면 ML 대신 명시적 rule engine으로 계산해야 한다. 곡선에서 gamma fraction을 추정하는 모델을 평가하려면 정답 gamma 농도를 feature에서 제거하고 SPEP curve만 입력해야 한다.

### Urine proteinuria type

Macro AP 0.7356, balanced accuracy 66.97%로 전체 task 중 EP pattern과 함께 개선 여지가 크다. Class별 sensitivity는 Indeterminate low-concentration 18.85%, Mixed glomerular-tubular 39.23%, Albumin-predominant nephrotic 43.82%가 낮다. 반면 Overflow 93.37%, Normal/minimal 92.15%, Tubular 90.24%는 높다.

낮은 class는 fraction 분포가 다른 유형과 겹치며, indeterminate label 자체가 저농도·noise 상황을 나타내므로 구분 정보가 제한적이다. 현재 feature에는 urine fractions와 합계가 들어 있어 일부 shortcut도 존재하지만, 유형 생성은 확률적이고 분포 overlap이 있어 완벽하게 복원되지는 않는다. UPEP curve를 직접 사용하는 모델, specimen/collection completeness/concentration factor feature, class-balanced 학습이 필요하다.

### Selective proteinuria

Prevalence 15.36%에도 AP와 sensitivity가 100%다. Label이 `Alb_A1_Beta_Sum_Percent > 80`으로 결정되고 그 합계 및 구성 분획이 모두 입력 feature에 포함되어 있어 명백한 target-definition leakage다. 이 task도 rule engine으로 분리하거나, UPEP curve에서 각 fraction을 추정하는 upstream 모델만 평가해야 한다.

### Serum–urine discordance

Accuracy는 90.41%지만 positive sensitivity는 64.80%에 불과하다. Class imbalance가 있으므로 AP 0.7666과 sensitivity가 핵심 지표다. Specificity 96.91%에 비해 sensitivity가 낮아 discordant case를 놓치는 방향으로 편향돼 있다.

Label이 작은 serum peak + overflow urine, 큰 serum peak + normal urine, 그리고 무작위 5% 사건을 조합해 생성돼 완전히 예측 가능하지 않다. UPEP curve가 baseline feature에 포함되지 않고 SPEP downsample과 수치 feature만 사용되는 점도 원인이다. Serum/UPEP 동시 curve feature, FLC와 specimen quality 정보, threshold 최적화가 필요하다.

## Stress-test 해석

| Subgroup | n | Sensitivity | Specificity | AUROC | AP | Macro F1 | 해석 |
|---|---:|---:|---:|---:|---:|---:|---|
| Daratumumab only | 44 | 100.0% | 100.0% | 1.000 | 1.000 | 1.000 | 직접적인 daratumumab/component feature에 의한 shortcut 가능성 큼 |
| Endogenous IgG-kappa only | 282 | 100.0% | 97.73% | 1.000 | 1.000 | peak/component 정답 파생 feature 영향 가능 |
| Daratumumab + IgG-kappa overlap | 84 | 100.0% | 100.0% | 1.000 | 1.000 | 전체 task의 Indeterminate sensitivity 0%와 모순; subgroup endpoint가 overlap class 검출이 아니라 exposure 검출임 |
| Daratumumab + non-IgG-kappa | 238 | 100.0% | 100.0% | 1.000 | 1.000 | direct feature leakage 가능 |
| Daratumumab peak <0.1 g/dL | 218 | 100.0% | 100.0% | 1.000 | 1.000 | 작은 curve peak 검출 성능으로 해석 불가; peak 농도 자체가 입력됨 |
| Daratumumab peak 0.1–0.25 g/dL | 48 | 100.0% | 100.0% | 1.000 | 1.000 | 동일 |
| Hypogammaglobulinemia <0.5 | 580 | 100.0% | 100.0% | 1.000 | 1.000 | threshold 변수 자체가 입력됨 |
| Spot urine ≥30 mg/dL | 914 | 63.61% | 54.62% | 0.630 | 0.831 | 전용 증가 확률이 아닌 urine-type proxy를 사용해 endpoint 불일치 |
| 24-hour urine ≥150 mg/day | 3,002 | 68.94% | 50.67% | 0.649 | 0.750 | 전용 증가 확률이 아닌 urine-type proxy를 사용해 endpoint 불일치 |
| Selective proteinuria >80% | 922 | 100.0% | 99.78% | 1.000 | 1.000 | 정답 합계가 입력됨 |
| Overflow light-chain | 814 | 100.0% | 99.68% | 1.000 | 1.000 | 평가 endpoint가 overflow-type 자체가 아니라 Peak_Present여서 subgroup 성능으로 부적절 |

Stress-test의 `n`은 순수 subgroup 건수가 아니라 subgroup positive와 코드가 앞에서 선택한 동일 수의 reference row를 합친 수다. 또한 reference가 무작위·층화 표본이 아니라 원본 순서의 첫 negative들이어서 selection bias가 생길 수 있다. Daratumumab overlap subgroup이 완벽한데 전체 모델이 Indeterminate overlap을 전혀 검출하지 못하는 이유도, stress test가 overlap class 검출 대신 daratumumab exposure probability를 평가했기 때문이다.

Spot/24-hour urine subgroup은 `Urine_Protein_Increased` 전용 모델 확률이 아니라 `1 - P(Normal or minimal proteinuria)`를 score로 사용한다. 따라서 높은 AP는 case-reference 표본의 높은 positive prevalence 영향을 받고, 낮은 specificity와 AUROC가 실제 proxy 부적합을 더 잘 보여준다. 현재 stress 결과를 해당 임계값 분류기의 검증 결과로 사용하면 안 된다.

## Label leakage 및 평가 설계 결론

환자 단위 split은 올바르지만, 이는 같은 환자의 직접 누수만 막는다. Synthetic label을 생성한 수치가 test feature에도 그대로 존재하면 train/test가 분리돼도 생성 규칙 leakage는 남는다.

| Task | 주요 shortcut/leakage 후보 | 판단 |
|---|---|---|
| Peak present | M-protein 및 daratumumab/endogenous component 농도 | 높음 |
| EP pattern | 상태와 연동해 생성된 labs, M-protein; 일부 class는 곡선 특징 자체 | 중간; 일부 과도한 class 성능 점검 필요 |
| ISUB required | label 생성 요인의 일부만 feature에 존재, 확률 label/불일치 포함 | 직접 leakage보다 threshold·정보 부족 문제 |
| Review priority | state, M-protein, prior M-protein과 거의 결정적 관계 | 중간–높음 |
| Daratumumab class | 투여 후 일수, daratumumab peak 농도, endogenous 농도 | 높음 |
| Hypogammaglobulinemia | Gamma fraction 절대농도 | 확정적 |
| Urine type | 정답 생성에 사용된 urine fraction들 | 중간–높음 |
| Selective proteinuria | Alb+A1+Beta 합계와 구성 분획 | 확정적 |
| Serum–urine discordance | M-protein 및 urine pattern proxy; 일부 무작위 label | 중간 |

## 권고 후속조치

1. **규칙 task와 ML task를 분리한다.** Hypogammaglobulinemia, spot/24-hour urine 증가, selective proteinuria는 임계값 rule engine으로 산출하고 ML 성능으로 홍보하지 않는다.
2. **세 가지 feature ablation benchmark를 만든다.** `(a) curve-only`, `(b) curve + 검사 시점에 실제 이용 가능한 labs`, `(c) longitudinal history`를 분리하고, 정답 component 농도·존재·합계 컬럼은 제외한다.
3. **Rare-class endpoint를 직접 평가한다.** Indeterminate overlap을 binary one-vs-rest로 평가하고 최소 sensitivity, AP, calibration과 bootstrap confidence interval을 저장한다.
4. **ISUB와 discordance threshold를 validation PR curve로 조정한다.** Accuracy 최적화 대신 목표 sensitivity를 먼저 정하고 그때의 specificity/precision을 보고한다.
5. **EP/urine 다중분류에 class-balanced 학습을 적용한다.** 특히 RELAPSE, BICLONAL, indeterminate urine, mixed urine에 oversampling 또는 class weight를 사용한다.
6. **Stress-test 구현을 수정한다.** 각 subgroup이 평가하려는 target의 실제 전용 probability를 사용하고, 전체 적절한 control population 또는 seed를 고정한 층화 표본을 사용한다. Subgroup case 수와 control 수를 따로 보고한다.
7. **Synthetic 규칙 변경에 대한 외부 시나리오 test를 만든다.** Train generator와 다른 peak 위치, noise, overlap, prevalence를 가진 held-out generator configuration을 사용해 생성 규칙 암기 여부를 확인한다.

현재 baseline은 synthetic 파이프라인의 실행 가능성을 확인하는 데는 유용하지만, 완벽하거나 매우 높은 task 성능을 임상적 판독 능력으로 해석해서는 안 된다. 우선순위는 `Indeterminate_Overlap` sensitivity 0%, ISUB sensitivity 48.19%, urine-type rare class recall 저하를 해결하고, threshold-derived task를 ML 평가에서 분리하는 것이다.
