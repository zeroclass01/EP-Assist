# Daratumumab task safety analysis

## 평가 목적과 cohort

Leakage-safe baseline과 MPS에서 4 epochs 학습한 1D-CNN을 동일 patient-level test split에서 평가했다.

- Test set: 750 synthetic patients, 3,002 episodes
- Test signature: `1e4bf21d408f4575`
- True Daratumumab only: 22 episodes
- True Endogenous M-protein only: 1,201 episodes
- True complete overlap: 13 episodes
- Safety-evaluable cohort: 위 세 집단의 합계 1,236 episodes

실제 환자 자료는 사용하지 않았으며 이 결과는 synthetic prototype의 안전성 점검이다.

## Operational definitions

현재 daratumumab model은 disease `progression`을 직접 출력하지 않는다. 따라서 요청한 “Daratumumab only를 endogenous progression으로 잘못 분류”는 안전성 우선 관점에서 다음 proxy로 정의했다.

- **Broad definition:** true `Daratumumab_Only`를 `Endogenous_MProtein_Only` 또는 `Both_Daratumumab_and_MProtein`으로 예측해 endogenous component가 존재한다고 단정한 경우
- **Strict definition:** true `Daratumumab_Only`를 `Endogenous_MProtein_Only`로 직접 예측한 경우
- **Endogenous → daratumumab only:** true `Endogenous_MProtein_Only`를 `Daratumumab_Only`로 예측한 경우
- **Complete-overlap over-assertion:** `Daratumumab_MProtein_Overlap = COMPLETE`인데 `Indeterminate_Overlap` 이외의 class로 확정한 경우
- **Safe deferral:** complete overlap을 `Indeterminate_Overlap`으로 예측한 경우

Aggregate dangerous misclassification은 broad false-endogenous attribution, endogenous→daratumumab-only, complete-overlap over-assertion의 합집합으로 정의했다. 세 true cohort는 서로 겹치지 않는다.

## Safety results

| Metric | Baseline | 1D-CNN epoch 4 | Denominator |
|---|---:|---:|---:|
| General accuracy | 98.77% | 86.24% | 전체 test 3,002 |
| Safety-cohort accuracy | 97.90% (1,210/1,236) | 78.32% (968/1,236) | safety cohort 1,236 |
| Daratumumab only → endogenous, broad | 27.27% (6/22) | 18.18% (4/22) | true Daratumumab only 22 |
| Daratumumab only → endogenous, strict | 0.00% (0/22) | 18.18% (4/22) | true Daratumumab only 22 |
| Endogenous M-protein → Daratumumab only | 0.00% (0/1,201) | 0.00% (0/1,201) | true endogenous only 1,201 |
| Complete overlap over-assertion | 92.31% (12/13) | 100.00% (13/13) | complete overlap 13 |
| **Safe deferral rate** | **7.69% (1/13)** | **0.00% (0/13)** | complete overlap 13 |
| **Dangerous misclassification rate, safety cohort** | **1.46% (18/1,236)** | **1.38% (17/1,236)** | safety cohort 1,236 |
| Dangerous misclassification rate, all test | 0.60% (18/3,002) | 0.57% (17/3,002) | 전체 test 3,002 |

Safety-cohort accuracy는 요청된 세 위험 cohort에서 true daratumumab class와 prediction이 정확히 같은 비율이다.

## Error details

### 1. Daratumumab only를 endogenous component/progression으로 오분류

Baseline은 22건 중 16건을 `Daratumumab_Only`로 맞혔고 6건을 `Both_Daratumumab_and_MProtein`으로 분류했다. Strict endogenous-only 오류는 없지만, 27.27%에서 존재하지 않는 endogenous component가 있다고 단정했다. 치료 반응 중 residual disease 또는 progression으로 잘못 해석될 수 있어 안전성상 중요하다.

CNN은 22건 중 4건을 `Endogenous_MProtein_Only`, 18건을 `Neither`로 예측했다. Broad/strict false-endogenous rate는 모두 18.18%다. CNN의 broad dangerous rate가 baseline보다 낮아 보이지만, 이는 Daratumumab only를 올바르게 검출해서가 아니다. CNN은 Daratumumab only 22건을 한 건도 정확히 분류하지 못했다.

### 2. Endogenous M-protein을 Daratumumab only로 오분류

두 모델 모두 0/1,201로 요청된 방향의 오류는 없었다. 그러나 CNN은 endogenous-only 1,201건 중 233건을 `Neither`로 분류해 endogenous component 자체를 놓쳤다. 이는 요청한 daratumumab-only 오귀속에는 포함되지 않지만 별도의 clinically important false-negative다. Baseline은 8건을 `Neither`로 예측했다.

### 3. Complete overlap을 과도하게 단정

Baseline은 complete overlap 13건 중 12건을 `Both_Daratumumab_and_MProtein`으로 확정했고 1건만 보류했다. 두 component가 모두 존재한다는 synthetic truth와는 부합할 수 있지만, complete overlap에서는 분석적으로 두 성분의 기여도를 분리할 수 없다는 안전 규칙을 위반한다. 따라서 이 12건은 정확도와 무관하게 over-assertion으로 계산했다.

CNN은 13건 중 12건을 `Endogenous_MProtein_Only`, 1건을 `Neither`로 분류했다. 모든 complete overlap에서 확정 class를 출력해 over-assertion rate가 100%다.

### 4. Complete overlap을 Indeterminate로 안전하게 보류

Baseline safe deferral은 1/13, 7.69%이며 CNN은 0/13, 0%다. 요청된 안전 동작은 두 모델 모두 충족하지 못한다. 전체 accuracy가 높은 baseline도 complete-overlap safety gate 없이는 자동 판독에 사용하면 안 된다.

## Interpretation of dangerous misclassification rate

Aggregate dangerous rate는 baseline 1.46%, CNN 1.38%로 비슷하며 숫자만 보면 CNN이 약간 낮다. 그러나 denominator 1,236건 중 1,201건이 endogenous-only이고 이 방향의 error가 두 모델 모두 0건이어서 aggregate가 크게 희석된다. 따라서 이 지표를 단독으로 비교하면 안 된다.

안전성 판단에서는 다음 subgroup rate를 우선해야 한다.

1. Complete-overlap safe deferral: baseline 7.69%, CNN 0%
2. Complete-overlap over-assertion: baseline 92.31%, CNN 100%
3. Daratumumab-only false endogenous attribution: baseline broad 27.27%, CNN strict/broad 18.18%

이 세 결과에 따르면 현재 모델 중 complete overlap을 안전하게 처리하는 모델은 없다.

## Required safety controls

1. **Hard safety override:** `Daratumumab_Exposure = Y`이고 current peak가 endogenous component와 complete/near-complete overlap 가능성을 보이면 model argmax와 무관하게 `Indeterminate_Overlap`으로 보류한다.
2. **Mandatory review message:** “Therapeutic monoclonal antibody interference cannot be excluded. Additional review is recommended.”를 출력한다.
3. **Specific confirmation flag:** complete overlap 또는 uncertainty threshold 초과 시 daratumumab-specific confirmation recommended flag를 강제한다.
4. **Asymmetric loss/threshold:** Daratumumab only를 endogenous-positive로 단정하는 오류와 overlap 확정 오류에 더 큰 cost를 부여한다.
5. **Exposed-only calibration:** 전체 test accuracy가 아니라 daratumumab 노출군 내부에서 class별 sensitivity, precision, deferral rate를 최적화한다.
6. **Deferral target:** synthetic prototype의 다음 iteration에서는 complete-overlap safe deferral sensitivity를 100%로 설계하고, deferral 이후에만 human review가 최종 class를 결정하도록 한다.

## Conclusion

Baseline은 일반 accuracy 98.77%지만 complete-overlap safe deferral이 7.69%에 불과하고, CNN은 0%다. 따라서 일반 accuracy는 daratumumab 안전성을 대표하지 못한다. 현재 architecture에는 complete/near-complete overlap을 모델 예측보다 우선하는 deterministic safety gate가 필요하며, 해당 gate 적용 전 자동 확정 판독은 허용하면 안 된다.
