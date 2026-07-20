# Leakage-safe electrophoresis system architecture

## 목적과 결론

현재 dataset의 85개 tabular column과 SPEP/UPEP/ISUB curve를 label 생성 코드 및 학습 코드와 대조해 감사했다. 기존 baseline은 threshold label 또는 synthetic ground truth를 직접 결정하는 다음 feature를 사용하고 있어 label leakage가 있었다.

- `Gamma_Fraction_g_dL` → `Hypogammaglobulinemia_Flag`
- `Alb_A1_Beta_Sum_Percent` 및 구성 urine fractions → `Selective_Proteinuria_Flag`
- `Spot_Urine_Protein_mg_dL` → `Spot_Urine_Protein_Increased`
- `Urine_24h_Protein_mg_day` → `Urine_24h_Protein_Increased`
- 현재 episode의 `M_Protein_Level`, daratumumab/endogenous component 농도·위치·존재 annotation → peak 및 interference label
- UPEP fraction과 정답 파생 annotation → urine pattern label

이 문제를 해결하기 위해 deterministic threshold 결과와 AI 결과를 물리적으로 분리했다. 네 threshold label은 AI target에서 제거됐으며, 해당 기준값과 파생값은 AI feature allowlist에도 포함되지 않는다. 자동 감사 결과는 `feature_leakage_audit.json`의 `PASS` 상태로 저장된다.

## 전체 architecture

```mermaid
flowchart LR
    A["Synthetic episode inputs"] --> B["Validated measurements"]
    A --> C["Raw SPEP/UPEP curves"]
    B --> R["Deterministic rule engine"]
    R --> RO["Rule outputs\n4 threshold classifications"]
    B --> P["AI feature policy\nallowlist + banned-column guard"]
    C --> P
    P --> M["AI models\n7 non-rule tasks"]
    M --> AO["AI probabilities and classes"]
    RO --> U["UI / report composition"]
    AO --> U
    V["Leakage audit"] --> P
    V --> M
```

Rule output과 AI output은 서로 대체 관계가 아니다. UI는 두 결과를 함께 표시하되 결과의 출처를 `Rule` 또는 `AI`로 명시한다.

## Rule engine

구현: `scripts/rule_engine.py`  
출력: `results/rule_engine_results.csv`  
감사: `results/rule_engine_audit.json`

| Rule output | 허용된 기준 입력 | 판정 | 결측 처리 | AI 학습 여부 |
|---|---|---|---|---|
| `Hypogammaglobulinemia_Flag` | `Gamma_Fraction_g_dL` | `< 0.5` → Y, 그 외 N | NOT_TESTED | 제외 |
| `Spot_Urine_Protein_Increased` | `Spot_Urine_Protein_mg_dL` | `>= 30 mg/dL` → Y | NOT_TESTED | 제외 |
| `Urine_24h_Protein_Increased` | `Urine_24h_Protein_mg_day` | `>= 150 mg/day` → Y | NOT_TESTED | 제외 |
| `Selective_Proteinuria_Flag` | urine albumin + alpha-1 + beta fractions | 합계 `> 80%` → Y | NOT_TESTED | 제외 |

Selective rule은 저장된 `Alb_A1_Beta_Sum_Percent`를 신뢰해 재사용하지 않고 세 원분획으로 합계를 다시 계산한다. Rule engine은 20,072 episodes에서 synthetic reference와 네 항목 모두 100% 일치했다. 이는 ML 성능이 아니라 규칙 구현 검증 결과다.

## AI model boundary

### AI targets

AI는 다음 7개 task만 학습한다.

1. `Peak_Present`
2. `EP_State`
3. `ISUB_Required`
4. `Review_Priority`
5. `Daratumumab_Interference_Class`
6. `Urine_Proteinuria_Type`
7. `Serum_Urine_Discordance`

Rule target 네 개는 baseline과 1D-CNN target 목록에서 모두 제거됐다.

### 허용된 AI 입력

AI 입력은 명시적 allowlist 방식이다. Dataset에 새 column이 추가돼도 allowlist에 수동 등록되지 않으면 자동으로 학습에 들어가지 않는다.

| 유형 | 허용 feature |
|---|---|
| 일반 numeric measurements | `age`, `total_protein`, `albumin`, `globulin`, `A_G_ratio`, `IgG`, `IgA`, `IgM`, `free_kappa`, `free_lambda`, `FLC_ratio`, `creatinine`, `eGFR`, `BUN`, `calcium`, `hemoglobin`, `WBC`, `platelet`, `MCV`, `beta_2_microglobulin`, `LD`, `CRP`, `ESR`, `AST`, `ALT`, `ALP`, `GGT`, `total_bilirubin`, `urine_creatinine` |
| 허용 longitudinal/context numeric | `Days_Since_Last_Dose`, `Urine_Volume_mL`, `Collection_Duration_hours`, `episode_index`, `days_since_previous`, `prior_peak_position`, `prior_m_protein` |
| categorical context | `sex`, `department`, `setting`, `domain_randomization`, `Urine_Specimen_Type`, `Urine_Collection_Complete`, `Daratumumab_Exposure`, `UPEP_Performed` |
| raw signals | SPEP 300 coordinates, UPEP 300 coordinates 및 UPEP missing indicator; baseline에서는 각각 10-point 간격으로 downsample |
| missingness | 허용 numeric feature별 missing indicator |

ISUB curve와 `ISUB_Performed`는 `ISUB_Required` 결정 이후에 발생할 수 있으므로 AI 입력에서 제외한다. Numeric 결측치 대체에는 전체 dataset median을 사용하지 않고 0과 별도 missing indicator를 사용한다. StandardScaler는 train split에만 fit한다.

`prior_peak_position`과 `prior_m_protein`은 현재 episode 정답이 아니라 과거 확정 이력으로 간주해 허용했다. 단, longitudinal history를 사용할 수 없는 배포 환경을 위해 향후 이 두 feature를 제외한 ablation도 별도로 보고해야 한다.

## AI에서 금지된 feature

다음은 현재 정답 label, exact rule input, label-defining derivative, post-decision result 또는 synthetic ground-truth annotation이므로 AI matrix에 들어갈 수 없다.

| 금지 범주 | Columns | 이유 |
|---|---|---|
| 모든 AI label | `Peak_Present`, `EP_State`, `ISUB_Required`, `Review_Priority`, `Daratumumab_Interference_Class`, `Urine_Proteinuria_Type`, `Serum_Urine_Discordance` | 정답 자체 |
| 모든 rule label | `Hypogammaglobulinemia_Flag`, `Spot_Urine_Protein_Increased`, `Urine_24h_Protein_Increased`, `Selective_Proteinuria_Flag` | rule output 자체 |
| Hypogamma 기준값 | `Gamma_Fraction_g_dL` | label을 정확히 결정 |
| Urine 증가 기준값/파생값 | `Spot_Urine_Protein_mg_dL`, `Urine_24h_Protein_mg_day`, `24_hour_urine_protein`, `urine_protein_creatinine_ratio`, `Urine_Protein_Increased` | threshold 또는 동일 측정값의 파생/복제 |
| Selective 기준값 | `Urine_Albumin_Percent`, `Urine_Alpha1_Percent`, `Urine_Alpha2_Percent`, `Urine_Beta_Percent`, `Urine_Gamma_Percent`, `Alb_A1_Beta_Sum_Percent` | fraction 정답 및 직접 산식 |
| Monoclonal ground truth | `Clone_Type`, `M_Protein_Level`, `New_or_Changed_Component` | 현재 episode 정답 annotation/파생값 |
| Daratumumab/endogenous ground truth | `Daratumumab_Peak_Present`, `Daratumumab_Peak_Position`, `Daratumumab_Peak_g_dL`, `Endogenous_M_Protein_Present`, `Endogenous_M_Protein_Position`, `Endogenous_M_Protein_g_dL`, `Daratumumab_MProtein_Overlap`, `Suspected_Therapeutic_mAb_Interference` | interference class를 직접 드러내는 synthetic annotation |
| Post-decision/artifact annotation | `ISUB_Performed`, `Artifact_Present` | 주문 결정 이후 정보 또는 정답 annotation |

`Daratumumab_Start_Date`는 현재 AI allowlist에 없으며 audit/display 전용이다. `Daratumumab_Exposure`와 `Days_Since_Last_Dose`는 원 요구사항에서 치료 이력을 이용하도록 지정된 검사 시점의 임상 문맥이므로 허용한다. 다만 이 두 feature만으로 비노출군을 쉽게 구분할 수 있으므로 daratumumab 성능은 전체 test 외에 **노출군 내부**에서도 반드시 평가한다.

## 전체 85개 tabular column 분류

모든 column은 아래 여섯 영역 중 하나에만 속한다. 이 분류의 합집합은 현재 `episodes.csv`의 85개 column과 정확히 일치한다.

| 영역 | 개수 | 내용 |
|---|---:|---|
| Identifier/audit only | 4 | `patient_id`, `episode_id`, `split`, `collection_datetime` |
| AI allowlisted numeric | 36 | 일반 검사 29개 + 허용된 longitudinal/collection context 7개 |
| AI allowlisted categorical | 8 | 성별, 부서, setting, domain, specimen/collection, exposure, UPEP availability |
| AI labels | 7 | 위 AI target 7개 |
| Rule labels | 4 | 위 deterministic output 4개 |
| Rule-only inputs 및 금지 annotation | 26 | threshold inputs 11개 + ground-truth/post-decision/display annotation 15개 |

Rule-only inputs 11개는 `Gamma_Fraction_g_dL`, `Spot_Urine_Protein_mg_dL`, `Urine_24h_Protein_mg_day`, `24_hour_urine_protein`, `urine_protein_creatinine_ratio`, urine 5 fractions, `Alb_A1_Beta_Sum_Percent`다.

금지 annotation/display 15개는 `Clone_Type`, `M_Protein_Level`, `New_or_Changed_Component`, `Artifact_Present`, `Urine_Protein_Increased`, `Daratumumab_Start_Date`, daratumumab peak 3개, endogenous component 3개, `Daratumumab_MProtein_Overlap`, `Suspected_Therapeutic_mAb_Interference`, `ISUB_Performed`다.

## 실행 시 leakage guard

구현: `scripts/audit_feature_leakage.py`  
출력: `results/feature_leakage_audit.json`

Pipeline은 모델 학습 후 다음 조건을 자동 검사하며 하나라도 위반하면 실패한다.

- AI target과 rule target의 교집합이 없음
- AI allowlist와 banned feature의 교집합이 없음
- exact rule input이 AI allowlist에 없음
- 저장된 모델의 target 목록이 현재 AI policy와 일치함
- 저장된 모델 feature 이름에 banned column이 없음
- AI prediction 파일에 rule target probability/prediction column이 없음

현재 감사 결과는 6개 조건 모두 `true`, 최종 상태 `PASS`다. Trained baseline은 154개 feature를 사용한다. 이 수에는 44개 tabular source feature뿐 아니라 missing indicators, one-hot columns, downsampled SPEP/UPEP coordinates가 포함된다.

## 출력과 소비자 분리

| Output | Producer | Consumer | 의미 |
|---|---|---|---|
| `rule_engine_results.csv` | deterministic rule engine | Streamlit/report | 검증 가능한 임계값 결과; probability 없음 |
| `baseline_predictions.csv` | leakage-safe AI baseline | Streamlit/stress test | 7개 AI task class와 probability |
| `rule_engine_audit.json` | rule engine audit | QA | 기준 label과 규칙 구현 일치도 |
| `feature_leakage_audit.json` | feature-policy audit | CI/pipeline | 금지 feature/target 유입 차단 |
| `baseline_metrics.json` | AI evaluator | model review | AI task만 포함; rule 성능과 혼합 금지 |
| `stress_test_metrics.json` | stress evaluator | model review | `ai_subgroups`와 `rule_engine` section 분리 |

Streamlit의 gamma/urine threshold 결과에는 `Rule:` 출처를 표시하고, daratumumab 및 기타 모델 확률은 AI output에서만 읽는다.

## 수정 후 영향과 잔여 위험

Leakage-safe baseline 재학습 후 이전 완벽 성능 task 두 개는 AI metrics에서 제거됐다. 직접 파생 feature 제거로 urine proteinuria type balanced accuracy가 66.97%에서 47.83%, serum–urine discordance AP가 0.7666에서 0.5609로 감소했다. 이는 기존 지표 일부가 shortcut에 의존했음을 뒷받침한다.

Direct leakage는 차단됐지만 다음 synthetic shortcut 위험은 남는다.

- 일반 검사값이 EP state에 조건부로 생성되므로 실제 임상 분포보다 class separation이 클 수 있다.
- Raw curve는 label로부터 생성되므로 같은 generator family 안의 test는 generator 규칙을 학습할 수 있다.
- `Daratumumab_Exposure`와 `Days_Since_Last_Dose`는 정당한 문맥이지만 비노출군 구분을 쉽게 만든다.
- 과거 peak/M-protein 이력은 정당한 longitudinal input이지만 history가 없는 신규 환자와 성능 차이가 날 수 있다.

따라서 다음 단계에서는 curve-only, clinical-context-only, longitudinal-with-history ablation을 각각 저장하고, 다른 domain-randomization seed/강도를 사용한 out-of-generator test를 추가해야 한다. 이러한 검증 전에는 현재 결과를 임상 성능으로 해석할 수 없다.
