# Feature-group ablation interpretation

## 설계

외부 환자 데이터 없이 동일 synthetic dataset과 기존 patient-level split을 유지했다. 모든 ablation 행의 test signature는 `1e4bf21d408f4575`로 동일하다. 모델과 hyperparameter는 모든 그룹에서 동일한 HistGradientBoosting(max_iter 60, max_leaf_nodes 20)이며 feature만 누적 추가했다.

| Group | 구성 | Feature count |
|---|---|---:|
| A | SPEP curve only; 300좌표를 동일 간격 150좌표로 downsample | 150 |
| B | A + age, sex, department | 160 |
| C | B + leakage-safe associated laboratory results와 missing indicators | 216 |
| D | C + episode index, 검사 간격, prior peak/M-protein, daratumumab exposure/dose interval | 228 |

Gamma fraction, spot/24-hour urine protein concentration, urine fraction/sum, 현재 M-protein/component ground truth와 네 rule-engine label은 어떤 그룹에도 포함하지 않았다.

## Average precision

| Task | A Curve | B + demographics | C + labs | D + longitudinal | D−A |
|---|---:|---:|---:|---:|---:|
| Peak present | 0.9874 | 0.9861 | 0.9953 | 0.9992 | +0.0118 |
| ISUB required | 0.5112 | 0.5120 | 0.5399 | 0.7306 | +0.2194 |
| Daratumumab class, macro | 0.4120 | 0.4089 | 0.4349 | 0.8108 | +0.3988 |
| Review priority, macro | 0.5422 | 0.5409 | 0.7008 | 0.9473 | +0.4051 |
| Serum–urine discordance | 0.3208 | 0.3203 | 0.3447 | 0.3492 | +0.0283 |

## Balanced accuracy

| Task | A Curve | B + demographics | C + labs | D + longitudinal | D−A |
|---|---:|---:|---:|---:|---:|
| Peak present | 93.97% | 93.73% | 96.86% | 99.07% | +5.11%p |
| ISUB required | 59.87% | 59.45% | 60.73% | 68.65% | +8.78%p |
| Daratumumab class, macro | 37.64% | 37.54% | 38.95% | 75.14% | +37.50%p |
| Review priority, macro | 48.83% | 49.15% | 66.46% | 90.46% | +41.62%p |
| Serum–urine discordance | 50.10% | 50.22% | 50.20% | 50.75% | +0.65%p |

## Feature group별 기여

### A. SPEP curve

Peak present는 curve만으로 AP 0.9874, balanced accuracy 93.97%에 도달해 morphology가 지배적인 정보원이다. 반면 ISUB, daratumumab class, review priority는 curve-only AP가 0.41–0.54 수준이다. Serum–urine discordance는 sensitivity 0.49%와 balanced accuracy 50.10%로 사실상 negative class 위주 판정이며 SPEP 단독으로는 사용할 수 없다.

### B. Age/sex/department

Demographics 추가 효과는 거의 없거나 작은 음의 변동이었다. A→B AP 변화는 Peak −0.0012, ISUB +0.0008, daratumumab −0.0031, review −0.0014, discordance −0.0005다. Synthetic generator에서 demographics와 target 관계가 약하게 설정됐으므로 예상 가능한 결과다. 실제 임상적 인과성이나 subgroup 공정성 근거로 해석해서는 안 된다.

### C. Associated laboratory results

Labs는 Peak AP를 0.9861→0.9953, ISUB 0.5120→0.5399, daratumumab 0.4089→0.4349, review priority 0.5409→0.7008로 개선했다. 특히 review priority balanced accuracy가 49.15%→66.46%로 17.31%p 증가해 anemia, renal function, calcium, immunoglobulin/FLC와 같은 연관 검사가 우선순위 규칙에 중요한 보조 신호임을 보여준다.

Serum–urine discordance AP도 0.3203→0.3447로 소폭 증가했지만 balanced accuracy는 사실상 변하지 않았다. Leakage 방지를 위해 직접 urine protein concentration과 urine fraction을 제외했기 때문에 일반 labs만으로 serum/urine 불일치를 구별하기 어렵다.

### D. Longitudinal/treatment history

가장 큰 증분은 C→D에서 나타났다.

- Daratumumab class: AP +0.3759, balanced accuracy +36.19%p
- Review priority: AP +0.2465, balanced accuracy +24.00%p
- ISUB required: AP +0.1906, balanced accuracy +7.92%p
- Peak present: AP +0.0039, balanced accuracy +2.22%p
- Serum–urine discordance: AP +0.0045, balanced accuracy +0.55%p

Daratumumab exposure/dose interval과 과거 peak/M-protein이 interference 감별에 핵심이며, episode 변화 이력이 ISUB 및 review decision에 필요하다는 생성 설계와 일치한다. 단, daratumumab exposure는 정당한 검사 시점 정보이면서도 비노출군을 쉽게 구분하는 강한 feature다. 따라서 전체 성능 외에 exposed-only stress test를 계속 병행해야 한다.

## Task별 결론

- **Peak present:** Curve가 대부분을 설명하고 labs/history는 작은 추가 개선을 제공한다. D sensitivity 99.39%, specificity 98.75%다.
- **ISUB required:** Curve-only로 부족하다. D에서도 sensitivity 49.07%이므로 threshold 조정과 추가 운영 문맥이 필요하다.
- **Daratumumab class:** Longitudinal treatment history가 가장 큰 기여를 한다. Macro AP는 A 0.4120에서 D 0.8108로 증가했다.
- **Review priority:** Labs와 history가 모두 중요하다. Macro AP는 A 0.5422에서 C 0.7008, D 0.9473으로 증가했다.
- **Serum–urine discordance:** 어떤 group도 충분하지 않다. D sensitivity는 2.47%, AP 0.3492다. UPEP curve 및 안전한 serum/urine paired representation이 필요하다.

## 제한사항

이 ablation은 feature 기여를 통제하기 위해 CNN이 아니라 동일 tree estimator를 사용했다. 그룹은 누적형이므로 D의 향상은 labs와 demographics를 유지한 상태에서 longitudinal feature를 추가한 조건부 효과다. Synthetic generator 내부 test이므로 feature 기여가 실제 임상 자료에서 재현된다고 주장할 수 없다.
