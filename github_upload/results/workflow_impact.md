# Laboratory workflow impact

## Scope and assumptions

동일 patient-level test split의 3,002 synthetic episodes를 사용했다. Primary operational candidate는 `baseline`이며 CNN은 비교 시나리오로 함께 계산했다. 실제 환자 자료 또는 실제 검사실 처리시간 자료는 사용하지 않았다.

| Config item | Value |
|---|---:|
| Manual SPEP review | 2.00 min/case |
| Automated low-risk review | 0.50 min/case |
| Automated high-risk review | 3.00 min/case |
| ISUB decision | 1.00 min/case |
| Manual ISUB decision scope | `all_cases` |
| Automated ISUB decision scope | `predicted_required` |

Manual workflow는 모든 case에 SPEP 2분과 ISUB 의사결정 1분을 적용한다. 자동화 workflow는 예측 ROUTINE에 30초, 예측 HIGH/STAT에 3분을 적용하고 ISUB-required 예측에만 1분을 추가한다. 이 정의는 `config/workflow_assumptions.json`에서 변경할 수 있다.

## Test-set total impact

| Model | Manual total | Automated total | Time saved | Reduction | Low/high predicted |
|---|---:|---:|---:|---:|---:|
| baseline | 150.10 h | 91.88 h | 58.23 h | 38.79% | 1,707 / 1,295 |
| cnn_1d_epoch4 | 150.10 h | 57.13 h | 92.97 h | 61.94% | 2,452 / 550 |

Primary baseline은 test set에서 150.10 h의 예상 수기 workflow를 91.88 h로 줄여 58.23 h, 38.79%를 절감한다.

## Daily volume projections

| Model | Cases/day | Manual time | Automated time | Saved time/day | Reduction |
|---|---:|---:|---:|---:|---:|
| baseline | 50 | 2.50 h | 1.53 h | 0.97 h | 38.79% |
| baseline | 100 | 5.00 h | 3.06 h | 1.94 h | 38.79% |
| baseline | 200 | 10.00 h | 6.12 h | 3.88 h | 38.79% |
| cnn_1d_epoch4 | 50 | 2.50 h | 0.95 h | 1.55 h | 61.94% |
| cnn_1d_epoch4 | 100 | 5.00 h | 1.90 h | 3.10 h | 61.94% |
| cnn_1d_epoch4 | 200 | 10.00 h | 3.81 h | 6.19 h | 61.94% |

## ISUB utilization and priority safety

`Unnecessary ISUB avoided`는 reflex-all ISUB comparator에서 true ISUB=N이며 model도 N으로 예측한 true negative다. 필요한 ISUB를 놓친 false negative는 시간 절감으로 인정하지 않고 별도 위해 지표로 표시한다.

| Model | Avoidable unnecessary ISUB | Unnecessary ISUB still ordered | Required ISUB missed | Required ISUB detected | High-priority missed |
|---|---:|---:|---:|---:|---:|
| baseline | 1,654 | 213 | 574 | 561 | 112 |
| cnn_1d_epoch4 | 1,629 | 238 | 821 | 314 | 936 |

### Primary baseline projections

| Cases/day | Unnecessary ISUB avoided | Required ISUB missed | High-priority missed |
|---:|---:|---:|---:|
| 50 | 27.55 | 9.56 | 1.87 |
| 100 | 55.10 | 19.12 | 3.73 |
| 200 | 110.19 | 38.24 | 7.46 |

## Interpretation

- Baseline의 시간 절감은 moderate하지만 high-priority miss와 required-ISUB miss가 남아 있다. 특히 필요한 ISUB를 놓쳐 줄어든 의사결정 시간은 안전한 효율 향상으로 해석하면 안 된다.
- CNN은 ROUTINE/N 예측이 많아 계산상 절감률이 더 높지만, high-priority와 required ISUB 누락이 크게 증가한다. 이는 생산성 향상이 아니라 under-triage에 의한 위험한 시간 단축이다.
- 운영 적용 전에는 review/ISUB threshold를 sensitivity 우선으로 재설정하고, high-risk false negative에 hard safety rule을 적용한 뒤 workflow impact를 다시 계산해야 한다.
- `Unnecessary ISUB avoided`는 실제 현행 주문률 자료가 없는 상태에서 reflex-all comparator를 사용한 최대 잠재치다. 실제 감소 건수로 주장할 수 없다.

## Conclusion

기본 가정에서 primary baseline은 3,002건당 58.23 h (38.79%)를 절감할 잠재력이 있다. 그러나 high-priority 112건과 required ISUB 574건을 놓치므로 현재 threshold 그대로는 안전한 자동화 workflow로 간주할 수 없다. 시간 절감과 안전성 지표를 반드시 함께 최적화해야 한다.
