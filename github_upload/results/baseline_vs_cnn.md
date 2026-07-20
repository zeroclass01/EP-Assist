# Leakage-safe baseline vs 1D-CNN

## 실행 조건

- Python: 3.12.10, macOS arm64
- PyTorch: 2.13.0 official macOS arm64 wheel
- Accelerator: Apple Silicon MPS (`mps:0`)
- CNN training: 4 epochs; train loss 7.9421 → 6.9800 → 6.1944 → 5.8095
- Test set: patient-level held-out 750 patients, 3,002 episodes
- 동일 test episode signature: `1e4bf21d408f4575`
- Rule-engine task는 비교 대상에서 제외하고 leakage-safe AI task 7개만 비교

Baseline은 leakage-safe tabular context와 downsampled SPEP/UPEP를 사용하는 HistGradientBoosting multi-model이고, CNN은 SPEP+UPEP raw curve만 사용하는 shared 1D convolution body와 7개 task head다. 따라서 아래 결과는 알고리즘 차이뿐 아니라 multimodal context 유무의 차이도 포함한다.

## 주요 결과

| Task | Model | Sensitivity | Specificity | AUROC | Average precision | Balanced accuracy | Macro F1 | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Peak present | Baseline | 99.24% | 98.75% | 0.9994 | 0.9993 | 99.00% | 98.95% | 98.97% |
|  | CNN epoch 4 | 80.44% | 97.33% | 0.9700 | 0.9673 | 88.88% | 89.52% | 89.91% |
| EP state | Baseline | 67.84% | 97.85% | 0.9699 | 0.7050 | 67.84% | 67.07% | 75.15% |
|  | CNN epoch 4 | 28.89% | 94.72% | 0.8791 | 0.3832 | 28.89% | 24.32% | 40.47% |
| ISUB required | Baseline | 49.43% | 88.59% | 0.8063 | 0.7350 | 69.01% | 69.78% | 73.78% |
|  | CNN epoch 4 | 27.67% | 87.25% | 0.6459 | 0.5108 | 57.46% | 56.35% | 64.72% |
| Review priority | Baseline | 90.61% | 95.77% | 0.9735 | 0.9458 | 90.61% | 90.65% | 92.97% |
|  | CNN epoch 4 | 42.90% | 71.83% | 0.7080 | 0.4900 | 42.90% | 42.41% | 58.83% |
| Daratumumab class | Baseline | 74.67% | 99.66% | 0.9973 | 0.8266 | 74.67% | 75.06% | 98.77% |
|  | CNN epoch 4 | 35.56% | 94.36% | 0.8114 | 0.3941 | 35.56% | 34.97% | 86.24% |
| Urine proteinuria type | Baseline | 47.83% | 93.56% | 0.8898 | 0.5750 | 47.83% | 51.40% | 63.42% |
|  | CNN epoch 4 | 28.55% | 90.81% | 0.7791 | 0.3619 | 28.55% | 24.41% | 48.43% |
| Serum–urine discordance | Baseline | 31.25% | 96.91% | 0.7625 | 0.5609 | 64.08% | 67.00% | 83.61% |
|  | CNN epoch 4 | 16.78% | 91.81% | 0.7040 | 0.3342 | 54.29% | 54.37% | 76.62% |

다중분류 sensitivity, specificity, AUROC와 AP는 one-vs-rest macro 평균이다. 이진 task는 Y class를 positive로 사용했다.

## 해석

Baseline이 7개 task 모두에서 CNN보다 우수했다. Accuracy보다 class imbalance에 덜 민감한 AP, sensitivity, balanced accuracy에서도 같은 방향이다.

### Curve만으로 비교적 가능한 task

Peak present는 CNN도 AP 0.9673과 AUROC 0.9700을 보여 raw electrophoresis morphology에 충분한 신호가 있음을 확인했다. 다만 sensitivity가 baseline보다 18.80%p 낮아 작은 peak 또는 background에 묻힌 peak를 더 많이 놓친다. 4 epochs의 짧은 학습, task별 class weight 부재, shared representation의 제한이 원인일 수 있다.

### Clinical/longitudinal context 의존 task

ISUB required, review priority, daratumumab class는 CNN의 macro AP가 각각 0.5108, 0.4900, 0.3941로 낮다. 이 세 label은 curve 형태만이 아니라 FLC, 과거 peak 변화, 투여 이력, review 규칙에 의존한다. Curve-only CNN에 없는 정보이므로 단순히 CNN 구조가 열등하다고 결론 내리기보다 multimodal input 부재가 핵심 원인이다.

Daratumumab class accuracy 86.24%는 높은 것처럼 보이지만 macro sensitivity 35.56%와 macro AP 0.3941이 rare interference class 검출 실패를 보여준다. Accuracy는 majority class 영향으로 과대평가된다.

### Urine 및 discordance task

CNN은 UPEP curve를 입력으로 받지만 urine-type macro AP가 0.3619, discordance AP가 0.3342에 그쳤다. UPEP missing episode, concentration variation, multi-class imbalance, serum/urine 관계를 단순 2-channel shared body가 충분히 표현하지 못한 것으로 보인다. SPEP와 UPEP를 별도 encoder로 처리하고 availability mask 및 cross-attention/fusion을 적용할 필요가 있다.

## 결론과 권고

현재 4-epoch CNN은 baseline을 대체할 수준이 아니다. 다음 CNN 실험에서는 validation macro AP 기반 checkpointing, class-weighted/focal loss, 15–30 epochs early stopping, SPEP/UPEP separate encoders, clinical/longitudinal tabular fusion을 적용해야 한다. 비교 CSV의 모든 행은 동일 test signature를 가지므로 split 차이에 의한 결과 차이는 없다.

이 결과는 synthetic prototype 내부 비교이며 임상 성능 검증이 아니다.

