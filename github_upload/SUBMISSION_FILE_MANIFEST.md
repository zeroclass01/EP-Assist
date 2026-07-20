# GitHub 제출 파일 목록

## 실행에 필요한 파일

- `README.md`, `requirements.txt`
- `app/app.py`
- `scripts/*.py`
- `models/baseline.joblib`, `models/external_curve_only.joblib`
- `data/episodes.csv`, `data/curves.npz`, `data/showcase_manifest.json`
- `results/rule_engine_results.csv`, `results/baseline_predictions_all.csv`
- `examples/upload_demo/virtual_patients_demo.csv`
- `examples/upload_demo/virtual_curves_demo.npz`
- `examples/upload_demo/manifest.json`
- `config/*.json`
- `tests/test_isub_quantification.py`

## 문서와 선별 결과

- `docs/EP_ASSIST_TUTORIAL.md`
- `docs/EP-Assist_실행_및_사용_안내.docx`
- `DATA_SOURCES.md`
- `results/model_performance_review.md`
- `results/system_architecture.md`
- `results/baseline_vs_cnn.*`
- `results/ablation_*`
- `results/daratumumab_safety_analysis.md`
- `results/workflow_impact.*`
- `results/external_validation/submission_metrics.csv`
- `results/external_validation/submission_report.md`
- `results/external_validation/confusion_matrix.png`
- `results/domain_gap/submission_distribution_report.md`
- `results/domain_gap/feature_distribution_comparison.csv`
- `results/domain_gap/harvard_curve_features.csv`
- `results/external_validation/transfer_split.csv`
- `results/isub_examples/`

## 의도적으로 제외한 파일

- `.venv`, cache, 로그 및 임시 문서
- 전체 5,000명 개발용 `data/`, `data_submission/` (제출본에는 1,000명 시연 부분집합만 포함)
- Harvard 원본 `external_data/`
- 전체 prediction과 feature intermediate CSV
- 공모전 지원서 초안 및 수정본
- 비밀번호, API key, `.env`, Streamlit secrets
